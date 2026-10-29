"""Small histogram gradient-boosting classifier in plain numpy.

sklearn and LightGBM are not available in this environment, so this
implements binary logistic boosting with depth-limited trees on
quantile-binned features (the same idea as sklearn's
HistGradientBoostingClassifier, without its refinements).
"""

import json

import numpy as np


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -35, 35)))


class HistGBM:
    def __init__(self, n_estimators=300, learning_rate=0.05, max_depth=3,
                 max_bins=64, min_child_weight=1e-3, min_samples_leaf=20,
                 l2=1.0, seed=0):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.max_bins = max_bins
        self.min_child_weight = min_child_weight
        self.min_samples_leaf = min_samples_leaf
        self.l2 = l2
        self.seed = seed
        self.edges = None
        self.trees = []
        self.base_score = 0.0

    # ---- binning ----------------------------------------------------------

    def _fit_bins(self, X):
        quantiles = np.linspace(0, 1, self.max_bins + 1)[1:-1]
        self.edges = [np.unique(np.quantile(X[:, j], quantiles))
                      for j in range(X.shape[1])]

    def _bin(self, X):
        binned = np.empty(X.shape, dtype=np.uint8)
        for j, edges in enumerate(self.edges):
            binned[:, j] = np.searchsorted(edges, X[:, j], side="right")
        return binned

    # ---- training ---------------------------------------------------------

    def _build_tree(self, binned, grad, hess):
        n, n_features = binned.shape
        n_bins = self.max_bins
        # node arrays: feature, bin threshold (go left if bin <= thr), left, right, value
        nodes = [[-1, 0, -1, -1, 0.0]]
        node_of = np.zeros(n, dtype=np.int64)
        frontier = [0]

        for depth in range(self.max_depth + 1):
            next_frontier = []
            for node in frontier:
                rows = np.flatnonzero(node_of == node)
                g, h = grad[rows], hess[rows]
                G, H = g.sum(), h.sum()
                nodes[node][4] = -G / (H + self.l2)

                if depth == self.max_depth or len(rows) < 2 * self.min_samples_leaf:
                    continue

                offsets = (binned[rows] + (np.arange(n_features) * n_bins)[None, :]).ravel()
                size = n_features * n_bins

                def histogram(values):
                    weights = None if values is None else np.repeat(values, n_features)
                    return np.bincount(offsets, weights, minlength=size).reshape(
                        n_features, n_bins)

                hist_g, hist_h, hist_n = histogram(g), histogram(h), histogram(None)

                GL = np.cumsum(hist_g, axis=1)[:, :-1]
                HL = np.cumsum(hist_h, axis=1)[:, :-1]
                NL = np.cumsum(hist_n, axis=1)[:, :-1]
                GR, HR, NR = G - GL, H - HL, len(rows) - NL

                gain = (GL ** 2 / (HL + self.l2) + GR ** 2 / (HR + self.l2)
                        - G ** 2 / (H + self.l2))
                valid = ((NL >= self.min_samples_leaf) & (NR >= self.min_samples_leaf)
                         & (HL >= self.min_child_weight) & (HR >= self.min_child_weight))
                gain = np.where(valid, gain, -np.inf)

                best = int(np.argmax(gain))
                feature, threshold = divmod(best, n_bins - 1)
                if not np.isfinite(gain.flat[best]) or gain.flat[best] <= 1e-12:
                    continue

                left, right = len(nodes), len(nodes) + 1
                nodes.append([-1, 0, -1, -1, 0.0])
                nodes.append([-1, 0, -1, -1, 0.0])
                nodes[node][:4] = [feature, threshold, left, right]

                goes_left = binned[rows, feature] <= threshold
                node_of[rows[goes_left]] = left
                node_of[rows[~goes_left]] = right
                next_frontier += [left, right]
            frontier = next_frontier
            if not frontier:
                break

        tree = np.array(nodes, dtype=np.float64)
        tree[:, 4] *= self.learning_rate
        return tree

    def fit(self, X, y, sample_weight=None, X_val=None, y_val=None,
            w_val=None, patience=50):
        """Fit; with validation data, stop when val log-loss stops improving."""
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        w = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight)

        self._fit_bins(X)
        binned = self._bin(X)

        p0 = np.clip(np.average(y, weights=w), 1e-6, 1 - 1e-6)
        self.base_score = float(np.log(p0 / (1 - p0)))
        raw = np.full(len(y), self.base_score)
        self.trees = []

        if X_val is not None:
            binned_val = self._bin(np.asarray(X_val, dtype=np.float64))
            raw_val = np.full(len(y_val), self.base_score)
            w_val = np.ones(len(y_val)) if w_val is None else w_val
            best_loss, best_count, history = np.inf, 0, []

        for _ in range(self.n_estimators):
            p = _sigmoid(raw)
            grad = (p - y) * w
            hess = np.maximum(p * (1 - p), 1e-6) * w
            tree = self._build_tree(binned, grad, hess)
            self.trees.append(tree)
            raw += self._predict_tree(tree, binned)

            if X_val is not None:
                raw_val += self._predict_tree(tree, binned_val)
                pv = np.clip(_sigmoid(raw_val), 1e-7, 1 - 1e-7)
                loss = -np.average(y_val * np.log(pv) + (1 - y_val) * np.log(1 - pv),
                                   weights=w_val)
                history.append(loss)
                if loss < best_loss - 1e-6:
                    best_loss, best_count = loss, len(self.trees)
                elif len(self.trees) - best_count >= patience:
                    break

        if X_val is not None:
            self.trees = self.trees[:best_count]
            self.val_history = history
        return self

    # ---- prediction -------------------------------------------------------

    @staticmethod
    def _predict_tree(tree, binned):
        node = np.zeros(len(binned), dtype=np.int64)
        while True:
            feature = tree[node, 0].astype(np.int64)
            internal = feature >= 0
            if not internal.any():
                break
            rows = np.flatnonzero(internal)
            go_left = binned[rows, feature[rows]] <= tree[node[rows], 1]
            node[rows] = np.where(go_left, tree[node[rows], 2], tree[node[rows], 3]).astype(np.int64)
        return tree[node, 4]

    def decision_function(self, X):
        binned = self._bin(np.asarray(X, dtype=np.float64))
        raw = np.full(len(binned), self.base_score)
        for tree in self.trees:
            raw += self._predict_tree(tree, binned)
        return raw

    def predict_proba(self, X):
        return _sigmoid(self.decision_function(X))

    # ---- persistence ------------------------------------------------------

    def save(self, path, extra=None):
        payload = {
            "params": {k: getattr(self, k) for k in (
                "n_estimators", "learning_rate", "max_depth", "max_bins",
                "min_child_weight", "min_samples_leaf", "l2", "seed")},
            "base_score": self.base_score,
            "edges": [e.tolist() for e in self.edges],
            "trees": [t.tolist() for t in self.trees],
            "extra": extra or {},
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            payload = json.load(f)
        model = cls(**payload["params"])
        model.base_score = payload["base_score"]
        model.edges = [np.array(e) for e in payload["edges"]]
        model.trees = [np.array(t) for t in payload["trees"]]
        model.extra = payload.get("extra", {})
        return model
