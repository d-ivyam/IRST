"""Tiny CNN false-alarm rejector in plain numpy (PyTorch/sklearn unavailable).

Architecture: 3 x [conv 3x3 'same' -> ReLU -> max-pool 2] with 8, 16, 32
channels, global average pooling, optional concatenation of handcrafted
features, dense 16 + ReLU, dense 1 (logit). Trained with Adam on a
class-weighted binary cross-entropy.
"""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


PATCH = 32
STD_FLOOR = 2.0
CHANNELS = (8, 16, 32)
HIDDEN = 16


# ---- patches ----------------------------------------------------------------

def extract_patches(image, centroids, size=PATCH, std_floor=STD_FLOOR):
    """size x size patches centred on (x, y) centroids, reflect-padded,
    normalized per patch: (p - mean) / max(std, std_floor)."""
    half = size // 2
    padded = np.pad(image.astype(np.float32), half, mode="reflect")
    patches = np.empty((len(centroids), size, size), dtype=np.float32)
    for i, (cx, cy) in enumerate(centroids):
        x, y = int(round(cx)), int(round(cy))
        patch = padded[y:y + size, x:x + size]   # padded offset cancels -half
        patches[i] = (patch - patch.mean()) / max(float(patch.std()), std_floor)
    return patches


def dihedral(patches, k, flip):
    """Rotate by k*90 degrees, optionally flip; patches shape (N, H, W)."""
    out = np.rot90(patches, k, axes=(1, 2))
    return out[:, :, ::-1] if flip else out


# ---- layers -------------------------------------------------------------------

def conv_forward(x, W, b):
    n, c, h, w = x.shape
    xp = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)))
    cols = sliding_window_view(xp, (3, 3), axis=(2, 3))          # n,c,h,w,3,3
    cols = cols.transpose(0, 2, 3, 1, 4, 5).reshape(n * h * w, c * 9)
    out = (cols @ W + b).reshape(n, h, w, -1).transpose(0, 3, 1, 2)
    return np.ascontiguousarray(out), (cols, x.shape)


def conv_backward(dout, W, cache):
    cols, (n, c, h, w) = cache
    d = dout.transpose(0, 2, 3, 1).reshape(-1, W.shape[1])
    dW = cols.T @ d
    db = d.sum(axis=0)
    dcols = (d @ W.T).reshape(n, h, w, c, 3, 3)
    dxp = np.zeros((n, c, h + 2, w + 2), dtype=dout.dtype)
    for i in range(3):
        for j in range(3):
            dxp[:, :, i:i + h, j:j + w] += dcols[:, :, :, :, i, j].transpose(0, 3, 1, 2)
    return dxp[:, :, 1:-1, 1:-1], dW, db


def pool_forward(x):
    n, c, h, w = x.shape
    r = x.reshape(n, c, h // 2, 2, w // 2, 2)
    out = r.max(axis=(3, 5))
    mask = r == out[:, :, :, None, :, None]
    mask = mask / mask.sum(axis=(3, 5), keepdims=True)
    return out, (mask, x.shape)


def pool_backward(dout, cache):
    mask, shape = cache
    return (mask * dout[:, :, :, None, :, None]).reshape(shape)


# ---- model --------------------------------------------------------------------

class TinyCNN:
    def __init__(self, n_features=0, seed=0):
        rng = np.random.default_rng(seed)
        self.n_features = n_features
        self.params = {}
        c_in = 1
        for index, c_out in enumerate(CHANNELS):
            fan_in = c_in * 9
            self.params[f"W{index}"] = (rng.normal(size=(fan_in, c_out))
                                        * np.sqrt(2 / fan_in)).astype(np.float32)
            self.params[f"b{index}"] = np.zeros(c_out, dtype=np.float32)
            c_in = c_out
        dense_in = CHANNELS[-1] + n_features
        self.params["Wd"] = (rng.normal(size=(dense_in, HIDDEN))
                             * np.sqrt(2 / dense_in)).astype(np.float32)
        self.params["bd"] = np.zeros(HIDDEN, dtype=np.float32)
        self.params["Wo"] = (rng.normal(size=(HIDDEN, 1))
                             * np.sqrt(1 / HIDDEN)).astype(np.float32)
        self.params["bo"] = np.zeros(1, dtype=np.float32)
        self.feature_mean = np.zeros(n_features, dtype=np.float32)
        self.feature_std = np.ones(n_features, dtype=np.float32)

    @property
    def n_params(self):
        return int(sum(p.size for p in self.params.values()))

    def forward(self, patches, features=None):
        """Return logits (N,) and a cache for backward."""
        p = self.params
        x = patches[:, None, :, :].astype(np.float32)
        caches = []
        for index in range(len(CHANNELS)):
            x, conv_cache = conv_forward(x, p[f"W{index}"], p[f"b{index}"])
            relu_mask = x > 0
            x = x * relu_mask
            x, pool_cache = pool_forward(x)
            caches.append((conv_cache, relu_mask, pool_cache))
        spatial = x.shape
        z = x.mean(axis=(2, 3))
        if self.n_features:
            f = (features - self.feature_mean) / self.feature_std
            z = np.concatenate([z, f.astype(np.float32)], axis=1)
        hidden = z @ p["Wd"] + p["bd"]
        hidden_mask = hidden > 0
        hidden = hidden * hidden_mask
        logits = (hidden @ p["Wo"] + p["bo"])[:, 0]
        return logits, (caches, spatial, z, hidden, hidden_mask)

    def backward(self, dlogits, cache):
        caches, spatial, z, hidden, hidden_mask = cache
        p = self.params
        grads = {}
        d = dlogits[:, None].astype(np.float32)
        grads["Wo"] = hidden.T @ d
        grads["bo"] = d.sum(axis=0)
        d = (d @ p["Wo"].T) * hidden_mask
        grads["Wd"] = z.T @ d
        grads["bd"] = d.sum(axis=0)
        d = (d @ p["Wd"].T)[:, :CHANNELS[-1]]
        n, c, h, w = spatial
        d = np.broadcast_to(d[:, :, None, None] / (h * w), spatial)
        for index in reversed(range(len(CHANNELS))):
            conv_cache, relu_mask, pool_cache = caches[index]
            d = pool_backward(d, pool_cache) * relu_mask
            d, grads[f"W{index}"], grads[f"b{index}"] = conv_backward(
                d, p[f"W{index}"], conv_cache)
        return grads

    def predict_proba(self, patches, features=None, batch=1024):
        out = []
        for start in range(0, len(patches), batch):
            f = None if features is None else features[start:start + batch]
            logits, _ = self.forward(patches[start:start + batch], f)
            out.append(1 / (1 + np.exp(-np.clip(logits, -35, 35))))
        return np.concatenate(out) if out else np.empty(0)

    def save(self, path, extra=None):
        np.savez(path, n_features=self.n_features, feature_mean=self.feature_mean,
                 feature_std=self.feature_std, extra=np.array(extra or {}, dtype=object),
                 **self.params)

    @classmethod
    def load(cls, path):
        data = np.load(path, allow_pickle=True)
        model = cls(n_features=int(data["n_features"]))
        for key in model.params:
            model.params[key] = data[key]
        model.feature_mean = data["feature_mean"]
        model.feature_std = data["feature_std"]
        model.extra = data["extra"].item()
        return model


def weighted_bce(logits, y, w):
    """Mean weighted BCE with logits and its gradient w.r.t. the logits."""
    p = 1 / (1 + np.exp(-np.clip(logits, -35, 35)))
    loss = np.maximum(logits, 0) - logits * y + np.log1p(np.exp(-np.abs(logits)))
    total = w.sum()
    return float((w * loss).sum() / total), (w * (p - y) / total).astype(np.float32)


class Adam:
    def __init__(self, params, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr, self.beta1, self.beta2, self.eps = lr, beta1, beta2, eps
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.t = 0

    def step(self, params, grads):
        self.t += 1
        for k in params:
            g = grads[k].astype(np.float32)
            self.m[k] = self.beta1 * self.m[k] + (1 - self.beta1) * g
            self.v[k] = self.beta2 * self.v[k] + (1 - self.beta2) * g * g
            m_hat = self.m[k] / (1 - self.beta1 ** self.t)
            v_hat = self.v[k] / (1 - self.beta2 ** self.t)
            params[k] -= (self.lr * m_hat / (np.sqrt(v_hat) + self.eps)).astype(np.float32)
