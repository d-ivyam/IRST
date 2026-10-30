"""Multi-target tracking for SIMULATED sequences: constant-velocity Kalman filter,
Mahalanobis + max-jump gating, global nearest neighbour (Hungarian) association,
M-of-N confirmation, coasting and deletion; plus sequence-level metrics.
"""

import math

import numpy as np

from src.components import match_pairs


# All tracker parameters, fixed a priori (not tuned on outcome metrics):
#   measurement sigma ~1 px: centroid error plus platform jitter (uniform +-1.5 px, std 0.87);
#   process noise: white acceleration 0.5 px/frame^2; initial velocity sigma 4 px/frame
#   (the fastest simulated speed); gate = chi-square 99% with 2 dof.
TRACKER = {
    "meas_sigma": 1.0,
    "accel_sigma": 0.5,
    "init_vel_sigma": 4.0,
    "gate_chi2": 9.21,
    "max_jump": 8.0,
    "confirm_m": 3,
    "confirm_n": 5,
    "delete_misses": 5,
    # Optional motion gate (post-hoc design change, see RESULTS.md): report a confirmed
    # track only if its filtered position moved more than motion_gate_px over the last
    # motion_window frames (whole history for younger tracks). None = off.
    "motion_gate_px": None,
    "motion_window": 10,
}

BIG = 1e9


def hungarian(cost):
    """Minimum-cost assignment for a rectangular cost matrix.

    Returns a list of (row, col) pairs, one per row if rows <= cols (else one
    per column). O(n^2 m) shortest augmenting path (Kuhn-Munkres with potentials).
    """
    cost = np.asarray(cost, dtype=float)
    if cost.size == 0:
        return []
    transposed = cost.shape[0] > cost.shape[1]
    a = cost.T if transposed else cost
    n, m = a.shape
    u, v = np.zeros(n + 1), np.zeros(m + 1)
    p = np.zeros(m + 1, dtype=int)      # p[j] = row (1-based) assigned to column j
    way = np.zeros(m + 1, dtype=int)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = np.full(m + 1, np.inf)
        used = np.zeros(m + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = p[j0]
            free = ~used[1:]
            cur = a[i0 - 1] - u[i0] - v[1:]
            better = free & (cur < minv[1:])
            minv[1:][better] = cur[better]
            way[1:][better] = j0
            candidates = np.where(free, minv[1:], np.inf)
            j1 = int(np.argmin(candidates)) + 1
            delta = candidates[j1 - 1]
            u[p[used]] += delta
            v[used] -= delta
            minv[1:][free] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while j0:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
    pairs = [(p[j] - 1, j - 1) for j in range(1, m + 1) if p[j] > 0]
    if transposed:
        pairs = [(c, r) for r, c in pairs]
    return sorted(pairs)


class Track:
    def __init__(self, track_id, position, config):
        r = config["meas_sigma"] ** 2
        vel = config["init_vel_sigma"] ** 2
        self.id = track_id
        self.x = np.array([position[0], position[1], 0.0, 0.0])
        self.P = np.diag([r, r, vel, vel])
        self.history = [True]
        self.misses = 0
        self.confirmed = False
        self.age = 1
        self.positions = [self.x[:2].copy()]


class Tracker:
    F = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=float)
    H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=float)

    def __init__(self, config=None):
        self.config = dict(TRACKER, **(config or {}))
        q = self.config["accel_sigma"] ** 2
        self.Q = q * np.array([[0.25, 0, 0.5, 0], [0, 0.25, 0, 0.5],
                               [0.5, 0, 1, 0], [0, 0.5, 0, 1]])
        self.R = np.eye(2) * self.config["meas_sigma"] ** 2
        self.tracks = []
        self.next_id = 1

    def step(self, detections):
        """Process one frame of (k, 2) detections; return confirmed tracks as
        [(id, x, y, coasting)]."""
        c = self.config
        detections = np.asarray(detections, dtype=float).reshape(-1, 2)

        for t in self.tracks:
            t.x = self.F @ t.x
            t.P = self.F @ t.P @ self.F.T + self.Q

        cost = np.full((len(self.tracks), len(detections)), BIG)
        for i, t in enumerate(self.tracks):
            if not len(detections):
                break
            S = self.H @ t.P @ self.H.T + self.R
            diff = detections - t.x[:2]
            d2 = np.einsum("ij,jk,ik->i", diff, np.linalg.inv(S), diff)
            ok = (d2 <= c["gate_chi2"]) & (np.linalg.norm(diff, axis=1) <= c["max_jump"])
            cost[i, ok] = d2[ok]

        assigned_tracks, assigned_dets = set(), set()
        rows = np.flatnonzero((cost < BIG).any(axis=1))
        cols = np.flatnonzero((cost < BIG).any(axis=0))
        if len(rows) and len(cols):
            for r, k in hungarian(cost[np.ix_(rows, cols)]):
                i, j = rows[r], cols[k]
                if cost[i, j] < BIG:
                    assigned_tracks.add(i)
                    assigned_dets.add(j)
                    self._update(self.tracks[i], detections[j])

        for i, t in enumerate(self.tracks):
            t.positions.append(t.x[:2].copy())
            t.age += 1
            if i not in assigned_tracks:
                t.history.append(False)
                t.misses += 1
            if not t.confirmed and sum(t.history[-c["confirm_n"]:]) >= c["confirm_m"]:
                t.confirmed = True

        self.tracks = [t for t in self.tracks if self._alive(t)]
        for j in range(len(detections)):
            if j not in assigned_dets:
                self.tracks.append(Track(self.next_id, detections[j], c))
                self.next_id += 1

        return [(t.id, t.x[0], t.x[1], t.history[-1] is False)
                for t in self.tracks if t.confirmed and self._moving(t)]

    def _moving(self, t):
        gate = self.config["motion_gate_px"]
        if gate is None:
            return True
        window = min(self.config["motion_window"], len(t.positions) - 1)
        if window < 1:
            return False
        return float(np.linalg.norm(t.positions[-1] - t.positions[-1 - window])) > gate

    def _update(self, t, z):
        S = self.H @ t.P @ self.H.T + self.R
        K = t.P @ self.H.T @ np.linalg.inv(S)
        t.x = t.x + K @ (z - self.H @ t.x)
        t.P = (np.eye(4) - K @ self.H) @ t.P
        t.history.append(True)
        t.misses = 0

    def _alive(self, t):
        c = self.config
        if t.confirmed:
            return t.misses < c["delete_misses"]
        # A tentative track that can no longer reach M hits within its first N frames.
        return t.age < c["confirm_n"] or sum(t.history[-c["confirm_n"]:]) >= c["confirm_m"]


def run_tracker(detections_per_frame, config=None):
    tracker = Tracker(config)
    return [tracker.step(d) for d in detections_per_frame]


def sequence_metrics(truth, detections_per_frame, tracks_per_frame, tol=3.0):
    """Detector and tracker metrics for one sequence.

    truth: (T, K, 2) true positions; detections_per_frame: list of (k, 2);
    tracks_per_frame: list of [(id, x, y, coasting)] confirmed tracks.
    """
    T, K, _ = truth.shape
    det_hits = det_false = track_hits = track_false = 0
    covered_by = np.zeros((T, K), dtype=np.int64)       # confirmed track id, 0 = none
    errors = [[] for _ in range(K)]
    track_frames, track_matched = {}, {}

    for f in range(T):
        dets = np.asarray(detections_per_frame[f]).reshape(-1, 2)
        matched, detected = match_pairs(dets, truth[f], tol)
        det_hits += int(detected.sum())
        det_false += int((~matched).sum())

        tracks = tracks_per_frame[f]
        positions = np.array([[x, y] for _, x, y, _ in tracks]).reshape(-1, 2)
        t_matched, t_detected = match_pairs(positions, truth[f], tol)
        track_hits += int(t_detected.sum())
        track_false += int((~t_matched).sum())
        for idx, (tid, x, y, _) in enumerate(tracks):
            track_frames[tid] = track_frames.get(tid, 0) + 1
            track_matched[tid] = track_matched.get(tid, 0) + int(t_matched[idx])
        for k in range(K):
            if t_detected[k]:
                d = np.linalg.norm(positions - truth[f, k], axis=1)
                d[~t_matched] = np.inf
                # the matched track nearest to this target
                best = int(np.argmin(d))
                covered_by[f, k] = tracks[best][0]
                errors[k].append(float(d[best]))

    first, continuity, switches, rmse = [], [], [], []
    for k in range(K):
        covered = np.flatnonzero(covered_by[:, k] > 0)
        if len(covered) == 0:
            first.append(math.nan)
            continuity.append(0.0)
            switches.append(0)
            rmse.append(math.nan)
            continue
        first.append(int(covered[0]))
        continuity.append(len(covered) / (T - covered[0]))
        ids = covered_by[covered, k]
        switches.append(int(np.sum(ids[1:] != ids[:-1])))
        rmse.append(float(np.sqrt(np.mean(np.square(errors[k])))))

    false_tracks = sum(1 for tid, n in track_frames.items()
                       if track_matched[tid] / n < 0.5)
    n = T * K
    return {
        "det_Pd": det_hits / n, "det_false_per_frame": det_false / T,
        "track_Pd": track_hits / n, "false_track_frames_per_frame": track_false / T,
        "false_confirmed_tracks": false_tracks,
        "frames_to_confirm": float(np.nanmean(first)) if not all(map(math.isnan, first)) else math.nan,
        "continuity": float(np.mean(continuity)), "id_switches": int(sum(switches)),
        "rmse": float(np.nanmean(rmse)) if not all(map(math.isnan, rmse)) else math.nan,
        "tracked": all(not math.isnan(x) for x in first),
    }
