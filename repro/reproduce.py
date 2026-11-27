"""Reproduce the overlay-error results table from the 18 Aug 2026 alignment data.

    pip install numpy
    python3 reproduce.py

Compares, on the same folds:
  residual               the gated learned residual (software/calibrator.py, unchanged) on top
                         of geometry with the live-tuned display constants
  geometry, live         geometry only, live-tuned constants (FOV 22.0 deg, centre -0.006, -0.466)
  geometry, run          geometry only, constants the run started with (21.75 deg, 0, -0.5)
  geometry, refit        geometry only, FOV + centre (cx, cy) refit by least squares on each
                         training fold
  geo refit+aspect       + the world cameras' vertical aspect refit too (geometry.py assumes
                         16:10 sensors)
  geo refit+aspect+roll  + a roll of the virtual screen about its centre (in true-pixel space),
                         the strongest geometry-only baseline here

The aspect and roll terms are added in this file; software/ is unchanged.
Fold schemes: leave-one-out (33), leave-one-seat-out (6), 5-fold (fixed permutation, seed 0).
Errors: px@1080 = |normalised error| x 1080 ; true px = |error x (1920, 1080)| per eye.
Bootstrap intervals use 4000 resamples of the 33 samples with a fixed seed.
Everything is deterministic: the output is identical on every run.
"""
import json
import os
import sqlite3
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True                  # keep the package folder clean
for _v in ("AR_DISPLAY_FOV", "AR_DISPLAY_OFF"):  # session overrides read by geometry.py
    os.environ.pop(_v, None)
sys.path.insert(0, str(HERE / "software"))
import calibrator  # noqa: E402
import geometry  # noqa: E402

geometry.DISPLAY_CENTER_OFF = np.zeros(2)       # the centre offset is added explicitly below

# World-camera aspect as a free parameter: wrap geometry.direction_from_frame so the aspect it
# uses can be set per call (default = geometry.py's own 10/16).
_ASPECT0 = 10.0 / 16.0
_ASPECT = [_ASPECT0]
_orig_dir = geometry.direction_from_frame


def _dir(u, v, fov_deg=None, res=None, aspect=None):
    return _orig_dir(u, v, fov_deg, res, _ASPECT[0] if aspect is None else aspect)


geometry.direction_from_frame = _dir

DB = HERE / "data" / "samples_20260818.db"
con = sqlite3.connect(DB.as_uri() + "?mode=ro", uri=True)
rows = con.execute("select features, pixel_x, pixel_y, weight, seat from samples order by ts").fetchall()
con.close()
X = np.array([json.loads(r[0]) for r in rows], float)
Y = np.array([[r[1], r[2]] for r in rows], float)
WT = np.array([r[3] for r in rows], float)
SEAT = np.array([r[4] for r in rows])
N = len(X)

SESSION = json.loads((HERE / "data" / "display_session.json").read_text())
LIVE = (float(SESSION["display_fov_deg"]),) + tuple(float(c) for c in SESSION["center_off"])
RUN = (21.75, 0.0, -0.5)
assert LIVE == (22.0, -0.006, -0.466)


def gpix(x, p):
    """Geometry-only prediction, clipped to the display.
    p = (fov_deg, cx, cy[, world-camera aspect[, display roll deg]])."""
    fov, cx, cy = p[:3]
    off = np.array([cx, cy])
    _ASPECT[0] = p[3] if len(p) > 3 else _ASPECT0
    try:
        q = geometry.geometric_pixel_raw(x, None, fov) + off
    finally:
        _ASPECT[0] = _ASPECT0
    if len(p) > 4:                      # roll the screen about its centre, in true-pixel space
        c, s = np.cos(np.radians(p[4])), np.sin(np.radians(p[4]))
        d = (q - off - 0.5) * [1920, 1080]
        d = np.array([c * d[0] - s * d[1], s * d[0] + c * d[1]]) / [1920, 1080]
        q = 0.5 + d + off
    return np.clip(q, 0, 1)


# sanity: equals geometry.py's own geometric_pixel with the module constants set to LIVE
geometry.DISPLAY_CENTER_OFF = np.array(LIVE[1:])
_ref = geometry.geometric_pixel(X[0], display_fov_deg=LIVE[0])
geometry.DISPLAY_CENTER_OFF = np.zeros(2)
assert np.allclose(_ref, gpix(X[0], LIVE), atol=1e-12)
assert np.allclose(gpix(X[0], LIVE), gpix(X[0], LIVE + (_ASPECT0, 0.0)), atol=1e-12)


def resid_vec(p, idx):
    return np.concatenate([gpix(X[i], p) - Y[i] for i in idx])


def fit_geo(idx, p0, iters=60):
    """Least squares on the stacked (u, v) errors of idx: Levenberg-Marquardt, numeric Jacobian."""
    p = np.array(p0, float)
    k = len(p)
    lam = 1e-3
    r = resid_vec(p, idx)
    cost = r @ r
    for _ in range(iters):
        J = np.empty((len(r), k))
        for j in range(k):
            h = 1e-6 * max(1.0, abs(p[j]))
            dp = p.copy()
            dp[j] += h
            J[:, j] = (resid_vec(dp, idx) - r) / h
        A, g = J.T @ J, J.T @ r
        while True:
            step = np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-12), -g)
            pn = p + step
            rn = resid_vec(pn, idx)
            if rn @ rn < cost:
                p, r, cost, lam = pn, rn, rn @ rn, lam * 0.3
                break
            lam *= 10
            if lam > 1e8:
                break
        if lam > 1e8 or np.linalg.norm(step) < 1e-10:
            break
    return p


class GCal(calibrator.Calibrator):
    """calibrator.Calibrator unchanged, except its geometry backbone uses the given constants."""

    def __init__(self, params, *a, **k):
        super().__init__(*a, **k)
        self._p = tuple(params)

    def geometric_pixel(self, x):
        return gpix(x, self._p)


def folds(kind):
    if kind == "leave-one-out":
        return [np.array([i]) for i in range(N)]
    if kind == "leave-one-seat-out":
        return [np.where(SEAT == s)[0] for s in sorted(set(SEAT))]
    idx = np.random.default_rng(0).permutation(N)          # 5-fold
    return [idx[f::5] for f in range(5)]


R, G3, G4, G5 = "residual", "geometry, refit", "geo refit+aspect", "geo refit+aspect+roll"
MODELS = [R, "geometry, live", "geometry, run", G3, G4, G5]


def run(kind):
    E = {m: np.full((N, 2), np.nan) for m in MODELS}
    kept, fs, P = 0, folds(kind), {G3: [], G4: [], G5: []}
    for te in fs:
        tr = np.setdiff1d(np.arange(N), te)
        p3 = fit_geo(tr, LIVE)
        p4 = fit_geo(tr, LIVE + (_ASPECT0,))
        p5 = fit_geo(tr, LIVE + (_ASPECT0, 0.0))
        for m, p in ((G3, p3), (G4, p4), (G5, p5)):
            P[m].append(p)
        cal = GCal(LIVE, X.shape[1])
        cal.fit(X[tr], Y[tr], WT[tr])
        kept += cal.W is not None
        preds = {R: cal.predict,
                 "geometry, live": lambda x: gpix(x, LIVE),
                 "geometry, run": lambda x: gpix(x, RUN),
                 G3: lambda x, p=p3: gpix(x, p),
                 G4: lambda x, p=p4: gpix(x, p),
                 G5: lambda x, p=p5: gpix(x, p)}
        for name, f in preds.items():
            for i in te:
                E[name][i] = f(X[i]) - Y[i]
    return E, kept, len(fs), {m: np.array(v) for m, v in P.items()}


def stats(e):
    a = np.linalg.norm(e, axis=1) * 1080
    t = np.linalg.norm(e * [1920, 1080], axis=1)
    return np.median(a), np.percentile(a, 90), np.median(t), np.percentile(t, 90)


def boot_ci(a, b, seed=1, n=4000):
    """95% bootstrap interval of median(b) - median(a), resampling the N samples."""
    rng = np.random.default_rng(seed)
    bs = [np.median(b[s]) - np.median(a[s]) for s in (rng.integers(0, N, N) for _ in range(n))]
    return np.percentile(bs, [2.5, 97.5])


if __name__ == "__main__":
    print("%d alignments, %d seats (program restarts), features per sample: %d"
          % (N, len(set(SEAT)), X.shape[1]))
    for kind in ["leave-one-out", "leave-one-seat-out", "5-fold"]:
        E, kept, nf, P = run(kind)
        print("\n== %s (%d folds) ==" % (kind, nf))
        print("  %-22s %8s %8s | %8s %8s" % ("", "median", "p90", "median", "p90"))
        print("  %-22s %17s | %17s" % ("", "px@1080", "true px"))
        for m in MODELS:
            print("  %-22s %8.2f %8.2f | %8.2f %8.2f" % ((m,) + stats(E[m])))
        print("  residual kept by its gate on %d of %d folds" % (kept, nf))
        print("  refit FOV %.2f .. %.2f deg; aspect %.3f .. %.3f; roll %.2f .. %.2f deg"
              % (P[G3][:, 0].min(), P[G3][:, 0].max(), P[G5][:, 3].min(), P[G5][:, 3].max(),
                 P[G5][:, 4].min(), P[G5][:, 4].max()))
        if kind != "5-fold":
            a = np.linalg.norm(E[R], axis=1) * 1080
            for m in (G3, G5):
                b = np.linalg.norm(E[m], axis=1) * 1080
                print("  paired vs %-21s residual better on %d/%d; median gap (it - residual)"
                      " 95%% CI %.2f .. %.2f px@1080" % (m + ":", (a < b).sum(), N, *boot_ci(a, b)))
