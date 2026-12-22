"""Verify wedge geometry (RUNBOOK 2 and 9): wedge_profile in the (kz,kx) plane [tilt axis y] and in the (kz,ky) plane
[tilt axis x]; estimate the measured range; save profile plots and a slice with picks overlaid."""
from paths import RSD_ROOT, RSD_SCRATCH
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rsd_ops_ref as R
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
VOL = f"{RSD_SCRATCH}/data/vol"; LOGS = f"{RSD_ROOT}/logs"


def measured_range(c, p):
    """Plateau = angles whose log power is above the midpoint between the 10th and 90th percentile."""
    lo_l, hi_l = np.percentile(p, 10), np.percentile(p, 90)
    on = p > (lo_l + hi_l) / 2
    ang = c[on]
    # measured region is contiguous around 0 for a symmetric range; take the run containing angle ~0
    i0 = int(np.argmin(np.abs(c)))
    if not on[i0]:
        return None, float(hi_l - lo_l)
    a = i0
    while a - 1 >= 0 and on[a - 1]: a -= 1
    b = i0
    while b + 1 < len(c) and on[b + 1]: b += 1
    w = c[1] - c[0]
    return (float(c[a] - w / 2), float(c[b] + w / 2)), float(hi_l - lo_l)


def check(keys, tag):
    out = {}
    fig, ax = plt.subplots(1, len(keys), figsize=(5 * len(keys), 3.5))
    for i, k in enumerate(keys):
        v = np.load(f"{VOL}/{k}.npy").astype(np.float32)
        c, py = R.wedge_profile(v)                          # tilt axis y: (kz, kx) plane
        _, px = R.wedge_profile(np.ascontiguousarray(v.transpose(0, 2, 1)))   # tilt axis x: (kz, ky) plane
        ry, dy = measured_range(c, py); rx, dx = measured_range(c, px)
        out[k] = dict(range_axis_y=ry, contrast_y=dy, range_axis_x=rx, contrast_x=dx)
        a = ax[i] if len(keys) > 1 else ax
        a.plot(c, py, label="tilt axis = y (kz,kx)"); a.plot(c, px, label="tilt axis = x (kz,ky)")
        a.set_title(k, fontsize=8); a.set_xlabel("psi (deg)"); a.legend(fontsize=6)
    fig.tight_layout(); fig.savefig(f"{LOGS}/wedge_profile_{tag}.png", dpi=90)
    return out


def overlay(key, tag):
    v = np.load(f"{VOL}/{key}.npy").astype(np.float32)
    j = json.load(open(f"{VOL}/{key}.json"))
    P = np.asarray(j["points"], np.float32).reshape(-1, 3)
    z = int(np.median(P[:, 0]))
    sel = np.abs(P[:, 0] - z) < 4
    fig, ax = plt.subplots(1, 2, figsize=(12, 6))
    sl = v[max(z - 2, 0):z + 3].mean(0)
    ax[0].imshow(sl, cmap="gray", vmin=np.percentile(sl, 1), vmax=np.percentile(sl, 99))
    ax[0].scatter(P[sel, 2], P[sel, 1], s=60, facecolors="none", edgecolors="r"); ax[0].set_title(f"{key} z={z} (x horiz, y vert)")
    y0 = int(np.median(P[:, 1])); sel2 = np.abs(P[:, 1] - y0) < 4
    sl2 = v[:, max(y0 - 2, 0):y0 + 3].mean(1)
    ax[1].imshow(sl2, cmap="gray", vmin=np.percentile(sl2, 1), vmax=np.percentile(sl2, 99), aspect="auto")
    ax[1].scatter(P[sel2, 2], P[sel2, 0], s=60, facecolors="none", edgecolors="r"); ax[1].set_title(f"y={y0} (x horiz, z vert)")
    fig.tight_layout(); fig.savefig(f"{LOGS}/picks_overlay_{tag}.png", dpi=80)


if __name__ == "__main__":
    tag = sys.argv[1]; keys = sys.argv[2].split(",")
    res = check(keys, tag)
    print(json.dumps(res, indent=1))
    overlay(keys[0], tag)
    json.dump(res, open(f"{LOGS}/wedge_check_{tag}.json", "w"), indent=1)
