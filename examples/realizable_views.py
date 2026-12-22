"""Which transformations of a tomogram could a microscope have recorded?  CPU only, a few seconds, no download.

A toy volume is given the Fourier support of a +-45 degree tilt series. The script then compares three views of it:
the exact degradation used by RSD, a 90 degree rotation, and that rotation with the support re-imposed. A single-axis
acquisition no wider than the original keeps all of its power inside the original support and fills one double cone.

    python examples/realizable_views.py [out.png]
"""
import os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "real_data"))
import rsd_ops_ref as R

N, TILT = 64, 45


def power(v):
    return np.abs(np.fft.fftn(v - v.mean())) ** 2


def outside(v, lo, hi):
    """Share of the Fourier power outside the support of [lo, hi]."""
    p = power(v)
    return float(p[R.support_mask(v.shape, lo, hi) == 0].sum() / p.sum())


def filled(v, lo, hi):
    """Share of the measurable frequencies of [lo, hi] that carry power."""
    p, m = power(v), R.support_mask(v.shape, lo, hi) > 0
    return float((p[m] > 1e-6 * np.median(p[m & (p > p.max() * 1e-12)])).mean())


def main():
    rng = np.random.default_rng(0)
    centers = rng.uniform(10, N - 10, (12, 3))
    clean = R.heatmap((N, N, N), centers, 2.5) + 0.3 * rng.normal(size=(N, N, N))
    u = R.degrade(clean, -TILT, TILT, 0.0, rng)                                  # the "recorded" tomogram
    rot = np.ascontiguousarray(np.rot90(u, 1, axes=(0, 2)))                      # 90 degrees about the tilt axis y
    views = [("original, +-45", u, TILT), ("RSD view, +-30 + noise", R.degrade(u, -30, 30, 0.5, rng), 30),
             ("90 deg rotation", rot, TILT), ("rotation + re-mask", R.degrade(rot, -TILT, TILT, 0.0, rng), TILT)]
    print(f"{'view':26s}{'power outside +-45':>20s}{'support filled':>16s}")
    for name, v, half in views:
        print(f"{name:26s}{outside(v, -TILT, TILT):20.1%}{filled(v, -half, half):16.1%}")
    if len(sys.argv) > 1:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(2, 4, figsize=(10, 5.2))
        for j, (name, v, _) in enumerate(views):
            ax[0, j].imshow(v[:, N // 2], cmap="gray"); ax[0, j].set_title(name, fontsize=10)
            ax[1, j].imshow(np.log(np.fft.fftshift(power(v).mean(1)) + 1e-2), cmap="magma")
        for a in ax.flat: a.axis("off")
        fig.tight_layout(); fig.savefig(sys.argv[1], dpi=150)


if __name__ == "__main__":
    main()
