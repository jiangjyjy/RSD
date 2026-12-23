"""Reference implementation (NumPy) of every operator RSD needs on real tomograms.

This file is the specification. The GPU code (PyTorch) must reproduce these functions; `test_port.py` shows how
to check a port against them. Nothing here is fast; it is meant to be read and to serve as ground truth.

Conventions (verify on the data with `wedge_profile` before trusting them):
  * volumes are indexed (z, y, x); z is the beam direction at zero tilt, y is the tilt axis;
  * the measured Fourier support of a single-axis series over [lo, hi] degrees is the set of k whose polar angle
    psi = atan2(kz, kx), taken mod 180 in [-90, 90), lies in [lo, hi]  (all ky are measured);
  * an acquisition a = (lo, hi, noise_sd): noise_sd is the white-noise s.d. of the standardized volume inside the
    support (estimate it with `noise_sd_estimate`, preferably from odd/even half tomograms).
"""
import numpy as np
from scipy.ndimage import maximum_filter

# ----------------------------------------------------------------------------------------------- Fourier geometry


def freq_grid(shape):
    kz, ky, kx = np.meshgrid(*[np.fft.fftfreq(n) for n in shape], indexing="ij")
    return kz, ky, kx


def support_mask(shape, lo, hi):
    """Indicator of Omega_[lo,hi] on the unshifted FFT grid (float32). DC is always measured."""
    kz, _, kx = freq_grid(shape)
    psi = np.degrees(np.arctan2(kz, kx))
    psi = (psi + 90.0) % 180.0 - 90.0
    m = (psi >= lo - 1e-6) & (psi <= hi + 1e-6)
    m |= (kz == 0) & (kx == 0)                               # the ky axis lies in every central slice
    return m.astype(np.float32)


def wedge_profile(vol, nbins=90):
    """Mean log power as a function of psi in the (kx, kz) plane, averaged over ky and over |k| in [0.1, 0.4].
    Measured angles show a plateau; use it to confirm the tilt axis and the range in the metadata."""
    F = np.abs(np.fft.fftn(vol - vol.mean())) ** 2
    kz, _, kx = freq_grid(vol.shape)
    r = np.sqrt(kz ** 2 + kx ** 2)
    psi = (np.degrees(np.arctan2(kz, kx)) + 90.0) % 180.0 - 90.0
    sel = (r > 0.1) & (r < 0.4)
    b = np.clip(((psi[sel] + 90) / 180 * nbins).astype(int), 0, nbins - 1)
    prof = np.bincount(b, np.log(F[sel] + 1e-12), nbins) / np.maximum(np.bincount(b, None, nbins), 1)
    centers = -90 + (np.arange(nbins) + 0.5) * 180 / nbins
    return centers, prof


def standardize(v):
    return ((v - v.mean()) / (v.std() + 1e-8)).astype(np.float32)


def noise_sd_estimate(v=None, odd=None, even=None):
    """Noise s.d. of the standardized full tomogram. With odd/even halves: noise of (o+e)/2 has a quarter of the
    power of (o-e), so sd = std(o-e)/2 in units of std((o+e)/2). Without halves, fall back to the power in the
    outer shell |k|>0.4 inside the support, which overestimates the noise when signal extends that far."""
    if odd is not None and even is not None:
        full = (odd + even) / 2
        return float(np.std(odd - even) / 2 / (np.std(full) + 1e-8))
    s = standardize(v)
    F = np.fft.fftn(s)
    kz, ky, kx = freq_grid(s.shape)
    sel = np.sqrt(kz ** 2 + ky ** 2 + kx ** 2) > 0.4
    sel &= np.abs(F) > 0                                    # inside the measured support
    return float(np.sqrt(np.mean(np.abs(F[sel]) ** 2) / s.size))


# ----------------------------------------------------------------------------------------------- Lemma 3.4


def degrade(v, lo_dst, hi_dst, extra_sd, rng, bfac_extra=0.0):
    """D_{a->a'} for a' <= a: restrict to Omega_[lo_dst,hi_dst] (must lie inside the source support), damp by the
    extra B-factor, add white Gaussian noise of s.d. `extra_sd` (in units of the input's s.d.) filtered by the same
    support, then re-standardize. With extra_sd=0 and the source range this is the identity up to standardization."""
    shape = v.shape
    m = support_mask(shape, lo_dst, hi_dst)
    F = np.fft.fftn(v)
    if bfac_extra:
        kz, ky, kx = freq_grid(shape)
        F = F * np.exp(-bfac_extra * (kz ** 2 + ky ** 2 + kx ** 2))
    if extra_sd > 0:
        F = F + np.fft.fftn(rng.normal(0, extra_sd * v.std(), shape))
    return standardize(np.real(np.fft.ifftn(F * m)))


def degrade_crop(vol, corner, size=64, pad=16, **kw):
    """Apply `degrade` to a (size+2*pad)^3 crop and return the central size^3 block, so the periodic boundary of
    the FFT does not reach the training patch. `corner` is the corner of the central block in `vol`."""
    sl = tuple(slice(c - pad, c + size + pad) for c in corner)
    big = degrade(vol[sl], **kw)
    return big[pad:-pad, pad:-pad, pad:-pad]


def sample_target_degradation(lo, hi, sd_max, rng, narrow_max=10.0):
    """a' <= a drawn as in the synthetic study: each end of the range moves inward by U(0, narrow_max) degrees and
    noise U(0, sd_max) is added. Returns kwargs for `degrade`."""
    return dict(lo_dst=lo + rng.uniform(0, narrow_max), hi_dst=hi - rng.uniform(0, narrow_max),
                extra_sd=rng.uniform(0, sd_max))


# ----------------------------------------------------------------------------------------------- views

KLEIN = [(), (1, 2), (0, 2), (0, 1)]        # identity; half-turns about z, y, x in (z,y,x) indexing (proper rotations)


def klein(v, k):
    """Element k of V. Each element is its own inverse, so klein(klein(v,k),k) == v."""
    for ax in KLEIN[k]:
        v = np.flip(v, ax)
    return np.ascontiguousarray(v)


def teacher_average(predict, u):
    """Equation (teacher): q(u) = 1/4 sum_g g^{-1} f(g u). `predict` maps a patch to probabilities of equal shape."""
    return np.mean([klein(predict(klein(u, k)), k) for k in range(4)], axis=0)


def rotate_tilt_axis(v, phi_deg, order=1):
    """R_phi about the tilt axis y (rotation in the z-x plane). Maps Omega_[lo,hi] to Omega_[lo+phi,hi+phi]."""
    from scipy.ndimage import rotate
    return rotate(v, phi_deg, axes=(0, 2), reshape=False, order=order, mode="reflect")


def cube_op(rng):
    """Standard (unrealizable) augmentation used by the Mean Teacher baseline: axis permutation and flips."""
    return rng.permutation(3), rng.random(3) < 0.5


def cube_apply(v, op):
    perm, fl = op
    v = np.transpose(v, perm)
    for ax in range(3):
        if fl[ax]:
            v = np.flip(v, ax)
    return np.ascontiguousarray(v)


def cube_inv(v, op):
    perm, fl = op
    for ax in range(3):
        if fl[ax]:
            v = np.flip(v, ax)
    return np.ascontiguousarray(np.transpose(v, np.argsort(perm)))


# ----------------------------------------------------------------------------------------------- labels and metrics


def heatmap(shape, centers, sigma):
    """Soft target: max over particles of an isotropic Gaussian of s.d. `sigma` voxels (centers in voxel units)."""
    h = np.zeros(shape, np.float32)
    zz, yy, xx = np.meshgrid(*[np.arange(n) for n in shape], indexing="ij")
    r = int(np.ceil(3 * sigma))
    for c in centers:
        lo = [max(int(np.floor(c[i])) - r, 0) for i in range(3)]
        hi = [min(int(np.ceil(c[i])) + r + 1, shape[i]) for i in range(3)]
        sl = tuple(slice(lo[i], hi[i]) for i in range(3))
        d2 = (zz[sl] - c[0]) ** 2 + (yy[sl] - c[1]) ** 2 + (xx[sl] - c[2]) ** 2
        h[sl] = np.maximum(h[sl], np.exp(-d2 / (2 * sigma ** 2)))
    return h


def detect(prob, nms_radius, floor=0.02):
    """Local maxima of the probability map within a cube of half-width nms_radius, above `floor`."""
    k = 2 * int(round(nms_radius)) + 1
    peaks = (prob == maximum_filter(prob, size=k, mode="constant")) & (prob > floor)
    idx = np.argwhere(peaks)
    return idx.astype(np.float32), prob[peaks]


def match(cands, scores, gt, dist):
    """Greedy one-to-one matching in descending score; a candidate is a true positive if an unmatched ground-truth
    particle lies within `dist` voxels. Returns scores and TP flags. CZII uses dist = 0.5 * particle radius."""
    order = np.argsort(-scores)
    gt = np.asarray(gt, np.float32).reshape(-1, 3)
    used = np.zeros(len(gt), bool)
    tp = np.zeros(len(cands), bool)
    if len(gt) and len(cands):
        # only ground truth within `dist` (+ margin) can matter; distances and tie-breaking as in the full search
        from scipy.spatial import cKDTree
        near = cKDTree(gt).query_ball_point(np.asarray(cands, np.float64), dist + 0.01, return_sorted=True)
        for i in order:
            q = near[i]
            if not q:
                continue
            q = np.asarray(q); q = q[~used[q]]
            if len(q) == 0:
                continue
            d = np.linalg.norm(gt[q] - cands[i], axis=1)
            j = int(np.argmin(d))
            if d[j] <= dist:
                used[q[j]] = True
                tp[i] = True
    return scores[order], tp[order]


def pooled_metrics(per_tomo, beta=4.0, thr=None):
    """per_tomo: list of (scores, tp, n_gt). AP is the area under the pooled precision-recall curve (all-point
    interpolation); F_beta at the given threshold, or the best threshold if thr is None (then also returned)."""
    s = np.concatenate([p[0] for p in per_tomo]); t = np.concatenate([p[1] for p in per_tomo])
    n = sum(p[2] for p in per_tomo)
    o = np.argsort(-s); s, t = s[o], t[o]
    ctp = np.cumsum(t); prec = ctp / np.arange(1, len(t) + 1); rec = ctp / max(n, 1)
    mprec = np.maximum.accumulate(prec[::-1])[::-1] if len(prec) else prec
    ap = float(np.sum(np.diff(np.concatenate([[0], rec])) * mprec)) if len(rec) else 0.0

    def fb(th):
        k = s >= th
        tp, fp = t[k].sum(), (~t[k]).sum()
        p = tp / max(tp + fp, 1); r = tp / max(n, 1)
        return float((1 + beta ** 2) * p * r / max(beta ** 2 * p + r, 1e-12))
    if thr is None:
        cand = np.unique(s)
        # same values as fb(c) for every c in cand, from cumulative counts (s is sorted in descending order)
        m = len(s) - np.searchsorted(s[::-1], cand, side="left"); tp = ctp[m - 1] if len(cand) else np.zeros(0)
        p = tp / np.maximum(m, 1); r = tp / max(n, 1)
        vals = (1 + beta ** 2) * p * r / np.maximum(beta ** 2 * p + r, 1e-12) if len(cand) else [0.0]
        i = int(np.argmax(vals))
        return dict(AP=ap, F=float(vals[i]), thr=float(cand[i]) if len(cand) else 0.5)
    return dict(AP=ap, F=fb(thr), thr=float(thr))


if __name__ == "__main__":
    # self-checks of the properties the method relies on
    rng = np.random.default_rng(0)
    v = rng.normal(size=(48, 40, 44)).astype(np.float32)
    m = support_mask(v.shape, -60, 60)
    y = standardize(np.real(np.fft.ifftn(np.fft.fftn(v) * m)))
    for k in range(4):                                       # every element of V is an involution
        assert np.allclose(klein(klein(y, k), k), y)
    m_sym = support_mask((32, 32, 32), -35, 35)
    for k in range(4):
        assert np.array_equal(np.abs(np.fft.fftn(klein(np.real(np.fft.ifftn(np.fft.fftn(
            rng.normal(size=(32, 32, 32))) * m_sym)), k))) > 1e-6, m_sym > 0), k
    d = degrade(y, -40, 40, 0.3, rng)                         # degraded support lies inside the narrower range
    leak = np.abs(np.fft.fftn(d))[support_mask(y.shape, -40, 40) == 0].max()
    assert leak < 1e-3, leak
    h = heatmap((32, 32, 32), [(10, 12, 14), (20, 20, 5)], 2.0)
    c, sc = detect(h, 3)
    s, tp = match(c, sc, [(10, 12, 14), (20, 20, 5)], 2.0)
    assert tp.sum() == 2
    print("pooled", pooled_metrics([(s, tp, 2)]))
    print("rsd_ops_ref self-checks passed")
