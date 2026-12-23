"""PyTorch (GPU) port of real_data/rsd_ops_ref.py, plus batched versions used in training.

Conventions are those of the reference: volumes (z, y, x), z beam, y tilt axis; support of a series over [lo, hi]
is the set of k with psi = atan2(kz, kx) (mod 180, in [-90, 90)) inside [lo, hi]; DC and the ky axis are always kept.
All FFT work is done in float32 regardless of autocast.
"""
import math
import numpy as np
import torch
import torch.nn.functional as Fnn

_PSI = {}


def _dev(device):
    if device is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def psi_grid(shape, device=None):
    """Polar angle psi (deg) of (kx, kz) on the unshifted FFT grid, plus a mask of the ky axis (kz == kx == 0)."""
    device = _dev(device)
    key = (tuple(shape), str(device))
    if key not in _PSI:
        kz = torch.fft.fftfreq(shape[0], dtype=torch.float64, device=device).view(-1, 1, 1)
        kx = torch.fft.fftfreq(shape[2], dtype=torch.float64, device=device).view(1, 1, -1)
        psi = torch.rad2deg(torch.atan2(kz, kx))
        psi = torch.remainder(psi + 90.0, 180.0) - 90.0
        axis = (kz == 0) & (kx == 0)
        psi = psi.expand(shape[0], 1, shape[2]).float().contiguous()
        axis = axis.expand(shape[0], 1, shape[2]).contiguous()
        _PSI[key] = (psi, axis)
    return _PSI[key]


def support_mask(shape, lo, hi, device=None):
    """Indicator of Omega_[lo,hi] (float32, unshifted FFT grid, full shape)."""
    psi, axis = psi_grid(shape, device)
    m = ((psi >= lo - 1e-6) & (psi <= hi + 1e-6)) | axis
    return m.float().expand(shape[0], shape[1], shape[2]).contiguous()


def support_masks(shape, lo, hi, device=None):
    """Batched masks: lo, hi tensors of shape (B,). Returns (B, D, 1, W) bool, broadcastable over y."""
    psi, axis = psi_grid(shape, device)
    lo = lo.view(-1, 1, 1, 1).float(); hi = hi.view(-1, 1, 1, 1).float()
    return ((psi[None] >= lo - 1e-6) & (psi[None] <= hi + 1e-6)) | axis[None]


def support_fraction(shape, lo, hi):
    return float(support_mask(shape, lo, hi, "cpu").mean())


def standardize(v):
    v = v.float()
    return (v - v.mean()) / (v.std(unbiased=False) + 1e-8)


def _std_batch(v):
    dims = tuple(range(1, v.dim()))
    m = v.mean(dims, keepdim=True)
    s = v.std(dims, keepdim=True, unbiased=False)
    return (v - m) / (s + 1e-8)


# --------------------------------------------------------------------------------------------- Klein four-group

KLEIN = [(), (1, 2), (0, 2), (0, 1)]


def klein(v, k):
    """Element k of V acting on the last three (z, y, x) dims. Involution."""
    if k == 0:
        return v
    nd = v.dim()
    return torch.flip(v, [nd - 3 + a for a in KLEIN[k]])


def teacher_average(predict, u):
    return torch.stack([klein(predict(klein(u, k)), k) for k in range(4)]).mean(0)


# --------------------------------------------------------------------------------------------- Lemma 3.4

def _torch_gen(rng, device):
    if isinstance(rng, torch.Generator):
        return rng
    g = torch.Generator(device=device)
    seed = int(rng.integers(1 << 62)) if rng is not None else int(torch.randint(1 << 62, (1,)))
    g.manual_seed(seed)
    return g


def degrade(v, lo_dst, hi_dst, extra_sd, rng=None, bfac_extra=0.0):
    """Single-volume D_{a->a'} exactly as the reference."""
    v = v.float()
    shape = tuple(v.shape)
    m = support_mask(shape, lo_dst, hi_dst, v.device)
    F = torch.fft.fftn(v)
    if bfac_extra:
        kz, ky, kx = torch.meshgrid(*[torch.fft.fftfreq(n, device=v.device) for n in shape], indexing="ij")
        F = F * torch.exp(-bfac_extra * (kz ** 2 + ky ** 2 + kx ** 2))
    if extra_sd > 0:
        g = _torch_gen(rng, v.device)
        n = torch.randn(shape, generator=g, device=v.device) * (extra_sd * v.std(unbiased=False))
        F = F + torch.fft.fftn(n)
    return standardize(torch.fft.ifftn(F * m).real)


def degrade_batch(v, lo, hi, extra_sd, gen):
    """Batched D: v (B, D, H, W) float32 crops; lo, hi, extra_sd tensors (B,). Each crop is restricted to its own
    support, white noise of s.d. extra_sd * std(crop) is added inside the support, and the result re-standardized."""
    v = v.float()
    B = v.shape[0]
    shape = tuple(v.shape[1:])
    m = support_masks(shape, lo, hi, v.device)                      # (B, D, 1, W)
    sd = extra_sd.view(-1, 1, 1, 1).float() * v.std(dim=(1, 2, 3), keepdim=True, unbiased=False)
    n = torch.randn(v.shape, generator=gen, device=v.device) * sd
    F = torch.fft.fftn(v + n, dim=(1, 2, 3))
    out = torch.fft.ifftn(F * m, dim=(1, 2, 3)).real
    return _std_batch(out)


def mask_only_batch(v, lo, hi):
    """Restrict crops to supports without noise (used when a degradation draws zero noise exactly)."""
    shape = tuple(v.shape[1:])
    m = support_masks(shape, lo, hi, v.device)
    return _std_batch(torch.fft.ifftn(torch.fft.fftn(v.float(), dim=(1, 2, 3)) * m, dim=(1, 2, 3)).real)


# --------------------------------------------------------------------------------------------- rotations

def rotate_tilt_axis_batch(v, phi_deg, out_size=None):
    """R_phi about y (rotation in the z-x plane), trilinear, applied to a batch (B, C, D, H, W) about its centre.
    If out_size is given, only the central out_size^3 block is sampled. Sign convention matches
    scipy.ndimage.rotate(axes=(0, 2)) up to the sign of phi, which is irrelevant for symmetric phi ranges."""
    B, C, D, H, W = v.shape
    o = out_size or D
    phi = torch.deg2rad(phi_deg.float()).to(v.device)
    c, s = torch.cos(phi), torch.sin(phi)
    # normalized coords in output; grid_sample expects (x, y, z) order, align_corners=True
    lin = lambda n, N: (torch.arange(n, device=v.device, dtype=torch.float32) - (n - 1) / 2) / ((N - 1) / 2)
    zz, yy, xx = torch.meshgrid(lin(o, D), lin(o, H), lin(o, W), indexing="ij")
    # physical voxel offsets differ per axis only if D != W; crops are cubic here
    xs = c.view(-1, 1, 1, 1) * xx - s.view(-1, 1, 1, 1) * zz
    zs = s.view(-1, 1, 1, 1) * xx + c.view(-1, 1, 1, 1) * zz
    ys = yy.expand_as(xs)
    grid = torch.stack([xs, ys, zs], -1)
    return Fnn.grid_sample(v.float(), grid, mode="bilinear", padding_mode="zeros", align_corners=True)


# --------------------------------------------------------------------------------------------- cube ops (MT baseline)

def cube_op(rng):
    return rng.permutation(3), rng.random(3) < 0.5


def cube_apply(v, op):
    perm, fl = op
    nd = v.dim()
    v = v.permute(*range(nd - 3), *[nd - 3 + int(p) for p in perm])
    dims = [nd - 3 + a for a in range(3) if fl[a]]
    return torch.flip(v, dims) if dims else v


def cube_inv(v, op):
    perm, fl = op
    nd = v.dim()
    dims = [nd - 3 + a for a in range(3) if fl[a]]
    if dims:
        v = torch.flip(v, dims)
    inv = np.argsort(perm)
    return v.permute(*range(nd - 3), *[nd - 3 + int(p) for p in inv])


# --------------------------------------------------------------------------------------------- labels

def heatmap(shape, centers, sigma, device=None, dtype=torch.float32):
    device = _dev(device)
    h = torch.zeros(shape, dtype=torch.float32, device=device)
    r = int(math.ceil(3 * sigma))
    for c in centers:
        lo = [max(int(math.floor(c[i])) - r, 0) for i in range(3)]
        hi = [min(int(math.ceil(c[i])) + r + 1, shape[i]) for i in range(3)]
        if any(hi[i] <= lo[i] for i in range(3)):
            continue
        g = [(torch.arange(lo[i], hi[i], device=device, dtype=torch.float32) - float(c[i])) ** 2 for i in range(3)]
        d2 = g[0].view(-1, 1, 1) + g[1].view(1, -1, 1) + g[2].view(1, 1, -1)
        sl = tuple(slice(lo[i], hi[i]) for i in range(3))
        h[sl] = torch.maximum(h[sl], torch.exp(-d2 / (2 * sigma ** 2)))
    return h.to(dtype)


def detect(prob, nms_radius, floor=0.02):
    k = 2 * int(round(nms_radius)) + 1
    p = prob.float()[None, None]
    mx = Fnn.max_pool3d(p, k, stride=1, padding=k // 2)
    peaks = (p == mx) & (p > floor)
    idx = torch.nonzero(peaks[0, 0]).float()
    return idx, prob.float()[peaks[0, 0]]
