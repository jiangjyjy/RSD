"""RSD real-data experiment: data, model, training (pretrain / fine-tune arms), evaluation, checkpoint/resume.

Everything follows real_data/RUNBOOK.md Sections 2-6. Fixed settings are module constants; the only settings chosen
from the pilot (step counts) live in runs/schedule.json and are identical for every arm.
"""
from paths import RSD_ROOT, RSD_SCRATCH
import json, math, os, sys, time, glob
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fnn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rsd_torch as T
import rsd_ops_ref as R

ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data")
VOL = f"{RSD_SCRATCH}/data/vol"
RUNS = os.path.join(ROOT, "runs")
RESULTS = os.path.join(ROOT, "results")
LOGS = os.path.join(ROOT, "logs")

# ------------------------------------------------------------------------------------------- pre-registered settings
PATCH, PAD = 64, 16
CROP = PATCH + 2 * PAD                      # 96^3 crops for degradation and rotation
SIGMA = 2.5                                 # heatmap Gaussian s.d. (voxels at 20 A)
POS_W = 20.0                                # supervised BCE positive weight
LR_PRE, LR_FT, WD = 1e-3, 3e-4, 1e-4
EMA = 0.999
RAMP = 0.10                                 # lambda ramp over first 10% of fine-tuning
PHI_MAX = 15.0                              # tilt-axis rotation for labeled views
NARROW = 10.0                               # each end of the range moves inward by U(0, 10) deg
BS_LAB, BS_UNL = 2, 1
NMS, MATCH_DIST = 4, 3.75
TILE, OVERLAP = 64, 16
ARM_CFG = {
    "sup": dict(unl=None, srcdeg=False),
    "mt": dict(unl="mt", srcdeg=False),
    "rsd": dict(unl="rsd", p_id=0.5, sd_max=0.5, srcdeg=False),
    "rsd_boost": dict(unl="rsd", p_id=0.25, sd_max=1.5, srcdeg=True),
    "rsd_noU": dict(unl=None, srcdeg=True),
    # ---- extension study (DECISIONS.md, 2026-12-08): baselines and H2-H4 ablations ported from synthetic/rsd_exp.py
    "fixmatch": dict(unl="fixmatch", srcdeg=False),
    "entmin": dict(unl="entmin", srcdeg=False),
    "tent": dict(unl="tent", srcdeg=False),
    "rsd_cube": dict(unl="rsd", p_id=0.5, sd_max=0.5, srcdeg=False, geo="cube"),
    "rsd_remask": dict(unl="rsd", p_id=0.5, sd_max=0.5, srcdeg=False, geo="remask"),
    "rsd_rev": dict(unl="rsd", p_id=0.5, sd_max=0.5, srcdeg=False, direction="rev"),
    "rsd_sym": dict(unl="rsd", p_id=0.5, sd_max=0.5, srcdeg=False, direction="sym"),
    "rsd_noavg": dict(unl="rsd", p_id=0.5, sd_max=0.5, srcdeg=False, avg=False),
    "rsd_pid0": dict(unl="rsd", p_id=0.0, sd_max=0.5, srcdeg=False),
    "rsd_pid100": dict(unl="rsd", p_id=1.0, sd_max=0.5, srcdeg=False),
    # ---- stage 5 (DECISIONS.md, 2026-12-15): controls
    "rsd_srcdeg": dict(unl="rsd", p_id=0.5, sd_max=0.5, srcdeg=True),
    "rsd_strong": dict(unl="rsd", p_id=0.25, sd_max=1.5, srcdeg=False),
    "rsd_cube_strong": dict(unl="rsd", p_id=0.25, sd_max=1.5, srcdeg=False, geo="cube"),
    "mt_strong": dict(unl="mt", srcdeg=False, mt_p_id=0.25, mt_sd_max=1.5),
}
CUTOUT = 21                                 # FixMatch cutout: synthetic 8^3 in a 24^3 crop, scaled to 64^3
LR_TENT = 1e-4                              # TENT: Adam on GroupNorm affine parameters (synthetic: 1e-4)
ARCH = {"base": (16, 32, 64, 128), "wide": (32, 64, 128, 256)}
_ARCH = ["base"]


def set_arch(name):
    _ARCH[0] = name


def base_shift(shift):
    return shift[:-5] if shift and shift.endswith("_wide") else shift
CKPT_EVERY = 15 * 60

torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
DEV = torch.device("cuda")
AMP_DTYPE = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def log(msg, f=None):
    s = f"{time.strftime('%m-%d %H:%M:%S')} {msg}"
    print(s, flush=True)
    if f:
        with open(f, "a") as fh:
            fh.write(s + "\n")


def atomic_json(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


# ------------------------------------------------------------------------------------------- model
class Block(nn.Sequential):
    def __init__(self, cin, cout):
        super().__init__(nn.Conv3d(cin, cout, 3, padding=1), nn.GroupNorm(8, cout), nn.ReLU(inplace=True),
                         nn.Conv3d(cout, cout, 3, padding=1), nn.GroupNorm(8, cout), nn.ReLU(inplace=True))


class UNet3D(nn.Module):
    """4 levels, 16-32-64-128, two 3x3x3 convs per level, GroupNorm(8), ReLU, trilinear upsampling, 1x1x1 head."""

    def __init__(self, ch=None):
        super().__init__()
        ch = ch or ARCH[_ARCH[0]]
        self.enc = nn.ModuleList([Block(1, ch[0])] + [Block(ch[i - 1], ch[i]) for i in range(1, 4)])
        self.dec = nn.ModuleList([Block(ch[i + 1] + ch[i], ch[i]) for i in range(3)])
        self.head = nn.Conv3d(ch[0], 1, 1)

    def forward(self, x):
        skips = []
        for i, e in enumerate(self.enc):
            x = e(x if i == 0 else Fnn.max_pool3d(x, 2))
            skips.append(x)
        x = skips[-1]
        for i in (2, 1, 0):
            x = Fnn.interpolate(x, scale_factor=2, mode="trilinear", align_corners=False)
            x = self.dec[i](torch.cat([x, skips[i]], 1))
        return self.head(x)


def fwd(model, x):
    """x (B, D, H, W) float32 -> logits (B, D, H, W) float32."""
    with torch.autocast("cuda", dtype=AMP_DTYPE):
        out = model(x[:, None])
    return out[:, 0].float()


def wbce(logit, h, pw, mask=None):
    l = pw * h * Fnn.softplus(-logit) + (1 - h) * Fnn.softplus(logit)
    return (l * mask).mean() if mask is not None else l.mean()


def entropy(logit):
    p = torch.sigmoid(logit)
    return (p * Fnn.softplus(-logit) + (1 - p) * Fnn.softplus(logit)).mean()


# ------------------------------------------------------------------------------------------- data
_MANIFEST = None
_MF_MTIME = None


def manifest():
    """data/manifest.json, reloaded when the file changes (the cross part is added while workers run)."""
    global _MANIFEST, _MF_MTIME
    f = os.path.join(DATA, "manifest.json")
    mt = os.path.getmtime(f) if os.path.exists(f) else None
    if _MANIFEST is None or (mt is not None and mt != _MF_MTIME):
        _MANIFEST = json.load(open(f)) if mt is not None else dict(tomograms={}, shifts={}, datasets={})
        _MF_MTIME = mt
    return _MANIFEST


def splits():
    return json.load(open(os.path.join(DATA, "splits.json")))


class Tomo:
    """A 20 A tomogram held on the GPU (float16), zero-padded by CROP/2 for crop extraction, with its heatmap."""

    def __init__(self, key, labels=True, vol_key=None):
        self.key = key
        j = json.load(open(f"{VOL}/{key}.json"))
        self.meta = j["meta"]
        v = np.load(f"{VOL}/{vol_key or key}.npy", mmap_mode="r")
        self.shape = tuple(v.shape)
        p = CROP // 2
        self.P = p
        vol = torch.zeros(tuple(n + 2 * p for n in self.shape), dtype=torch.float16, device=DEV)
        vol[p:-p, p:-p, p:-p] = torch.from_numpy(np.ascontiguousarray(v)).to(DEV)
        self.vol = vol
        self.points = np.asarray(j["points"] or [], np.float32).reshape(-1, 3) if labels else None
        self.heat = None
        if labels and self.points is not None:
            h = torch.zeros_like(vol)
            h[p:-p, p:-p, p:-p] = T.heatmap(self.shape, self.points, SIGMA, DEV, torch.float16)
            self.heat = h
        m = manifest()["tomograms"].get(key, {})
        self.tilt = tuple(m.get("tilt_use", (-45.0, 45.0)))

    def crop(self, center, size=CROP, heat=False):
        c = [int(round(x)) for x in center]
        sl = tuple(slice(c[i] + self.P - size // 2, c[i] + self.P - size // 2 + size) for i in range(3))
        return (self.heat if heat else self.vol)[sl]

    def unpadded(self):
        p = self.P
        return self.vol[p:-p, p:-p, p:-p]


def uniform_center(shape, rng):
    """Centre such that the 64^3 patch lies inside the tomogram (or is centred if the axis is shorter)."""
    return [rng.uniform(PATCH / 2, n - PATCH / 2) if n > PATCH else n / 2 for n in shape]


class Sampler:
    """Labeled source views and unlabeled target crops. Separate RNG streams: labeled order, unlabeled order,
    labeled-degradation parameters; plus a torch generator for noise."""

    def __init__(self, src_tomos, unl_tomos, seed, kind):
        self.src, self.unl = src_tomos, unl_tomos
        base = {"pre": 0, "ft": 1000}[kind]
        self.rng_lab = np.random.default_rng(base + seed)
        self.rng_unl = np.random.default_rng(2000 + seed)
        self.rng_deg = np.random.default_rng(3000 + seed)
        self.gen = torch.Generator(device=DEV); self.gen.manual_seed(4000 + seed)

    def state(self):
        return dict(lab=self.rng_lab.bit_generator.state, unl=self.rng_unl.bit_generator.state,
                    deg=self.rng_deg.bit_generator.state, gen=self.gen.get_state())

    def load_state(self, s):
        self.rng_lab.bit_generator.state = s["lab"]; self.rng_unl.bit_generator.state = s["unl"]
        self.rng_deg.bit_generator.state = s["deg"]; self.gen.set_state(s["gen"])

    def labeled(self, srcdeg=None):
        """V.Phi views of labeled source patches; srcdeg = dict(lo, hi, sdmax) enables the rsd_boost degradation
        w.p. 0.5 (degrade in the source frame first, then rotate: T = R o D)."""
        r = self.rng_lab
        vols, heats, phis, ks = [], [], [], []
        for _ in range(BS_LAB):
            t = self.src[r.integers(len(self.src))]
            if r.random() < 0.5 and len(t.points):
                c = t.points[r.integers(len(t.points))]
            else:
                c = uniform_center(t.shape, r)
            vols.append(t.crop(c).float()); heats.append(t.crop(c, heat=True).float())
            phis.append(r.uniform(-PHI_MAX, PHI_MAX)); ks.append(int(r.integers(4)))
        v = torch.stack(vols); h = torch.stack(heats)
        if srcdeg is not None:
            d = self.rng_deg
            do = [d.random() < 0.5 for _ in range(BS_LAB)]
            lo = [srcdeg["lo"] + d.uniform(0, NARROW) for _ in range(BS_LAB)]
            hi = [srcdeg["hi"] - d.uniform(0, NARROW) for _ in range(BS_LAB)]
            sd = [d.uniform(0, srcdeg["sdmax"]) for _ in range(BS_LAB)]
            idx = [i for i in range(BS_LAB) if do[i]]
            if idx:
                ii = torch.tensor(idx, device=DEV)
                v[ii] = T.degrade_batch(v[ii], torch.tensor([lo[i] for i in idx], device=DEV),
                                        torch.tensor([hi[i] for i in idx], device=DEV),
                                        torch.tensor([sd[i] for i in idx], device=DEV), self.gen)
        both = torch.stack([v, h], 1)                                  # (B, 2, 96, 96, 96)
        both = T.rotate_tilt_axis_batch(both, torch.tensor(phis), out_size=PATCH)
        x, y = both[:, 0], both[:, 1]
        x = torch.stack([T.klein(x[i], ks[i]) for i in range(BS_LAB)])
        y = torch.stack([T.klein(y[i], ks[i]) for i in range(BS_LAB)])
        return x.contiguous(), y.clamp(0, 1).contiguous()

    def unlabeled(self):
        r = self.rng_unl
        t = self.unl[r.integers(len(self.unl))]
        c = uniform_center(t.shape, r)
        return t, t.crop(c).float()


def center64(v):
    return v[..., PAD:PAD + PATCH, PAD:PAD + PATCH, PAD:PAD + PATCH]


# ------------------------------------------------------------------------------------------- unlabeled terms
@torch.no_grad()
def teacher_mt(teacher, u64, rng, p_id=None, sd_max=0.5):
    """MT pair. Default (p_id None) is the pre-registered MT and keeps its rng order. Stage 5 mt_strong: noise s.d.
    U(0, sd_max), and with prob. p_id no noise (the identity coin of RSD)."""
    g1, g2 = T.cube_op(rng), T.cube_op(rng)
    q = T.cube_inv(torch.sigmoid(fwd(teacher, T.cube_apply(u64, g1)[None].contiguous()))[0], g1)
    sig = rng.uniform(0, sd_max)
    if p_id is not None and rng.random() < p_id:
        sig = 0.0
    noise = torch.from_numpy(rng.normal(0, 1, u64.shape).astype(np.float32)).to(DEV) * sig
    xs = T.standardize(u64 + noise)
    return T.cube_apply(xs, g2).contiguous(), T.cube_apply(q, g2).contiguous()


@torch.no_grad()
def _teacher_q(teacher, v64, avg=True):
    if not avg:
        return torch.sigmoid(fwd(teacher, v64[None].contiguous()))[0]
    views = torch.stack([T.klein(v64, k) for k in range(4)])
    pr = torch.sigmoid(fwd(teacher, views.contiguous()))
    return torch.stack([T.klein(pr[k], k) for k in range(4)]).mean(0)


@torch.no_grad()
def teacher_rsd(teacher, tomo, u96, rng, gen, p_id, sd_max, direction="fwd", avg=True, geo="klein"):
    """RSD pair. Default (fwd, avg, klein) is the pre-registered RSD and draws from rng in the original order
    (narrowing, noise, identity coin, Klein element). Ablations: direction rev/sym (H3), avg=False (H4),
    geo cube/remask (H2)."""
    lo, hi = tomo.tilt

    def tview():
        lo_d, hi_d, sd = lo + rng.uniform(0, NARROW), hi - rng.uniform(0, NARROW), rng.uniform(0, sd_max)
        if rng.random() < p_id:
            return u96, True
        return T.degrade_batch(u96[None], torch.tensor([lo_d], device=DEV), torch.tensor([hi_d], device=DEV),
                               torch.tensor([sd], device=DEV), gen)[0], False

    if direction == "fwd":
        tin, sin = u96, tview()[0]
    elif direction == "rev":
        tin, sin = tview()[0], u96
    else:
        tin = tview()[0]; sin = tview()[0]
    q = _teacher_q(teacher, center64(tin), avg)
    if geo == "klein":
        g = int(rng.integers(4))
        return T.klein(center64(sin), g).contiguous(), T.klein(q, g).contiguous()
    op = T.cube_op(rng)
    if geo == "cube":
        return T.cube_apply(center64(sin), op).contiguous(), T.cube_apply(q, op).contiguous()
    # remask: rotate the 96^3 crop by the cube operation, re-impose the tomogram's own support, keep the centre
    sv = T.cube_apply(sin, op).contiguous()
    sv = T.mask_only_batch(sv[None], torch.tensor([lo], device=DEV), torch.tensor([hi], device=DEV))[0]
    return center64(sv).contiguous(), T.cube_apply(q, op).contiguous()


@torch.no_grad()
def fixmatch_pair(model, u64, rng):
    """Weak view (Klein element) -> hard confident pseudo-labels from the current student; strong view = noise,
    cutout, re-standardization and a cube operation (as synthetic/rsd_exp.py)."""
    k = int(rng.integers(4))
    q = T.klein(torch.sigmoid(fwd(model, T.klein(u64, k)[None].contiguous()))[0], k)
    hard = (q > 0.5).float()
    mask = (torch.maximum(q, 1 - q) >= 0.95).float()
    sig = rng.uniform(0, 0.5)
    noise = torch.from_numpy(rng.normal(0, 1, u64.shape).astype(np.float32)).to(DEV) * sig
    xs = (u64 + noise).clone()
    o = rng.integers(0, PATCH - CUTOUT, 3)
    xs[o[0]:o[0] + CUTOUT, o[1]:o[1] + CUTOUT, o[2]:o[2] + CUTOUT] = 0.0
    xs = T.standardize(xs)
    op = T.cube_op(rng)
    return (T.cube_apply(xs, op).contiguous(), T.cube_apply(hard, op).contiguous(),
            T.cube_apply(mask, op).contiguous())


# ------------------------------------------------------------------------------------------- inference & metrics
def _gauss_window():
    s = TILE / 8.0
    a = torch.arange(TILE, dtype=torch.float32, device=DEV) - (TILE - 1) / 2
    g = torch.exp(-a ** 2 / (2 * s ** 2))
    w = g.view(-1, 1, 1) * g.view(1, -1, 1) * g.view(1, 1, -1)
    return (w / w.max()).clamp_min(1e-3)


def _starts(n):
    step = TILE - OVERLAP
    if n <= TILE:
        return [0]
    s = list(range(0, n - TILE + 1, step))
    if s[-1] != n - TILE:
        s.append(n - TILE)
    return s


@torch.no_grad()
def predict_volume(model, tomo, tta, bs=16, both=False):
    """both=True: return (plain, V-averaged) from one sweep; the plain map is the identity pass of the V-average.
    Whole-tomogram probability map by 64^3 tiles (16-voxel overlap, Gaussian blending); tta = V-average."""
    model.eval()
    v = tomo.unpadded()
    shape = v.shape
    pads = [max(0, TILE - n) for n in shape]
    if any(pads):
        v = Fnn.pad(v[None, None].float(), (0, pads[2], 0, pads[1], 0, pads[0]))[0, 0]
    S = v.shape
    acc = torch.zeros(S, device=DEV); wsum = torch.zeros(S, device=DEV)
    acc0 = torch.zeros(S, device=DEV) if both else None
    w = _gauss_window()
    coords = [(a, b, c) for a in _starts(S[0]) for b in _starts(S[1]) for c in _starts(S[2])]
    ks = range(4) if tta else [0]
    for i in range(0, len(coords), bs):
        cs = coords[i:i + bs]
        x = torch.stack([v[a:a + TILE, b:b + TILE, c:c + TILE] for a, b, c in cs]).float()
        p = 0
        for k in ks:
            p = p + T.klein(torch.sigmoid(fwd(model, T.klein(x, k).contiguous())), k)
            if both and k == 0:
                p0 = p
        p = p / len(ks)
        for j, (a, b, c) in enumerate(cs):
            acc[a:a + TILE, b:b + TILE, c:c + TILE] += p[j] * w
            if both:
                acc0[a:a + TILE, b:b + TILE, c:c + TILE] += p0[j] * w
            wsum[a:a + TILE, b:b + TILE, c:c + TILE] += w
    out = (acc / wsum)[:shape[0], :shape[1], :shape[2]]
    if both:
        return (acc0 / wsum)[:shape[0], :shape[1], :shape[2]], out
    return out


@torch.no_grad()
def score_tomo(model, tomo, tta):
    return _score(predict_volume(model, tomo, tta), tomo)


def _score(prob, tomo):
    c, s = T.detect(prob, NMS)
    c, s = c.cpu().numpy(), s.cpu().numpy()
    gt = tomo.points
    sc, tp = R.match(c, s, gt, MATCH_DIST)
    return (sc, tp, len(gt))


def eval_sets(model, sets):
    """sets: dict name -> (tomos, thr_from) ; returns {plain: {name: metrics}, tta: {...}}.
    F4 for a target uses the threshold that maximises F4 on its dev tomograms (pooled)."""
    out = {}
    pair = {name: [[_score(q, t) for q in predict_volume(model, t, True, both=True)] for t in ts] for name, (ts, _) in sets.items()}
    for i, mode in enumerate(("plain", "tta")):
        per = {name: [x[i] for x in pair[name]] for name in sets}
        res = {}
        for name, (ts, thr_from) in sets.items():
            if thr_from is None:
                res[name] = R.pooled_metrics(per[name])
        for name, (ts, thr_from) in sets.items():
            if thr_from is not None:
                res[name] = R.pooled_metrics(per[name], thr=res[thr_from]["thr"])
        out[mode] = {k: {kk: float(vv) for kk, vv in v.items()} for k, v in res.items()}
    return out


# ------------------------------------------------------------------------------------------- shift definitions
def shift_sets(shift):
    """Returns (unlabeled keys, dev keys, test keys, vol-key prefix) for a shift."""
    sp = splits()
    shift = base_shift(shift)
    if shift.startswith("cross"):
        g = shift[:-1] if shift.endswith("f") else shift
        ds = {"cross": "10426", "cross2": "10003", "cross3": "10001", "cross4": "10000"}[g]
        x = sp[g]
        return ([f"{ds}_{n}" for n in x["unlabeled"]], [f"{ds}_{n}" for n in x["target_dev"]],
                [f"{ds}_{n}" for n in x["target_test"]], shift + "__" if shift.endswith("f") else "")
    c = sp["czii"]
    key = lambda n: f"{czii_ds(n)}_{n}"
    return ([key(n) for n in c["unlabeled"]], [key(n) for n in c["target_dev"]], [key(n) for n in c["target_test"]],
            f"{shift}__")


_CAT = None


def czii_ds(name):
    global _CAT
    if _CAT is None:
        _CAT = json.load(open(os.path.join(DATA, "selected.json")))
    for k, r in _CAT.items():
        if r["run"] == name and r["group"] == "czii":
            return str(r["dataset"])
    raise KeyError(name)


def shift_ready(shift):
    """True when every tomogram a job of this shift needs has been resampled (and generated, for dose/t35)."""
    if shift is None:
        keys = src_keys("source_train") + src_keys("source_dev")
        return all(os.path.exists(f"{VOL}/{k}.json") for k in keys)
    shift = base_shift(shift)
    if shift in ("cross2", "cross2f") and "cross2" not in splits():
        return False
    unl, dev, test, prefix = shift_sets(shift)
    keys = unl + dev + test + src_keys("source_train") + src_keys("source_dev")
    ok = all(os.path.exists(f"{VOL}/{k}.json") for k in keys)
    if prefix:
        ok &= all(os.path.exists(f"{VOL}/{prefix}{k}.npy") for k in unl + dev + test)
        ok &= shift in manifest().get("shifts", {})
    if shift in ("cross", "cross2"):
        ok &= shift in manifest().get("shifts", {})
    return ok


def src_keys(which):
    c = splits()["czii"]
    return [f"{czii_ds(n)}_{n}" for n in c[which]]


def load_tomos(keys, labels=True, prefix=""):
    out = []
    for k in keys:
        t = Tomo(k, labels=labels, vol_key=(prefix + k) if prefix else None)
        if prefix:
            t.tilt = tuple(manifest()["shifts"][prefix[:-2]]["tilt"][k])
        out.append(t)
    return out


# ------------------------------------------------------------------------------------------- training loops
class Ckpt:
    def __init__(self, d):
        self.d = d; os.makedirs(d, exist_ok=True)
        self.path = os.path.join(d, "ckpt.pt"); self.t = time.time()

    def load(self):
        if os.path.exists(self.path):
            return torch.load(self.path, map_location=DEV, weights_only=False)
        return None

    def save(self, state, force=False):
        if force or time.time() - self.t > CKPT_EVERY:
            tmp = self.path + ".tmp"
            torch.save(state, tmp); os.replace(tmp, self.path)
            self.t = time.time()


def pretrain(seed, steps, out_dir, logf, eval_every=None, eval_cb=None, hb=None):
    """Source pretraining on labeled CZII source-train views from V.Phi; cosine lr 1e-3 -> 0."""
    torch.manual_seed(seed)
    model = UNet3D().to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=LR_PRE, weight_decay=WD)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    src = load_tomos(src_keys("source_train"))
    smp = Sampler(src, [], seed, "pre")
    ck = Ckpt(out_dir); st = ck.load(); start = 0; hist = []
    if st:
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        smp.load_state(st["smp"]); start = st["step"]; hist = st.get("hist", [])
        log(f"resumed pretrain seed {seed} at step {start}", logf)
    model.train(); t0 = time.time()
    for it in range(start, steps):
        x, h = smp.labeled()
        loss = wbce(fwd(model, x), h, POS_W)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss at step {it}")
        if (it + 1) % 200 == 0:
            sps = (it + 1 - start) / (time.time() - t0)
            log(f"[pre s{seed}] step {it+1}/{steps} loss {loss.item():.4f} {sps:.2f} it/s", logf)
            if hb: hb(it + 1, steps, sps)
        if eval_every and (it + 1) % eval_every == 0 and eval_cb:
            hist.append(eval_cb(model, it + 1)); model.train()
        ck.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), smp=smp.state(),
                     step=it + 1, hist=hist))
    ck.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), smp=smp.state(),
                 step=steps, hist=hist), force=True)
    return model, hist


def finetune(shift, arm, seed, src_model_path, steps, out_dir, logf, hb=None, max_seconds=None):
    """Fine-tune one arm from the source checkpoint of this seed. Same steps, data streams and precision for all."""
    cfg = ARM_CFG[arm]
    model = UNet3D().to(DEV)
    sd0 = torch.load(src_model_path, map_location=DEV, weights_only=False)["model"]
    model.load_state_dict(sd0)
    teacher = None
    if cfg["unl"] in ("mt", "rsd"):
        teacher = UNet3D().to(DEV); teacher.load_state_dict(sd0); teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
    if cfg["unl"] == "tent":
        gn = [p for m_ in model.modules() if isinstance(m_, nn.GroupNorm) for p in m_.parameters()]
        gn_ids = {id(p) for p in gn}
        for p in model.parameters():
            p.requires_grad_(id(p) in gn_ids)
        opt = torch.optim.Adam(gn, lr=LR_TENT)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=LR_FT, weight_decay=WD)
    src = load_tomos(src_keys("source_train")) if cfg["unl"] != "tent" else []
    unl_keys, _, _, prefix = shift_sets(shift)
    unl = load_tomos(unl_keys, labels=False, prefix=prefix) if cfg["unl"] else []
    smp = Sampler(src, unl, seed, "ft")
    srcdeg = None
    if cfg["srcdeg"]:
        m = manifest()
        sh = m["shifts"][base_shift(shift)]
        srcdeg = dict(lo=sh["src_tgt_range"][0], hi=sh["src_tgt_range"][1], sdmax=sh["s_tgt"] + 0.5)
    ck = Ckpt(out_dir); st = ck.load(); start = 0
    if st:
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); smp.load_state(st["smp"])
        if teacher is not None:
            teacher.load_state_dict(st["teacher"])
        start = st["step"]
        log(f"resumed {shift}/{arm}/s{seed} at step {start}", logf)
    model.train(); t0 = time.time(); ramp = max(1, int(RAMP * steps))
    for it in range(start, steps):
        lam = min(1.0, it / ramp)
        if cfg["unl"] == "tent":                    # source-free: entropy on 2 unlabeled Klein views, GN affine only
            xs = []
            for _ in range(2):
                _, u96 = smp.unlabeled()
                xs.append(T.klein(center64(u96), int(smp.rng_unl.integers(4))))
            loss = entropy(fwd(model, torch.stack(xs).contiguous()))
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at step {it}")
            if (it + 1) % 100 == 0:
                sps = (it + 1 - start) / (time.time() - t0)
                if (it + 1) % 500 == 0:
                    log(f"[{shift}/{arm}/s{seed}] step {it+1}/{steps} loss {loss.item():.4f} {sps:.2f} it/s", logf)
                if hb: hb(it + 1, steps, sps)
            if time.time() - ck.t > CKPT_EVERY:
                ck.save(dict(model=model.state_dict(), opt=opt.state_dict(), smp=smp.state(), step=it + 1, teacher=None))
            continue
        x, h = smp.labeled(srcdeg)
        if cfg["unl"] is None:
            loss = wbce(fwd(model, x), h, POS_W)
        elif cfg["unl"] == "entmin":
            _, u96 = smp.unlabeled()
            xs = T.klein(center64(u96), int(smp.rng_unl.integers(4)))
            logits = fwd(model, torch.cat([x, xs[None]], 0))
            loss = wbce(logits[:BS_LAB], h, POS_W) + lam * entropy(logits[BS_LAB:])
        elif cfg["unl"] == "fixmatch":
            _, u96 = smp.unlabeled()
            xs, q, mu = fixmatch_pair(model, center64(u96), smp.rng_unl)
            logits = fwd(model, torch.cat([x, xs[None]], 0))
            loss = wbce(logits[:BS_LAB], h, POS_W) + lam * wbce(logits[BS_LAB:], q[None], 1.0, mu[None])
        else:
            tomo, u96 = smp.unlabeled()
            if cfg["unl"] == "mt":
                xs, q = teacher_mt(teacher, center64(u96), smp.rng_unl, cfg.get("mt_p_id"), cfg.get("mt_sd_max", 0.5))
            else:
                xs, q = teacher_rsd(teacher, tomo, u96, smp.rng_unl, smp.gen, cfg["p_id"], cfg["sd_max"],
                                    cfg.get("direction", "fwd"), cfg.get("avg", True), cfg.get("geo", "klein"))
            logits = fwd(model, torch.cat([x, xs[None]], 0))
            loss = wbce(logits[:BS_LAB], h, POS_W) + lam * wbce(logits[BS_LAB:], q[None], 1.0)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss at step {it}")
        if teacher is not None:
            with torch.no_grad():
                for pt, ps in zip(teacher.parameters(), model.parameters()):
                    pt.mul_(EMA).add_(ps.detach(), alpha=1 - EMA)
                for bt, bs in zip(teacher.buffers(), model.buffers()):
                    bt.copy_(bs)
        if (it + 1) % 100 == 0:
            sps = (it + 1 - start) / (time.time() - t0)
            if (it + 1) % 500 == 0:
                log(f"[{shift}/{arm}/s{seed}] step {it+1}/{steps} loss {loss.item():.4f} {sps:.2f} it/s", logf)
            if hb: hb(it + 1, steps, sps)
        state = lambda: dict(model=model.state_dict(), opt=opt.state_dict(), smp=smp.state(), step=it + 1,
                             teacher=teacher.state_dict() if teacher is not None else None)
        if max_seconds and time.time() - t0 > max_seconds:
            return model, it + 1 - start, time.time() - t0
        if time.time() - ck.t > CKPT_EVERY:
            ck.save(state())
    ck.save(dict(model=model.state_dict(), opt=opt.state_dict(), smp=smp.state(), step=steps,
                 teacher=teacher.state_dict() if teacher is not None else None), force=True)
    return model, steps - start, time.time() - t0


class LazyTomos:
    """Evaluation sets that hold one tomogram on the GPU at a time (stage 6: large volumes on a shared GPU)."""

    def __init__(self, keys, prefix=""):
        self.keys, self.prefix = keys, prefix

    def __iter__(self):
        for k in self.keys:
            t = load_tomos([k], prefix=self.prefix)[0]
            t.heat = None
            yield t
            del t
            torch.cuda.empty_cache()


def eval_model(model, shift):
    _, dev_keys, test_keys, prefix = shift_sets(shift)
    dev, test, srcdev = LazyTomos(dev_keys, prefix), LazyTomos(test_keys, prefix), LazyTomos(src_keys("source_dev"))
    r = eval_sets(model, {"dev": (dev, None), shift: (test, "dev"), "src": (srcdev, None)})
    del dev, test, srcdev
    torch.cuda.empty_cache()
    return r


def eval_srcdev_ap(model):
    srcdev = load_tomos(src_keys("source_dev"))
    per = [score_tomo(model, t, False) for t in srcdev]
    return R.pooled_metrics(per)["AP"]
