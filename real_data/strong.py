"""Strong supervised particle pickers as additional baselines (stage 4, pre-registered in DECISIONS.md, 2026-12-14).

Three re-implementations in the shared pipeline: same source-train tomograms, same labeled patch stream and spatial
augmentation (tilt-axis rotation and V), same tiled inference and V-averaging, same matching rule and AP. Each keeps
the defining choices of its published method (architecture, label type, loss, optimizer, post-processing):

  deepfinder    Moebel et al. 2021. Two-level encoder-decoder, 32-48-64 filters, no normalization, ReLU; sphere labels;
                soft Dice (v2: foreground term only, see DECISIONS.md); Adam lr 1e-4,
                betas (0.95, 0.99); batch 24; connected-component centroids of the thresholded segmentation.
  deepetpicker  Liu et al. 2024. Residual 3D U-Net with coordinate channels (CoordConv); small "weak" sphere labels;
                soft Dice loss; Adam lr 1e-3 with cosine decay; batch 8; mean-pooling + max-pooling NMS.
  nnunet        Isensee et al. 2021, 3d_fullres defaults for a 64^3 patch: 5 stages 32-64-128-256-320, strided-conv
                downsampling, InstanceNorm, LeakyReLU, transposed-conv upsampling, deep supervision, Dice + CE,
                SGD Nesterov lr 1e-2 momentum 0.99 wd 3e-5 with poly(0.9) decay, batch 2, nnU-Net intensity
                augmentations and mirroring; connected-component centroids.

Model selection uses the source-dev tomograms only: every steps/10 steps the model is scored on source dev with its
own post-processing, the shared peak detector and connected-component centroids, and the best (step, post-processing)
pair is kept. (v2, 2026-12-14: cc added to every method's set and Glorot init for DeepFinder, after the v1 runs failed
on source dev; see DECISIONS.md.) Target
tomograms are used only in the final evaluation.

Usage: python strong.py run METHOD SEED          (train, select, evaluate on cross and cross2f, write diag npz)
       python strong.py bench METHOD             (speed and memory over 60 steps, no files written)"""
from paths import RSD_ROOT, RSD_SCRATCH
import json, math, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fnn
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rsd_real as M
import rsd_torch as T
import rsd_ops_ref as R

DEV = M.DEV
SIG = M.SIGMA                                    # the shared Gaussian heatmap (s.d. 2.5 voxels) is thresholded into spheres
SPHERE = lambda r: math.exp(-r * r / (2 * SIG * SIG))
CFG = {
    "deepfinder": dict(bs=24, r=6.0, post="cc"),
    "deepetpicker": dict(bs=8, r=4.0, post="mpnms"),
    "nnunet": dict(bs=2, r=6.0, post="cc"),
}
STEPS_FILE = os.path.join(M.RUNS, "strong_steps.json")   # pre-registered step budget per method (from the benchmark)
OUT_RUNS = os.path.join(M.RUNS, "strong")
OUT_RES = os.path.join(M.RESULTS, "strong")
OUT_DIAG = os.path.join(M.RESULTS, "diag")
SMOKE = os.environ.get("STRONG_SMOKE") == "1"          # pipeline check: 40 steps, all outputs under scratch
if SMOKE:
    _S = f"{RSD_SCRATCH}/smoke_strong"
    OUT_RUNS, OUT_RES, OUT_DIAG = f"{_S}/runs", f"{_S}/results", f"{_S}/diag"
SHIFTS = ("cross", "cross2f")


# ----------------------------------------------------------------------------------------------- architectures
def conv(cin, cout, norm, act, stride=1):
    layers = [nn.Conv3d(cin, cout, 3, stride=stride, padding=1, bias=norm is None)]
    if norm == "in":
        layers.append(nn.InstanceNorm3d(cout, affine=True))
    layers.append(nn.LeakyReLU(0.01, inplace=True) if act == "lrelu" else nn.ReLU(inplace=True))
    return layers


class DeepFinderNet(nn.Module):
    def __init__(self):
        super().__init__()
        c = lambda a, b: nn.Sequential(*conv(a, b, None, "relu"))
        self.e1 = nn.Sequential(c(1, 32), c(32, 32))
        self.e2 = nn.Sequential(c(32, 48), c(48, 48))
        self.mid = nn.Sequential(c(48, 64), c(64, 64), c(64, 64), c(64, 64))
        self.u2 = nn.Sequential(nn.Upsample(scale_factor=2, mode="trilinear", align_corners=False), c(64, 64))
        self.d2 = nn.Sequential(c(64 + 48, 48), c(48, 48))
        self.u1 = nn.Sequential(nn.Upsample(scale_factor=2, mode="trilinear", align_corners=False), c(48, 48))
        self.d1 = nn.Sequential(c(48 + 32, 32), c(32, 32))
        self.head = nn.Conv3d(32, 2, 1)                      # two-class softmax
        for mod in self.modules():                           # Keras defaults of the original: Glorot-uniform, zero bias
            if isinstance(mod, nn.Conv3d):
                nn.init.xavier_uniform_(mod.weight); nn.init.zeros_(mod.bias)

    def forward(self, x):
        a = self.e1(x); b = self.e2(Fnn.max_pool3d(a, 2)); m = self.mid(Fnn.max_pool3d(b, 2))
        y = self.d2(torch.cat([self.u2(m), b], 1)); y = self.d1(torch.cat([self.u1(y), a], 1))
        z = self.head(y)
        return z[:, 1:2] - z[:, 0:1]                         # softmax p(particle) = sigmoid(z1 - z0)


class ResBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.f = nn.Sequential(nn.Conv3d(cin, cout, 3, padding=1, bias=False), nn.InstanceNorm3d(cout, affine=True),
                               nn.ReLU(inplace=True), nn.Conv3d(cout, cout, 3, padding=1, bias=False),
                               nn.InstanceNorm3d(cout, affine=True))
        self.s = nn.Conv3d(cin, cout, 1, bias=False) if cin != cout else nn.Identity()

    def forward(self, x):
        return Fnn.relu(self.f(x) + self.s(x))


class DeepETPickerNet(nn.Module):
    """Residual U-Net; three normalized coordinate channels are concatenated to the input (CoordConv)."""

    def __init__(self, ch=(32, 64, 128, 256)):
        super().__init__()
        self.enc = nn.ModuleList([ResBlock(4, ch[0])] + [ResBlock(ch[i - 1], ch[i]) for i in range(1, 4)])
        self.up = nn.ModuleList([nn.ConvTranspose3d(ch[i + 1], ch[i], 2, stride=2) for i in range(3)])
        self.dec = nn.ModuleList([ResBlock(2 * ch[i], ch[i]) for i in range(3)])
        self.head = nn.Conv3d(ch[0], 1, 1)

    def forward(self, x):
        B, _, D, H, W = x.shape
        g = [torch.linspace(-1, 1, n, device=x.device, dtype=x.dtype) for n in (D, H, W)]
        zz, yy, xx = torch.meshgrid(*g, indexing="ij")
        x = torch.cat([x, torch.stack([zz, yy, xx])[None].expand(B, -1, -1, -1, -1)], 1)
        sk = []
        for i, e in enumerate(self.enc):
            x = e(x if i == 0 else Fnn.max_pool3d(x, 2)); sk.append(x)
        x = sk[-1]
        for i in (2, 1, 0):
            x = self.dec[i](torch.cat([self.up[i](x), sk[i]], 1))
        return self.head(x)


class NNUNet(nn.Module):
    """PlainConvUNet as configured by nnU-Net for a 64^3 patch; deep supervision outputs in training mode."""

    def __init__(self, ch=(32, 64, 128, 256, 320)):
        super().__init__()
        st = lambda a, b, s: nn.Sequential(*conv(a, b, "in", "lrelu", s), *conv(b, b, "in", "lrelu"))
        self.enc = nn.ModuleList([st(1, ch[0], 1)] + [st(ch[i - 1], ch[i], 2) for i in range(1, 5)])
        self.up = nn.ModuleList([nn.ConvTranspose3d(ch[i + 1], ch[i], 2, stride=2) for i in range(4)])
        self.dec = nn.ModuleList([st(2 * ch[i], ch[i], 1) for i in range(4)])
        self.heads = nn.ModuleList([nn.Conv3d(ch[i], 2, 1) for i in range(4)])

    def forward(self, x):
        sk = []
        for e in self.enc:
            x = e(x); sk.append(x)
        x = sk[-1]; outs = []
        for i in (3, 2, 1, 0):
            x = self.dec[i](torch.cat([self.up[i](x), sk[i]], 1))
            outs.append(self.heads[i](x))
        outs = outs[::-1]                                     # full resolution first
        if self.training:
            return outs
        z = outs[0]
        return z[:, 1:2] - z[:, 0:1]


def build(method):
    return {"deepfinder": DeepFinderNet, "deepetpicker": DeepETPickerNet, "nnunet": NNUNet}[method]().to(DEV)


# ----------------------------------------------------------------------------------------------- losses, augmentation
def soft_dice(p, y, eps=1e-5):
    return (2 * (p * y).sum() + eps) / (p.sum() + y.sum() + eps)


def loss_fn(method, out, y):
    if method == "deepfinder":
        # v2: foreground soft Dice. The original two-class Tversky(0.5, 0.5) diverged on our 1.4% foreground (logits
        # reached -1e5 within 50 steps in this normalization-free network, under bf16, fp32 and lr 1e-3 alike).
        return 1.0 - soft_dice(torch.sigmoid(out[:, 0].float()), y)
    if method == "deepetpicker":
        return 1.0 - soft_dice(torch.sigmoid(out[:, 0].float()), y)
    # nnunet: Dice (foreground) + CE over deep-supervision outputs, weights 1/2^k normalized, lowest level excluded
    w = np.array([1 / 2 ** k for k in range(len(out))]); w[-1] = 0; w = w / w.sum()
    tot = 0
    for k, z in enumerate(out):
        if w[k] == 0:
            continue
        yk = y if k == 0 else (Fnn.max_pool3d(y[:, None], 2 ** k)[:, 0] > 0.5).float()
        z = z.float(); ce = Fnn.cross_entropy(z, yk.long())
        p = torch.softmax(z, 1)[:, 1]
        tot = tot + w[k] * (ce + 1.0 - soft_dice(p, yk))
    return tot


def nnunet_intensity(x, rng):
    """nnU-Net default intensity augmentations (per sample) and mirroring; x (B, D, H, W), returns (x, flips)."""
    out = []
    for i in range(x.shape[0]):
        v = x[i]
        if rng.random() < 0.1:
            v = v + torch.randn_like(v) * math.sqrt(rng.uniform(0, 0.1))
        if rng.random() < 0.2:
            s = rng.uniform(0.5, 1.0); r = int(math.ceil(3 * s)); a = torch.arange(-r, r + 1, device=v.device).float()
            k = torch.exp(-a ** 2 / (2 * s * s)); k = k / k.sum()
            v = v[None, None]
            v = Fnn.conv3d(Fnn.pad(v, (r, r, 0, 0, 0, 0), mode="replicate"), k.view(1, 1, 1, 1, -1))
            v = Fnn.conv3d(Fnn.pad(v, (0, 0, r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1, 1))
            v = Fnn.conv3d(Fnn.pad(v, (0, 0, 0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1, 1))[0, 0]
        if rng.random() < 0.15:
            v = v * rng.uniform(0.75, 1.25)
        if rng.random() < 0.15:
            m = v.mean(); v = (v - m) * rng.uniform(0.75, 1.25) + m
        if rng.random() < 0.3:
            lo, hi = v.min(), v.max(); g = rng.uniform(0.7, 1.5)
            v = ((v - lo) / (hi - lo + 1e-8)).clamp(0, 1) ** g * (hi - lo) + lo
        out.append(v)
    return torch.stack(out)


# ----------------------------------------------------------------------------------------------- post-processing
def postproc(prob, post):
    if post == "peak":
        c, s = T.detect(prob, M.NMS)
        return c.cpu().numpy().astype(np.float32), s.cpu().numpy().astype(np.float32)
    if post == "mpnms":
        sm = Fnn.avg_pool3d(prob.float()[None, None], 3, stride=1, padding=1)[0, 0]
        c, s = T.detect(sm, M.NMS)
        return c.cpu().numpy().astype(np.float32), s.cpu().numpy().astype(np.float32)
    p = prob.float().cpu().numpy()                                       # cc: components of p > 0.5 (argmax)
    lab, n = ndimage.label(p > 0.5, structure=np.ones((3, 3, 3)))
    if n == 0:
        return np.zeros((0, 3), np.float32), np.zeros(0, np.float32)
    idx = np.arange(1, n + 1)
    c = np.asarray(ndimage.center_of_mass(p, lab, idx), np.float32).reshape(-1, 3)
    s = np.asarray(ndimage.maximum(p, lab, idx), np.float32)
    return c, s


def cands(model, tomo, tta, post):
    return postproc(M.predict_volume(model, tomo, tta), post)


def srcdev_ap(model, tomos, posts):
    probs = [M.predict_volume(model, t, False) for t in tomos]
    out = {}
    for post in posts:
        per = []
        for t, pr in zip(tomos, probs):
            c, s = postproc(pr, post)
            per.append((*R.match(c, s, t.points, M.MATCH_DIST), len(t.points)))
        out[post] = R.pooled_metrics(per)["AP"]
    return out


# ----------------------------------------------------------------------------------------------- training
def make_opt(method, model, steps):
    if method == "deepfinder":
        opt = torch.optim.Adam(model.parameters(), lr=1e-4, betas=(0.95, 0.99), eps=1e-8)
        f = lambda s: 1.0
    elif method == "deepetpicker":
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        f = lambda s: 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps))
    else:
        opt = torch.optim.SGD(model.parameters(), lr=1e-2, momentum=0.99, nesterov=True, weight_decay=3e-5)
        f = lambda s: (1 - min(s, steps) / steps) ** 0.9
    return opt, torch.optim.lr_scheduler.LambdaLR(opt, f)


def batch(method, smp, rng):
    xs, ys = [], []
    for _ in range(CFG[method]["bs"] // M.BS_LAB):
        x, h = smp.labeled(); xs.append(x); ys.append(h)
    x, h = torch.cat(xs), torch.cat(ys)
    y = (h > SPHERE(CFG[method]["r"])).float()
    if method == "nnunet":
        x = nnunet_intensity(x, rng)
        for ax in (1, 2, 3):
            if rng.random() < 0.5:
                x = torch.flip(x, [ax]); y = torch.flip(y, [ax])
    return x.contiguous(), y.contiguous()


def train(method, seed, steps, out_dir, logf, n_eval=10):
    torch.manual_seed(seed)
    model = build(method)
    opt, sched = make_opt(method, model, steps)
    src = M.load_tomos(M.src_keys("source_train"))
    sdev = M.load_tomos(M.src_keys("source_dev"))
    smp = M.Sampler(src, [], seed, "pre")
    rng = np.random.default_rng(5000 + seed)
    posts = sorted({CFG[method]["post"], "peak", "cc"})   # v2: cc added for all (saturated outputs form plateaus)
    ck = M.Ckpt(out_dir); st = ck.load(); start = 0; hist = []; best = None
    if st:
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        smp.load_state(st["smp"]); rng.bit_generator.state = st["rng"]; start = st["step"]; hist = st["hist"]
        best = st["best"]
        M.log(f"resumed {method} s{seed} at step {start}", logf)
    every = max(1, steps // n_eval)
    model.train(); t0 = time.time()
    for it in range(start, steps):
        x, y = batch(method, smp, rng)
        with torch.autocast("cuda", dtype=M.AMP_DTYPE):
            out = model(x[:, None])
        loss = loss_fn(method, out, y)
        opt.zero_grad(set_to_none=True); loss.backward()
        if method == "nnunet":
            nn.utils.clip_grad_norm_(model.parameters(), 12)
        opt.step(); sched.step()
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss at step {it}")
        if (it + 1) % 200 == 0:
            M.log(f"[{method} s{seed}] step {it+1}/{steps} loss {loss.item():.4f} "
                  f"{(it + 1 - start) / (time.time() - t0):.2f} it/s", logf)
        if (it + 1) % every == 0 or it + 1 == steps:
            ap = srcdev_ap(model, sdev, posts); model.train()
            hist.append(dict(step=it + 1, **ap))
            M.log(f"[{method} s{seed}] step {it+1} source-dev AP {ap}", logf)
            for post, v in ap.items():
                if best is None or v > best["ap"]:
                    best = dict(ap=v, step=it + 1, post=post,
                                model={k: t.detach().cpu().clone() for k, t in model.state_dict().items()})
        st = lambda: dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), smp=smp.state(),
                          rng=rng.bit_generator.state, step=it + 1, hist=hist, best=best)
        if time.time() - ck.t > M.CKPT_EVERY:
            ck.save(st())
    ck.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), smp=smp.state(),
                 rng=rng.bit_generator.state, step=steps, hist=hist, best=best), force=True)
    return best, hist, time.time() - t0


# ----------------------------------------------------------------------------------------------- evaluation
def evaluate(model, post, shift):
    _, dev_keys, test_keys, prefix = M.shift_sets(shift)
    sets = {"dev": M.load_tomos(dev_keys, prefix=prefix), shift: M.load_tomos(test_keys, prefix=prefix),
            "src": M.load_tomos(M.src_keys("source_dev"))}
    res, diag = {}, {}
    for mode in ("plain", "tta"):
        per = {}
        for name, ts in sets.items():
            per[name] = []
            for t in ts:
                c, s = cands(model, t, mode == "tta", post)
                per[name].append((*R.match(c, s, t.points, M.MATCH_DIST), len(t.points)))
                if name == shift:
                    diag[f"{t.key}|{mode}|cand"] = c; diag[f"{t.key}|{mode}|score"] = s
                    diag[f"{t.key}|gt"] = t.points.astype(np.float32)
        r = {"dev": R.pooled_metrics(per["dev"]), "src": R.pooled_metrics(per["src"])}
        r[shift] = R.pooled_metrics(per[shift], thr=r["dev"]["thr"])
        res[mode] = {k: {kk: float(vv) for kk, vv in v.items()} for k, v in r.items()}
    del sets
    torch.cuda.empty_cache()
    return res, diag


def run(method, seed):
    steps = 40 if SMOKE else json.load(open(STEPS_FILE))[method]
    out = os.path.join(OUT_RUNS, method, f"seed{seed}")
    os.makedirs(out, exist_ok=True)
    logf = os.path.join(OUT_RUNS if SMOKE else M.LOGS, "strong", f"{method}_seed{seed}.log")
    os.makedirs(os.path.dirname(logf), exist_ok=True)
    final = os.path.join(out, "model.pt")
    if not os.path.exists(final):
        best, hist, dt = train(method, seed, steps, out, logf)
        torch.save(dict(model=best["model"], seed=seed, step=best["step"], post=best["post"], srcdev_AP=best["ap"],
                        hist=hist, steps=steps, time_h=dt / 3600), final)
    info = torch.load(final, map_location=DEV, weights_only=False)
    model = build(method); model.load_state_dict(info["model"]); model.eval()
    M.log(f"[{method} s{seed}] selected step {info['step']} post {info['post']} source-dev AP {info['srcdev_AP']:.3f}", logf)
    for shift in SHIFTS:
        rf = os.path.join(OUT_RES, shift, f"{method}_seed{seed}.json")
        if os.path.exists(rf):
            continue
        t0 = time.time()
        res, diag = evaluate(model, info["post"], shift)
        res.update(time_h=info["time_h"], steps=info["steps"], step_selected=info["step"], post=info["post"],
                   srcdev_AP_select=info["srcdev_AP"], eval_h=(time.time() - t0) / 3600)
        dd = os.path.join(OUT_DIAG, shift); os.makedirs(dd, exist_ok=True)
        tmp = os.path.join(dd, f"{method}_seed{seed}.tmp.npz"); np.savez_compressed(tmp, **diag)
        os.replace(tmp, os.path.join(dd, f"{method}_seed{seed}.npz"))
        os.makedirs(os.path.dirname(rf), exist_ok=True); M.atomic_json(res, rf)
        M.log(f"[{method} s{seed}] {shift} test AP plain {res['plain'][shift]['AP']:.3f} tta {res['tta'][shift]['AP']:.3f}", logf)


def bench(method, n=60):
    model = build(method); opt, sched = make_opt(method, model, 1000)
    src = M.load_tomos(M.src_keys("source_train"))
    smp = M.Sampler(src, [], 123, "pre"); rng = np.random.default_rng(0)
    torch.cuda.reset_peak_memory_stats(); model.train()
    for it in range(n):
        if it == 10:
            torch.cuda.synchronize(); t0 = time.time()
        x, y = batch(method, smp, rng)
        with torch.autocast("cuda", dtype=M.AMP_DTYPE):
            out = model(x[:, None])
        loss = loss_fn(method, out, y)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
    torch.cuda.synchronize(); sps = (n - 10) / (time.time() - t0)
    npar = sum(p.numel() for p in model.parameters())
    sdev = M.load_tomos(M.src_keys("source_dev")); t1 = time.time()
    ap = srcdev_ap(model, sdev, sorted({CFG[method]["post"], "peak", "cc"}))
    print(json.dumps(dict(method=method, it_s=round(sps, 2), params_M=round(npar / 1e6, 2), loss=float(loss),
                          peak_mem_GB=round(torch.cuda.max_memory_allocated() / 1e9, 1),
                          srcdev_eval_s=round(time.time() - t1, 1), ap_untrained=ap)), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    if sys.argv[1] == "bench":
        bench(sys.argv[2])
    else:
        run(sys.argv[2], int(sys.argv[3]))
