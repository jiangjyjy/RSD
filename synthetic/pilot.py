"""Pilot: forward-model-consistent augmentation (FMCA) for cryo-ET particle localization.
Synthetic tomograms with missing wedge (tilt axis y, beam z), CTF-like envelope, noise inside the observed wedge.
Conditions:
  flip      : random flips only (wedge-preserving)
  naive     : flips + random 90-degree rotations of the full cube group (wedge rotates with data)
  naive_xy  : flips + rot90 in xy plane only (common practice)
  fmca      : naive, then re-impose the acquisition wedge in Fourier space
"""
import argparse, json, os, time
import numpy as np
from scipy.ndimage import maximum_filter
from scipy.spatial.transform import Rotation

N = 32
DATA = os.path.join(os.path.dirname(__file__), "data")

# ---------------------------------------------------------------- simulator
TARGET = np.array([[0, 0, 0], [3.2, 0, 0], [0, 2.4, 0], [0, 0, 2.8]], float)
TARGET -= TARGET.mean(0)
DISTRACT = np.array([[-3.3, 0, 0], [-1.1, 0, 0], [1.1, 0, 0], [3.3, 0, 0]], float)
SIG = 1.2

g = np.stack(np.meshgrid(*[np.arange(N)] * 3, indexing="ij"), -1).astype(np.float32)
kf = np.fft.fftfreq(N)
KX, KY, KZ = np.meshgrid(kf, kf, kf, indexing="ij")  # axes: x, y, z(beam)
K2 = KX**2 + KY**2 + KZ**2


def wedge(theta_deg):
    t = np.tan(np.deg2rad(theta_deg))
    m = np.abs(KZ) <= np.abs(KX) * t + 1e-9
    m[0, 0, 0] = True
    return m.astype(np.float32)


def blob_density(centers):
    vol = np.zeros((N, N, N), np.float32)
    for c in centers:
        d2 = ((g - c) ** 2).sum(-1)
        vol += np.exp(-d2 / (2 * SIG**2))
    return vol


def make_volume(rng, theta, noise, bfac=60.0):
    n_t, n_d = rng.integers(3, 6), rng.integers(3, 6)
    pts = []
    while len(pts) < n_t + n_d:
        p = rng.uniform(5, N - 5, 3)
        if all(np.linalg.norm(p - q) > 8 for q in pts):
            pts.append(p)
    pts = np.array(pts)
    blobs = []
    for i, p in enumerate(pts):
        shape = TARGET if i < n_t else DISTRACT
        R = Rotation.random(random_state=rng.integers(1 << 31)).as_matrix()
        blobs += list(p + shape @ R.T)
    x = blob_density(blobs)
    F = np.fft.fftn(x) * np.exp(-bfac * K2)
    F = F + np.fft.fftn(rng.normal(0, noise, x.shape))
    y = np.real(np.fft.ifftn(F * wedge(theta))).astype(np.float32)
    y = (y - y.mean()) / (y.std() + 1e-8)
    return y, pts[:n_t]


def heatmap(centers, s=1.5):
    h = np.zeros((N, N, N), np.float32)
    for c in centers:
        h = np.maximum(h, np.exp(-((g - c) ** 2).sum(-1) / (2 * s**2)))
    return h


def build(name, n, seed, theta, noise):
    path = os.path.join(DATA, f"{name}.npz")
    if os.path.exists(path):
        z = np.load(path, allow_pickle=True)
        return z["y"], list(z["c"])
    rng = np.random.default_rng(seed)
    ys, cs = [], []
    for _ in range(n):
        y, c = make_volume(rng, theta, noise)
        ys.append(y); cs.append(c)
    os.makedirs(DATA, exist_ok=True)
    c_arr = np.empty(n, dtype=object); c_arr[:] = cs
    np.savez(path, y=np.stack(ys), c=c_arr)
    return np.stack(ys), cs


# ---------------------------------------------------------------- augmentation
def rand_rot90(rng, v, h, xy_only):
    # random element of the cube rotation group (or the z-axis subgroup)
    if xy_only:
        k = rng.integers(4)
        return np.rot90(v, k, (0, 1)), np.rot90(h, k, (0, 1))
    perm = rng.permutation(3)
    v, h = np.transpose(v, perm), np.transpose(h, perm)
    for ax in range(3):
        if rng.random() < 0.5:
            v, h = np.flip(v, ax), np.flip(h, ax)
    return v, h


def augment(rng, v, h, mode, W):
    for ax in range(3):
        if rng.random() < 0.5:
            v, h = np.flip(v, ax), np.flip(h, ax)
    if mode in ("naive", "fmca"):
        v, h = rand_rot90(rng, v, h, xy_only=False)
    elif mode in ("naive_xy", "fmca_xy"):
        v, h = rand_rot90(rng, v, h, xy_only=True)
    if mode.startswith("yrot"):
        from scipy.ndimage import rotate
        phi = rng.uniform(-20, 20)
        v = rotate(v, phi, axes=(0, 2), reshape=False, order=1, mode="wrap")
        h = rotate(h, phi, axes=(0, 2), reshape=False, order=1, mode="wrap")
        if mode == "yrot_mask":
            v = np.real(np.fft.ifftn(np.fft.fftn(v) * W)).astype(np.float32)
        v = ((v - v.mean()) / (v.std() + 1e-8)).astype(np.float32)
        h = h.astype(np.float32)
    if mode.endswith("tilt"):
        th = rng.uniform(40, 60)
        v = np.real(np.fft.ifftn(np.fft.fftn(v) * wedge(th))).astype(np.float32)
        v = (v - v.mean()) / (v.std() + 1e-8)
    if mode.startswith("fmca"):
        v = np.real(np.fft.ifftn(np.fft.fftn(v) * W)).astype(np.float32)
        v = (v - v.mean()) / (v.std() + 1e-8)
    return np.ascontiguousarray(v), np.ascontiguousarray(h)


# ---------------------------------------------------------------- model (JAX)
def run(args):
    import jax, jax.numpy as jnp, optax
    from jax import lax

    ytr, ctr = build("train", args.ntrain, 1, 60, args.noise)
    yva, cva = build("val", 24, 2, 60, args.noise)
    tests = {f"t{t}": build(f"test_t{t}", 32, 100 + t, t, args.noise) for t in args.test_thetas}
    htr = np.stack([heatmap(c) for c in ctr])
    W = wedge(60)

    def conv_init(key, cin, cout, k=3):
        std = np.sqrt(2.0 / (cin * k**3))
        return {"w": jax.random.normal(key, (k, k, k, cin, cout)) * std, "b": jnp.zeros(cout)}

    C = args.width
    spec = [("e1a", 1, C), ("e1b", C, C), ("e2a", C, 2 * C), ("e2b", 2 * C, 2 * C),
            ("ba", 2 * C, 4 * C), ("bb", 4 * C, 4 * C), ("u2a", 6 * C, 2 * C), ("u2b", 2 * C, 2 * C),
            ("u1a", 3 * C, C), ("u1b", C, C)]
    key = jax.random.PRNGKey(args.seed)
    keys = jax.random.split(key, len(spec) + 1)
    params = {n: conv_init(k, a, b) for (n, a, b), k in zip(spec, keys)}
    params["out"] = conv_init(keys[-1], C, 1, 1)

    def conv(p, x):
        y = lax.conv_general_dilated(x, p["w"], (1, 1, 1), "SAME",
                                     dimension_numbers=("NDHWC", "DHWIO", "NDHWC"))
        return y + p["b"]

    def pool(x):
        b, d, h, w, c = x.shape
        return x.reshape(b, d // 2, 2, h // 2, 2, w // 2, 2, c).mean((2, 4, 6))

    def up(x):
        return jnp.repeat(jnp.repeat(jnp.repeat(x, 2, 1), 2, 2), 2, 3)

    r = jax.nn.relu

    def net(p, x):
        e1 = r(conv(p["e1b"], r(conv(p["e1a"], x))))
        e2 = r(conv(p["e2b"], r(conv(p["e2a"], pool(e1)))))
        b = r(conv(p["bb"], r(conv(p["ba"], pool(e2)))))
        u2 = r(conv(p["u2b"], r(conv(p["u2a"], jnp.concatenate([up(b), e2], -1)))))
        u1 = r(conv(p["u1b"], r(conv(p["u1a"], jnp.concatenate([up(u2), e1], -1)))))
        return conv(p["out"], u1)[..., 0]

    def loss_fn(p, x, h):
        logit = net(p, x[..., None])
        pw = 20.0
        l = pw * h * jax.nn.softplus(-logit) + (1 - h) * jax.nn.softplus(logit)
        return l.mean()

    opt = optax.adam(args.lr)
    st = opt.init(params)

    @jax.jit
    def step(p, s, x, h):
        l, gr = jax.value_and_grad(loss_fn)(p, x, h)
        u, s = opt.update(gr, s, p)
        return optax.apply_updates(p, u), s, l

    predict = jax.jit(lambda p, x: jax.nn.sigmoid(net(p, x[..., None])))

    rng = np.random.default_rng(args.seed)
    t0 = time.time()
    for it in range(args.steps):
        idx = rng.integers(len(ytr), size=args.bs)
        xb, hb = [], []
        for i in idx:
            v, h = augment(rng, ytr[i], htr[i], args.aug, W)
            o = rng.integers(0, N - args.crop + 1, 3)
            sl = tuple(slice(a, a + args.crop) for a in o)
            xb.append(v[sl]); hb.append(h[sl])
        params, st, l = step(params, st, jnp.stack(xb), jnp.stack(hb))
        if it % 200 == 0:
            print(f"[{args.aug} s{args.seed}] it {it} loss {float(l):.4f} {time.time()-t0:.0f}s", flush=True)

    def preds(ys):
        out = []
        for i in range(0, len(ys), 8):
            out.append(np.asarray(predict(params, jnp.asarray(ys[i:i + 8]))))
        return np.concatenate(out)

    res = {"aug": args.aug, "seed": args.seed}
    pv = preds(yva)
    thr = best_threshold(pv, cva)
    res["thr"] = thr
    res["val"] = evaluate(pv, cva, thr)
    for k, (ys, cs) in tests.items():
        res[k] = evaluate(preds(ys), cs, thr)
    res["time"] = time.time() - t0
    print(json.dumps(res), flush=True)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, f"{args.aug}_s{args.seed}.json"), "w") as f:
        json.dump(res, f)


# ---------------------------------------------------------------- evaluation
def detect(p, floor=0.02):
    mx = maximum_filter(p, size=5, mode="wrap")
    idx = np.argwhere((p == mx) & (p > floor))
    return idx.astype(float), p[tuple(idx.T)]


def match(cands, scores, gt, dist=3.0):
    order = np.argsort(-scores)
    used = np.zeros(len(gt), bool)
    tp = np.zeros(len(order), bool)
    for j, o in enumerate(order):
        if len(gt) == 0:
            break
        d = np.linalg.norm(gt - cands[o], axis=1)
        d[used] = np.inf
        k = d.argmin()
        if d[k] <= dist:
            used[k] = True; tp[j] = True
    return scores[order], tp


def collect(P, C):
    s_all, tp_all, n_gt = [], [], 0
    for p, c in zip(P, C):
        cands, sc = detect(p)
        s, tp = match(cands, sc, np.asarray(c))
        s_all.append(s); tp_all.append(tp); n_gt += len(c)
    s, tp = np.concatenate(s_all), np.concatenate(tp_all)
    o = np.argsort(-s)
    return s[o], tp[o], n_gt


def fbeta_at(s, tp, n_gt, thr, beta=4.0):
    k = s >= thr
    TP = tp[k].sum(); FP = k.sum() - TP; FN = n_gt - TP
    b2 = beta**2
    return (1 + b2) * TP / max((1 + b2) * TP + b2 * FN + FP, 1e-9), TP / max(k.sum(), 1), TP / n_gt


def best_threshold(P, C):
    s, tp, n = collect(P, C)
    grid = np.unique(np.round(s, 3))
    best = max(grid, key=lambda t: fbeta_at(s, tp, n, t)[0])
    return float(best)


def evaluate(P, C, thr):
    s, tp, n = collect(P, C)
    ctp = np.cumsum(tp)
    prec, rec = ctp / np.arange(1, len(tp) + 1), ctp / n
    ap = float(np.sum(np.diff(np.concatenate([[0], rec])) * np.maximum.accumulate(prec[::-1])[::-1]))
    f, p, r = fbeta_at(s, tp, n, thr)
    return {"AP": round(ap, 4), "F4": round(float(f), 4), "P": round(float(p), 4), "R": round(float(r), 4)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--aug", default="flip")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--crop", type=int, default=24)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--width", type=int, default=6)
    ap.add_argument("--ntrain", type=int, default=16)
    ap.add_argument("--noise", type=float, default=0.12)
    ap.add_argument("--test_thetas", type=int, nargs="+", default=[60, 45, 35])
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "results"))
    run(ap.parse_args())
