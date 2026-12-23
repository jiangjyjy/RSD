"""Full synthetic experiment suite for RSD (extends rsd_pilot.py).

Per (scenario, seed): a source model is pretrained on labeled +-60 deg volumes with realizable augmentation
(Klein four-group + tilt-axis rotation) and cached per seed. Every arm then fine-tunes from that same checkpoint
for FT steps on identical labeled batches; arms differ only in how they use 16 unlabeled target volumes.

Scenarios (target acquisition of the unlabeled data and of the target test set):
  t35  : symmetric tilt range +-35 deg
  asym : asymmetric range [-25, +45] deg (pre-tilted lamella)
  dose : +-60 deg, noise 0.35 instead of 0.12 (low dose)

Usage: python rsd_exp.py --scenario t35 --seed 0 --arms sup,mt,rsd
"""
import argparse, os, sys, json, time, pickle
import numpy as np
from scipy.ndimage import rotate

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pilot as P
import jax, jax.numpy as jnp, optax
from jax import lax

N, CROP, W_ = P.N, 24, 6
DATA = os.path.join(HERE, "data_exp")
OUT = os.path.join(HERE, "results_exp")

# ------------------------------------------------------------------ acquisition geometry
PSI = np.degrees(np.arctan2(P.KZ, P.KX))
PSI = (PSI + 90.0) % 180.0 - 90.0                          # polar angle of (kx, kz) mod pi, in [-90, 90)


def wedge_range(lo, hi):
    """Measured support of a single-axis series over [lo, hi] degrees (tilt axis y, beam z)."""
    m = (PSI >= lo - 1e-6) & (PSI <= hi + 1e-6)
    m[0, 0, 0] = True
    return m.astype(np.float32)


def make_volume(rng, rng_deg, noise, bfac=60.0):
    n_t, n_d = rng.integers(3, 6), rng.integers(3, 6)
    pts = []
    while len(pts) < n_t + n_d:
        p = rng.uniform(5, N - 5, 3)
        if all(np.linalg.norm(p - q) > 8 for q in pts):
            pts.append(p)
    pts = np.array(pts)
    blobs = []
    from scipy.spatial.transform import Rotation
    for i, p in enumerate(pts):
        shape = P.TARGET if i < n_t else P.DISTRACT
        R = Rotation.random(random_state=rng.integers(1 << 31)).as_matrix()
        blobs += list(p + shape @ R.T)
    x = P.blob_density(blobs)
    F = np.fft.fftn(x) * np.exp(-bfac * P.K2) + np.fft.fftn(rng.normal(0, noise, x.shape))
    y = np.real(np.fft.ifftn(F * wedge_range(*rng_deg))).astype(np.float32)
    return ((y - y.mean()) / (y.std() + 1e-8)).astype(np.float32), pts[:n_t]


def build(name, n, seed, rng_deg, noise):
    path = os.path.join(DATA, f"{name}.npz")
    if os.path.exists(path):
        z = np.load(path, allow_pickle=True)
        return z["y"], list(z["c"])
    rng = np.random.default_rng(seed)
    ys, cs = [], []
    for _ in range(n):
        y, c = make_volume(rng, rng_deg, noise)
        ys.append(y); cs.append(c)
    os.makedirs(DATA, exist_ok=True)
    c_arr = np.empty(n, dtype=object); c_arr[:] = cs
    np.savez(path, y=np.stack(ys), c=c_arr)
    return np.stack(ys), cs


ACQ = {  # name: (tilt range, noise)
    "src": ((-60, 60), 0.12),
    "t45": ((-45, 45), 0.12),
    "t35": ((-35, 35), 0.12),
    "asym": ((-25, 45), 0.12),
    "dose": ((-60, 60), 0.35),
}
TEST_SEED = {"src": 160, "t45": 145, "t35": 135, "asym": 170, "dose": 180}
UNL_SEED = {"t35": 7, "asym": 8, "dose": 9}
DEV_SEED = {"t35": 235, "asym": 270, "dose": 280}   # labeled target dev sets: used only for method decisions


def deg_sample(scen, rng):
    """Draw a less-informative acquisition a' <= a for the target of a scenario (Lemma 3.4)."""
    if scen == "t35":
        th = rng.uniform(25, 35); return (-th, th), rng.uniform(0, 0.5)
    if scen == "asym":
        return (-25 + rng.uniform(0, 10), 45 - rng.uniform(0, 10)), rng.uniform(0, 0.5)
    if scen == "dose":
        th = rng.uniform(50, 60); return (-th, th), rng.uniform(0, 0.5)
    raise ValueError(scen)


def src_deg_sample(scen, rng):
    """Degradations of the +-60 source used by RSD without U (supervised term over T(a) only)."""
    if scen == "t35":
        th = rng.uniform(25, 60); return (-th, th), rng.uniform(0, 0.5)
    if scen == "asym":
        return (rng.uniform(-60, -25), rng.uniform(45, 60)), rng.uniform(0, 0.5)
    if scen == "dose":
        th = rng.uniform(50, 60); return (-th, th), rng.uniform(0, 1.0)
    raise ValueError(scen)


def degrade(v, rng_deg, sig, rng):
    F = np.fft.fftn(v) + np.fft.fftn(rng.normal(0, sig, v.shape))
    return std(np.real(np.fft.ifftn(F * wedge_range(*rng_deg))))


# ------------------------------------------------------------------ model
def conv_init(key, cin, cout, k=3):
    return {"w": jax.random.normal(key, (k, k, k, cin, cout)) * np.sqrt(2.0 / (cin * k**3)), "b": jnp.zeros(cout)}


SPEC = [("e1a", 1, W_), ("e1b", W_, W_), ("e2a", W_, 2 * W_), ("e2b", 2 * W_, 2 * W_), ("ba", 2 * W_, 4 * W_),
        ("bb", 4 * W_, 4 * W_), ("u2a", 6 * W_, 2 * W_), ("u2b", 2 * W_, 2 * W_), ("u1a", 3 * W_, W_), ("u1b", W_, W_)]


def init_params(seed):
    keys = jax.random.split(jax.random.PRNGKey(seed), len(SPEC) + 1)
    p = {n: conv_init(k, a, b) for (n, a, b), k in zip(SPEC, keys)}
    p["out"] = conv_init(keys[-1], W_, 1, 1)
    return p


def conv(p, x):
    """3x3x3 'SAME' convolution as im2col + matmul; numerically equal to lax.conv_general_dilated (max diff ~6e-6)
    and about 2x faster on a single CPU core. 1x1x1 kernels reduce to a matmul."""
    k = p["w"]; ks, cin, cout = k.shape[0], k.shape[3], k.shape[4]
    if ks == 1:
        return x @ k.reshape(cin, cout) + p["b"]
    D, H, Wd = x.shape[1:4]
    xp = jnp.pad(x, ((0, 0), (1, 1), (1, 1), (1, 1), (0, 0)))
    col = jnp.concatenate([xp[:, a:a + D, b:b + H, c:c + Wd, :] for a in range(3) for b in range(3) for c in range(3)], -1)
    return col @ k.reshape(27 * cin, cout) + p["b"]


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


def wbce(logit, h, pw=20.0, mask=None):
    l = pw * h * jax.nn.softplus(-logit) + (1 - h) * jax.nn.softplus(logit)
    return (l * mask).mean() if mask is not None else l.mean()


def entropy(logit):
    pr = jax.nn.sigmoid(logit)
    return (pr * jax.nn.softplus(-logit) + (1 - pr) * jax.nn.softplus(logit)).mean()


opt = optax.adam(2e-3)
opt_tent = optax.adam(1e-4)


@jax.jit
def step_sup(p, s, x, h):
    l, g = jax.value_and_grad(lambda q: wbce(net(q, x[..., None]), h))(p)
    u, s = opt.update(g, s, p)
    return optax.apply_updates(p, u), s, l


@jax.jit
def step_u(p, s, x, h, xu, qu, mu, lam, pw_u):
    """Supervised (class-weighted) + lam * distillation (soft CE with positive weight pw_u, voxel mask mu)."""
    f = lambda q: wbce(net(q, x[..., None]), h) + lam * wbce(net(q, xu[..., None]), qu, pw_u, mu)
    l, g = jax.value_and_grad(f)(p)
    u, s = opt.update(g, s, p)
    return optax.apply_updates(p, u), s, l


@jax.jit
def step_ent(p, s, x, h, xu, lam):
    f = lambda q: wbce(net(q, x[..., None]), h) + lam * entropy(net(q, xu[..., None]))
    l, g = jax.value_and_grad(f)(p)
    u, s = opt.update(g, s, p)
    return optax.apply_updates(p, u), s, l


@jax.jit
def step_tent(p, s, xu):
    """Source-free TENT analogue: entropy minimisation on target, only bias parameters are updated."""
    l, g = jax.value_and_grad(lambda q: entropy(net(q, xu[..., None])))(p)
    g = {k: {"w": jnp.zeros_like(v["w"]), "b": v["b"]} for k, v in g.items()}
    u, s = opt_tent.update(g, s, p)
    return optax.apply_updates(p, u), s, l


predict = jax.jit(lambda p, x: jax.nn.sigmoid(net(p, x[..., None])))
ema = jax.jit(lambda e, p: jax.tree_util.tree_map(lambda a, b: 0.99 * a + 0.01 * b, e, p))

# ------------------------------------------------------------------ views
KLEIN = [(), (1, 2), (0, 2), (0, 1)]                      # identity and half-turns about x, y, z


def klein(v, k):
    for ax in KLEIN[k]:
        v = np.flip(v, ax)
    return v


def cube_op(rng):
    return rng.permutation(3), rng.random(3) < 0.5


def cube_apply(v, op):
    perm, fl = op
    v = np.transpose(v, perm)
    for ax in range(3):
        if fl[ax]:
            v = np.flip(v, ax)
    return v


def cube_inv(v, op):
    perm, fl = op
    for ax in range(3):
        if fl[ax]:
            v = np.flip(v, ax)
    return np.transpose(v, np.argsort(perm))


def std(v):
    return ((v - v.mean()) / (v.std() + 1e-8)).astype(np.float32)


def crop_slices(rng):
    o = rng.integers(0, N - CROP + 1, 3)
    return tuple(slice(a, a + CROP) for a in o)


def C(v):
    return np.ascontiguousarray(v).astype(np.float32)


def teacher_avg(pe, uc):
    views = jnp.stack([C(klein(uc, k)) for k in range(4)])
    pr = np.asarray(predict(pe, views))
    return np.mean([klein(pr[k], k) for k in range(4)], 0)


def teacher_single(pe, uc):
    return np.asarray(predict(pe, jnp.asarray(C(uc))[None]))[0]


class Exp:
    def __init__(self, scen):
        self.scen = scen
        self.ytr, ctr = build("train", 16, 1, *ACQ["src"])
        self.htr = np.stack([P.heatmap(c) for c in ctr])
        self.yva, self.cva = build("val", 24, 2, *ACQ["src"])
        self.tests = {k: build(f"test_{k}", 64, TEST_SEED[k], *ACQ[k]) for k in ACQ}
        self.yu, _ = build(f"unlab_{scen}", 16, UNL_SEED[scen], *ACQ[scen])   # labels never used
        self.tgt_wedge = wedge_range(*ACQ[scen][0])
        self.dev = build(f"dev_{scen}", 32, DEV_SEED[scen], *ACQ[scen])

    # supervised batch: realizable views of labeled source (Klein + tilt-axis rotation); optional degradation
    def sup_batch(self, rng, bs=2, src_deg_pid=None):
        xs, hs = [], []
        for i in rng.integers(len(self.ytr), size=bs):
            k = rng.integers(4)
            v, h = klein(self.ytr[i], k), klein(self.htr[i], k)
            phi = rng.uniform(-20, 20)
            v = rotate(v, phi, axes=(0, 2), reshape=False, order=1, mode="wrap")
            h = rotate(h, phi, axes=(0, 2), reshape=False, order=1, mode="wrap")
            v = std(v)
            if src_deg_pid is not None:
                drng = np.random.default_rng(rng.integers(1 << 31))
                if drng.random() >= src_deg_pid:
                    rd, sg = src_deg_sample(self.scen, drng)
                    v = degrade(v, rd, sg, drng)
            sl = crop_slices(rng)
            xs.append(v[sl]); hs.append(h.astype(np.float32)[sl])
        return jnp.stack(xs), jnp.stack(hs)

    def tview(self, u, rng, p_id):
        """Exact degradation T = D_{a->a'} with identity drawn w.p. p_id."""
        rd, sg = deg_sample(self.scen, rng)
        if rng.random() < p_id:
            return u
        return degrade(u, rd, sg, rng)

    # ---------------------------------------------------------- unlabeled pairs
    def pair(self, arm, rng, pe, p):
        u = self.yu[rng.integers(len(self.yu))]
        sl = crop_slices(rng)
        ones = np.ones((CROP,) * 3, np.float32)
        if arm == "mt":                                    # Mean Teacher, standard views
            uc = u[sl]
            g1, g2 = cube_op(rng), cube_op(rng)
            q = cube_inv(teacher_single(pe, cube_apply(uc, g1)), g1)
            xs = std(uc + rng.normal(0, rng.uniform(0, 0.5), uc.shape))
            return C(cube_apply(xs, g2)), C(cube_apply(q, g2)), ones, 1.0
        if arm == "fixmatch":                              # weak Klein view -> hard confident labels; strong student
            uc = u[sl]
            k = rng.integers(4)
            q = klein(teacher_single(p, klein(uc, k)), k)
            hard = (q > 0.5).astype(np.float32)
            mask = (np.maximum(q, 1 - q) >= 0.95).astype(np.float32)
            g = cube_op(rng)
            xs = uc + rng.normal(0, rng.uniform(0, 0.5), uc.shape)
            o = rng.integers(0, CROP - 8, 3)
            xs = xs.copy(); xs[o[0]:o[0] + 8, o[1]:o[1] + 8, o[2]:o[2] + 8] = 0.0
            xs = std(xs)
            return C(cube_apply(xs, g)), C(cube_apply(hard, g)), C(cube_apply(mask, g)), 1.0
        # ---- RSD family
        cfg = dict(p_id=0.5, geo="klein", direction="fwd", avg=True, pw=1.0)
        if arm.startswith("rsd_pid"):
            cfg["p_id"] = float(arm.split("+")[0][len("rsd_pid"):]) / 100.0
        cfg.update({"rsd_cube": dict(geo="cube"), "rsd_remask": dict(geo="remask"),
                    "rsd_rev": dict(direction="rev"), "rsd_sym": dict(direction="sym"),
                    "rsd_noavg": dict(avg=False), "rsd_wce": dict(pw=20.0)}.get(arm, {}))
        # method-development candidates (selected on the labeled dev set only)
        for tag in arm.split("+")[1:]:
            cfg[tag] = True
        tf = teacher_avg if cfg["avg"] else teacher_single
        if cfg["direction"] == "fwd":
            tin, sin = u, self.tview(u, rng, cfg["p_id"])
        elif cfg["direction"] == "rev":
            tin, sin = self.tview(u, rng, cfg["p_id"]), u
        else:
            tin, sin = self.tview(u, rng, cfg["p_id"]), self.tview(u, rng, cfg["p_id"])
        if cfg.get("phi"):                                 # tilt-axis rotation R_phi applied to both branches
            phi = rng.uniform(-20, 20)
            tin = std(rotate(tin, phi, axes=(0, 2), reshape=False, order=1, mode="wrap"))
            sin = std(rotate(sin, phi, axes=(0, 2), reshape=False, order=1, mode="wrap"))
        q = tf(pe, C(tin[sl]))
        xs = sin[sl]
        mu = ones
        if cfg.get("conf"):                                # confidence weight |2q-1|, independent of the student
            mu = np.abs(2 * q - 1).astype(np.float32)
        if cfg["geo"] == "klein":
            g = rng.integers(4)
            return C(klein(xs, g)), C(klein(q, g)), C(klein(mu, g)), cfg["pw"]
        op = cube_op(rng)
        if cfg["geo"] == "cube":
            return C(cube_apply(xs, op)), C(cube_apply(q, op)), ones, cfg["pw"]
        # remask: rotate the full volume, re-impose the target support, then crop
        sv = cube_apply(sin, op)
        sv = std(np.real(np.fft.ifftn(np.fft.fftn(sv) * self.tgt_wedge)))
        qf = np.zeros((N, N, N), np.float32); qf[sl] = q
        cnt = np.zeros((N, N, N), np.float32); cnt[sl] = 1
        qf, cnt = cube_apply(qf, op), cube_apply(cnt, op)
        idx = np.argwhere(cnt > 0); lo = idx.min(0)
        sl2 = tuple(slice(a, a + CROP) for a in lo)
        return C(sv[sl2]), C(qf[sl2]), ones, cfg["pw"]

    # ---------------------------------------------------------- evaluation
    def preds(self, p, ys, tta):
        out = []
        for i in range(0, len(ys), 8):
            b = ys[i:i + 8]
            if not tta:
                out.append(np.asarray(predict(p, jnp.asarray(b))))
            else:
                acc = 0
                for k in range(4):
                    pk = np.asarray(predict(p, jnp.asarray(C(np.stack([klein(v, k) for v in b])))))
                    acc = acc + np.stack([klein(v, k) for v in pk])
                out.append(acc / 4)
        return np.concatenate(out)

    def evaluate(self, p):
        """Plain predictions: AP/F4 on the scenario target (64 volumes), source +-60 (32) and, for t35, +-45 (32);
        F4 threshold chosen on the +-60 validation set. Klein-averaged (TTA) predictions: AP on the target."""
        keys = {"src": 32, self.scen: 64}
        if self.scen == "t35":
            keys["t45"] = 32
        thr = P.best_threshold(self.preds(p, self.yva, False), self.cva)
        plain = {}
        for k, n in keys.items():
            ys, cs = self.tests[k]
            plain[k] = P.evaluate(self.preds(p, ys[:n], False), cs[:n], thr)
        plain["dev"] = P.evaluate(self.preds(p, self.dev[0], False), self.dev[1], thr)
        ys, cs = self.tests[self.scen]
        tta = {self.scen: P.evaluate(self.preds(p, ys, True), cs, thr),
               "dev": P.evaluate(self.preds(p, self.dev[0], True), self.dev[1], thr)}
        return {"plain": plain, "tta": tta}


def pretrain(E, seed, steps):
    path = os.path.join(OUT, "pre", f"seed{seed}_{steps}.pkl")
    if os.path.exists(path):
        return pickle.load(open(path, "rb"))
    rng = np.random.default_rng(seed)
    p = init_params(seed); s = opt.init(p)
    t0 = time.time()
    for it in range(steps):
        x, h = E.sup_batch(rng)
        p, s, l = step_sup(p, s, x, h)
        if it % 200 == 0:
            print(f"[pre s{seed}] {it} loss {float(l):.3f} {time.time()-t0:.0f}s", flush=True)
    p = jax.tree_util.tree_map(np.asarray, p)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pickle.dump(p, open(path, "wb"))
    return p


def run_arm(E, arm, pre, seed, FT):
    arng = np.random.default_rng(1000 + seed)              # identical source batches across arms
    urng = np.random.default_rng(2000 + seed)
    p, pe = pre, pre
    s = opt_tent.init(pre) if arm == "tent" else opt.init(pre)
    for it in range(FT):
        lam = min(1.0, it / 100) * (3.0 if "+lam3" in arm else 1.0)
        if arm == "tent":
            u = E.yu[urng.integers(len(E.yu))]
            xu = jnp.stack([C(klein(u[crop_slices(urng)], urng.integers(4))) for _ in range(2)])
            p, s, l = step_tent(p, s, xu)
            continue
        x, h = E.sup_batch(arng, src_deg_pid=0.5 if (arm == "rsd_noU" or "+srcdeg" in arm) else None)
        if arm in ("sup", "rsd_noU"):
            p, s, l = step_sup(p, s, x, h)
        elif arm == "entmin":
            u = E.yu[urng.integers(len(E.yu))]
            xu = C(klein(u[crop_slices(urng)], urng.integers(4)))
            p, s, l = step_ent(p, s, x, h, jnp.asarray(xu)[None], lam)
        else:
            xu, qu, mu, pw = E.pair(arm, urng, pe, p)
            p, s, l = step_u(p, s, x, h, jnp.asarray(xu)[None], jnp.asarray(qu)[None], jnp.asarray(mu)[None],
                             lam, pw)
            pe = ema(pe, p)
        if not np.isfinite(float(l)):
            print(f"[{arm}] non-finite loss at {it}", flush=True); break
    return p


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="t35")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--arms", default="pre,sup,mt,fixmatch,entmin,tent,rsd_pid50")
    ap.add_argument("--pre_steps", type=int, default=600)
    ap.add_argument("--ft_steps", type=int, default=300)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    E = Exp(a.scenario)
    pre = pretrain(E, a.seed, a.pre_steps)
    odir = os.path.join(OUT, a.scenario + a.tag); os.makedirs(odir, exist_ok=True)
    fpath = os.path.join(odir, f"seed{a.seed}.json")
    res = json.load(open(fpath)) if os.path.exists(fpath) else {}
    for arm in a.arms.split(","):
        if arm in res:
            continue
        t1 = time.time()
        p = pre if arm == "pre" else run_arm(E, arm, pre, a.seed, a.ft_steps)
        res[arm] = E.evaluate(p); res[arm]["time"] = round(time.time() - t1, 1)
        print(f"[{a.scenario} s{a.seed}] {arm} {res[arm]['time']}s tgt AP plain "
              f"{res[arm]['plain'][a.scenario]['AP']} tta {res[arm]['tta'][a.scenario]['AP']} | dev plain "
              f"{res[arm]['plain']['dev']['AP']} tta {res[arm]['tta']['dev']['AP']}", flush=True)
        json.dump(res, open(fpath, "w"))
    print("DONE", a.scenario, a.seed, flush=True)
