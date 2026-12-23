"""RSD pilot on synthetic tomograms.
Per seed: pretrain on labeled source (+-60 deg) with realizable augmentation (Klein four-group + tilt-axis rotation),
then fine-tune three arms from the same checkpoint for the same number of steps, differing only in the unlabeled term
computed on unlabeled target tomograms (+-35 deg):
  src  : no unlabeled term (supervised training continues)
  mt   : Mean Teacher with standard views (random 90-degree cube rotations, white noise on the student)
  rsd  : realizable self-distillation (teacher on original crop averaged over Klein four-group,
         student on exact degradation: narrower tilt range + extra noise inside the measured support,
         followed by a random Klein four-group element)
Usage: python rsd_pilot.py SEED [PRETRAIN_STEPS] [FINETUNE_STEPS]
"""
import os, sys, json, time
import numpy as np
from scipy.ndimage import rotate
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pilot as P
import jax, jax.numpy as jnp, optax
from jax import lax

seed = int(sys.argv[1])
PRE = int(sys.argv[2]) if len(sys.argv) > 2 else 600
FT = int(sys.argv[3]) if len(sys.argv) > 3 else 300
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results_rsd" if PRE >= 100 else "results_rsd_smoke")
os.makedirs(OUT, exist_ok=True)
N, CROP, NOISE, W_ = P.N, 24, 0.12, 6

ytr, ctr = P.build("train", 16, 1, 60, NOISE)
yva, cva = P.build("val", 24, 2, 60, NOISE)
tests = {f"t{t}": P.build(f"test_t{t}", 32, 100 + t, t, NOISE) for t in (60, 45, 35)}
yu, _ = P.build("unlab_t35", 16, 7, 35, NOISE)          # labels never used
htr = np.stack([P.heatmap(c) for c in ctr])

# ------------------------------------------------------------------ model
def conv_init(key, cin, cout, k=3):
    return {"w": jax.random.normal(key, (k, k, k, cin, cout)) * np.sqrt(2.0 / (cin * k**3)), "b": jnp.zeros(cout)}

spec = [("e1a", 1, W_), ("e1b", W_, W_), ("e2a", W_, 2 * W_), ("e2b", 2 * W_, 2 * W_), ("ba", 2 * W_, 4 * W_),
        ("bb", 4 * W_, 4 * W_), ("u2a", 6 * W_, 2 * W_), ("u2b", 2 * W_, 2 * W_), ("u1a", 3 * W_, W_), ("u1b", W_, W_)]
keys = jax.random.split(jax.random.PRNGKey(seed), len(spec) + 1)
params0 = {n: conv_init(k, a, b) for (n, a, b), k in zip(spec, keys)}
params0["out"] = conv_init(keys[-1], W_, 1, 1)

def conv(p, x):
    return lax.conv_general_dilated(x, p["w"], (1, 1, 1), "SAME", dimension_numbers=("NDHWC", "DHWIO", "NDHWC")) + p["b"]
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

def wbce(logit, h, pw=20.0):
    return (pw * h * jax.nn.softplus(-logit) + (1 - h) * jax.nn.softplus(logit)).mean()

opt = optax.adam(2e-3)

@jax.jit
def step_sup(p, s, x, h):
    l, g = jax.value_and_grad(lambda q: wbce(net(q, x[..., None]), h))(p)
    u, s = opt.update(g, s, p)
    return optax.apply_updates(p, u), s, l

@jax.jit
def step_u(p, s, x, h, xu, qu, lam):
    f = lambda q: wbce(net(q, x[..., None]), h) + lam * wbce(net(q, xu[..., None]), qu, 1.0)
    l, g = jax.value_and_grad(f)(p)
    u, s = opt.update(g, s, p)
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

def sup_batch(rng, bs=2):
    xs, hs = [], []
    for i in rng.integers(len(ytr), size=bs):
        k = rng.integers(4)
        v, h = klein(ytr[i], k), klein(htr[i], k)
        phi = rng.uniform(-20, 20)
        v = rotate(v, phi, axes=(0, 2), reshape=False, order=1, mode="wrap")
        h = rotate(h, phi, axes=(0, 2), reshape=False, order=1, mode="wrap")
        sl = crop_slices(rng)
        xs.append(std(v)[sl]); hs.append(h.astype(np.float32)[sl])
    return jnp.stack(xs), jnp.stack(hs)

def rsd_pair(rng, pe, p_id=0.0):
    u = yu[rng.integers(len(yu))]
    th, sig = rng.uniform(25, 35), rng.uniform(0, 0.5)
    if rng.random() < p_id:
        th, sig = 35.0, 0.0                               # identity degradation (a' = a)
    F = np.fft.fftn(u) + np.fft.fftn(rng.normal(0, sig, u.shape))
    d = std(np.real(np.fft.ifftn(F * P.wedge(th))))      # exact degradation (Lemma 3.4)
    sl = crop_slices(rng)
    uc = np.ascontiguousarray(u[sl])
    views = jnp.stack([np.ascontiguousarray(klein(uc, k)) for k in range(4)])
    pr = np.asarray(predict(pe, views))
    q = np.mean([klein(pr[k], k) for k in range(4)], 0)  # Klein-averaged teacher on the original
    g = rng.integers(4)
    return np.ascontiguousarray(klein(d[sl], g)), np.ascontiguousarray(klein(q, g)).astype(np.float32)

def mt_pair(rng, pe):
    u = yu[rng.integers(len(yu))]
    sl = crop_slices(rng)
    uc = u[sl]
    g1, g2 = cube_op(rng), cube_op(rng)
    q = cube_inv(np.asarray(predict(pe, jnp.asarray(np.ascontiguousarray(cube_apply(uc, g1)))[None]))[0], g1)
    xs = std(uc + rng.normal(0, rng.uniform(0, 0.5), uc.shape))
    return np.ascontiguousarray(cube_apply(xs, g2)), np.ascontiguousarray(cube_apply(q, g2)).astype(np.float32)

def evaluate(p):
    def preds(ys):
        return np.concatenate([np.asarray(predict(p, jnp.asarray(ys[i:i + 8]))) for i in range(0, len(ys), 8)])
    thr = P.best_threshold(preds(yva), cva)
    return {k: P.evaluate(preds(ys), cs, thr) for k, (ys, cs) in tests.items()}

# ------------------------------------------------------------------ run
rng = np.random.default_rng(seed)
p, s = params0, opt.init(params0)
t0 = time.time()
for it in range(PRE):
    x, h = sup_batch(rng)
    p, s, l = step_sup(p, s, x, h)
    if it % 200 == 0:
        print(f"[s{seed}] pre {it} loss {float(l):.3f} {time.time()-t0:.0f}s", flush=True)
pre = p
res = {"pre": evaluate(pre)}
print(f"[s{seed}] pre done {json.dumps(res['pre'])}", flush=True)

ARMS = os.environ.get("ARMS", "src,mt,rsd,rsd_mix").split(",")
fpath = os.path.join(OUT, f"seed{seed}.json")
if os.path.exists(fpath):
    old = json.load(open(fpath)); old.update(res); res = old
for arm in ARMS:
    arng = np.random.default_rng(1000 + seed)              # identical source batches across arms
    urng = np.random.default_rng(2000 + seed)
    p, s, pe = pre, opt.init(pre), pre
    t1 = time.time()
    for it in range(FT):
        x, h = sup_batch(arng)
        if arm == "src":
            p, s, l = step_sup(p, s, x, h)
        else:
            xu, qu = mt_pair(urng, pe) if arm == "mt" else rsd_pair(urng, pe, 0.5 if arm == "rsd_mix" else 0.0)
            p, s, l = step_u(p, s, x, h, jnp.asarray(xu)[None], jnp.asarray(qu)[None], min(1.0, it / 100))
            pe = ema(pe, p)
    res[arm] = evaluate(p)
    print(f"[s{seed}] {arm} done {time.time()-t1:.0f}s {json.dumps(res[arm])}", flush=True)
    json.dump(res, open(fpath, "w"))
print("SEED_DONE", seed, flush=True)
