from paths import RSD_ROOT, RSD_SCRATCH
import os, sys, time, glob, json
sys.path.insert(0, f"{RSD_ROOT}/real_data")
import numpy as np, torch
import rsd_real as M, rsd_torch as T, rsd_ops_ref as R
# detect port check
rng = np.random.default_rng(1)
from scipy.ndimage import gaussian_filter
p = gaussian_filter(rng.random((40, 50, 60)), 2).astype(np.float32); p = (p - p.min()) / (p.max() - p.min())
c1, s1 = R.detect(p, 4); c2, s2 = T.detect(torch.tensor(p).cuda(), 4)
print("detect ref", len(c1), "port", len(c2), "same", np.array_equal(c1, c2.cpu().numpy()), np.allclose(s1, s2.cpu().numpy()))
# degrade_batch vs single degrade (deterministic part)
v = torch.randn(2, 96, 96, 96, device="cuda")
a = T.degrade_batch(v, torch.tensor([-30., -40.], device="cuda"), torch.tensor([30., 35.], device="cuda"), torch.zeros(2, device="cuda"), torch.Generator(device="cuda"))
b = T.degrade(v[1], -40, 35, 0.0)
print("degrade_batch vs degrade", float((a[1] - b).abs().max()))
avail = sorted(os.path.basename(f)[:-5] for f in glob.glob(f"{RSD_SCRATCH}/data/vol/1044*.json"))
print("avail", avail)
M.src_keys = lambda which: avail[:3] if which == "source_train" else avail[3:4]
M.shift_sets = lambda shift: (avail[4:6], avail[3:4], avail[4:5], "")
os.makedirs(f"{RSD_SCRATCH}/smoke", exist_ok=True)
for f in glob.glob(f"{RSD_SCRATCH}/smoke/*/ckpt.pt"): os.remove(f)
t0 = time.time()
model, hist = M.pretrain(0, 200, f"{RSD_SCRATCH}/smoke/pre", None)
print("pretrain 200 steps", time.time() - t0, "s; mem", torch.cuda.max_memory_allocated() / 1e9)
for arm in ["sup", "mt", "rsd", "rsd_boost", "rsd_noU"]:
    M.manifest = lambda: dict(shifts={"x": dict(src_tgt_range=[-45, 45], s_tgt=0.3)}, tomograms={})
    torch.cuda.reset_peak_memory_stats(); t0 = time.time()
    m, n, dt = M.finetune("x", arm, 0, f"{RSD_SCRATCH}/smoke/pre/ckpt.pt", 100, f"{RSD_SCRATCH}/smoke/{arm}", None)
    print(arm, f"{n/dt:.2f} it/s", "mem", torch.cuda.max_memory_allocated() / 1e9)
t0 = time.time()
r = M.eval_model(m, "x")
print("eval", time.time() - t0, json.dumps(r)[:400])
