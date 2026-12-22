"""Stage 5 (DECISIONS.md 2026-12-15): perturbation strength of each arm's unlabeled view, without labels.
For each seed's source model used as both teacher and student, the mean voxel-wise Bernoulli KL(q || f(view)) between
the teacher target q and the student prediction on the student view, over N crops of the unlabeled target tomograms.
Usage: python strength.py [N]   -> results/stage5/strength.json"""
import json, os, sys
import numpy as np
import torch
import rsd_real as M
from rsd_real import T

N = int(sys.argv[1]) if len(sys.argv) > 1 else 64
ARMS = ["mt", "mt_strong", "rsd", "rsd_strong", "rsd_cube", "rsd_cube_strong", "rsd_remask", "rsd_pid0"]
SHIFTS = {"cross": "10426", "cross2f": "10003"}
OUT = os.path.join(M.RESULTS, "stage5", "strength.json")
os.makedirs(os.path.dirname(OUT), exist_ok=True)
res = json.load(open(OUT)) if os.path.exists(OUT) else {}


def kl(q, p, eps=1e-6):
    q = q.clamp(eps, 1 - eps); p = p.clamp(eps, 1 - eps)
    return (q * (q / p).log() + (1 - q) * ((1 - q) / (1 - p)).log()).mean().item()


M.set_arch("base")
for shift in SHIFTS:
    unl_keys, _, _, prefix = M.shift_sets(shift)
    unl = M.load_tomos(unl_keys, labels=False, prefix=prefix)
    for seed in range(10):
        model = M.UNet3D().to(M.DEV)
        model.load_state_dict(torch.load(os.path.join(M.RUNS, "pre", f"seed{seed}", "model.pt"), map_location=M.DEV,
                                         weights_only=False)["model"])
        model.eval()
        for arm in ARMS:
            key = f"{shift}|{arm}|{seed}"
            if key in res:
                continue
            cfg = M.ARM_CFG[arm]
            smp = M.Sampler([], unl, 7000 + seed, "ft")        # fixed crops: same rng for every arm of a seed
            vals = []
            with torch.no_grad():
                for _ in range(N):
                    tomo, u96 = smp.unlabeled()
                    if cfg["unl"] == "mt":
                        xs, q = M.teacher_mt(model, M.center64(u96), smp.rng_unl, cfg.get("mt_p_id"),
                                             cfg.get("mt_sd_max", 0.5))
                    else:
                        xs, q = M.teacher_rsd(model, tomo, u96, smp.rng_unl, smp.gen, cfg["p_id"], cfg["sd_max"],
                                              cfg.get("direction", "fwd"), cfg.get("avg", True), cfg.get("geo", "klein"))
                    p = torch.sigmoid(M.fwd(model, xs[None].contiguous()))[0]
                    vals.append(kl(q.float(), p.float()))
            res[key] = float(np.mean(vals))
            M.atomic_json(res, OUT)
        print(shift, seed, {a: round(res[f"{shift}|{a}|{seed}"], 5) for a in ARMS}, flush=True)
        del model; torch.cuda.empty_cache()
    del unl
summ = {}
for shift in SHIFTS:
    for arm in ARMS:
        v = [res[f"{shift}|{arm}|{s}"] for s in range(10)]
        summ[f"{shift}|{arm}"] = dict(mean=float(np.mean(v)), sd=float(np.std(v, ddof=1)))
res["summary"] = summ
M.atomic_json(res, OUT)
print(json.dumps(summ, indent=1))
