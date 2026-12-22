"""Stage 4b (pre-registered 2026-12-14 20:50, after the interim baseline comparison): give RSD the same post-processing
choice the strong baselines had. For each saved model (RSD on 10426 = cross, RSD-boost on 10003 = cross2f; seeds 0-9;
the Table 1 models, no training), choose post in {peak, cc} by source-dev AP (plain), exactly as strong.py does, then
evaluate once on the target with strong.evaluate. Writes results/strong/<shift>/<arm>_selpost_seed<s>.json and
results/diag/<shift>/<arm>_selpost_seed<s>.npz.  Usage: python rsd_selpost.py"""
import json, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rsd_real as M
import strong as S

JOBS = [("cross", "rsd", s) for s in range(10)] + [("cross2f", "rsd_boost", s) for s in range(10)]
if __name__ == "__main__":
    torch.set_num_threads(2)
    sdev = M.load_tomos(M.src_keys("source_dev"))
    logf = os.path.join(M.LOGS, "strong", "rsd_selpost.log")
    for shift, arm, s in JOBS:
        rf = os.path.join(S.OUT_RES, shift, f"{arm}_selpost_seed{s}.json")
        if os.path.exists(rf):
            continue
        t0 = time.time()
        M.set_arch("base")
        model = M.UNet3D().to(M.DEV)
        model.load_state_dict(torch.load(os.path.join(M.RUNS, shift, arm, f"seed{s}", "model.pt"),
                                         map_location=M.DEV, weights_only=False)["model"])
        model.eval()
        with torch.no_grad():
            ap = S.srcdev_ap(model, sdev, ["peak", "cc"])
        post = max(ap, key=ap.get)                       # ties keep "cc" only if strictly better (dict order: peak, cc)
        if ap["cc"] <= ap["peak"]:
            post = "peak"
        with torch.no_grad():
            res, diag = S.evaluate(model, post, shift)
        res.update(post=post, srcdev_AP_select=ap, arm=arm, eval_h=(time.time() - t0) / 3600)
        dd = os.path.join(S.OUT_DIAG, shift); os.makedirs(dd, exist_ok=True)
        tmp = os.path.join(dd, f"{arm}_selpost_seed{s}.tmp.npz"); np.savez_compressed(tmp, **diag)
        os.replace(tmp, os.path.join(dd, f"{arm}_selpost_seed{s}.npz"))
        os.makedirs(os.path.dirname(rf), exist_ok=True); M.atomic_json(res, rf)
        M.log(f"[{arm} s{s} {shift}] source-dev AP {ap} -> {post}", logf)
        del model; torch.cuda.empty_cache()
    M.log("selpost done", logf)
