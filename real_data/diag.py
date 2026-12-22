"""Diagnostics (extension study, no training): raw detections of saved models on the target test tomograms, so that
per-tomogram AP, AP at several matching radii and precision-recall curves can be computed on the CPU, and the final
EMA teacher of mt / rsd / rsd_boost can be scored (H4: plain vs V-averaged teacher).
Writes results/diag/<shift>/<who>_seed<s>.npz with, per test tomogram and mode (plain, tta): candidates and scores.
Usage: python diag.py loop   (keeps scanning for finished runs until the queue is empty)"""
import glob, json, os, sys, time
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rsd_real as M
import rsd_torch as T

OUT = os.path.join(M.RESULTS, "diag")
SHIFTS = {"cross": ["pre", "sup", "mt", "rsd", "rsd_boost", "rsd_noU", "fixmatch", "entmin", "tent",
                   "rsd_cube", "rsd_remask", "rsd_rev", "rsd_sym", "rsd_noavg", "rsd_pid0", "rsd_pid100"],
          "cross2": ["pre", "sup", "mt", "rsd", "rsd_boost", "rsd_noU", "fixmatch", "entmin", "tent"],
          "cross2f": ["pre", "sup", "mt", "rsd", "rsd_boost", "rsd_noU", "fixmatch", "entmin", "tent",
                     "rsd_cube", "rsd_remask", "rsd_rev", "rsd_sym", "rsd_noavg", "rsd_pid0", "rsd_pid100"],
          "cross_wide": ["pre", "sup", "mt", "rsd", "rsd_boost", "rsd_noU", "fixmatch", "entmin", "tent", "rsd_sym", "rsd_cube"]}
TEACHER = ["mt", "rsd", "rsd_boost", "rsd_noavg"]
SEEDMAP = os.path.join(M.RUNS, "seedmap.json")


def todo():
    sm = json.load(open(SEEDMAP))
    out = []
    for shift, arms in SHIFTS.items():
        wide = shift.endswith("_wide")
        seeds = sorted({v for k, v in sm.items() if not k.startswith("excluded") and k.startswith("w") == wide})
        pre = "pre_wide" if wide else "pre"
        for s in seeds:
            for arm in arms:
                mp = os.path.join(M.RUNS, pre, f"seed{s}", "model.pt") if arm == "pre" else \
                    os.path.join(M.RUNS, shift, arm, f"seed{s}", "model.pt")
                if os.path.exists(mp):
                    out.append((shift, arm, s, mp, "model"))
                if arm in TEACHER:
                    cp = os.path.join(M.RUNS, shift, arm, f"seed{s}", "ckpt.pt")
                    if os.path.exists(mp) and os.path.exists(cp):
                        out.append((shift, arm + "@teacher", s, cp, "teacher"))
    return [t for t in out if not os.path.exists(os.path.join(OUT, t[0], f"{t[1]}_seed{t[2]}.npz"))]


def run_one(shift, who, s, path, key):
    M.set_arch("wide" if shift.endswith("_wide") else "base")
    model = M.UNet3D().to(M.DEV)
    model.load_state_dict(torch.load(path, map_location=M.DEV, weights_only=False)[key])
    model.eval()
    _, _, test_keys, prefix = M.shift_sets(shift)
    tomos = M.load_tomos(test_keys, prefix=prefix)
    rec = {}
    for t in tomos:
        for mode in ("plain", "tta"):
            prob = M.predict_volume(model, t, mode == "tta")
            c, sc = T.detect(prob, M.NMS)
            rec[f"{t.key}|{mode}|cand"] = c.cpu().numpy().astype(np.float32)
            rec[f"{t.key}|{mode}|score"] = sc.cpu().numpy().astype(np.float32)
        rec[f"{t.key}|gt"] = t.points.astype(np.float32)
    os.makedirs(os.path.join(OUT, shift), exist_ok=True)
    tmp = os.path.join(OUT, shift, f"{who}_seed{s}.tmp.npz")
    np.savez_compressed(tmp, **rec)
    os.replace(tmp, os.path.join(OUT, shift, f"{who}_seed{s}.npz"))
    del tomos, model
    torch.cuda.empty_cache()


if __name__ == "__main__":
    torch.set_num_threads(2)
    while True:
        t = todo()
        for job in t:
            while torch.cuda.mem_get_info()[0] < 7e9:      # leave the GPU to the training workers when memory is tight
                time.sleep(30)
            t0 = time.time()
            try:
                run_one(*job)
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache(); print(time.strftime("%H:%M:%S"), job[:3], "OOM, retry later", flush=True)
                time.sleep(60); continue
            print(time.strftime("%H:%M:%S"), job[:3], f"{time.time() - t0:.0f}s", flush=True)
        if not t:
            q = glob.glob(os.path.join(M.ROOT, "jobs", "pending", "*.json")) + glob.glob(os.path.join(M.ROOT, "jobs", "running", "*.json"))
            if not q:
                print("queue empty and nothing left: done", flush=True); break
            time.sleep(120)
