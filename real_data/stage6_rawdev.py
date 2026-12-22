"""Stage 6: dev AP of the five source models with and without the spectral-shape filter (promised in DECISIONS; dev only)."""
import json, os, torch
import rsd_real as M
out = {}
for sh in ("cross3", "cross3f", "cross4", "cross4f"):
    _, dev, _, prefix = M.shift_sets(sh); out[sh] = {"plain": [], "tta": []}
    for s in range(5):
        m = M.UNet3D().to(M.DEV); m.load_state_dict(torch.load(f"{M.RUNS}/pre/seed{s}/model.pt", map_location=M.DEV, weights_only=False)["model"]); m.eval()
        r = M.eval_sets(m, {"dev": (M.LazyTomos(dev, prefix), None)})
        for k in out[sh]: out[sh][k].append(float(r[k]["dev"]["AP"]))
    print(sh, out[sh], flush=True)
p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "stage6"); os.makedirs(p, exist_ok=True)
json.dump(out, open(os.path.join(p, "rawdev.json"), "w"), indent=1)
