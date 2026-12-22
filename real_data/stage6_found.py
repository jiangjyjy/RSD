"""Stage 6, descriptive: share of annotated ribosomes with one of the top-|gt| detections of the source model within 10 voxels
(V-averaged), the quantity reported for 10426 and 10003 in results/ext. Usage: python stage6_found.py SHIFT"""
import json, os, sys, numpy as np, torch
from scipy.spatial import cKDTree
import rsd_real as M
sh = sys.argv[1]; _, _, test, prefix = M.shift_sets(sh); out = []
for s in range(5):
    m = M.UNet3D().to(M.DEV); m.load_state_dict(torch.load(f"{M.RUNS}/pre/seed{s}/model.pt", map_location=M.DEV, weights_only=False)["model"]); m.eval()
    f = n = 0
    for t in M.LazyTomos(test, prefix):
        c, p = M.T.detect(M.predict_volume(m, t, True), M.NMS); c = c.cpu().numpy(); p = p.cpu().numpy(); g = t.points
        if len(c):
            top = c[np.argsort(-p)[:len(g)]]; d, _ = cKDTree(top).query(g); f += int((d < 10).sum())
        n += len(g)
    out.append(f / n); print(sh, s, round(f / n, 3), flush=True)
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "stage6", f"found_{sh}.json"), "w"))
