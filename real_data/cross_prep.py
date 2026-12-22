"""Wait for the 10426 tomograms; check geometry (tilt axis y, plateau ~ deposited +-50) on 3 annotated runs, save
plots; if the check passes, write the cross part of data/manifest.json so the workers can start the cross jobs.
If it fails, write logs/CROSS_GEOMETRY_FAILED and stop (handled by hand)."""
from paths import RSD_ROOT, RSD_SCRATCH
import json, os, subprocess, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import geometry as G
D = f"{RSD_ROOT}/data"; VOL = f"{RSD_SCRATCH}/data/vol"; LOGS = f"{RSD_ROOT}/logs"
sel = json.load(open(f"{D}/selected.json")); sp = json.load(open(f"{D}/splits.json"))
keys = [k for k, r in sel.items() if r["group"] == "cross"]
ann = [f"10426_{n}" for n in sp["cross"]["target_dev"] + sp["cross"]["target_test"]]
checked = False
while True:
    have = [k for k in keys if os.path.exists(f"{VOL}/{k}.json")]
    if not checked and sum(k in have for k in ann) >= 3:
        g = [k for k in ann if k in have][:3]
        res = G.check(g, "cross"); G.overlay(g[0], "cross")
        json.dump(res, open(f"{LOGS}/wedge_check_cross.json", "w"), indent=1)
        ok = all(r["contrast_y"] > r["contrast_x"] and r["range_axis_y"] and r["range_axis_y"][0] < -40 and r["range_axis_y"][1] > 40
                 for r in res.values())
        print(time.ctime(), "geometry", json.dumps(res), "OK" if ok else "FAILED", flush=True)
        if not ok:
            open(f"{LOGS}/CROSS_GEOMETRY_FAILED", "w").write(json.dumps(res, indent=1)); sys.exit(1)
        checked = True
    if len(have) == len(keys):
        r = subprocess.run([sys.executable, os.path.join(HERE, "prep_manifest.py"), "cross"], capture_output=True, text=True)
        print(r.stdout[-3000:], r.stderr[-2000:], flush=True)
        sys.exit(r.returncode)
    time.sleep(60)
