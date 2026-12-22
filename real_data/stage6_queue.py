"""Stage 6 jobs: 2 targets x (source model + 8 arms + 7 ablations) x seeds 0-4; source models already trained."""
import json, os
J = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "jobs", "pending"); os.makedirs(J, exist_ok=True); n = 0
ARMS = ["pre", "rsd", "mt", "sup", "rsd_boost", "rsd_rev", "rsd_sym", "rsd_noU", "fixmatch", "entmin", "tent", "rsd_cube", "rsd_remask", "rsd_noavg", "rsd_pid0", "rsd_pid100"]
for b, sh in enumerate(("cross3f", "cross4f")):
    for a in ARMS:
        for s in range(5):
            typ = "eval_pre" if a == "pre" else "finetune"; name = f"u{b}_{n:03d}_{typ}_{sh}_{a}_slot{s}"; n += 1
            json.dump(dict(name=name, type=typ, shift=sh, arm=a, slot=s, deps=[], prio=30 + b, est_h=0.2), open(f"{J}/{name}.json", "w"), indent=1)
print(n, "jobs")
