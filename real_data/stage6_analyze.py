"""Stage 6 analysis (DECISIONS 2026-12-22). Usage: python stage6_analyze.py RESULTS_DIR OUT.json [SHIFT]
With SHIFT only that target is read and S1 is left without the Holm correction, which needs both targets.
Refuses to run for a target unless all 16 x 5 arm results and 3 x 5 picker results exist."""
import json, os, sys
import numpy as np
from scipy import stats
RES, OUT = sys.argv[1:3]
SHIFTS = tuple(sys.argv[3:]) or ("cross3f", "cross4f")
MAIN = ["pre", "sup", "mt", "fixmatch", "entmin", "tent", "rsd", "rsd_boost", "rsd_noU"]
ABL = ["rsd_cube", "rsd_remask", "rsd_rev", "rsd_sym", "rsd_noavg", "rsd_pid0", "rsd_pid100"]
PICK = ["nnunet", "deepetpicker", "deepfinder"]
def holm(p):
    p = np.asarray(p); o = np.argsort(p); a = np.empty(len(p)); m = 0
    for r, i in enumerate(o): m = max(m, min(1, p[i] * (len(p) - r))); a[i] = m
    return a.tolist()
def paired(x, y):
    d = np.asarray(x) - np.asarray(y); h = stats.t.ppf(.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return dict(mean=float(d.mean()), ci=[float(d.mean() - h), float(d.mean() + h)], wins=int((d > 0).sum()), n=len(d), p=float(stats.ttest_1samp(d, 0).pvalue))
out = {}
for sh in SHIFTS:
    v = {}
    for a in MAIN + ABL + PICK:
        r = []
        for s in range(5):
            f = f"{RES}/strong/{sh}/{a}_seed{s}.json" if a in PICK else f"{RES}/{sh}/parts/seed{s}_{a}.json"
            assert os.path.exists(f), f"missing {f}"
            r.append(json.load(open(f)))
        v[a] = {f"{m}_{k}": [x[m][sh][k] for x in r] for m in ("tta", "plain") for k in ("AP", "F")}
        v[a]["src_AP"] = [x["tta"]["src"]["AP"] for x in r]
    ap = {a: v[a]["tta_AP"] for a in v}
    o = dict(values=v, mean={a: [float(np.mean(ap[a])), float(np.std(ap[a], ddof=1))] for a in ap},
             F4={a: [float(np.mean(v[a]["tta_F"])), float(np.std(v[a]["tta_F"], ddof=1))] for a in v},
             rsd_minus={a: paired(ap["rsd"], ap[a]) for a in ap if a != "rsd"},
             boost_minus={a: paired(ap["rsd_boost"], ap[a]) for a in ap if a != "rsd_boost"},
             abl_minus_rsd={a: paired(ap[a], ap["rsd"]) for a in ABL},
             rsd_minus_mt_plain=paired(v["rsd"]["plain_AP"], v["mt"]["plain_AP"]))
    for a, h in zip(ABL, holm([o["abl_minus_rsd"][a]["p"] for a in ABL])): o["abl_minus_rsd"][a]["holm"] = h
    out[sh] = o
h = holm([out[s]["rsd_minus"]["mt"]["p"] for s in out])
for s, x in zip(out, h if len(out) == 2 else []): out[s]["rsd_minus"]["mt"]["holm"] = x
json.dump(out, open(OUT, "w"), indent=1)
for s, o in out.items():
    print("==", s); [print(f"{a:12s} AP {o['mean'][a][0]:.3f}+-{o['mean'][a][1]:.3f} F4 {o['F4'][a][0]:.3f}") for a in o["mean"]]
    print("RSD-MT", o["rsd_minus"]["mt"]); [print(a, x) for a, x in o["abl_minus_rsd"].items()]
