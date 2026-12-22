"""Stage 5 analysis, fixed in DECISIONS.md (2026-12-15 Stage 5 plan). V-averaged pooled test AP, seeds 0-9.
F1 factorial (rsd, rsd_srcdeg, rsd_strong, rsd_boost) main effects + interaction; F2 rsd_strong - mt_strong;
F3 rsd_cube_strong - rsd_strong (10003). Holm over F1 source/student (10003), F2 (both targets), F3.
Usage: python stage5_analyze.py [ROOT]  -> ROOT/results/stage5/stage5.json"""
import json, os, sys
import numpy as np
from scipy import stats

ROOT = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
SEEDS = range(10)
TG = {"cross2f": "10003", "cross": "10426"}


def ap(shift, arm):
    out = {}
    for s in SEEDS:
        f = os.path.join(RES, shift, f"seed{s}.json")
        if os.path.exists(f):
            r = json.load(open(f)).get(arm)
            if r:
                out[s] = r["tta"][shift]["AP"]
    return out


def paired(d):
    d = np.asarray(d, float); n = len(d); m = d.mean()
    if n < 2:
        return dict(mean=float(m), n=n)
    se = d.std(ddof=1) / np.sqrt(n); t = stats.t.ppf(0.975, n - 1)
    p = float(stats.ttest_1samp(d, 0).pvalue) if se > 0 else 0.0
    return dict(mean=float(m), lo=float(m - t * se), hi=float(m + t * se), wins=int((d > 0).sum()), n=n, p=p)


def diff(shift, a, b):
    A, B = ap(shift, a), ap(shift, b); ss = sorted(set(A) & set(B))
    return paired([A[s] - B[s] for s in ss])


out = {"means": {}, "F1": {}, "F2": {}, "F3": {}, "extra": {}}
ARMS = ["rsd", "rsd_srcdeg", "rsd_strong", "rsd_boost", "mt", "mt_strong", "rsd_cube", "rsd_cube_strong",
        "rsd_noU", "rsd_pid0", "rsd_remask", "pre"]
for sh, t in TG.items():
    for a in ARMS:
        v = ap(sh, a)
        if v:
            out["means"][f"{t}|{a}"] = dict(mean=float(np.mean(list(v.values()))), sd=float(np.std(list(v.values()), ddof=1)) if len(v) > 1 else 0.0, n=len(v))
    A = {k: ap(sh, k) for k in ("rsd", "rsd_srcdeg", "rsd_strong", "rsd_boost")}
    ss = sorted(set.intersection(*[set(v) for v in A.values()]))
    if ss:
        src = [0.5 * ((A["rsd_srcdeg"][s] - A["rsd"][s]) + (A["rsd_boost"][s] - A["rsd_strong"][s])) for s in ss]
        stu = [0.5 * ((A["rsd_strong"][s] - A["rsd"][s]) + (A["rsd_boost"][s] - A["rsd_srcdeg"][s])) for s in ss]
        inter = [(A["rsd_boost"][s] - A["rsd_strong"][s]) - (A["rsd_srcdeg"][s] - A["rsd"][s]) for s in ss]
        out["F1"][t] = dict(source_half=paired(src), student_half=paired(stu), interaction=paired(inter),
                            srcdeg_vs_rsd=diff(sh, "rsd_srcdeg", "rsd"), strong_vs_rsd=diff(sh, "rsd_strong", "rsd"),
                            boost_vs_strong=diff(sh, "rsd_boost", "rsd_strong"))
    if ap(sh, "mt_strong"):
        out["F2"][t] = diff(sh, "rsd_strong", "mt_strong")
        out["extra"][f"{t}|mt_strong-mt"] = diff(sh, "mt_strong", "mt")
        out["extra"][f"{t}|rsd_boost-mt_strong"] = diff(sh, "rsd_boost", "mt_strong")
    if ap(sh, "rsd_cube_strong"):
        out["F3"][t] = diff(sh, "rsd_cube_strong", "rsd_strong")
        out["extra"][f"{t}|rsd_cube-rsd"] = diff(sh, "rsd_cube", "rsd")
# Holm over the five pre-specified tests
fam = []
if "10003" in out["F1"]:
    fam += [("F1 source half 10003", out["F1"]["10003"]["source_half"]), ("F1 student half 10003", out["F1"]["10003"]["student_half"])]
fam += [(f"F2 {t}", out["F2"][t]) for t in ("10003", "10426") if t in out["F2"]]
if "10003" in out["F3"]:
    fam.append(("F3 10003", out["F3"]["10003"]))
fam = [(k, r) for k, r in fam if "p" in r]
order = sorted(range(len(fam)), key=lambda i: fam[i][1]["p"])
holm, run = {}, 0.0
for rank, i in enumerate(order):
    run = max(run, min(1.0, (len(fam) - rank) * fam[i][1]["p"]))
    holm[fam[i][0]] = run
out["holm"] = holm
st = os.path.join(RES, "stage5", "strength.json")
if os.path.exists(st):
    out["strength"] = json.load(open(st)).get("summary", {})
os.makedirs(os.path.join(RES, "stage5"), exist_ok=True)
json.dump(out, open(os.path.join(RES, "stage5", "stage5.json"), "w"), indent=1)
print(json.dumps({k: out[k] for k in ("F1", "F2", "F3", "holm")}, indent=1)[:4000])
