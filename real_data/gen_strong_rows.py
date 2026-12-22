"""Table 1 rows for the stage-4 strong supervised pickers, in the format of make_paper_tables.py (RSD is the reference
on both targets, as in Table 1). Prints the rows and the per-column means of every arm for bold/underline checks.
Usage: python gen_strong_rows.py > tab_strong_rows.tex"""
from paths import RSD_ROOT, RSD_SCRATCH
import json, sys
import numpy as np
from scipy import stats

R = f"{RSD_ROOT}/results"
per = json.load(open(f"{R}/ext/summary.json"))["perseed"]
LAB = {"nnunet": "nnU-Net (3d\\_fullres recipe)", "deepetpicker": "DeepETPicker",
       "deepfinder": "DeepFinder$^{\\dagger}$"}
COLS = [("cross", range(5), False), ("cross", range(10), False), ("cross2f", range(5), True), ("cross2f", range(10), False)]


def strong(m, shift, s):
    r = json.load(open(f"{R}/strong/{shift}/{m}_seed{s}.json"))["tta"][shift]
    return r["AP"], r["F"]


def pf(p):
    return "p<0.001" if p < 0.001 else f"p={p:.2f}" if p >= 0.01 else f"p={p:.3f}"


def ms(x):
    return f"{np.mean(x):.3f} $\\pm$ {np.std(x, ddof=1):.3f}"


out, means = [], {}
for m in [x for x in ("nnunet", "deepetpicker", "deepfinder") if __import__("os").path.exists(f"{R}/strong/cross2f/{x}_seed9.json")]:
    c = [LAB[m]]
    for shift, seeds, f4 in COLS:
        a = np.array([strong(m, shift, s)[0] for s in seeds])
        o = np.array([per[f"{shift}_10"]["rsd"][str(s)][1] for s in seeds])
        means[(m, shift, len(seeds))] = a.mean()
        c.append(ms(a))
        if f4:
            f = np.array([strong(m, shift, s)[1] for s in seeds]); c.append(ms(f)); means[(m, shift, "F4")] = f.mean()
        d = o - a
        c.append(f"${d.mean():+.3f}$ ({int((d > 0).sum())}/{len(d)}, ${pf(stats.ttest_rel(o, a).pvalue)}$)")
    out.append(" & ".join(c) + " \\\\")
print("\n".join(out))
for k, v in means.items():
    print("%", k, round(v, 3), file=sys.stderr)
