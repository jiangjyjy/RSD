"""Stage-4 comparison (pre-registered analysis): ours (RSD on 10426 = cross, RSD-boost on 10003 = cross2f) vs every arm,
10 seeds, target AP with V-averaging (the Table 1 metric). Paired by seed; also reported with collapsed runs removed
(source-dev AP < 0.1). Writes results/strong/compare.json and prints a table."""
from paths import RSD_ROOT, RSD_SCRATCH
import json, os, sys
import numpy as np
from scipy import stats

R = f"{RSD_ROOT}/results"
OURS = {"cross": "rsd", "cross2f": "rsd_boost"}
STRONG = ("nnunet", "deepetpicker", "deepfinder", "rsd_selpost", "rsd_boost_selpost")
SEL = len(sys.argv) > 1 and sys.argv[1] == "sel"     # ours = the stage-4b selected-post-processing version
per = json.load(open(f"{R}/ext/summary.json"))["perseed"]
out = {}
for shift in ("cross", "cross2f"):
    P = per[f"{shift}_10"]
    arms = {}
    for a, d in P.items():                                    # [target plain, target tta, source AP]
        arms[a] = {int(s): (v[1], v[2]) for s, v in d.items()}
    for m in STRONG:
        arms[m] = {}
        for s in range(10):
            f = f"{R}/strong/{shift}/{m}_seed{s}.json"
            if os.path.exists(f):
                r = json.load(open(f)); arms[m][s] = (r["tta"][shift]["AP"], r["tta"]["src"]["AP"])
    if SEL:
        OURS = {"cross": "rsd_selpost", "cross2f": "rsd_boost_selpost"}
    ours = arms[OURS[shift]]
    rows = []
    for a, d in arms.items():
        seeds = sorted(set(d) & set(ours))
        if not seeds:
            continue
        x = np.array([d[s][0] for s in seeds]); o = np.array([ours[s][0] for s in seeds])
        ok = [i for i, s in enumerate(seeds) if d[s][1] >= 0.1]
        row = dict(arm=a, n=len(seeds), mean=x.mean(), sd=x.std(ddof=1) if len(x) > 1 else 0.0,
                   n_collapsed=len(seeds) - len(ok), mean_ok=x[ok].mean() if ok else float("nan"))
        if a != OURS[shift] and len(seeds) > 1:
            dd = o - x
            row.update(diff=dd.mean(), wins=int((dd > 0).sum()), p=float(stats.ttest_rel(o, x).pvalue),
                       rel=(o.mean() - x.mean()) / x.mean())
            if len(ok) > 1:
                row.update(diff_ok=(o[ok] - x[ok]).mean(), p_ok=float(stats.ttest_rel(o[ok], x[ok]).pvalue),
                           rel_ok=(o[ok].mean() - x[ok].mean()) / x[ok].mean(), wins_ok=int(((o - x)[ok] > 0).sum()))
        rows.append(row)
    rows.sort(key=lambda r: -r["mean"])
    out[shift] = rows
    print(f"\n=== {shift}  (ours = {OURS[shift]})")
    print(f"{'arm':16s} n  mean±sd        coll  mean(ok) | ours-arm  wins  p       rel   | rel(ok) p(ok)")
    for r in rows:
        s = f"{r['arm']:16s} {r['n']:2d} {r['mean']:.3f}±{r['sd']:.3f}  {r['n_collapsed']}    {r['mean_ok']:.3f}"
        if "diff" in r:
            s += f"  | {r['diff']:+.3f}  {r['wins']:2d}/{r['n']}  {r['p']:.4f}  {100*r['rel']:+.1f}%"
            if "rel_ok" in r:
                s += f" | {100*r['rel_ok']:+.1f}% {r['p_ok']:.4f}"
        print(s)
json.dump(out, open(f"{R}/strong/compare{'_sel' if SEL else ''}.json", "w"), indent=1, default=float)
