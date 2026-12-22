"""Post-hoc analyses (all from saved predictions; nothing retrained).
1. paired RSD-MT and Boost-MT differences per target: seeds 0-4, 5-9, 0-9, 95% t interval, wins
2. sensitivity of the pooled H1 test to shared source models: average each seed over the two targets
3. leave-one-test-tomogram-out pooled AP (V-averaged, radius 3.75) and paired differences
Usage: python -I review_stats.py ROOT OUT_JSON  (ROOT: the supplementary folder, with results/ incl. results/diag)"""
import json, os, sys
import numpy as np
from scipy import stats

DUMP, OUT = sys.argv[1:3]
for _c in (os.path.join(DUMP, "RSD_v2", "real_data"), os.path.join(DUMP, "code", "real_data")):
    if os.path.isdir(_c):
        sys.path.insert(0, _c)            # server dump layout, or the supplementary layout
import rsd_ops_ref as R

S = json.load(open(os.path.join(DUMP, "results", "ext", "summary.json")))
P = S["perseed"]
KEY = {"10426": "cross_10", "10003": "cross2f_10"}


def ps(target, arm):
    d = P[KEY[target]][arm]
    return np.array([d[str(s)][1] for s in range(10)], float)


def summ(x):
    n = len(x); m = float(np.mean(x)); se = float(np.std(x, ddof=1) / np.sqrt(n))
    h = float(stats.t.ppf(0.975, n - 1) * se)
    return dict(mean=m, lo=m - h, hi=m + h, p=float(stats.ttest_1samp(x, 0).pvalue), wins=int((x > 0).sum()), n=n)


out = {"paired": {}, "sensitivity": {}, "loto": {}}
for a, b in (("rsd", "mt"), ("rsd_boost", "mt"), ("rsd_boost", "rsd"), ("rsd_boost", "rsd_noU")):
    for t in ("10426", "10003"):
        d = ps(t, a) - ps(t, b)
        out["paired"][f"{a}-{b}|{t}"] = {"0-4": summ(d[:5]), "5-9": summ(d[5:]), "0-9": summ(d)}

# H1 pooled test treats 10 pairs as independent; the two targets share each seed's source model
for seeds, nm in ((range(5), "0-4"), (range(10), "0-9")):
    d = np.array([np.mean([ps(t, "rsd")[s] - ps(t, "mt")[s] for t in ("10426", "10003")]) for s in seeds])
    out["sensitivity"][nm] = summ(d) | {"wilcoxon_p": float(stats.wilcoxon(d).pvalue)}
    pooled = np.concatenate([ps(t, "rsd")[list(seeds)] - ps(t, "mt")[list(seeds)] for t in ("10426", "10003")])
    out["sensitivity"][nm + "_pooled_as_reported"] = summ(pooled)

# leave-one-tomogram-out pooled AP
DIAG = os.path.join(DUMP, "results", "diag")
SH = {"10426": "cross", "10003": "cross2f"}


def per_tomo(shift, arm, seed):
    z = np.load(os.path.join(DIAG, shift, f"{arm}_seed{seed}.npz"))
    tomos = sorted({k.split("|")[0] for k in z.files})
    res = {}
    for t in tomos:
        g = z[f"{t}|gt"]
        sc, tp = R.match(z[f"{t}|tta|cand"], z[f"{t}|tta|score"], g, 3.75)
        res[t] = (sc, tp, len(np.asarray(g).reshape(-1, 3)))
    return res


check = {}
for t in ("10426", "10003"):
    arms = ("pre", "mt", "rsd", "rsd_boost")
    PT = {(a, s): per_tomo(SH[t], a, s) for a in arms for s in range(10)}
    tomos = sorted(PT[("rsd", 0)])
    full = {a: np.array([R.pooled_metrics(list(PT[(a, s)].values()))["AP"] for s in range(10)]) for a in arms}
    check[t] = {a: [float(full[a].mean()), float(ps(t, a).mean())] for a in arms}
    rows = {}
    for drop in [None] + tomos:
        keep = [x for x in tomos if x != drop]
        ap = {a: np.array([R.pooled_metrics([PT[(a, s)][x] for x in keep])["AP"] for s in range(10)]) for a in arms}
        rows["none" if drop is None else drop] = dict(
            n_gt=int(sum(PT[("rsd", 0)][x][2] for x in keep)),
            ap={a: float(ap[a].mean()) for a in arms},
            rsd_mt=summ(ap["rsd"] - ap["mt"]), rsd_pre=summ(ap["rsd"] - ap["pre"]),
            boost_mt=summ(ap["rsd_boost"] - ap["mt"]))
    out["loto"][t] = rows
out["check_recomputed_vs_table"] = check
json.dump(out, open(OUT, "w"), indent=1)

f = lambda r: f"{r['mean']:+.4f} [{r['lo']:+.4f},{r['hi']:+.4f}] {r['wins']}/{r['n']} p={r['p']:.3f}"
for k, v in out["paired"].items():
    print(k, "| 0-4", f(v["0-4"]), "| 5-9", f(v["5-9"]), "| 0-9", f(v["0-9"]))
for k, v in out["sensitivity"].items():
    print("sens", k, f(v), v.get("wilcoxon_p"))
for t, rows in out["loto"].items():
    for d, r in rows.items():
        print("loto", t, d, r["n_gt"], {a: round(x, 3) for a, x in r["ap"].items()}, "RSD-MT", f(r["rsd_mt"]),
              "RSD-pre", f(r["rsd_pre"]), "Boost-MT", f(r["boost_mt"]))
print("check", check)
