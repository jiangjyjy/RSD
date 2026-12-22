"""(Copied from synthetic/aggregate.py; only scenario names, paths and the reference arm changed.)
Aggregate results/<shift>/seed*.json into mean +- sd tables and paired comparisons."""
import json, glob, os, sys
import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(os.path.dirname(HERE), "results")


def load(scen):
    out = {}
    for f in sorted(glob.glob(os.path.join(RES, scen, "seed*.json"))):
        s = int(os.path.basename(f)[4:-5])
        out[s] = json.load(open(f))
    return out


def get(R, arm, split, key, metric="AP"):
    """Per-seed values for arm, aligned by seed; split in {plain, tta}."""
    return {s: r[arm][split][key][metric] for s, r in R.items() if arm in r and key in r[arm][split]}


def summary(R, arm, split, key, metric="AP"):
    v = np.array(list(get(R, arm, split, key, metric).values()))
    if len(v) == 0:
        return None
    return v.mean(), (v.std(ddof=1) if len(v) > 1 else float("nan")), len(v)


def paired(R, a, b, split, key):
    va, vb = get(R, a, split, key), get(R, b, split, key)
    seeds = sorted(set(va) & set(vb))
    d = np.array([va[s] - vb[s] for s in seeds])
    if len(d) < 2:
        return None
    t = stats.ttest_rel([va[s] for s in seeds], [vb[s] for s in seeds])
    w = stats.wilcoxon(d).pvalue if len(d) >= 5 and np.any(d != 0) else float("nan")
    return d.mean(), d.std(ddof=1), int((d > 0).sum()), len(d), t.pvalue, w


if __name__ == "__main__":
    for scen in sys.argv[1:] or ["cross", "dose", "t35"]:
        R = load(scen)
        if not R:
            continue
        arms = []
        for r in R.values():
            arms += [a for a in r if a not in arms]
        print(f"\n=== {scen}: seeds {sorted(R)}")
        keys = ["src", scen, "dev"]
        print(f"{'arm':12s} " + " ".join(f"{k:>15s}" for k in keys) + f" {'tgt TTA':>15s} {'dev TTA':>15s}")
        for a in arms:
            row = []
            for k in keys:
                m = summary(R, a, "plain", k)
                row.append(f"{m[0]:.3f}±{m[1]:.3f}(n{m[2]})" if m else "-")
            for k in (scen, "dev"):
                m = summary(R, a, "tta", k)
                row.append(f"{m[0]:.3f}±{m[1]:.3f}(n{m[2]})" if m else "-")
            print(f"{a:12s} " + " ".join(f"{x:>15s}" for x in row))
        ref = "rsd"
        for split in ("plain", "tta"):
            print(f"-- paired: {ref} minus baseline on target test ({split}); mean d, sd, wins/n, t-test p, Wilcoxon p")
            for b in arms:
                if b == ref:
                    continue
                pr = paired(R, ref, b, split, scen)
                if pr:
                    print(f"   vs {b:12s} {pr[0]:+.4f} sd {pr[1]:.4f} wins {pr[2]}/{pr[3]} p_t={pr[4]:.3f} p_w={pr[5]:.3f}")
