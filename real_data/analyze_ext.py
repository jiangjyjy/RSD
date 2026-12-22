"""Extension-study analysis (plan fixed in DECISIONS.md, 'Extension study'; stage-3 completion analyses fixed in
DECISIONS.md 2026-12-09 02:45). Reads results/<shift>/seed*.json and
results/diag/, writes results/ext/: summary.json, REPORT_EXT.md, tables_ext.tex and figures (PDF + PNG).
Usage: python analyze_ext.py"""
import glob, json, os, sys, time
import numpy as np
from scipy import stats
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import aggregate as A
import rsd_ops_ref as R_

RES = os.path.join(ROOT, "results"); OUT = os.path.join(RES, "ext"); os.makedirs(OUT, exist_ok=True)
SM = json.load(open(os.path.join(ROOT, "runs", "seedmap.json")))
BASE5 = [SM[str(i)] for i in range(5) if str(i) in SM]
BASE10 = [SM[str(i)] for i in range(10) if str(i) in SM]
WIDE5 = [SM[f"w{i}"] for i in range(5) if f"w{i}" in SM]

LABEL = {"pre": "Source model", "sup": "Supervised fine-tuning", "mt": "Mean Teacher", "fixmatch": "FixMatch-style",
         "entmin": "Entropy minimization", "tent": "TENT-style (source-free)", "rsd": "RSD",
         "rsd_boost": "RSD-boost", "rsd_noU": "RSD-boost without U",
         "rsd_cube": "H2: cube-rotated student views", "rsd_remask": "H2: cube rotation, support re-imposed",
         "rsd_rev": "H3: reverse direction", "rsd_sym": "H3: symmetric (both degraded)",
         "rsd_noavg": "H4: teacher without V-averaging", "rsd_pid0": "p_id = 0 (degraded only)",
         "rsd_pid100": "p_id = 1 (no degradation)"}
MAIN = ["pre", "sup", "mt", "fixmatch", "entmin", "tent", "rsd", "rsd_boost", "rsd_noU"]
WIDE_ARMS = ["pre", "sup", "mt", "fixmatch", "entmin", "tent", "rsd", "rsd_boost", "rsd_noU", "rsd_sym", "rsd_cube"]
ABL = ["rsd_cube", "rsd_remask", "rsd_rev", "rsd_sym", "rsd_noavg", "rsd_pid0", "rsd_pid100"]


def load(shift, seeds=None):
    R = A.load(shift)
    return {s: r for s, r in R.items() if seeds is None or s in seeds}


def vals(R, arm, split, key, metric="AP"):
    return A.get(R, arm, split, key, metric)


def ms(R, arm, split, key, metric="AP"):
    v = list(vals(R, arm, split, key, metric).values())
    return (float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else float("nan"), len(v)) if v else None


def paired(R, a, b, split, key):
    va, vb = vals(R, a, split, key), vals(R, b, split, key)
    seeds = sorted(set(va) & set(vb))
    if len(seeds) < 2:
        return None
    d = np.array([va[s] - vb[s] for s in seeds])
    return diffstats(d)


def diffstats(d):
    d = np.asarray(d, float)
    n = len(d)
    t = stats.ttest_1samp(d, 0.0).pvalue if n > 1 and np.std(d) > 0 else float("nan")
    w = stats.wilcoxon(d).pvalue if n >= 5 and np.any(d != 0) else float("nan")
    se = d.std(ddof=1) / np.sqrt(n) if n > 1 else float("nan")
    h = stats.t.ppf(0.975, n - 1) * se if n > 1 else float("nan")
    return dict(d=float(d.mean()), sd=float(d.std(ddof=1)) if n > 1 else float("nan"), wins=int((d > 0).sum()), n=n,
                p_t=float(t), p_w=float(w), ci=[float(d.mean() - h), float(d.mean() + h)], diffs=[float(x) for x in d])


def holm(ps):
    ps = np.asarray(ps, float); o = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0.0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (m - r) * ps[i])); adj[i] = run
    return adj.tolist()


def table(R, shift, arms, ref="rsd"):
    rows = []
    for a in arms:
        n = len(vals(R, a, "plain", shift))
        if not n:
            continue
        row = dict(arm=a, label=LABEL.get(a, a), seeds=n,
                   src=ms(R, a, "plain", "src"), plain=ms(R, a, "plain", shift), tta=ms(R, a, "tta", shift),
                   f4=ms(R, a, "tta", shift, "F"))
        if a != ref:
            row["d_tta"] = paired(R, ref, a, "tta", shift); row["d_plain"] = paired(R, ref, a, "plain", shift)
        rows.append(row)
    return rows


# ------------------------------------------------------------------------------------------------ diagnostics
RADII = [2.5, 3.75, 5.0, 7.5]
GRID = np.linspace(0, 1, 101)


def fast_match(cands, scores, gt, dist):
    """Same greedy rule as rsd_ops_ref.match (descending score, nearest unused particle within dist), with a k-d tree
    for the neighbour search. Checked equal to the reference on real files (see check_match below)."""
    from scipy.spatial import cKDTree
    order = np.argsort(-scores)
    tp = np.zeros(len(cands), bool)
    gt = np.asarray(gt, np.float32).reshape(-1, 3)
    if len(gt) and len(cands):
        tree = cKDTree(gt); used = np.zeros(len(gt), bool)
        nb = tree.query_ball_point(cands[order], dist)
        for r, i in enumerate(order):
            js = [j for j in nb[r] if not used[j]]
            if js:
                d = np.linalg.norm(gt[js] - cands[i], axis=1)
                k = int(np.argmin(d))
                if d[k] <= dist:
                    used[js[k]] = True; tp[i] = True
    return scores[order], tp[order]


def pr_curve(per):
    s = np.concatenate([p[0] for p in per]); t = np.concatenate([p[1] for p in per]); n = sum(p[2] for p in per)
    o = np.argsort(-s); t = t[o]
    ctp = np.cumsum(t); prec = ctp / np.arange(1, len(t) + 1); rec = ctp / max(n, 1)
    mprec = np.maximum.accumulate(prec[::-1])[::-1]
    out = np.full(len(GRID), np.nan)                     # recall never reached: no point
    for i, r in enumerate(GRID):
        k = np.where(rec >= r)[0]
        if len(k):
            out[i] = mprec[k[0]]
    return out


def loc_error(D, mode="tta", cap=10.0):
    """Per-axis localisation error: for each ground-truth particle, the nearest of the top-|gt| candidates within `cap`
    voxels; returns mean offset (z, y, x), s.d. per axis and the fraction of particles found within cap."""
    offs, found, n = [], 0, 0
    for t, d in D.items():
        c, s = d[mode]; g = d["gt"]
        if not len(g) or not len(c):
            continue
        top = c[np.argsort(-s)[:len(g)]]
        dist = np.linalg.norm(g[:, None, :] - top[None], axis=2); j = dist.argmin(1); dm = dist.min(1)
        k = dm < cap; offs.append(top[j[k]] - g[k]); found += int(k.sum()); n += len(g)
    o = np.concatenate(offs) if offs else np.zeros((0, 3))
    return dict(mean=o.mean(0).tolist() if len(o) else [float("nan")] * 3,
                sd=o.std(0).tolist() if len(o) else [float("nan")] * 3, found=found / max(n, 1))


def file_metrics(f):
    """All diagnostics of one saved model, cached next to the npz (recomputed if the npz is newer)."""
    cf = f[:-4] + ".metrics.json"
    if os.path.exists(cf) and os.path.getmtime(cf) >= os.path.getmtime(f):
        return json.load(open(cf))
    z = np.load(f)
    tomos = sorted({k.split("|")[0] for k in z.files})
    D = {t: dict(gt=z[f"{t}|gt"], **{m: (z[f"{t}|{m}|cand"], z[f"{t}|{m}|score"]) for m in ("plain", "tta")}) for t in tomos}
    out = dict(ap={}, per_tomo={}, pr=None, loc=loc_error(D))
    for m in ("plain", "tta"):
        for r in RADII:
            per = [(*fast_match(D[t][m][0], D[t][m][1], D[t]["gt"], r), len(D[t]["gt"])) for t in tomos]
            out["ap"][f"{m}|{r}"] = R_.pooled_metrics(per)["AP"]
            if m == "tta" and r == 3.75:
                out["per_tomo"] = {t: R_.pooled_metrics([p])["AP"] for t, p in zip(tomos, per)}
                out["pr"] = [None if np.isnan(x) else float(x) for x in pr_curve(per)]
    tmp = cf + ".tmp"; json.dump(out, open(tmp, "w")); os.replace(tmp, cf)
    return out


def get_fm(shift, who, seed):
    f = os.path.join(RES, "diag", shift, f"{who}_seed{seed}.npz")
    return file_metrics(f) if os.path.exists(f) else None


def check_match(n=1):
    """Equality of fast_match and the reference matcher on the first n diag files."""
    fs = sorted(glob.glob(os.path.join(RES, "diag", "*", "*_seed*.npz")))[:n]
    for f in fs:
        z = np.load(f)
        for t in sorted({k.split("|")[0] for k in z.files}):
            c, s, g = z[f"{t}|tta|cand"], z[f"{t}|tta|score"], z[f"{t}|gt"]
            for r in RADII:
                a, b = fast_match(c, s, g, r), R_.match(c, s, g, r)
                assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]), (f, t, r)
    return len(fs)


def diagnostics(shift, seeds, arms):
    out = dict(radius={}, per_tomo={}, teacher={}, pr={}, loc={})
    for a in arms:
        F = [x for x in (get_fm(shift, a, s) for s in seeds) if x]
        if not F:
            continue
        out["radius"][a] = {str(r): [float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, len(v)]
                            for r in RADII for v in [[x["ap"][f"tta|{r}"] for x in F]]}
        tomos = sorted({t for x in F for t in x["per_tomo"]})
        out["per_tomo"][a] = {t: [float(np.mean([x["per_tomo"][t] for x in F if t in x["per_tomo"]])), len(F)] for t in tomos}
        out["loc"][a] = dict(sd_zyx=np.mean([x["loc"]["sd"] for x in F], 0).tolist(),
                             mean_zyx=np.mean([x["loc"]["mean"] for x in F], 0).tolist(),
                             found=float(np.mean([x["loc"]["found"] for x in F])), n=len(F))
        P = np.array([[np.nan if v is None else v for v in x["pr"]] for x in F], float)
        P = np.where(np.isnan(P).any(0), np.nan, np.nanmean(P, 0))       # only where every seed reaches that recall
        out["pr"][a] = dict(recall=GRID.tolist(), precision=[None if np.isnan(x) else float(x) for x in P], n=len(F))
    for a in ("mt", "rsd", "rsd_boost", "rsd_noavg"):
        res = {"teacher_plain": [], "teacher_tta": [], "student_plain": [], "student_tta": []}
        for s in seeds:
            Ft, Fs = get_fm(shift, a + "@teacher", s), get_fm(shift, a, s)
            if Ft is None or Fs is None:
                continue
            for who, x in (("teacher", Ft), ("student", Fs)):
                for m in ("plain", "tta"):
                    res[f"{who}_{m}"].append(x["ap"][f"{m}|3.75"])
        if res["teacher_plain"]:
            r = {k: [float(np.mean(v)), len(v)] for k, v in res.items()}
            r["avg_gain"] = diffstats(np.array(res["teacher_tta"]) - np.array(res["teacher_plain"]))
            out["teacher"][a] = r
    return out


# ------------------------------------------------------------------------------------------------ formatting
def f_ms(m):
    return "-" if m is None else (f"{m[0]:.3f} ± {m[1]:.3f}" if m[2] > 1 else f"{m[0]:.3f}")


def f_d(p):
    if not p:
        return "-"
    h = f", Holm {p['p_holm']:.3f}" if "p_holm" in p else ""
    return f"{p['d']:+.3f} ({p['wins']}/{p['n']}, p={p['p_t']:.3f}{h})"


def md_rows(rows):
    best = {k: max((r[k][0] for r in rows if r.get(k)), default=None) for k in ("src", "plain", "tta", "f4")}
    out = ["| arm | seeds | AP source-dev | AP plain | AP V-avg | F4 V-avg | RSD − arm, V-avg | RSD − arm, plain |",
           "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        c = [(f"**{f_ms(r[k])}**" if r.get(k) and abs(r[k][0] - best[k]) < 5e-4 else f_ms(r.get(k))) for k in ("src", "plain", "tta", "f4")]
        out.append(f"| {r['label']} | {r['seeds']} | " + " | ".join(c) + f" | {f_d(r.get('d_tta'))} | {f_d(r.get('d_plain'))} |")
    return "\n".join(out)


def tex_rows(rows, cols=("src", "plain", "tta", "f4"), diffs=("d_plain", "d_tta")):
    best = {k: max((r[k][0] for r in rows if r.get(k)), default=None) for k in cols}
    lines = []
    for r in rows:
        cells = []
        for k in cols:
            m = r.get(k)
            if m is None:
                cells.append("---"); continue
            s = f"{m[0]:.3f} $\\pm$ {m[1]:.3f}" if m[2] > 1 else f"{m[0]:.3f}"
            cells.append(f"\\B{{{s}}}" if abs(m[0] - best[k]) < 5e-4 else s)
        for k in diffs:
            p = r.get(k)
            if not p:
                cells.append("---")
            else:
                pv = "p<0.001" if p["p_t"] < 0.001 else f"p={p['p_t']:.2f}"
                cells.append(f"${p['d']:+.3f}$ ({p['wins']}/{p['n']}, ${pv}$)")
        lab = r["label"].replace("without U", "without $\\mathcal{U}$").replace("p_id", "$p_{\\mathrm{id}}$")
        lines.append(f"{lab} & {r['seeds']} & " + " & ".join(cells) + " \\\\")
    return "\n".join(lines)


# ------------------------------------------------------------------------------------------------ figures
C = dict(rsd="#257de0", mt="#f47230", sup="#00b894", pre="#8c8c8c", cross="#257de0", cross2="#f47230", cross2f="#f47230", ink="#191919",
         ink2="#666666", grid="#e6e6e6")


def _ax_style(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(C["ink2"]); ax.spines[sp].set_linewidth(0.6)
    ax.tick_params(colors=C["ink2"], labelsize=7, width=0.6)
    ax.grid(axis="x", color=C["grid"], linewidth=0.6); ax.set_axisbelow(True)


def figures(S):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix",
                         "font.size": 7, "axes.labelcolor": C["ink"], "text.color": C["ink"]})
    # F1: forest plot, RSD minus each baseline (V-avg AP), both targets
    comp = ["pre", "sup", "mt", "fixmatch", "entmin", "tent", "rsd_noU"]
    fig, ax = plt.subplots(figsize=(3.3, 2.6))
    ys = np.arange(len(comp))[::-1]
    for j, (tg, key) in enumerate((("cross", "cross_5"), ("cross2f", "cross2_5"))):
        rows = {r["arm"]: r for r in S["tables"].get(key, [])}
        for y, a in zip(ys, comp):
            p = rows.get(a, {}).get("d_tta")
            if not p:
                continue
            yy = y + (0.15 if j == 0 else -0.15)
            ax.plot(p["ci"], [yy, yy], color=C[tg], linewidth=1.5, solid_capstyle="round")
            ax.plot([p["d"]], [yy], "o", color=C[tg], markersize=4, markeredgecolor="white", markeredgewidth=0.8)
    ax.axvline(0, color=C["ink2"], linewidth=0.8)
    ax.set_yticks(ys); ax.set_yticklabels([LABEL[a] for a in comp], fontsize=7)
    ax.set_xlabel("RSD − baseline, target AP (V-avg)\nmean and 95% CI over paired seeds")
    _ax_style(ax)
    h1, = ax.plot([], [], "o-", color=C["cross"], linewidth=1.5, markersize=4)
    h2, = ax.plot([], [], "o-", color=C["cross2f"], linewidth=1.5, markersize=4)
    fig.legend([h1, h2], ["CZII → 10426", "CZII → 10003 (matched)"], fontsize=7, frameon=False, loc="upper center",
               bbox_to_anchor=(0.5, 1.0), ncol=2, handlelength=1.5, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(os.path.join(OUT, "fig_forest.pdf")); fig.savefig(os.path.join(OUT, "fig_forest.png"), dpi=200)
    plt.close(fig)
    # F2: per-seed RSD vs MT (V-avg), both targets
    fig, axs = plt.subplots(1, 2, figsize=(3.3, 1.75))
    for ax, (tg, key) in zip(axs, (("cross", "cross_10"), ("cross2f", "cross2_10"))):
        R = S["raw"].get(key)
        if not R:
            continue
        mt, rs = R["mt"], R["rsd"]
        seeds = sorted(set(mt) & set(rs), key=int)
        if not seeds:
            ax.set_axis_off(); continue
        x = [mt[s] for s in seeds]; y = [rs[s] for s in seeds]
        lo, hi = min(x + y) * 0.95, max(x + y) * 1.05
        ax.plot([lo, hi], [lo, hi], color=C["ink2"], linewidth=0.6)
        ax.plot(x, y, "o", color=C[tg], markersize=4, markeredgecolor="white", markeredgewidth=0.8)
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal")
        ax.set_xlabel("Mean Teacher AP", fontsize=7); ax.set_ylabel("RSD AP", fontsize=7)
        ax.set_title({"cross": "10426, %d seeds" % len(seeds), "cross2f": "10003, %d seeds" % len(seeds)}[tg], fontsize=7)
        _ax_style(ax); ax.grid(axis="y", color=C["grid"], linewidth=0.6)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_seeds.pdf")); fig.savefig(os.path.join(OUT, "fig_seeds.png"), dpi=200)
    plt.close(fig)
    # F3: precision-recall curves (V-avg), pooled test tomograms, mean over seeds
    fig, axs = plt.subplots(1, 2, figsize=(6.8, 2.2))
    for ax, tg in zip(axs, ("cross", "cross2f")):
        P = S["diag"].get(tg, {}).get("pr", {})
        for a in ("pre", "sup", "mt", "rsd"):
            if a not in P:
                continue
            pr = np.array([np.nan if x is None else x for x in P[a]["precision"]], float)
            ax.plot(P[a]["recall"], pr, color=C[a], linewidth=1.5, label=LABEL[a])
        ax.set_xlabel("recall (match radius 3.75 voxels)"); ax.set_ylabel("precision"); ax.set_xlim(0, 0.8); ax.set_ylim(0, 1)
        ax.set_title({"cross": "CZII → 10426", "cross2f": "CZII → 10003"}[tg], fontsize=7)
        _ax_style(ax); ax.grid(axis="y", color=C["grid"], linewidth=0.6)
    axs[0].legend(fontsize=6, frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_pr.pdf")); fig.savefig(os.path.join(OUT, "fig_pr.png"), dpi=200)
    plt.close(fig)
    # F4: ablations, variant minus RSD (V-avg), both targets, seeds 0-9
    fig, ax = plt.subplots(figsize=(3.3, 2.4))
    ys = np.arange(len(ABL))[::-1]
    for j, (tg, key) in enumerate((("cross", "abl_10"), ("cross2f", "abl2_10"))):
        rows = {r["arm"]: r for r in S["tables"].get(key, [])}
        for y, a in zip(ys, ABL):
            p = rows.get(a, {}).get("d_tta")
            if not p:
                continue
            yy = y + (0.15 if j == 0 else -0.15)
            d = -p["d"]; ci = [-p["ci"][1], -p["ci"][0]]           # variant minus RSD
            ax.plot(ci, [yy, yy], color=C[tg], linewidth=1.5, solid_capstyle="round")
            ax.plot([d], [yy], "o", color=C[tg], markersize=4, markeredgecolor="white", markeredgewidth=0.8)
    ax.axvline(0, color=C["ink2"], linewidth=0.8)
    ax.set_yticks(ys); ax.set_yticklabels([LABEL[a] for a in ABL], fontsize=7)
    ax.set_xlabel("variant − RSD, target AP (V-avg)\nmean and 95% CI over paired seeds")
    _ax_style(ax)
    h1, = ax.plot([], [], "o-", color=C["cross"], linewidth=1.5, markersize=4)
    h2, = ax.plot([], [], "o-", color=C["cross2f"], linewidth=1.5, markersize=4)
    fig.legend([h1, h2], ["CZII → 10426", "CZII → 10003 (matched)"], fontsize=7, frameon=False, loc="upper center",
               bbox_to_anchor=(0.5, 1.0), ncol=2, handlelength=1.5, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0, 1, 0.92)); fig.savefig(os.path.join(OUT, "fig_ablation.pdf")); fig.savefig(os.path.join(OUT, "fig_ablation.png"), dpi=200)
    plt.close(fig)

    # F5: AP vs matching radius (localisation vs detection), both targets
    fig, axs = plt.subplots(1, 2, figsize=(3.3, 2.0), sharey=True)
    for ax, tg in zip(axs, ("cross", "cross2f")):
        Rd = S["diag"].get(tg, {}).get("radius", {})
        for a in ("pre", "sup", "mt", "rsd"):
            if a not in Rd:
                continue
            xs = [2.5, 3.75, 5.0, 7.5]
            ax.plot(xs, [Rd[a][str(x)][0] for x in xs], "o-", color=C[a], linewidth=1.5, markersize=3, label=LABEL[a])
        ax.axvline(3.75, color=C["grid"], linewidth=0.8, zorder=0)
        ax.set_xticks([2.5, 3.75, 5.0, 7.5]); ax.set_xticklabels(["2.5", "3.75", "5", "7.5"]); ax.set_xlim(2, 8)
        ax.set_xlabel("match radius (voxels)", fontsize=7)
        ax.set_title({"cross": "CZII → 10426", "cross2f": "CZII → 10003"}[tg], fontsize=7)
        _ax_style(ax); ax.grid(axis="y", color=C["grid"], linewidth=0.6)
    axs[0].set_ylabel("target AP (V-avg)", fontsize=7)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=6, frameon=False, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(os.path.join(OUT, "fig_radius.pdf")); fig.savefig(os.path.join(OUT, "fig_radius.png"), dpi=200)
    plt.close(fig)


# ------------------------------------------------------------------------------------------------ main
def main():
    if "--check" in sys.argv:
        print("fast_match equal to reference on", check_match(int(sys.argv[-1]) if sys.argv[-1].isdigit() else 1), "files")
        return
    S = dict(time=time.strftime("%Y-%m-%d %H:%M"), seeds=dict(base5=BASE5, base10=BASE10, wide5=WIDE5), tables={}, raw={},
             h1={}, diag={})
    Rc5, Rc10 = load("cross", BASE5), load("cross", BASE10)
    Rx = load("cross2f", BASE5); Rxr = load("cross2", BASE5); Rx10 = load("cross2f", BASE10)
    S["tables"]["cross_5"] = table(Rc5, "cross", MAIN)
    S["tables"]["cross_10"] = table(Rc10, "cross", MAIN)
    S["tables"]["cross2_5"] = table(Rx, "cross2f", MAIN)
    S["tables"]["cross2_10"] = table(Rx10, "cross2f", MAIN)
    S["tables"]["cross2raw_5"] = table(Rxr, "cross2", MAIN)
    S["tables"]["abl_5"] = table(Rc5, "cross", ["rsd"] + ABL)
    S["tables"]["abl_10"] = table(Rc10, "cross", ["rsd"] + ABL)
    S["tables"]["abl2_5"] = table(Rx, "cross2f", ["rsd"] + ABL)       # stage 3: replication on 10003
    S["tables"]["abl2_10"] = table(Rx10, "cross2f", ["rsd"] + ABL)
    for key in ("abl_5", "abl_10", "abl2_5", "abl2_10"):                      # Holm over the ablation family (7 variants), per metric
        for dk in ("d_tta", "d_plain"):
            rr = [r for r in S["tables"][key] if r.get(dk)]
            for r, a in zip(rr, holm([r[dk]["p_t"] for r in rr])):
                r[dk]["p_holm"] = a
    for sh in ("dose", "dose15", "t35"):
        S["tables"][f"{sh}_5"] = table(load(sh, BASE5), sh, MAIN)
    Rw = load("cross_wide", WIDE5)
    S["tables"]["wide_5"] = table(Rw, "cross_wide", WIDE_ARMS)
    # replication rule (DECISIONS 2026-12-09 02:45): same sign as on 10426 and Holm p < 0.05 on 10003, seeds 0-9
    S["replication"] = {}
    r10 = {r["arm"]: r for r in S["tables"]["abl_10"]}; r2 = {r["arm"]: r for r in S["tables"]["abl2_10"]}
    for a, sign in (("rsd_sym", +1), ("rsd_cube", +1), ("rsd_pid0", -1)):
        p = r2.get(a, {}).get("d_tta")
        if p:
            d = -p["d"]                                      # variant minus RSD
            S["replication"][a] = dict(d_10003=d, p_holm=p.get("p_holm"), wins_variant=p["n"] - p["wins"], n=p["n"],
                                       d_10426=-r10[a]["d_tta"]["d"],
                                       replicated=bool(np.sign(d) == sign and p.get("p_holm", 1) < 0.05))
    S["perseed"] = {}
    for key, R, sh, arms in (("cross_10", Rc10, "cross", MAIN + ABL), ("cross2f_5", Rx, "cross2f", MAIN),
                             ("cross2f_10", Rx10, "cross2f", MAIN + ABL),
                             ("cross2raw_5", Rxr, "cross2", MAIN), ("wide_5", Rw, "cross_wide", WIDE_ARMS)):
        S["perseed"][key] = {a: {str(s): [vals(R, a, "plain", sh).get(s), vals(R, a, "tta", sh).get(s),
                                          vals(R, a, "plain", "src").get(s)] for s in sorted(R)} for a in arms
                             if vals(R, a, "tta", sh)}
    S["raw"]["cross_10"] = {a: {str(s): v for s, v in vals(Rc10, a, "tta", "cross").items()} for a in ("mt", "rsd")}
    S["raw"]["cross2_5"] = {a: {str(s): v for s, v in vals(Rx, a, "tta", "cross2f").items()} for a in ("mt", "rsd")}
    S["raw"]["cross2_10"] = {a: {str(s): v for s, v in vals(Rx10, a, "tta", "cross2f").items()} for a in ("mt", "rsd")}
    # H1 family (V-avg primary, plain secondary)
    for split in ("tta", "plain"):
        fam = {}
        dc = paired(Rc5, "rsd", "mt", split, "cross"); dx = paired(Rx, "rsd", "mt", split, "cross2f")
        fam["cross (5 seeds, pre-registered)"] = dc
        fam["second target 10003, spectrally matched (5 seeds)"] = dx
        if dc and dx:
            fam["pooled 10426 + 10003 (10 pairs)"] = diffstats(dc["diffs"] + dx["diffs"])
        names = [k for k, v in fam.items() if v]
        adj = holm([fam[k]["p_t"] for k in names]) if names else []
        for k, a in zip(names, adj):
            fam[k]["p_holm"] = a
        fam["cross (10 seeds, extension after seeing 5)"] = paired(Rc10, "rsd", "mt", split, "cross")
        fam["10003 (10 seeds, stage-3 extension, supporting only)"] = paired(Rx10, "rsd", "mt", split, "cross2f")
        a10, b10 = fam["cross (10 seeds, extension after seeing 5)"], fam["10003 (10 seeds, stage-3 extension, supporting only)"]
        if a10 and b10:
            fam["pooled 10426 + 10003, 10 seeds each (20 pairs, supporting only)"] = diffstats(a10["diffs"] + b10["diffs"])
        S["h1"][split] = fam
    for tg, seeds in (("cross", BASE10), ("cross2f", BASE10), ("cross2", BASE5), ("cross_wide", WIDE5)):
        arms = {"cross": MAIN + ABL, "cross2": MAIN, "cross2f": MAIN + ABL}.get(tg, WIDE_ARMS)
        S["diag"][tg] = diagnostics(tg, seeds, arms)
    json.dump(S, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    # report
    L = [f"# Extension study: results ({S['time']})", "",
         "Plan and arm definitions: DECISIONS.md, 'Extension study'. AP pooled over the target test tomograms; mean ± s.d. "
         "over seeds; RSD − arm = paired difference with seeds won and paired t-test p. Bold: best mean per column.", ""]
    for key, title in (("cross_5", "Cross (CZII → 10426), seeds 0-4 (pre-registered seeds)"),
                       ("cross_10", "Cross, seeds 0-9 (seeds 5-9 added after seeing the 5-seed result)"),
                       ("cross2_5", "Second target CZII → 10003 after spectral matching (cross2f), seeds 0-4"),
                       ("cross2_10", "Second target 10003 (cross2f), seeds 0-9 (seeds 5-9: stage 3, supporting only)"),
                       ("cross2raw_5", "Negative control: CZII → 10003 raw reconstructions (cross2), seeds 0-4"),
                       ("abl_5", "Ablations on cross, seeds 0-4 (RSD − variant)"), ("abl_10", "Ablations on cross, seeds 0-9"),
                       ("abl2_5", "Ablations on 10003 (cross2f), seeds 0-4"), ("abl2_10", "Ablations on 10003 (cross2f), seeds 0-9, Holm over 7"),
                       ("dose_5", "Dose (3× noise), seeds 0-4"), ("dose15_5", "Dose15 (1.5× noise), seeds 0-4"),
                       ("t35_5", "t35, seeds 0-4"), ("wide_5", "Wide backbone (32-64-128-256), cross, seeds 0-4")):
        L += [f"## {title}", "", md_rows(S["tables"][key]) if S["tables"][key] else "_no results yet_", ""]
    L += ["## Replication of the 10426 ablation findings on 10003 (rule fixed 2026-12-09 02:45)", "",
          "| variant | variant − RSD on 10426 | variant − RSD on 10003 | variant wins | Holm p (10003) | replicated |", "|---|---|---|---|---|---|"]
    for a, r in S["replication"].items():
        L.append(f"| {LABEL[a]} | {r['d_10426']:+.3f} | {r['d_10003']:+.3f} | {r['wins_variant']}/{r['n']} | {r['p_holm']:.3f} | {'yes' if r['replicated'] else 'no'} |")
    L += ["", "## H1 family: RSD − Mean Teacher", ""]
    for split, nm in (("tta", "V-averaged (primary)"), ("plain", "plain (secondary)")):
        L += [f"**{nm}**", "", "| comparison | mean d | 95% CI | wins | t-test p | Holm p | Wilcoxon p |", "|---|---|---|---|---|---|---|"]
        for k, p in S["h1"][split].items():
            if p:
                L.append(f"| {k} | {p['d']:+.4f} | [{p['ci'][0]:+.3f}, {p['ci'][1]:+.3f}] | {p['wins']}/{p['n']} | {p['p_t']:.3f} | "
                         f"{p.get('p_holm', float('nan')):.3f} | {p['p_w']:.3f} |")
        L.append("")
    L += ["## Diagnostics", ""]
    for tg in ("cross", "cross2f", "cross2", "cross_wide"):
        Dg = S["diag"][tg]
        L += [f"### {tg}: AP (V-avg) vs matching radius (voxels)", "", "| arm | 2.5 | 3.75 | 5.0 | 7.5 |", "|---|---|---|---|---|"]
        for a, r in Dg["radius"].items():
            L.append(f"| {LABEL[a]} | " + " | ".join(f"{r[k][0]:.3f}" for k in ("2.5", "3.75", "5.0", "7.5")) + " |")
        L += ["", f"### {tg}: per-tomogram AP (V-avg, mean over seeds)", ""]
        tomos = sorted({t for v in Dg["per_tomo"].values() for t in v})
        L += ["| arm | " + " | ".join(tomos) + " |", "|---|" + "---|" * len(tomos)]
        for a, v in Dg["per_tomo"].items():
            L.append(f"| {LABEL[a]} | " + " | ".join(f"{v[t][0]:.3f}" if t in v else "-" for t in tomos) + " |")
        L += ["", f"### {tg}: localisation error per axis (top-|gt| detections, nearest within 10 voxels)", "",
              "| arm | s.d. z | s.d. y | s.d. x | mean offset z, y, x | particles found within 10 voxels |", "|---|---|---|---|---|---|"]
        for a, r in Dg["loc"].items():
            L.append(f"| {LABEL[a]} | {r['sd_zyx'][0]:.2f} | {r['sd_zyx'][1]:.2f} | {r['sd_zyx'][2]:.2f} | "
                     + ", ".join(f"{x:+.2f}" for x in r["mean_zyx"]) + f" | {r['found']:.2f} |")
        L += ["", f"### {tg}: teacher quality (H4), AP of the final EMA teacher", "",
              "| arm | teacher plain | teacher V-avg | V-avg gain | student plain | student V-avg |", "|---|---|---|---|---|---|"]
        for a, r in Dg["teacher"].items():
            g = r["avg_gain"]
            L.append(f"| {LABEL[a]} | {r['teacher_plain'][0]:.3f} | {r['teacher_tta'][0]:.3f} | {g['d']:+.3f} ({g['wins']}/{g['n']}, p={g['p_t']:.3f}) | "
                     f"{r['student_plain'][0]:.3f} | {r['student_tta'][0]:.3f} |")
        L.append("")
    open(os.path.join(OUT, "REPORT_EXT.md"), "w", encoding="utf-8").write("\n".join(L))
    # LaTeX bodies
    T = []
    for key in S["tables"]:
        T += [f"% ---- {key}", tex_rows(S["tables"][key]), ""]
    open(os.path.join(OUT, "tables_ext_rows.tex"), "w").write("\n".join(T))
    figures(S)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
