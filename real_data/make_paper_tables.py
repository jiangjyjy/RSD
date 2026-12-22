"""LaTeX table bodies for the paper from results/ext/summary.json (stages 2 and 3) and, for the synthetic
column of the ablation table, the synthetic summary written by synthetic/make_synth_tables.py.
Usage: python make_paper_tables.py summary.json out_dir [synth_summary.json]"""
import json, os, sys
import numpy as np

S = json.load(open(sys.argv[1])); OUT = sys.argv[2]; os.makedirs(OUT, exist_ok=True)
SY = json.load(open(sys.argv[3])) if len(sys.argv) > 3 else None
T = S["tables"]
LAB = {"pre": "Source model, before fine-tuning", "sup": "Supervised fine-tuning only",
       "mt": "Mean Teacher, standard views", "fixmatch": "FixMatch-style pseudo-labels",
       "entmin": "Entropy minimization on $\\mathcal{U}$", "tent": "TENT-style (source-free)",
       "rsd": "RSD ($p_{\\mathrm{id}}=0.5$)", "rsd_boost": "RSD-boost", "rsd_noU": "RSD-boost without $\\mathcal{U}$",
       "rsd_cube": "H2: cube-rotated student views", "rsd_remask": "H2: cube rot., support re-imposed",
       "rsd_rev": "H3: reverse direction", "rsd_sym": "H3: symmetric (both degraded)",
       "rsd_noavg": "H4: teacher without $V$-averaging", "rsd_pid0": "$p_{\\mathrm{id}}=0$ (degraded only)",
       "rsd_pid100": "$p_{\\mathrm{id}}=1$ (no degradation)",
       "nnunet": "nnU-Net (3d\\_fullres recipe)", "deepetpicker": "DeepETPicker", "deepfinder": "DeepFinder$^{\\dagger}$"}
GROUPS = [["pre"], ["sup", "mt", "fixmatch", "entmin", "tent"], ["rsd", "rsd_boost", "rsd_noU"]]
MAIN = [a for g in GROUPS for a in g]
# stage 4: strong supervised pickers (results/strong/<shift>/<m>_seed<s>.json next to results/ext), shown in Table 1 only
STRONG = ["nnunet", "deepetpicker", "deepfinder"]
STRONG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(sys.argv[1]))), "strong")
ABLS = ["rsd_cube", "rsd_remask", "rsd_rev", "rsd_sym", "rsd_noavg", "rsd_pid0", "rsd_pid100"]
REF = "ref."


def rows(key):
    return {r["arm"]: r for r in T.get(key, [])}


def pf(p):
    return "p<0.001" if p < 0.001 else f"p={p:.2f}" if p >= 0.01 else f"p={p:.3f}"


def ms(m, bold=False):
    if not m:
        raise KeyError("missing cell")                    # every cell must be filled; fail loudly otherwise
    s = f"{m[0]:.3f} $\\pm$ {m[1]:.3f}" if m[2] > 1 else f"{m[0]:.3f}"
    if bold == "u":                                       # second best: underlined
        return f"\\U{{{s}}}"
    return f"\\B{{{s}}}" if bold else s


def mk(R, a, k, arms):
    """True for the best displayed mean in a column, 'u' for the second best (next distinct displayed value)."""
    v = sorted({round(R[b][k][0], 3) for b in arms if b in R and R[b].get(k)}, reverse=True)
    if a not in R or not R[a].get(k) or not v:
        return False
    x = round(R[a][k][0], 3)
    return True if x == v[0] else ("u" if len(v) > 1 and x == v[1] and v[1] > 0 else False)


def dd(p, ref=False):
    if ref:
        return REF
    if not p:
        raise KeyError("missing difference")
    return f"${p['d']:+.3f}$ ({p['wins']}/{p['n']}, ${pf(p['p_t'])}$)"


def best(R, k, arms):
    v = [R[a][k][0] for a in arms if a in R and R[a].get(k)]
    return max(v) if v else None


def isb(R, a, k, b):
    return a in R and R[a].get(k) is not None and b is not None and abs(R[a][k][0] - b) < 5e-4


def add_strong(Rs):
    """Stage-4 rows in the summary format: (mean, s.d., n) of target AP and F4 with V-averaging, and RSD minus the arm
    (paired by seed, t-test), RSD per seed from the summary's perseed table."""
    from scipy import stats
    per = S["perseed"]
    for (shift, n), R in zip((("cross", 5), ("cross", 10), ("cross2f", 5), ("cross2f", 10)), Rs):
        o = np.array([per[f"{shift}_10"]["rsd"][str(s)][1] for s in range(n)])
        for m in STRONG:
            js = [json.load(open(os.path.join(STRONG_DIR, shift, f"{m}_seed{s}.json")))["tta"][shift] for s in range(n)]
            a = np.array([j["AP"] for j in js]); f = np.array([j["F"] for j in js]); d = o - a
            R[m] = dict(tta=(a.mean(), a.std(ddof=1), n), f4=(f.mean(), f.std(ddof=1), n),
                        d_tta=dict(d=d.mean(), wins=int((d > 0).sum()), n=n, p_t=float(stats.ttest_rel(o, a).pvalue)))


def main_table():
    Rs = [rows(k) for k in ("cross_5", "cross_10", "cross2_5", "cross2_10")]
    groups, arms = GROUPS, MAIN
    if os.path.isdir(STRONG_DIR):
        add_strong(Rs)
        groups = GROUPS[:2] + [STRONG] + GROUPS[2:]; arms = MAIN + STRONG
    L = []
    for gi, g in enumerate(groups):
        if gi:
            L.append("\\midrule")
        for a in g:
            c = [LAB[a]]
            for i, R in enumerate(Rs):
                r = R[a]
                c.append(ms(r["tta"], mk(R, a, "tta", arms)))
                if i == 2:
                    c.append(ms(r["f4"], mk(R, a, "f4", arms)))
                c.append(dd(r.get("d_tta"), a == "rsd"))
            L.append(" & ".join(c) + " \\\\")
    open(f"{OUT}/tab_real_main.tex", "w").write("\n".join(L) + "\n")


def synth_table():
    Rs = [rows(k) for k in ("dose15_5", "dose_5", "t35_5")]
    bs = [(best(R, "tta", MAIN), best(R, "f4", MAIN)) for R in Rs]
    L = []
    for gi, g in enumerate(GROUPS):
        if gi:
            L.append("\\midrule")
        for a in g:
            cells = [LAB[a]]
            for R, (bt, bf) in zip(Rs, bs):
                r = R[a]
                cells += [ms(r["tta"], mk(R, a, "tta", MAIN)), ms(r["f4"], mk(R, a, "f4", MAIN))]
            L.append(" & ".join(cells) + " \\\\")
    L.append("\\midrule")
    for a, nm in (("mt", "Mean Teacher"), ("sup", "supervised fine-tuning"), ("fixmatch", "FixMatch-style")):
        cells = [f"RSD $-$ {nm}"]
        for R in Rs:
            both0 = R[a]["tta"][0] < 0.005 and R["rsd"]["tta"][0] < 0.005
            cells.append("\\multicolumn{2}{c}{both $<0.005$}" if both0 else
                         "\\multicolumn{2}{c}{" + dd(R[a]["d_tta"]) + "}")
        L.append(" & ".join(cells) + " \\\\")
    open(f"{OUT}/tab_real_synth.tex", "w").write("\n".join(L) + "\n")


ABL = {"rsd": "RSD", "rsd_cube": "H2: cube-rotated student", "rsd_remask": r"H2: cube rot.\ + re-mask",
       "rsd_rev": "H3: reverse direction", "rsd_sym": "H3: both views degraded", "rsd_noavg": r"H4: no $V$-avg.\ teacher",
       "rsd_pid0": r"$p_{\mathrm{id}}=0$", "rsd_pid100": r"$p_{\mathrm{id}}=1$"}


def vdiff(p):
    """variant minus RSD from an 'RSD - variant' record: (mean, seeds won by the variant, n, Holm p)."""
    d = np.array(p["diffs"])
    return -p["d"], int((d < 0).sum()), p["n"], p.get("p_holm", float("nan"))


def abl_table():
    As = [rows("abl_10"), rows("abl2_10")]
    arms = ["rsd"] + ABLS
    bs = [best(A, "tta", arms) for A in As]
    syn = SY["abl"] if SY else {}
    c = [ABL["rsd"], REF]
    for A, b in zip(As, bs):
        c += [ms(A["rsd"]["tta"], mk(A, "rsd", "tta", arms)), REF]
    L = [" & ".join(c) + " \\\\", "\\midrule"]
    for a in ABLS:
        sd = syn[a]
        c = [ABL[a], f"${sd['d']:+.3f}$ ({sd['wins']}/{sd['n']})"]
        for A, b in zip(As, bs):
            d, vw, n, hp = vdiff(A[a]["d_tta"])
            c += [ms(A[a]["tta"], mk(A, a, "tta", arms)), f"${d:+.3f}$ ({vw}/{n}, ${pf(hp)}$)"]
        L.append(" & ".join(c) + " \\\\")
    open(f"{OUT}/tab_ablation.tex", "w").write("\n".join(L) + "\n")


def perseed_table():
    L = []
    for tag, D in (("10426", S["perseed"]["cross_10"]), ("10003", S["perseed"]["cross2f_10"])):
        seeds = sorted({s for a in MAIN if a in D for s in D[a]}, key=int)
        for s in seeds:
            v = {a: D[a][s][1] for a in MAIN if a in D and D[a].get(s) and D[a][s][1] is not None}
            assert len(v) == len(MAIN), (tag, s, sorted(set(MAIN) - set(v)))
            bmax = max(v.values())
            cells = [f"{tag} & {s}"] + [("\\B{%.3f}" % v[a]) if abs(v[a] - bmax) < 5e-4 else "%.3f" % v[a] for a in MAIN]
            L.append(" & ".join(cells) + " \\\\")
        L.append("\\midrule")
    open(f"{OUT}/tab_perseed.tex", "w").write("\n".join(L[:-1]) + "\n")


def f2(x):
    return "n/a" if x is None or not np.isfinite(x) else f"{x:.2f}"


def diag_table():
    L = []
    for tg, nm in (("cross", "10426"), ("cross2f", "10003")):
        D = S["diag"][tg]
        for a in MAIN + ABLS:
            r = D["radius"][a]; l = D["loc"][a]
            L.append(f"{nm} & {LAB[a]} & " + " & ".join(f"{r[k][0]:.3f}" for k in ("2.5", "3.75", "5.0", "7.5")) +
                     f" & {l['found']:.2f} & {f2(l['sd_zyx'][0])} & {f2(np.mean(l['sd_zyx'][1:]))} \\\\")
            if a in ("pre", "tent", "rsd_noU"):
                L.append("\\cmidrule(l){2-9}")
        L.append("\\midrule")
    open(f"{OUT}/tab_diag.tex", "w").write("\n".join(L[:-1]) + "\n")
    L = []
    for tg, nm in (("cross", "10426"), ("cross2f", "10003")):
        for a in ("mt", "rsd", "rsd_boost", "rsd_noavg"):
            r = S["diag"][tg]["teacher"][a]; g = r["avg_gain"]
            L.append(f"{nm} & {LAB[a]} & {r['teacher_plain'][0]:.3f} & {r['teacher_tta'][0]:.3f} & "
                     f"${g['d']:+.3f}$ ({g['wins']}/{g['n']}, ${pf(g['p_t'])}$) & {r['student_tta'][0]:.3f} \\\\")
        L.append("\\midrule")
    open(f"{OUT}/tab_teacher.tex", "w").write("\n".join(L[:-1]) + "\n")


def wide_table():
    W, B, BA = rows("wide_5"), rows("cross_5"), rows("abl_5")
    arms = MAIN + ["rsd_sym", "rsd_cube"]
    Bd = {a: (BA if a.startswith("rsd_") and a not in ("rsd_boost", "rsd_noU") else B)[a] for a in arms}
    bw, bb = best(W, "tta", arms), best(Bd, "tta", arms)
    L = []
    for a in arms:
        if a in ("sup", "rsd", "rsd_sym"):
            L.append("\\midrule")
        b, w = Bd[a], W[a]
        L.append(" & ".join([LAB[a], ms(b["tta"], isb(Bd, a, "tta", bb)), dd(b.get("d_tta"), a == "rsd"),
                             ms(w["tta"], isb(W, a, "tta", bw)), dd(w.get("d_tta"), a == "rsd")]) + " \\\\")
    open(f"{OUT}/tab_wide.tex", "w").write("\n".join(L) + "\n")


def raw_table():
    R = rows("cross2raw_5")
    L = []
    for a in MAIN:
        r = R[a]
        L.append(f"{LAB[a]} & {r['seeds']} & {ms(r['src'])} & {ms(r['plain'])} & {ms(r['tta'])} \\\\")
    open(f"{OUT}/tab_raw10003.tex", "w").write("\n".join(L) + "\n")


def h1_macros():
    H = S["h1"]["tta"]; P = S["h1"]["plain"]
    names = {"Cfive": "cross (5 seeds, pre-registered)", "Xf": "second target 10003, spectrally matched (5 seeds)",
             "Pool": "pooled 10426 + 10003 (10 pairs)", "Cten": "cross (10 seeds, extension after seeing 5)",
             "Xten": "10003 (10 seeds, stage-3 extension, supporting only)",
             "Pooltwenty": "pooled 10426 + 10003, 10 seeds each (20 pairs, supporting only)"}
    m = {}
    for nm, k in names.items():
        for mode, D in (("V", H), ("P", P)):
            p = D.get(k)
            if not p:
                continue
            m[f"h{nm}{mode}d"] = f"{p['d']:+.3f}"; m[f"h{nm}{mode}w"] = f"{p['wins']}/{p['n']}"
            m[f"h{nm}{mode}p"] = pf(p["p_t"]); m[f"h{nm}{mode}wil"] = pf(p["p_w"])
            if "p_holm" in p:
                m[f"h{nm}{mode}holm"] = pf(p["p_holm"])
            m[f"h{nm}{mode}ci"] = f"[{p['ci'][0]:+.3f}, {p['ci'][1]:+.3f}]"
    for a, r in S.get("replication", {}).items():
        m[f"rep_{a}"] = f"d10426={r['d_10426']:+.3f} d10003={r['d_10003']:+.3f} wins={r['wins_variant']}/{r['n']} " \
                        f"holm={pf(r['p_holm'])} replicated={r['replicated']}"
    open(f"{OUT}/h1_values.txt", "w").write("\n".join(f"{k} = {v}" for k, v in m.items()) + "\n")


if __name__ == "__main__":
    for f in (main_table, synth_table, abl_table, perseed_table, diag_table, wide_table, raw_table, h1_macros):
        try:
            f()
        except (KeyError, AssertionError) as e:
            print(f"{f.__name__}: incomplete ({e!r})")
