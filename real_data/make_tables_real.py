"""LaTeX tables for the real-data study in the paper style -> results/tables_real.tex (the paper is not edited)."""
import os
import numpy as np
import aggregate as A

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), "results", "tables_real.tex")
NAMES = {"pre": "Source model, before fine-tuning", "sup": "Supervised fine-tuning only",
         "mt": "Mean Teacher, standard views", "rsd": "RSD ($p_{\\mathrm{id}}=0.5$)",
         "rsd_boost": "RSD-boost ($p_{\\mathrm{id}}=0.25$, degraded supervised term)",
         "rsd_noU": "RSD-boost without $\\mathcal{U}$ (supervised term only)"}
ARMS = ["pre", "sup", "mt", "rsd", "rsd_boost", "rsd_noU"]


def ms(R, arm, split, key):
    v = list(A.get(R, arm, split, key).values())
    if not v:
        return "---"
    if len(v) == 1:
        return f"{v[0]:.3f}"
    return f"{np.mean(v):.3f} $\\pm$ {np.std(v, ddof=1):.3f}"


def dp(R, a, b, split, key):
    p = A.paired(R, a, b, split, key)
    if p is None:
        return "---"
    d, sd, wins, n, pt, pw = p
    ps = "<0.001" if pt < 0.001 else "=" + (f"{pt:.2f}" if pt >= 0.01 else f"{pt:.3f}")
    return f"${d:+.3f}$ ({wins}/{n}, $p{ps}$)"


def nseeds(R, arm, key):
    return len(A.get(R, arm, "plain", key))


def table_cross(R):
    rows = []
    for a in ARMS:
        if not nseeds(R, a, "cross"):
            continue
        cmp = "---" if a == "rsd" else dp(R, "rsd", a, "tta", "cross")
        rows.append(f"{NAMES[a]} & {nseeds(R, a, 'cross')} & {ms(R, a, 'plain', 'src')} & {ms(R, a, 'plain', 'cross')} & "
                    f"{ms(R, a, 'tta', 'cross')} & {ms_f(R, a)} & {cmp} \\\\")
        if a in ("pre", "mt"):
            rows.append("\\midrule")
    return "\n".join([
        "\\begin{table*}[t]",
        "\\caption{Cross-dataset shift: source CZII phantom tomograms (CryoET Data Portal 10440/10445, $\\pm45^\\circ$) to "
        "unroofed plasma membranes (Portal 10426, $\\pm50^\\circ$, manually picked ribosomes). All arms fine-tune the same "
        "source model of a seed for the same number of steps on identical labeled batches. AP is pooled over 4 test "
        "tomograms (783 ribosomes), mean $\\pm$ sample standard deviation over seeds; source AP is on 2 held-out CZII "
        "runs. F$_4$ uses the threshold that maximizes F$_4$ on 2 target dev tomograms ($V$-averaged inference). The last "
        "column is RSD minus the arm in $V$-averaged target AP, with wins/seeds and a paired $t$-test.}",
        "\\label{tab:real-cross}", "\\centering", "\\small", "\\resizebox{\\textwidth}{!}{\\begin{tabular}{@{}lcccccc@{}}",
        "\\toprule", "Arm & Seeds & AP source & AP target & AP target, $V$-avg & F$_4$ target, $V$-avg & RSD $-$ arm \\\\",
        "\\midrule", *rows, "\\bottomrule", "\\end{tabular}}", "\\end{table*}"])


def ms_f(R, a):
    v = [r[a]["tta"]["cross"]["F"] for r in R.values() if a in r]
    if not v:
        return "---"
    return f"{np.mean(v):.3f}" + (f" $\\pm$ {np.std(v, ddof=1):.3f}" if len(v) > 1 else "")


def table_synth_shifts(RS):
    scen = [(s, lab) for s, lab in (("dose", "$\\pm45^\\circ$, low dose ($3\\times$ noise)"), ("t35", "$\\pm35^\\circ$"))]
    head = " & ".join(f"\\multicolumn{{2}}{{c}}{{{lab}}}" for _, lab in scen)
    cmid = "".join(f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(scen)))
    rows = []
    for a in ARMS:
        if not any(nseeds(RS[s], a, s) for s, _ in scen):
            continue
        cells = []
        for s, _ in scen:
            cells += [ms(RS[s], a, "plain", s), ms(RS[s], a, "tta", s)]
        rows.append(f"{NAMES[a]} & " + " & ".join(cells) + " \\\\")
        if a == "mt":
            rows.append("\\midrule")
    diff = []
    for b in ["pre", "sup", "mt", "rsd_boost", "rsd_noU"]:
        cells = []
        for s, _ in scen:
            cells += [dp(RS[s], "rsd", b, "plain", s), dp(RS[s], "rsd", b, "tta", s)]
        diff.append(f"RSD $-$ {NAMES[b].split(',')[0].split(' (')[0]} & " + " & ".join(cells) + " \\\\")
    ns = ", ".join(f"{lab}: {len(RS[s])}" for s, lab in scen)
    return "\n".join([
        "\\begin{table*}[t]",
        "\\caption{Shifts generated from held-out CZII tomograms with the exact degradation operator: $3\\times$ the "
        "source noise at the source range, and the range narrowed to $\\pm35^\\circ$. Both are produced by the operator "
        "RSD itself uses, which favours RSD. Left column plain, right column $V$-averaged inference; AP pooled over 8 test "
        f"tomograms. Seeds: {ns}. Lower block: paired differences with wins/seeds and paired $t$-test $p$.}}",
        "\\label{tab:real-synthshift}", "\\centering", "\\scriptsize", "\\setlength{\\tabcolsep}{3pt}",
        f"\\resizebox{{\\textwidth}}{{!}}{{\\begin{{tabular}}{{@{{}}l{'cc' * len(scen)}@{{}}}}", "\\toprule", f" & {head} \\\\", cmid,
        "Arm & " + " & ".join(["plain & $V$-avg"] * len(scen)) + " \\\\", "\\midrule", *rows, "\\midrule", *diff,
        "\\bottomrule", "\\end{tabular}}", "\\end{table*}"])


if __name__ == "__main__":
    RS = {s: A.load(s) for s in ("cross", "dose", "t35")}
    tex = "% Generated by real_data/make_tables_real.py\n" + table_cross(RS["cross"]) + "\n\n" + table_synth_shifts(RS) + "\n"
    open(OUT, "w").write(tex)
    print("wrote", OUT)
