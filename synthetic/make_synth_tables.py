"""Table bodies (rows only) for the synthetic tables of the paper, from synthetic/results_exp,
results_augmentation and results_rsd; also synth_summary.json (ablation deltas used by make_paper_tables.py).
Usage: python make_synth_tables.py out_dir      (run from synthetic/)"""
import json, os, sys, glob
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import aggregate as A

OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
NAMES = {
    "pre": "Source model, before fine-tuning", "sup": "Supervised fine-tuning only",
    "mt": "Mean Teacher, standard views", "fixmatch": "FixMatch-style pseudo-labels",
    "entmin": "Entropy minimization on $\\mathcal{U}$", "tent": "TENT-style test-time adaptation",
    "rsd_pid50": "RSD ($p_{\\mathrm{id}}=0.5$)",
    "rsd_cube": "H2: student views from cube rotations", "rsd_remask": "H2: cube rotations, target support re-imposed",
    "rsd_rev": "H3: reverse (teacher on degraded view)", "rsd_sym": "H3: symmetric (both views degraded)",
    "rsd_noavg": "H4: teacher without $V$-averaging", "rsd_pid0": "$p_{\\mathrm{id}}=0$ (degraded views only)",
    "rsd_pid100": "$p_{\\mathrm{id}}=1$ (no degradation)",
    "rsd_noU": "RSD without $\\mathcal{U}$ (supervised over $\\Tset(a)$)",
    "rsd_pid50+lam3": "Distillation weight $\\lambda=3$", "rsd_pid50+phi": "Tilt-axis rotation on both branches",
    "rsd_pid50+conf": "Confidence weight $|2q-1|$", "rsd_pid50+srcdeg": "RSD, supervised term over $\\Tset(a)$"}
REF = "ref."
RS = {s: A.load(s) for s in ("t35", "asym", "dose")}


def stat(R, arm, split, key, metric="AP"):
    v = list(A.get(R, arm, split, key, metric).values())
    if not v:
        raise KeyError(f"missing {arm} {split} {key}")
    return float(np.mean(v)), (float(np.std(v, ddof=1)) if len(v) > 1 else None), len(v)


def fm(m, bold=False):
    s = f"{m[0]:.3f} $\\pm$ {m[1]:.3f}" if m[1] is not None else f"{m[0]:.3f}"
    return f"\\B{{{s}}}" if bold else s


def pf(p):
    return "<0.001" if p < 0.001 else "=" + (f"{p:.2f}" if p >= 0.01 else f"{p:.3f}")


def dp(R, a, b, split, key):
    p = A.paired(R, a, b, split, key)
    if p is None:
        raise KeyError(f"no pairs {a} {b}")
    d, sd, wins, n, pt, pw = p
    return f"${d:+.3f}$ ({wins}/{n}, $p{pf(pt)}$)", dict(d=float(d), wins=int(wins), n=int(n), p=float(pt))


def cells(R, arms, cols):
    """cols: list of (split, key); returns {arm: [stat,...]} and the best mean per column."""
    M = {a: [stat(R, a, sp, k) for sp, k in cols] for a in arms}
    best = [max(M[a][i][0] for a in arms) for i in range(len(cols))]
    return M, best


def seeds_of(R, arm):
    return sorted(A.get(R, arm, "plain", "src"))


def sub(R, seeds):
    return {s: R[s] for s in seeds}


# ---------------------------------------------------------------- main synthetic table (t35)
def t_main():
    R = RS["t35"]
    arms = ["pre", "sup", "mt", "fixmatch", "entmin", "tent", "rsd_pid50", "rsd_pid50+srcdeg"]
    cols = [("plain", "src"), ("plain", "t45"), ("plain", "t35"), ("tta", "t35")]
    M, best = cells(R, arms, cols)
    L = []
    for a in arms:
        c = [NAMES[a], str(M[a][0][2])] + [fm(m, abs(m[0] - b) < 5e-4) for m, b in zip(M[a], best)]
        c.append(REF if a == "rsd_pid50" else dp(R, "rsd_pid50", a, "tta", "t35")[0])
        L.append(" & ".join(c) + " \\\\")
        if a in ("pre", "tent"):
            L.append("\\midrule")
    return L


# ---------------------------------------------------------------- shifts (t35, asym, dose)
def t_shift():
    arms = ["pre", "sup", "mt", "fixmatch", "entmin", "tent", "rsd_pid50", "rsd_pid50+srcdeg", "rsd_noU"]
    scen = ["t35", "asym", "dose"]
    Ms = {s: cells(RS[s], arms, [("plain", s), ("tta", s)]) for s in scen}
    L = []
    for a in arms:
        c = [NAMES[a]]
        for s in scen:
            M, best = Ms[s]
            c += [fm(m, abs(m[0] - b) < 5e-4) for m, b in zip(M[a], best)]
        L.append(" & ".join(c) + " \\\\")
        if a in ("pre", "tent"):
            L.append("\\midrule")
    L.append("\\midrule")
    short = {"sup": "supervised fine-tuning only", "mt": "Mean Teacher", "fixmatch": "FixMatch-style pseudo-labels",
             "entmin": "entropy minimization", "tent": "TENT-style"}
    for b in ["sup", "mt", "fixmatch", "entmin", "tent"]:
        c = [f"RSD $-$ {short[b]}"]
        for s in scen:
            c += [dp(RS[s], "rsd_pid50", b, "plain", s)[0], dp(RS[s], "rsd_pid50", b, "tta", s)[0]]
        L.append(" & ".join(c) + " \\\\")
    ns = {s: len(seeds_of(RS[s], "rsd_pid50")) for s in scen}
    return L, ns


# ---------------------------------------------------------------- ablations (t35)
def t_abl():
    R0 = RS["t35"]
    arms = ["rsd_pid50", "rsd_cube", "rsd_remask", "rsd_rev", "rsd_sym", "rsd_noavg", "rsd_pid0", "rsd_pid100", "rsd_noU"]
    seeds = sorted(set.intersection(*[set(seeds_of(R0, a)) for a in arms]))
    R = sub(R0, seeds)
    M, best = cells(R, arms, [("plain", "t35"), ("tta", "t35")])
    L, summ = [], {}
    for a in arms:
        c = [NAMES[a], str(M[a][0][2])] + [fm(m, abs(m[0] - b) < 5e-4) for m, b in zip(M[a], best)]
        if a == "rsd_pid50":
            c += [REF, REF]
        else:
            s1, _ = dp(R, a, "rsd_pid50", "plain", "t35"); s2, d2 = dp(R, a, "rsd_pid50", "tta", "t35")
            c += [s1, s2]; summ[a] = d2
        L.append(" & ".join(c) + " \\\\")
        if a == "rsd_pid50":
            L.append("\\midrule")
    return L, seeds, summ


# ---------------------------------------------------------------- development candidates
def t_dev():
    R0 = RS["t35"]
    arms = ["rsd_pid50", "rsd_pid50+lam3", "rsd_pid50+phi", "rsd_pid50+conf"]
    seeds = sorted(set.intersection(*[set(seeds_of(R0, a)) for a in arms]))
    R = sub(R0, seeds)
    M, best = cells(R, arms, [("plain", "dev"), ("tta", "dev")])
    L = []
    for a in arms:
        c = [NAMES[a], str(M[a][0][2])] + [fm(m, abs(m[0] - b) < 5e-4) for m, b in zip(M[a], best)]
        c += [REF, REF] if a == "rsd_pid50" else [dp(R, a, "rsd_pid50", "plain", "dev")[0], dp(R, a, "rsd_pid50", "tta", "dev")[0]]
        L.append(" & ".join(c) + " \\\\")
    return L, seeds


# ---------------------------------------------------------------- augmentation pilot
PILOT = [("flip", "Axis flips only", "yes"), ("flip_tilt", "Flips with narrower tilt range ($40^\\circ$--$60^\\circ$)", "yes"),
         ("yrot", "Tilt-axis rotation ($|\\phi|\\le20^\\circ$)", "yes"), ("yrot_mask", "Tilt-axis rotation with re-masking", "yes"),
         ("naive_xy", "$90^\\circ$ in-plane rotation", "no"), ("naive", "$90^\\circ$ cube rotations", "no"),
         ("fmca", "Cube rotations with re-masking", "no")]


def t_pilot():
    D = {}
    for aug, _, _ in PILOT:
        fs = sorted(glob.glob(os.path.join(HERE, "results_augmentation", f"{aug}_s*.json")))
        rs = [json.load(open(f)) for f in fs]
        D[aug] = [(float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else None, len(v))
                  for v in ([r[k]["AP"] for r in rs] for k in ("t60", "t45", "t35"))]
        D[aug].append((float(np.mean([r["t60"]["F4"] for r in rs])), None, len(rs)))
    best = [max(D[a][i][0] for a, _, _ in PILOT) for i in range(4)]
    L = []
    for aug, name, wedge in PILOT:
        c = [name, wedge, str(D[aug][0][2])] + [fm(m, abs(m[0] - b) < 5e-4) for m, b in zip(D[aug], best)]
        L.append(" & ".join(c) + " \\\\")
        if aug == "yrot_mask":
            L.append("\\midrule")
    return L, sorted({D[a][0][2] for a, _, _ in PILOT})


# ---------------------------------------------------------------- first RSD test (rsd_pilot.py)
def t_first():
    rs = {s: json.load(open(os.path.join(HERE, "results_rsd", f"seed{s}.json"))) for s in (0, 1)}
    arms = [("pre", "Source model, before fine-tuning"), ("src", "Supervised fine-tuning only"),
            ("mt", "Mean Teacher, standard views"), ("rsd", "RSD, degraded views only"),
            ("rsd_mix", "RSD with identity degradation ($p_{\\mathrm{id}}=0.5$)")]
    cols = [(s, k) for s in (0, 1) for k in ("t60", "t45", "t35")]
    best = [max(rs[s][a][k]["AP"] for a, _ in arms[1:]) for s, k in cols]     # best fine-tuned arm per column
    L = []
    for a, name in arms:
        c = [name]
        for (s, k), b in zip(cols, best):
            v = rs[s][a][k]["AP"]
            c.append(f"\\B{{{v:.3f}}}" if a != "pre" and abs(v - b) < 5e-4 else f"{v:.3f}")
        L.append(" & ".join(c) + " \\\\")
        if a == "pre":
            L.append("\\midrule")
    return L


if __name__ == "__main__":
    out = {}
    out["main"] = t_main()
    out["shift"], ns = t_shift()
    out["abl"], abl_seeds, summ = t_abl()
    out["dev"], dev_seeds = t_dev()
    out["pilot"], pilot_n = t_pilot()
    out["first"] = t_first()
    for k, L in out.items():
        open(os.path.join(OUT, f"tab_synth_{k}.tex"), "w").write("\n".join(L) + "\n")
    meta = dict(abl=summ, abl_seeds=abl_seeds, dev_seeds=dev_seeds, shift_seeds=ns, pilot_seeds=pilot_n,
                main_seeds=seeds_of(RS["t35"], "rsd_pid50"))
    json.dump(meta, open(os.path.join(OUT, "synth_summary.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in meta.items() if k != "abl"}))
