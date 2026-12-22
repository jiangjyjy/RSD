"""Extension study queue (DECISIONS.md, 'Extension study', 2026-12-08). Blocks q1-q6 = priorities 7-12.
Writes only jobs that do not exist yet in any queue folder."""
import json, os, glob
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
J = os.path.join(ROOT, "jobs")
sch = json.load(open(os.path.join(ROOT, "runs", "schedule.json")))
E = sch["est_h"]
existing = {os.path.basename(f) for f in glob.glob(os.path.join(J, "*", "*.json"))}
PRE = {0: "p1_000_pretrain_src_x_slot0", 1: "p1_001_pretrain_src_x_slot1", 2: "p1_002_pretrain_src_x_slot2",
       3: "p5_039_pretrain_src_x_slot3", 4: "p5_040_pretrain_src_x_slot4"}
jobs = []


def add(block, typ, shift=None, arm=None, slot=0, deps=(), arch=None):
    name = f"q{block}_{100 + len(jobs):03d}_{typ}_{shift or 'src'}_{arm or 'x'}_slot{slot}"
    est = {"pretrain": E["pretrain"] * (3 if arch == "wide" else 1), "finetune": E["finetune"] + E["eval"],
           "eval_pre": E["eval"]}[typ]
    j = dict(name=name, type=typ, shift=shift, arm=arm, slot=slot, deps=list(deps), prio=6 + block, est_h=est)
    if arch:
        j["arch"] = arch
    jobs.append(j)
    return name


MAIN = ["sup", "mt", "rsd", "rsd_boost", "rsd_noU"]
BASE = ["fixmatch", "entmin", "tent"]
ABL = ["rsd_cube", "rsd_remask", "rsd_rev", "rsd_sym", "rsd_noavg", "rsd_pid0", "rsd_pid100"]
S5 = range(5)
# q1: cross baselines + ablations, seeds 0-4
for arm in BASE + ABL:
    for s in S5:
        add(1, "finetune", "cross", arm, s, [PRE[s]])
# q2: second target
for s in S5:
    add(2, "eval_pre", "cross2", "pre", s, [PRE[s]])
for arm in MAIN + BASE:
    for s in S5:
        add(2, "finetune", "cross2", arm, s, [PRE[s]])
# q3: 5 seeds on dose and t35
for s in (3, 4):
    add(3, "eval_pre", "dose", "pre", s, [PRE[s]])
    for arm in MAIN:
        add(3, "finetune", "dose", arm, s, [PRE[s]])
    add(3, "eval_pre", "t35", "pre", s, [PRE[s]])
    for arm in ["sup", "mt", "rsd", "rsd_boost"]:
        add(3, "finetune", "t35", arm, s, [PRE[s]])
for s in S5:
    add(3, "finetune", "t35", "rsd_noU", s, [PRE[s]])
# q4: milder dose shift
for s in S5:
    add(4, "eval_pre", "dose15", "pre", s, [PRE[s]])
for arm in MAIN:
    for s in S5:
        add(4, "finetune", "dose15", arm, s, [PRE[s]])
# q5: seeds 5-9 on cross, every arm
for s in range(5, 10):
    PRE[s] = add(5, "pretrain", slot=s)
for s in range(5, 10):
    add(5, "eval_pre", "cross", "pre", s, [PRE[s]])
    for arm in MAIN + BASE + ABL:
        add(5, "finetune", "cross", arm, s, [PRE[s]])
# q6: wide backbone
PW = {}
for s in S5:
    PW[s] = add(6, "pretrain", slot=f"w{s}", arch="wide")
for s in S5:
    add(6, "eval_pre", "cross_wide", "pre", f"w{s}", [PW[s]])
    for arm in MAIN:
        add(6, "finetune", "cross_wide", arm, f"w{s}", [PW[s]])

n = 0
for j in jobs:
    fn = j["name"] + ".json"
    if fn in existing:
        continue
    json.dump(j, open(os.path.join(J, "pending", fn), "w"), indent=1); n += 1
print(f"{len(jobs)} extension jobs defined, {n} new written")
from collections import Counter
print(Counter(j["name"][:2] for j in jobs))
