"""Stage 3 completion queue (DECISIONS.md 2026-12-09 02:45). Blocks r0-r4, priorities 14-18.
Writes only jobs that do not exist yet in any queue folder."""
import json, os, glob
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
J = os.path.join(ROOT, "jobs")
sch = json.load(open(os.path.join(ROOT, "runs", "schedule.json")))
E = sch["est_h"]
existing = {os.path.basename(f) for f in glob.glob(os.path.join(J, "*", "*.json"))}
PRE = {0: "p1_000_pretrain_src_x_slot0", 1: "p1_001_pretrain_src_x_slot1", 2: "p1_002_pretrain_src_x_slot2",
       3: "p5_039_pretrain_src_x_slot3", 4: "p5_040_pretrain_src_x_slot4",
       5: "q5_252_pretrain_src_x_slot5", 6: "q5_253_pretrain_src_x_slot6", 7: "q5_254_pretrain_src_x_slot7",
       8: "q5_255_pretrain_src_x_slot8", 9: "q5_256_pretrain_src_x_slot9"}
PW = {s: f"q6_{337 + s}_pretrain_src_x_slotw{s}" for s in range(5)}
for d in list(PRE.values()) + list(PW.values()):
    assert os.path.exists(os.path.join(J, "done", d + ".json")), d
jobs = []


def add(block, typ, shift, arm, slot, dep, wide=False):
    name = f"r{block}_{500 + len(jobs):03d}_{typ}_{shift}_{arm}_slot{slot}"
    est = E["eval"] if typ == "eval_pre" else (E["finetune"] * (2 if wide else 1) + E["eval"])
    jobs.append(dict(name=name, type=typ, shift=shift, arm=arm, slot=slot, deps=[dep], prio=14 + block, est_h=est))


BASE = ["fixmatch", "entmin", "tent"]
ABL = ["rsd_cube", "rsd_remask", "rsd_rev", "rsd_sym", "rsd_noavg", "rsd_pid0", "rsd_pid100"]
MAIN8 = ["sup", "mt", "fixmatch", "entmin", "tent", "rsd", "rsd_boost", "rsd_noU"]
# r0: wide backbone baselines + the two significant ablations
for arm in BASE + ["rsd_sym", "rsd_cube"]:
    for s in range(5):
        add(0, "finetune", "cross_wide", arm, f"w{s}", PW[s], wide=True)
# r1: 10003 seeds 5-9, every main arm
for s in range(5, 10):
    add(1, "eval_pre", "cross2f", "pre", s, PRE[s])
    for arm in MAIN8:
        add(1, "finetune", "cross2f", arm, s, PRE[s])
# r2: 10003 ablations, seeds 0-4
for s in range(5):
    for arm in ABL:
        add(2, "finetune", "cross2f", arm, s, PRE[s])
# r3: baselines on the operator shifts
for shift in ["dose15", "t35", "dose"]:
    for s in range(5):
        for arm in BASE:
            add(3, "finetune", shift, arm, s, PRE[s])
# r4: 10003 ablations, seeds 5-9
for s in range(5, 10):
    for arm in ABL:
        add(4, "finetune", "cross2f", arm, s, PRE[s])

n = 0
for j in jobs:
    fn = j["name"] + ".json"
    if fn in existing:
        continue
    json.dump(j, open(os.path.join(J, "pending", fn), "w"), indent=1); n += 1
from collections import Counter
print(f"{len(jobs)} stage-3 jobs defined, {n} new written", Counter(j["name"][:2] for j in jobs))
print("estimated GPU hours / 3 workers:", round(sum(j["est_h"] for j in jobs) / 3, 1))
