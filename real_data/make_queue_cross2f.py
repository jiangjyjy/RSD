"""cross2f block (DECISIONS.md 2026-12-08 04:40): the q2 design on the spectrally matched 10003 volumes, run before
the remaining raw-cross2 jobs, which are renamed q9_* (priority 13) and kept, not removed."""
import json, os, glob
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
J = os.path.join(ROOT, "jobs")
assert os.path.exists(os.path.join(J, "STOP")), "touch jobs/STOP first"
sch = json.load(open(os.path.join(ROOT, "runs", "schedule.json"))); E = sch["est_h"]
existing = {os.path.basename(f) for f in glob.glob(os.path.join(J, "*", "*.json"))}
PRE = {0: "p1_000_pretrain_src_x_slot0", 1: "p1_001_pretrain_src_x_slot1", 2: "p1_002_pretrain_src_x_slot2",
       3: "p5_039_pretrain_src_x_slot3", 4: "p5_040_pretrain_src_x_slot4"}
# 1) raw cross2 jobs that have not started: move behind everything else
moved = 0
for f in sorted(glob.glob(os.path.join(J, "pending", "q2_*.json"))):
    j = json.load(open(f))
    j["name"] = "q9" + j["name"][2:]; j["prio"] = 13
    json.dump(j, open(os.path.join(J, "pending", j["name"] + ".json"), "w"), indent=1)
    os.remove(f); moved += 1
# 2) cross2f block
jobs = []
def add(typ, arm, slot):
    name = f"q2f_{400 + len(jobs):03d}_{typ}_cross2f_{arm}_slot{slot}"
    est = E["eval"] if typ == "eval_pre" else E["finetune"] + E["eval"]
    jobs.append(dict(name=name, type=typ, shift="cross2f", arm=arm, slot=slot, deps=[PRE[slot]], prio=8, est_h=est))
for s in range(5):
    add("eval_pre", "pre", s)
for arm in ["sup", "mt", "rsd", "rsd_boost", "rsd_noU", "fixmatch", "entmin", "tent"]:
    for s in range(5):
        add("finetune", arm, s)
n = 0
for j in jobs:
    if j["name"] + ".json" not in existing:
        json.dump(j, open(os.path.join(J, "pending", j["name"] + ".json"), "w"), indent=1); n += 1
print(f"moved {moved} raw cross2 jobs to q9_*; wrote {n} cross2f jobs")
