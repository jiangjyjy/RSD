"""Stage 5 queue (DECISIONS.md 2026-12-15 Stage 5 plan). 10003 first (prio 20), then 10426 (prio 21).
Writes only jobs that do not exist yet in any queue folder."""
import json, os, glob
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
J = os.path.join(ROOT, "jobs")
E = json.load(open(os.path.join(ROOT, "runs", "schedule.json")))["est_h"]
existing = {os.path.basename(f) for f in glob.glob(os.path.join(J, "*", "*.json"))}
PRE = {0: "p1_000_pretrain_src_x_slot0", 1: "p1_001_pretrain_src_x_slot1", 2: "p1_002_pretrain_src_x_slot2",
       3: "p5_039_pretrain_src_x_slot3", 4: "p5_040_pretrain_src_x_slot4",
       5: "q5_252_pretrain_src_x_slot5", 6: "q5_253_pretrain_src_x_slot6", 7: "q5_254_pretrain_src_x_slot7",
       8: "q5_255_pretrain_src_x_slot8", 9: "q5_256_pretrain_src_x_slot9"}
for d in PRE.values():
    assert os.path.exists(os.path.join(J, "done", d + ".json")), d
jobs = []


def add(block, shift, arm, s):
    name = f"t{block}_{700 + len(jobs):03d}_finetune_{shift}_{arm}_slot{s}"
    jobs.append(dict(name=name, type="finetune", shift=shift, arm=arm, slot=s, deps=[PRE[s]], prio=20 + block,
                     est_h=E["finetune"] + E["eval"]))


for s in range(10):                      # seed-major so partial results stay balanced across arms
    for arm in ("rsd_strong", "rsd_srcdeg", "mt_strong", "rsd_cube_strong"):
        add(0, "cross2f", arm, s)
for s in range(10):
    for arm in ("rsd_strong", "rsd_srcdeg", "mt_strong"):
        add(1, "cross", arm, s)
n = 0
for j in jobs:
    fn = j["name"] + ".json"
    if fn in existing:
        continue
    json.dump(j, open(os.path.join(J, "pending", fn), "w"), indent=1); n += 1
print(f"{len(jobs)} stage-5 jobs defined, {n} new written; est. hours / 3 workers:",
      round(sum(j["est_h"] for j in jobs) / 3, 1))
