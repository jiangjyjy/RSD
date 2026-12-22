"""Create the job queue of RUNBOOK 7 (priorities 1-6) and runs/schedule.json.
Usage: python make_queue.py --n_pre N --n_ft N --w W --pre_h H --ft_h H --eval_h H"""
import argparse, json, os, time, glob
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
J = os.path.join(ROOT, "jobs")
ap = argparse.ArgumentParser()
for k in ("n_pre", "n_ft", "w"): ap.add_argument(f"--{k}", type=int, required=True)
for k in ("pre_h", "ft_h", "eval_h"): ap.add_argument(f"--{k}", type=float, required=True)
ap.add_argument("--t_start", default="2026-12-07 19:50")
a = ap.parse_args()
t0 = time.mktime(time.strptime(a.t_start, "%Y-%m-%d %H:%M"))
os.makedirs(os.path.join(ROOT, "runs"), exist_ok=True)
json.dump(dict(N_pre=a.n_pre, N_ft=a.n_ft, W=a.w, t_start=t0, deadline=t0 + 168 * 3600,
               est_h=dict(pretrain=a.pre_h, finetune=a.ft_h, eval=a.eval_h)), open(os.path.join(ROOT, "runs", "schedule.json"), "w"), indent=1)
for d in ("pending", "running", "done", "failed"):
    os.makedirs(os.path.join(J, d), exist_ok=True)
existing = {os.path.basename(f) for f in glob.glob(os.path.join(J, "*", "*.json"))}
jobs = []
def add(prio, typ, shift=None, arm=None, slot=0, deps=()):
    name = f"p{prio}_{len(jobs):03d}_{typ}_{shift or 'src'}_{arm or 'x'}_slot{slot}"
    est = {"pretrain": a.pre_h, "finetune": a.ft_h + a.eval_h, "eval_pre": a.eval_h}[typ]
    jobs.append(dict(name=name, type=typ, shift=shift, arm=arm, slot=slot, deps=list(deps), prio=prio, est_h=est))
    return name
pre = {s: add(1, "pretrain", slot=s) for s in (0, 1, 2)}
for s in (0, 1, 2):
    add(2, "eval_pre", "cross", "pre", s, [pre[s]])
for arm in ("rsd", "mt", "sup", "rsd_boost"):
    for s in (0, 1, 2):
        add(2, "finetune", "cross", arm, s, [pre[s]])
for s in (0, 1, 2):
    add(3, "finetune", "cross", "rsd_noU", s, [pre[s]])
for s in (0, 1, 2):
    add(4, "eval_pre", "dose", "pre", s, [pre[s]])
for arm in ("rsd", "mt", "sup", "rsd_boost", "rsd_noU"):
    for s in (0, 1, 2):
        add(4, "finetune", "dose", arm, s, [pre[s]])
for s in (3, 4):
    pre[s] = add(5, "pretrain", slot=s)
for s in (3, 4):
    add(5, "eval_pre", "cross", "pre", s, [pre[s]])
    for arm in ("rsd", "mt", "sup", "rsd_boost", "rsd_noU"):
        add(5, "finetune", "cross", arm, s, [pre[s]])
for s in (0, 1, 2):
    add(6, "eval_pre", "t35", "pre", s, [pre[s]])
for arm in ("rsd", "mt", "sup", "rsd_boost"):
    for s in (0, 1, 2):
        add(6, "finetune", "t35", arm, s, [pre[s]])
n = 0
for j in jobs:
    fn = j["name"] + ".json"
    if fn in existing:
        continue
    json.dump(j, open(os.path.join(J, "pending", fn), "w"), indent=1); n += 1
print(f"{len(jobs)} jobs defined, {n} new written")
