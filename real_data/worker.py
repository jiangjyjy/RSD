"""Queue worker. Jobs move jobs/pending -> jobs/running -> jobs/done by atomic renames; a worker first resumes any job
it owned before a crash, then takes the first pending job (sorted by name = priority) whose dependencies are done.
Usage: python worker.py --wid 0"""
import argparse, fcntl, glob, json, os, shutil, sys, time, traceback
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import torch
torch.set_num_threads(2)
import rsd_real as M

ROOT = M.ROOT
JOBS = os.path.join(ROOT, "jobs")
for d in ("pending", "running", "done", "failed"):
    os.makedirs(os.path.join(JOBS, d), exist_ok=True)
SEEDMAP = os.path.join(M.RUNS, "seedmap.json")
SCHED = os.path.join(M.RUNS, "schedule.json")
LOCK = os.path.join(M.RUNS, ".lock")


class Locked:
    def __enter__(self):
        self.f = open(LOCK, "a"); fcntl.flock(self.f, fcntl.LOCK_EX); return self

    def __exit__(self, *a):
        fcntl.flock(self.f, fcntl.LOCK_UN); self.f.close()


def schedule():
    return json.load(open(SCHED))


def arch_of(j):
    """Wide-backbone jobs: arch 'wide' (pretraining) or a shift ending in '_wide'. Their slots are 'w<k>' and their
    seeds are tracked separately from the base backbone's in the same seedmap."""
    return "wide" if j.get("arch") == "wide" or (j.get("shift") or "").endswith("_wide") else "base"


def predir(arch):
    return "pre" if arch == "base" else "pre_wide"


def seed_of(slot):
    with Locked():
        sm = json.load(open(SEEDMAP)) if os.path.exists(SEEDMAP) else {}
        if str(slot) not in sm:
            sm[str(slot)] = int(str(slot).lstrip("w")); M.atomic_json(sm, SEEDMAP)
        return sm[str(slot)]


def replace_seed(slot, bad_seed, ap, arch="base"):
    """Seed exclusion rule: source-dev AP < 0.1 -> next unused seed; checked before any target evaluation."""
    wide = arch != "base"
    ek = "excluded_list_wide" if wide else "excluded_list"
    with Locked():
        sm = json.load(open(SEEDMAP))
        excl = sm.get(ek, [])
        used = {v for k, v in sm.items() if not k.startswith("excluded") and k.startswith("w") == wide} | set(excl)
        new = 0
        while new in used:
            new += 1
        sm[str(slot)] = new
        sm[ek] = excl + [bad_seed]
        M.atomic_json(sm, SEEDMAP)
    src = os.path.join(M.RUNS, predir(arch), f"seed{bad_seed}")
    dst = os.path.join(M.RESULTS, "invalid", f"{predir(arch)}_seed{bad_seed}")
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.exists(src):
        shutil.move(src, dst)
    with open(os.path.join(ROOT, "DECISIONS.md"), "a") as f:
        f.write(f"\n- {time.strftime('%Y-%m-%d %H:%M')} (automatic) Seed exclusion: slot {slot} seed {bad_seed} source "
                f"model has source-dev AP {ap:.3f} < 0.1; replaced by seed {new} (rule of RUNBOOK Section 0). "
                f"The run was moved to results/invalid/pre_seed{bad_seed}. No target evaluation had been made for it.\n")
    return new


def merge_result(shift, seed, arm, rec):
    d = os.path.join(M.RESULTS, shift); os.makedirs(os.path.join(d, "parts"), exist_ok=True)
    M.atomic_json(rec, os.path.join(d, "parts", f"seed{seed}_{arm}.json"))
    with Locked():
        f = os.path.join(d, f"seed{seed}.json")
        res = json.load(open(f)) if os.path.exists(f) else {}
        res[arm] = rec
        M.atomic_json(res, f)


class Worker:
    def __init__(self, wid):
        self.wid = wid
        self.hbf = os.path.join(M.LOGS, f"hb_w{wid}.json")
        self.logf = os.path.join(M.LOGS, f"worker{wid}.log")
        self.job = None

    def hb(self, step=None, steps=None, sps=None):
        M.atomic_json(dict(wid=self.wid, pid=os.getpid(), time=time.time(), job=self.job, step=step, steps=steps,
                           it_s=sps), self.hbf)

    def claim(self):
        mine = []
        for f in sorted(glob.glob(os.path.join(JOBS, "running", "*.json"))):
            try:
                j = json.load(open(f))
            except Exception:
                continue
            if j.get("owner") == self.wid:
                mine.append(f)
        if mine:
            return mine[0]
        done = {os.path.basename(f)[:-5] for f in glob.glob(os.path.join(JOBS, "done", "*.json"))}
        sch = schedule()
        deadline = sch.get("deadline", 1e18)
        for f in sorted(glob.glob(os.path.join(JOBS, "pending", "*.json"))):
            try:
                j = json.load(open(f))
            except Exception:
                continue
            if not all(d in done for d in j.get("deps", [])):
                continue
            if not M.shift_ready(j.get("shift")):
                continue                                    # data for this shift not downloaded/prepared yet
            est = j.get("est_h", 0) * 3600
            if time.time() + est > deadline:
                continue                                    # never start a job that cannot finish in time
            dst = os.path.join(JOBS, "running", os.path.basename(f))
            try:
                os.rename(f, dst)
            except FileNotFoundError:
                continue
            j["owner"] = self.wid; j["started"] = time.time()
            M.atomic_json(j, dst)
            return dst
        return None

    def run(self, path):
        j = json.load(open(path)); name = os.path.basename(path)[:-5]; self.job = name
        jl = os.path.join(M.LOGS, "jobs", f"{name}.log"); os.makedirs(os.path.dirname(jl), exist_ok=True)
        M.log(f"[w{self.wid}] start {name}", self.logf)
        self.hb()
        sch = schedule()
        arch = arch_of(j)
        M.set_arch(arch)
        PRE = predir(arch)
        if j["type"] == "pretrain":
            while True:
                seed = seed_of(j["slot"])
                out = os.path.join(M.RUNS, PRE, f"seed{seed}")
                final = os.path.join(out, "model.pt")
                if not os.path.exists(final):
                    t0 = time.time()
                    model, _ = M.pretrain(seed, sch["N_pre"], out, jl, hb=self.hb)
                    torch.save(dict(model=model.state_dict(), seed=seed, steps=sch["N_pre"]), final)
                    ap = M.eval_srcdev_ap(model)
                    M.atomic_json(dict(seed=seed, srcdev_AP=ap, steps=sch["N_pre"], time_h=(time.time() - t0) / 3600),
                                  os.path.join(out, "srcdev.json"))
                info = json.load(open(os.path.join(out, "srcdev.json")))
                M.log(f"[w{self.wid}] pretrain slot {j['slot']} seed {seed} srcdev AP {info['srcdev_AP']:.3f}", jl)
                if info["srcdev_AP"] >= 0.1:
                    break
                replace_seed(j["slot"], seed, info["srcdev_AP"], arch)
        elif j["type"] == "eval_pre":
            seed = seed_of(j["slot"])
            model = M.UNet3D().to(M.DEV)
            model.load_state_dict(torch.load(os.path.join(M.RUNS, PRE, f"seed{seed}", "model.pt"),
                                             map_location=M.DEV, weights_only=False)["model"])
            t0 = time.time()
            r = M.eval_model(model, j["shift"])
            r.update(time_h=0.0, steps=0, eval_h=(time.time() - t0) / 3600)
            merge_result(j["shift"], seed, "pre", r)
        elif j["type"] == "finetune":
            seed = seed_of(j["slot"])
            out = os.path.join(M.RUNS, j["shift"], j["arm"], f"seed{seed}")
            final = os.path.join(out, "model.pt")
            src = os.path.join(M.RUNS, PRE, f"seed{seed}", "model.pt")
            if not os.path.exists(final):
                t0 = time.time()
                model, n, dt = M.finetune(j["shift"], j["arm"], seed, src, sch["N_ft"], out, jl, hb=self.hb)
                prev = json.load(open(os.path.join(out, "time.json"))) if os.path.exists(os.path.join(out, "time.json")) else {"time_h": 0}
                th = prev["time_h"] + (time.time() - t0) / 3600
                torch.save(dict(model=model.state_dict(), seed=seed, steps=sch["N_ft"], time_h=th), final)
                M.atomic_json(dict(time_h=th), os.path.join(out, "time.json"))
            else:
                model = M.UNet3D().to(M.DEV)
                model.load_state_dict(torch.load(final, map_location=M.DEV, weights_only=False)["model"])
            th = json.load(open(os.path.join(out, "time.json")))["time_h"]
            t0 = time.time()
            r = M.eval_model(model, j["shift"])
            r.update(time_h=th, steps=sch["N_ft"], eval_h=(time.time() - t0) / 3600)
            merge_result(j["shift"], seed, j["arm"], r)
            M.log(f"[w{self.wid}] {j['shift']}/{j['arm']}/s{seed} AP plain {r['plain'][j['shift']]['AP']:.3f} "
                  f"tta {r['tta'][j['shift']]['AP']:.3f}", jl)
        j["finished"] = time.time()
        M.atomic_json(j, path)
        os.rename(path, os.path.join(JOBS, "done", os.path.basename(path)))
        M.log(f"[w{self.wid}] done {name} ({(j['finished'] - j['started']) / 60:.1f} min)", self.logf)
        self.job = None
        torch.cuda.empty_cache()

    def loop(self):
        idle = 0
        while True:
            if os.path.exists(os.path.join(JOBS, "STOP")):
                M.log(f"[w{self.wid}] STOP file present, exiting", self.logf); return
            need = float(os.environ.get("RSD_MINFREE_GB", 0))      # shared GPU (stage 6): wait for free memory, no effect on results
            if need and torch.cuda.mem_get_info()[0] / 2**30 < need:
                self.hb(); time.sleep(20 + 7 * self.wid); continue
            p = self.claim()
            if p is None:
                self.hb()
                if not glob.glob(os.path.join(JOBS, "pending", "*.json")) and not glob.glob(os.path.join(JOBS, "running", "*.json")):
                    M.log(f"[w{self.wid}] queue empty, exiting", self.logf); return
                time.sleep(20); idle += 1
                continue
            try:
                self.run(p)
            except Exception:
                tb = traceback.format_exc()
                M.log(f"[w{self.wid}] FAILED {os.path.basename(p)}\n{tb}", self.logf)
                j = json.load(open(p)); j["fails"] = j.get("fails", 0) + 1; j.pop("owner", None)
                M.atomic_json(j, p)
                dst = "pending" if j["fails"] < 3 else "failed"
                os.rename(p, os.path.join(JOBS, dst, os.path.basename(p)))
                self.job = None
                torch.cuda.empty_cache()
                time.sleep(10)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--wid", type=int, required=True)
    a = ap.parse_args()
    Worker(a.wid).loop()
