"""Stage 5 smoke test: 30 fine-tuning steps of each new arm on 10003 seed 0, into /tmp (no results written)."""
import os, shutil, rsd_real as M
M.set_arch("base")
for arm in ("rsd_strong", "rsd_srcdeg", "mt_strong", "rsd_cube_strong", "mt"):
    out = f"/tmp/smoke5/{arm}"; shutil.rmtree(out, ignore_errors=True); os.makedirs(out)
    _, n, dt = M.finetune("cross2f", arm, 0, os.path.join(M.RUNS, "pre", "seed0", "model.pt"), 30, out, "/tmp/smoke5/log.txt")
    print(arm, n, "steps", round(dt, 1), "s", flush=True)
