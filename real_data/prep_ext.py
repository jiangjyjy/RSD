"""Extension study data preparation.
  python prep_ext.py dose15   generate the dose15 target tomograms (total noise 1.5x the source estimate) + manifest
  python prep_ext.py cross2   wait for the 10003 tomograms, check geometry, write the cross2 part of the manifest
Same construction as prep_manifest.py; fixed seeds 60000 + i for dose15."""
import json, os, sys, time
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rsd_ops_ref as R
import rsd_torch as T
from prep_manifest import measured_range, load, D, VOL, LOGS, MF, CROP


def save_mf(mf):
    tmp = MF + ".tmp"
    json.dump(mf, open(tmp, "w"), indent=1)
    os.replace(tmp, MF)


def dose15():
    mf = json.load(open(MF)); sel = json.load(open(f"{D}/selected.json")); sp = json.load(open(f"{D}/splits.json"))
    sd_src = mf["datasets"]["czii"]["noise_sd"]
    keys = [k for k, r in sel.items() if r["group"] == "czii"]
    tkeys = sorted(k for k in keys if sel[k]["run"] in sp["czii"]["unlabeled"] + sp["czii"]["target_dev"] + sp["czii"]["target_test"])
    sh = dict(tilt={}, extra_sd={}, f={}, sd_src=sd_src, seeds={})
    for i, k in enumerate(tkeys):
        v = torch.from_numpy(load(k)).cuda()
        lo, hi = mf["tomograms"][k]["tilt_use"]
        f = float(T.support_mask(tuple(v.shape), lo, hi, "cuda").mean())
        s = float(np.sqrt(1.25 / f) * sd_src)
        g = torch.Generator(device="cuda"); g.manual_seed(60000 + i)
        d = T.degrade(v, lo, hi, s, g)
        np.save(f"{VOL}/dose15__{k}.npy", d.half().cpu().numpy())
        sh["tilt"][k] = [lo, hi]; sh["extra_sd"][k] = s; sh["f"][k] = f; sh["seeds"][k] = 60000 + i
    lo_s, hi_s = mf["datasets"]["czii"]["tilt_deposited_mean"]
    rng_ = [lo_s, hi_s]
    fc = float(T.support_mask((CROP,) * 3, rng_[0], rng_[1], "cpu").mean())
    sd_t = 1.5 * sd_src
    sh.update(src_tgt_range=rng_, sd_tgt=sd_t, f_crop=fc, s_tgt=float(np.sqrt(max(sd_t ** 2 - sd_src ** 2, 0) / fc)),
              note="extension study: total noise 1.5x the source estimate")
    mf = json.load(open(MF)); mf["shifts"]["dose15"] = sh; save_mf(mf)
    print(json.dumps({k: v for k, v in sh.items() if k not in ("tilt", "extra_sd", "f", "seeds")}, indent=1))


def cross2():
    import geometry as G
    sel = json.load(open(f"{D}/selected.json")); sp = json.load(open(f"{D}/splits.json"))
    keys = [k for k, r in sel.items() if r["group"] == "cross2"]
    ann = [f"10003_{n}" for n in sp["cross2"]["target_dev"] + sp["cross2"]["target_test"]]
    while not all(os.path.exists(f"{VOL}/{k}.json") for k in keys):
        time.sleep(30)
    g = ann[:3]
    res = G.check(g, "cross2"); G.overlay(g[0], "cross2")
    json.dump(res, open(f"{LOGS}/wedge_check_cross2.json", "w"), indent=1)
    ok = all(r["contrast_y"] > r["contrast_x"] and r["range_axis_y"] and r["range_axis_y"][0] < -45 and r["range_axis_y"][1] > 45
             for r in res.values())
    print(time.ctime(), "geometry", json.dumps(res), "OK" if ok else "FAILED", flush=True)
    if not ok:
        open(f"{LOGS}/CROSS2_GEOMETRY_FAILED", "w").write(json.dumps(res, indent=1)); sys.exit(1)
    mf = json.load(open(MF))
    for k in keys:
        r = sel[k]; j = json.load(open(f"{VOL}/{k}.json"))["meta"]
        mf["tomograms"][k] = dict(dataset=r["dataset"], run=r["run"], tilt_deposited=r["tilt"],
                                  tilt_use=[round(r["tilt"][0], 2), round(r["tilt"][1], 2)], shape=j["shape"],
                                  voxel_out=j["voxel_out"], voxel_in=r["voxel"], transpose=None,
                                  noise_sd=R.noise_sd_estimate(load(k)), n_points=j.get("n_points"))
    meas = {k: measured_range(load(k)) for k in g}
    dep = [sel[k]["tilt"] for k in keys]
    unl = [f"10003_{n}" for n in sp["cross2"]["unlabeled"]]
    mf["datasets"]["cross2"] = dict(
        dataset_ids=[10003], voxel_in=sel[keys[0]]["voxel"], voxel_out=20.0,
        tilt_deposited_mean=[float(np.mean([d[0] for d in dep])), float(np.mean([d[1] for d in dep]))],
        tilt_measured=meas, tilt_axis="y (verified by wedge_profile; no transposition)", transpose=None,
        noise_sd=float(np.mean([mf["tomograms"][k]["noise_sd"] for k in unl])),
        noise_sd_method="noise_sd_estimate fallback (outer shell |k|>0.4); no odd/even halves on the Portal",
        n_tomograms=len(keys), reconstruction="Fourier-space reconstruction, CTF-corrected ('raw' on the Portal), not denoised")
    sd_src = mf["datasets"]["czii"]["noise_sd"]; sd_t = mf["datasets"]["cross2"]["noise_sd"]
    lo_s, hi_s = mf["datasets"]["czii"]["tilt_deposited_mean"]; lo_t, hi_t = mf["datasets"]["cross2"]["tilt_deposited_mean"]
    rng_ = [max(lo_s, lo_t), min(hi_s, hi_t)]
    f = float(T.support_mask((CROP,) * 3, rng_[0], rng_[1], "cpu").mean())
    mf["shifts"]["cross2"] = dict(src_tgt_range=rng_, sd_src=sd_src, sd_tgt=sd_t, f_crop=f,
                                  s_tgt=float(np.sqrt(max(sd_t ** 2 - sd_src ** 2, 0) / f)),
                                  tilt={k: mf["tomograms"][k]["tilt_use"] for k in keys})
    save_mf(mf)
    print(json.dumps(mf["datasets"]["cross2"], indent=1)); print(json.dumps({k: v for k, v in mf["shifts"]["cross2"].items() if k != "tilt"}))


if __name__ == "__main__":
    {"dose15": dose15, "cross2": cross2}[sys.argv[1]]()
