"""data/manifest.json: per-dataset geometry (deposited vs measured tilt), voxel size, noise s.d., transposition;
per-tomogram tilt ranges; shift parameters; generates the dose and t35 target tomograms once (fixed seeds).
Usage: python prep_manifest.py czii   (CZII part + dose/t35)   |   python prep_manifest.py cross"""
from paths import RSD_ROOT, RSD_SCRATCH
import json, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rsd_ops_ref as R
import rsd_torch as T
D = f"{RSD_ROOT}/data"; VOL = f"{RSD_SCRATCH}/data/vol"; LOGS = f"{RSD_ROOT}/logs"
MF = f"{D}/manifest.json"
CROP = 96


def measured_range(v):
    from scipy.ndimage import median_filter
    c, p = R.wedge_profile(v)
    p = median_filter(p, size=5, mode="nearest")             # suppress single-bin dips of the noisy profile
    inner = np.median(p[np.abs(c) < 20]); outer = np.median(p[np.abs(c) > 70])
    on = p > (inner + outer) / 2
    w = c[1] - c[0]
    idx = np.where(on)[0]
    return [float(c[idx.min()] - w / 2), float(c[idx.max()] + w / 2)]


def load(key):
    return np.load(f"{VOL}/{key}.npy").astype(np.float32)


def main(part):
    sel = json.load(open(f"{D}/selected.json")); sp = json.load(open(f"{D}/splits.json"))
    mf = json.load(open(MF)) if os.path.exists(MF) else dict(datasets={}, tomograms={}, shifts={})
    group = "czii" if part == "czii" else "cross"
    keys = [k for k, r in sel.items() if r["group"] == group]
    missing = [k for k in keys if not os.path.exists(f"{VOL}/{k}.json")]
    if missing:
        print("missing", missing); sys.exit(1)
    for k in keys:
        r = sel[k]; j = json.load(open(f"{VOL}/{k}.json"))["meta"]
        v = load(k)
        mf["tomograms"][k] = dict(dataset=r["dataset"], run=r["run"], tilt_deposited=r["tilt"],
                                  tilt_use=[round(r["tilt"][0], 2), round(r["tilt"][1], 2)], shape=j["shape"],
                                  voxel_out=j["voxel_out"], voxel_in=r["voxel"], transpose=None,
                                  noise_sd=R.noise_sd_estimate(v), n_points=j.get("n_points"))
    names = sp[group]
    if group == "czii":
        geo_keys = [k for k in keys if sel[k]["run"] in sp["czii"]["source_train"]][:3]
        src_noise = [mf["tomograms"][k]["noise_sd"] for k in keys if sel[k]["run"] in sp["czii"]["source_train"]]
    else:
        geo_keys = [k for k in keys if sel[k]["run"] in sp["cross"]["target_dev"] + sp["cross"]["target_test"]][:3]
        src_noise = [mf["tomograms"][k]["noise_sd"] for k in keys if sel[k]["run"] in sp["cross"]["unlabeled"]]
    meas = {k: measured_range(load(k)) for k in geo_keys}
    dep = [sel[k]["tilt"] for k in keys]
    mf["datasets"][group] = dict(
        dataset_ids=sorted({sel[k]["dataset"] for k in keys}), voxel_in=sel[keys[0]]["voxel"], voxel_out=20.0,
        tilt_deposited_mean=[float(np.mean([d[0] for d in dep])), float(np.mean([d[1] for d in dep]))],
        tilt_measured={k: v for k, v in meas.items()}, tilt_axis="y (verified by wedge_profile; no transposition)",
        transpose=None, noise_sd=float(np.mean(src_noise)), noise_sd_method="noise_sd_estimate fallback (outer shell |k|>0.4); no odd/even halves on the Portal",
        n_tomograms=len(keys), reconstruction="WBP, AreTomo3, CTF-corrected ('filtered' on the Portal), not denoised")
    if group == "czii":
        sd_src = mf["datasets"]["czii"]["noise_sd"]
        tkeys = [k for k in keys if sel[k]["run"] in sp["czii"]["unlabeled"] + sp["czii"]["target_dev"] + sp["czii"]["target_test"]]
        dose = dict(tilt={}, extra_sd={}, f={}, sd_src=sd_src, seeds={})
        t35 = dict(tilt={}, seeds={})
        for i, k in enumerate(sorted(tkeys)):
            v = torch.from_numpy(load(k)).cuda()
            lo, hi = mf["tomograms"][k]["tilt_use"]
            f = float(T.support_mask(tuple(v.shape), lo, hi, "cuda").mean())
            s = float(np.sqrt(8.0 / f) * sd_src)
            g = torch.Generator(device="cuda"); g.manual_seed(50000 + i)
            d = T.degrade(v, lo, hi, s, g)
            np.save(f"{VOL}/dose__{k}.npy", d.half().cpu().numpy())
            dose["tilt"][k] = [lo, hi]; dose["extra_sd"][k] = s; dose["f"][k] = f; dose["seeds"][k] = 50000 + i
            lo35, hi35 = max(lo, -35.0), min(hi, 35.0)
            d = T.degrade(v, lo35, hi35, 0.0, None)
            np.save(f"{VOL}/t35__{k}.npy", d.half().cpu().numpy())
            t35["tilt"][k] = [lo35, hi35]
        lo_s, hi_s = mf["datasets"]["czii"]["tilt_deposited_mean"]
        for name, sh, sd_t, tgt in (("dose", dose, 3 * sd_src, (lo_s, hi_s)), ("t35", t35, sd_src, (max(lo_s, -35), min(hi_s, 35)))):
            rng_ = [max(lo_s, tgt[0]), min(hi_s, tgt[1])]
            f = float(T.support_mask((CROP,) * 3, rng_[0], rng_[1], "cpu").mean())
            sh.update(src_tgt_range=rng_, sd_tgt=sd_t, f_crop=f, s_tgt=float(np.sqrt(max(sd_t ** 2 - sd_src ** 2, 0) / f)),
                      note="sd_tgt by construction (dose: 3x source noise; t35: unchanged)")
            mf["shifts"][name] = sh
    else:
        sd_src = mf["datasets"]["czii"]["noise_sd"]; sd_t = mf["datasets"]["cross"]["noise_sd"]
        lo_s, hi_s = mf["datasets"]["czii"]["tilt_deposited_mean"]; lo_t, hi_t = mf["datasets"]["cross"]["tilt_deposited_mean"]
        rng_ = [max(lo_s, lo_t), min(hi_s, hi_t)]
        f = float(T.support_mask((CROP,) * 3, rng_[0], rng_[1], "cpu").mean())
        mf["shifts"]["cross"] = dict(src_tgt_range=rng_, sd_src=sd_src, sd_tgt=sd_t, f_crop=f,
                                     s_tgt=float(np.sqrt(max(sd_t ** 2 - sd_src ** 2, 0) / f)),
                                     tilt={k: mf["tomograms"][k]["tilt_use"] for k in keys})
    json.dump(mf, open(MF, "w"), indent=1)
    print(json.dumps(mf["datasets"][group], indent=1))
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk not in ("tilt", "extra_sd", "f", "seeds")} for k, v in mf["shifts"].items()}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
