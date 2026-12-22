"""Stage 6 preparation. Usage: python stage6_prep.py GROUP   (cross3 | cross4)
Geometry (tilt axis, sign of the range), polarity on dev, manifest, spectral filter (recipe of spec_match.py)."""
import json, os, sys, time, fcntl
import numpy as np, scipy.fft as sf
from scipy.ndimage import gaussian_filter
import rsd_ops_ref as R, rsd_torch as T, geometry as G, spec_match as SM, rsd_real as M
from prep_ext import MF, D, CROP
g = sys.argv[1]; sh = g + "f"
np.fft.fftn = lambda v: sf.fftn(np.asarray(v, np.float32), workers=5)
np.fft.ifftn = lambda v: sf.ifftn(v, workers=5)
sel = json.load(open(f"{D}/selected.json")); keys = [k for k, r in sel.items() if r["group"] == g]
unl, dev, test, _ = M.shift_sets(g)
rep = dict(group=g)
geo = G.check(keys, g); G.overlay(dev[0], g)
def err(sign):
    e = 0
    for k in keys:
        m = geo[k]["range_axis_y"]
        if m:
            lo, hi = sel[k]["tilt"]
            if sign < 0: lo, hi = -hi, -lo
            e += abs(m[0] - lo) + abs(m[1] - hi)
    return e
rep["geometry"] = geo; rep["fit_deposited"] = err(1); rep["fit_mirrored"] = err(-1)
sign = -1 if rep["fit_mirrored"] < rep["fit_deposited"] else 1; rep["tilt_sign"] = sign
rep["axis_ok"] = all(v["contrast_y"] > v["contrast_x"] for v in geo.values())
def pol(k):
    j = json.load(open(f"{M.VOL}/{k}.json")); v = gaussian_filter(SM.load(k), 2)
    P = np.round(np.asarray(j["points"])).astype(int); P = np.clip(P, 0, np.array(v.shape) - 1)
    return float((v[tuple(P.T)].mean() - v.mean()))
rep["polarity_dev"] = {k: pol(k) for k in dev}; rep["polarity_src"] = {k: pol(k) for k in M.src_keys("source_dev")}
flip = -1.0 if np.mean(list(rep["polarity_dev"].values())) * np.mean(list(rep["polarity_src"].values())) < 0 else 1.0
rep["polarity_flip"] = flip
S = np.mean([SM.spectrum(SM.load(k)) for k in M.src_keys("source_train")[:8]], 0)
A = np.mean([SM.spectrum(SM.load(k)) for k in unl], 0)
ratio = S / np.maximum(A, 1e-12); H = np.clip(ratio / ratio[1:].max(), 0, 1); H[0] = 1.0
json.dump(dict(H=H.tolist(), src=S.tolist(), tgt=A.tolist(), tgt_keys=unl, nb=SM.NB), open(f"{M.LOGS}/{sh}_filter.json", "w"), indent=1)
sd, sd_raw = {}, {}
for k in keys:
    v = SM.load(k); sd_raw[k] = float(R.noise_sd_estimate(v)); w = SM.apply(v, H) * flip; sd[k] = float(R.noise_sd_estimate(w))
    np.save(f"{M.VOL}/{sh}__{k}.tmp.npy", w.astype(np.float16)); os.replace(f"{M.VOL}/{sh}__{k}.tmp.npy", f"{M.VOL}/{sh}__{k}.npy")
    print(time.ctime(), "wrote", sh, k, w.shape, round(sd[k], 3), flush=True)
tilt = {k: [round(x, 2) for x in (sel[k]["tilt"] if sign > 0 else [-sel[k]["tilt"][1], -sel[k]["tilt"][0]])] for k in keys}
with open(MF + ".lock", "w") as lk:
    fcntl.flock(lk, fcntl.LOCK_EX); mf = json.load(open(MF))
    for k in keys:
        j = json.load(open(f"{M.VOL}/{k}.json"))["meta"]
        mf["tomograms"][k] = dict(dataset=sel[k]["dataset"], run=sel[k]["run"], tilt_deposited=sel[k]["tilt"], tilt_use=tilt[k],
            shape=j["shape"], voxel_out=j["voxel_out"], voxel_in=sel[k]["voxel"], transpose=None, noise_sd=sd_raw[k], n_points=j.get("n_points"))
    lo_s, hi_s = mf["datasets"]["czii"]["tilt_deposited_mean"]; lo_t, hi_t = np.mean([tilt[k] for k in keys], 0)
    rng = [float(max(lo_s, lo_t)), float(min(hi_s, hi_t))]; f = float(T.support_mask((CROP,) * 3, rng[0], rng[1], "cpu").mean())
    ss = mf["datasets"]["czii"]["noise_sd"]; st = float(np.mean([sd[k] for k in unl]))
    mf["shifts"][sh] = dict(src_tgt_range=rng, sd_src=ss, sd_tgt=st, f_crop=f, s_tgt=float(np.sqrt(max(st**2 - ss**2, 0) / f)), tilt=tilt,
        note=f"{sel[keys[0]]['dataset']} after the spectral-shape filter (logs/{sh}_filter.json)")
    json.dump(mf, open(MF + ".tmp", "w"), indent=1); os.replace(MF + ".tmp", MF)
rep["shift"] = {k: v for k, v in mf["shifts"][sh].items() if k != "tilt"}
json.dump(rep, open(f"{M.LOGS}/{sh}_prep.json", "w"), indent=1); print(json.dumps(rep, indent=1), flush=True)
