"""cross2f: spectral matching of the 10003 tomograms to the source (CZII) amplitude spectrum.
The 10003 tomograms are only available as 'raw' Fourier-space reconstructions, without the low-pass of the CZII
'filtered' WBP reconstructions; after standardisation the particle signal is ~5x weaker than in the source.
Filter H(k) proportional to A_src(k) / A_10003(k), divided by its maximum over k > 0 (radially averaged amplitude spectra of standardised volumes, source = CZII
source_train tomograms, target = 10003 UNLABELED tomograms only), clipped to [0, 1] (never amplifies), applied to every
10003 volume, then re-standardised. Nothing here looks at dev or test labels.
Usage: python spec_match.py spectra   (compute + save the filter, print spectra)
       python spec_match.py write     (write cross2f__<key>.npy/.json for all 10003 volumes + manifest entry)
       python spec_match.py devcheck  (source models seeds 0-2: target-DEV AP with and without the filter)"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import rsd_real as M
import rsd_ops_ref as R

NB = 64
FILT = os.path.join(M.LOGS, "cross2f_filter.json")


def radial(shape):
    k = [np.fft.fftfreq(n) for n in shape]
    kz, ky, kx = np.meshgrid(*k, indexing="ij")
    return np.sqrt(kz ** 2 + ky ** 2 + kx ** 2)


def spectrum(v):
    v = (v - v.mean()) / (v.std() + 1e-8)
    A = np.abs(np.fft.fftn(v)); r = radial(v.shape)
    b = np.minimum((r / 0.5 * NB).astype(int), NB - 1)
    return np.bincount(b.ravel(), A.ravel(), NB) / np.maximum(np.bincount(b.ravel(), None, NB), 1) / np.sqrt(v.size)


def load(k):
    return np.load(f"{M.VOL}/{k}.npy").astype(np.float32)


def spectra():
    src = M.src_keys("source_train")[:8]
    unl, _, _, _ = M.shift_sets("cross2")
    unl1, _, _, _ = M.shift_sets("cross")
    S = np.mean([spectrum(load(k)) for k in src], 0)
    T = np.mean([spectrum(load(k)) for k in unl], 0)
    T1 = np.mean([spectrum(load(k)) for k in unl1[:8]], 0)
    ratio = S / np.maximum(T, 1e-12)
    H = np.clip(ratio / ratio[1:].max(), 0, 1); H[0] = 1.0      # match the spectral SHAPE (scale is re-standardised);
                                                                # normalised so that the filter never amplifies
    print("bin |k|   CZII    10003   10426   H")
    for i in range(0, NB, 4):
        print(f"{(i + .5) / NB * .5:.3f}  {S[i]:.4f}  {T[i]:.4f}  {T1[i]:.4f}  {H[i]:.3f}")
    json.dump(dict(H=H.tolist(), src=S.tolist(), tgt=T.tolist(), cross=T1.tolist(), src_keys=src, tgt_keys=unl, nb=NB),
              open(FILT, "w"), indent=1)


def apply(v, H):
    r = radial(v.shape); b = np.minimum((r / 0.5 * NB).astype(int), NB - 1)
    # piecewise-linear interpolation of H over |k| instead of a staircase
    kc = (np.arange(NB) + 0.5) / NB * 0.5
    Hk = np.interp(r, kc, H).astype(np.float32)
    w = np.real(np.fft.ifftn(np.fft.fftn(v) * Hk)).astype(np.float32)
    return (w - w.mean()) / (w.std() + 1e-8)


def all_keys():
    unl, dev, test, _ = M.shift_sets("cross2")
    return unl + dev + test


def write():
    H = np.array(json.load(open(FILT))["H"])
    sd = {}
    for k in all_keys():
        out = f"{M.VOL}/cross2f__{k}.npy"
        w = apply(load(k), H)
        sd[k] = R.noise_sd_estimate(w)
        if not os.path.exists(out):
            np.save(out[:-4] + ".tmp.npy", w.astype(np.float16)); os.replace(out[:-4] + ".tmp.npy", out)
        print("wrote", out, f"noise_sd {sd[k]:.3f}", flush=True)
    from prep_ext import save_mf, MF
    mf = json.load(open(MF))
    unl, dev, test, _ = M.shift_sets("cross2")
    sh = dict(mf["shifts"]["cross2"])
    sd_t = float(np.mean([sd[k] for k in unl])); sd_src = sh["sd_src"]
    sh.update(sd_tgt=sd_t, s_tgt=float(np.sqrt(max(sd_t ** 2 - sd_src ** 2, 0) / sh["f_crop"])),
              note="10003 after the fixed spectral-shape matching filter (logs/cross2f_filter.json)",
              tilt={k: mf["tomograms"][k]["tilt_use"] for k in unl + dev + test})
    mf["shifts"]["cross2f"] = sh
    save_mf(mf)
    print(json.dumps({k: v for k, v in sh.items() if k != "tilt"}))


def devcheck():
    import torch
    H = np.array(json.load(open(FILT))["H"])
    _, dev, _, _ = M.shift_sets("cross2")
    for s in range(3):
        model = M.UNet3D().to(M.DEV)
        model.load_state_dict(torch.load(f"{M.RUNS}/pre/seed{s}/model.pt", map_location=M.DEV, weights_only=False)["model"])
        model.eval()
        for tag in ("raw", "filtered"):
            per = []
            for k in dev:
                t = M.Tomo(k)
                if tag == "filtered":
                    v = apply(load(k), H)
                    t.vol[t.P:-t.P, t.P:-t.P, t.P:-t.P] = torch.from_numpy(v).to(M.DEV).half()
                per.append(M.score_tomo(model, t, True))
            print(f"seed {s} {tag}: target-dev AP (V-avg) {R.pooled_metrics(per)['AP']:.3f}", flush=True)


if __name__ == "__main__":
    {"spectra": spectra, "write": write, "devcheck": devcheck}[sys.argv[1]]()
