"""Watch the raw folder; Fourier-crop each finished MRC to 20 A, standardize, store float16 .npy, delete the MRC.
Also converts the annotation points to 20 A voxel indices (z, y, x)."""
from paths import RSD_ROOT, RSD_SCRATCH
import json, os, time, sys
import numpy as np, mrcfile, torch
D = f"{RSD_ROOT}/data"; RAW = f"{RSD_SCRATCH}/raw"; VOL = f"{RSD_SCRATCH}/data/vol"
os.makedirs(VOL, exist_ok=True)
TARGET = 20.0


def fourier_crop(v, n_out):
    """v: (nz, ny, nx) float32 tensor on GPU. Crop the centred spectrum to n_out (no real-space interpolation)."""
    n_in = v.shape
    F = torch.fft.rfftn(v)
    del v
    idx = []
    for a in range(2):
        n, m = n_in[a], n_out[a]
        pos = torch.arange(0, (m + 1) // 2, device=F.device)
        neg = torch.arange(n - m // 2, n, device=F.device)
        idx.append(torch.cat([pos, neg]))
    F = F.index_select(0, idx[0]).index_select(1, idx[1])[:, :, : n_out[2] // 2 + 1]
    out = torch.fft.irfftn(F, s=n_out)
    return out * (np.prod(n_out) / np.prod(n_in))


def process(key, r):
    src = f"{RAW}/{key}.mrc"
    with mrcfile.mmap(src, permissive=True) as m:
        hdr = dict(mapc=int(m.header.mapc), mapr=int(m.header.mapr), maps=int(m.header.maps),
                   vs=[float(m.voxel_size.z), float(m.voxel_size.y), float(m.voxel_size.x)])
        a = np.asarray(m.data, dtype=np.float32)
    vs = r["voxel"]
    n_in = a.shape
    n_out = tuple(int(round(n * vs / TARGET)) for n in n_in)
    v = torch.from_numpy(a).cuda(); del a
    out = fourier_crop(v, n_out)
    out = (out - out.mean()) / out.std()
    np.save(f"{VOL}/{key}.npy", out.half().cpu().numpy())
    meta = dict(key=key, shape_in=list(n_in), shape=list(n_out), voxel_in=vs,
                voxel_out=[n_in[i] * vs / n_out[i] for i in range(3)], mrc_header=hdr)
    pts = None
    af = f"{D}/ann/{key}.ndjson"
    if r["ann"] and os.path.exists(af):
        avs = r["ann"].get("ann_vs") or vs
        P = []
        for line in open(af):
            if not line.strip():
                continue
            j = json.loads(line); l = j["location"]
            # Portal points are in voxels of the annotation's voxel spacing; (x, y, z) -> (z, y, x) at 20 A
            P.append([l["z"] * avs / meta["voxel_out"][0], l["y"] * avs / meta["voxel_out"][1], l["x"] * avs / meta["voxel_out"][2]])
        pts = P
        meta["n_points"] = len(P)
    json.dump(dict(meta=meta, points=pts), open(f"{VOL}/{key}.json", "w"))
    os.remove(src)
    torch.cuda.empty_cache()
    return meta


if __name__ == "__main__":
    sel = json.load(open(f"{D}/selected.json"))
    keep_raw = set(sys.argv[1:])
    while True:
        todo = [k for k in sel if not os.path.exists(f"{VOL}/{k}.json")]
        if not todo:
            print("all done", flush=True); break
        did = False
        for k in todo:
            f = f"{RAW}/{k}.mrc"
            if os.path.exists(f) and not os.path.exists(f + ".aria2"):
                t0 = time.time()
                try:
                    m = process(k, sel[k])
                    print(f"{time.strftime('%H:%M:%S')} {k} {m['shape_in']} -> {m['shape']} {time.time()-t0:.1f}s pts {m.get('n_points')}", flush=True)
                except Exception as e:
                    print("ERR", k, repr(e), flush=True)
                did = True
        if not did:
            time.sleep(10)
