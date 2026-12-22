"""Build data/catalog.json and data/splits.json: which runs, which tomogram (linear recon), which annotation file."""
from paths import RSD_ROOT, RSD_SCRATCH
import sys, json, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gq import q

OUT = f"{RSD_ROOT}/data"
os.makedirs(OUT, exist_ok=True)


def tomos(ds):
    return q("""query($d:Int){ tomograms(where:{run:{datasetId:{_eq:$d}}}, limitOffset:{limit:5000}) {
        id voxelSpacing reconstructionMethod processing ctfCorrected sizeX sizeY sizeZ httpsMrcFile fileSizeMrc
        run { id name } } }""", {"d": ds})["tomograms"]


def tilts(ds):
    return q("""query($d:Int){ tiltseries(where:{run:{datasetId:{_eq:$d}}}, limitOffset:{limit:5000}) {
        tiltMin tiltMax tiltAxis run { name } } }""", {"d": ds})["tiltseries"]


def ann_files(ds):
    return q("""query($d:Int){ annotationFiles(where:{annotationShape:{annotation:{run:{datasetId:{_eq:$d}}, objectName:{_ilike:"%ribosom%"}}}}, limitOffset:{limit:5000}) {
        format httpsPath tomogramVoxelSpacing { voxelSpacing }
        annotationShape { shapeType annotation { id objectName methodType groundTruthStatus depositionId objectCount run { name } } } } }""", {"d": ds})["annotationFiles"]


def collect(ds, proc, recon, ann_sel):
    T = [t for t in tomos(ds) if t["processing"] == proc and t["reconstructionMethod"] == recon]
    TL = {t["run"]["name"]: t for t in tilts(ds)}
    A = {}
    for f in ann_files(ds):
        a = f["annotationShape"]["annotation"]
        if f["annotationShape"]["shapeType"] == "Point" and ann_sel(a):
            A[a["run"]["name"]] = dict(url=f["httpsPath"], format=f["format"], ann_id=a["id"], n=a["objectCount"],
                                       method=a["methodType"], ann_vs=(f.get("tomogramVoxelSpacing") or {}).get("voxelSpacing"))
    runs = {}
    for t in T:
        n = t["run"]["name"]
        if n in runs and runs[n]["voxel"] <= t["voxelSpacing"]:
            continue
        runs[n] = dict(dataset=ds, run=n, voxel=t["voxelSpacing"], url=t["httpsMrcFile"], bytes=t["fileSizeMrc"],
                       size_xyz=[t["sizeX"], t["sizeY"], t["sizeZ"]], recon=recon, processing=proc, ctf=t["ctfCorrected"],
                       tomo_id=t["id"], tilt=[TL[n]["tiltMin"], TL[n]["tiltMax"]] if n in TL else None,
                       tilt_axis=TL[n]["tiltAxis"] if n in TL else None, ann=A.get(n))
    return runs


if __name__ == "__main__":
    czii = {}
    for ds in (10440, 10445):
        r = collect(ds, "filtered", "WBP", lambda a: a["depositionId"] == 10310 and a["groundTruthStatus"])
        # prefer the 10 A tomogram (the 5 A one is 8x larger); collect() keeps the smallest voxel, so filter here
        czii.update(r)
    # keep 10 A versions explicitly
    for ds in (10440, 10445):
        T = [t for t in tomos(ds) if t["processing"] == "filtered" and abs(t["voxelSpacing"] - 10.012) < 0.01]
        for t in T:
            n = t["run"]["name"]
            czii[n].update(voxel=t["voxelSpacing"], url=t["httpsMrcFile"], bytes=t["fileSizeMrc"],
                           size_xyz=[t["sizeX"], t["sizeY"], t["sizeZ"]], tomo_id=t["id"])
    tgt = collect(10426, "filtered", "WBP", lambda a: a["methodType"] == "manual" and a["groundTruthStatus"])
    json.dump(dict(czii=czii, cross=tgt), open(f"{OUT}/catalog_full.json", "w"), indent=1)

    # ---- splits (pre-registered rule: sort run names, seeded permutation, seed 0)
    names = sorted(n for n, r in czii.items() if r["ann"] is not None)
    perm = [names[i] for i in np.random.default_rng(0).permutation(len(names))]
    use = perm[:36]
    sp = {"czii": dict(source_train=sorted(use[:16]), source_dev=sorted(use[16:18]), unlabeled=sorted(use[18:26]),
                       target_dev=sorted(use[26:28]), target_test=sorted(use[28:36]))}
    ann = sorted(n for n, r in tgt.items() if r["ann"] is not None)
    pa = [ann[i] for i in np.random.default_rng(0).permutation(len(ann))]
    rest = sorted(n for n in tgt if tgt[n]["ann"] is None)
    pr = [rest[i] for i in np.random.default_rng(0).permutation(len(rest))]
    sp["cross"] = dict(target_dev=sorted(pa[:2]), target_test=sorted(pa[2:]), unlabeled=sorted(pr[:8]))
    sp["rule"] = ("CZII pool = Portal datasets 10440+10445 (deposition 10310, ground-truth ribosome points); names sorted, "
                  "numpy default_rng(0).permutation, first 36 used: 16 source_train, 2 source_dev, 8 unlabeled, 2 target_dev, "
                  "8 target_test. Cross (10426): 6 manually annotated runs sorted + default_rng(0) permutation: 2 dev, 4 test; "
                  "unlabeled = first 8 of the permuted non-annotated runs (their automated annotations are never read).")
    json.dump(sp, open(f"{OUT}/splits.json", "w"), indent=1)
    print(json.dumps(sp, indent=1))
    print("czii runs", len(czii), "with ann", len(names), "| cross runs", len(tgt), "annotated", len(ann))
    for k in list(czii)[:1] + ann[:1]:
        print(json.dumps(czii.get(k) or tgt.get(k))[:600])
