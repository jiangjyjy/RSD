"""Second cross-dataset target (extension study): Portal 10003, M. pneumoniae, +-60 deg, 6.8 A, Fourier-space
reconstruction (CTF-corrected, raw), ribosome annotations 'hybrid' (template matching + manual filtering + 3D
classification), stored as OrientedPoint. Adds catalog_full['cross2'], splits['cross2'], selected.json entries
(group 'cross2') and writes the aria2 input list for the 14 runs used.
Split rule (same as cross): annotated runs sorted, default_rng(0).permutation: 2 dev, 4 test; the next 8 runs of the
same permutation form the unlabeled pool (their annotations are never read)."""
from paths import RSD_ROOT, RSD_SCRATCH
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import catalog as C

D = f"{RSD_ROOT}/data"; RAW = f"{RSD_SCRATCH}/raw"
DS = 10003

T = [t for t in C.tomos(DS) if t["reconstructionMethod"] == "Fourier_Space"]
TL = {t["run"]["name"]: t for t in C.tilts(DS)}
A = {}
for f in C.ann_files(DS):
    a = f["annotationShape"]["annotation"]
    if f["annotationShape"]["shapeType"] in ("Point", "OrientedPoint") and a["groundTruthStatus"] and "ribosom" in a["objectName"]:
        A[a["run"]["name"]] = dict(url=f["httpsPath"], format=f["format"], ann_id=a["id"], n=a["objectCount"],
                                   method=a["methodType"], ann_vs=(f.get("tomogramVoxelSpacing") or {}).get("voxelSpacing"),
                                   shape=f["annotationShape"]["shapeType"])
runs = {}
for t in T:
    n = t["run"]["name"]
    runs[n] = dict(dataset=DS, run=n, voxel=t["voxelSpacing"], url=t["httpsMrcFile"], bytes=t["fileSizeMrc"],
                   size_xyz=[t["sizeX"], t["sizeY"], t["sizeZ"]], recon="Fourier_Space", processing=t["processing"],
                   ctf=t["ctfCorrected"], tomo_id=t["id"],
                   tilt=[TL[n]["tiltMin"], TL[n]["tiltMax"]] if n in TL else None,
                   tilt_axis=TL[n]["tiltAxis"] if n in TL else None, ann=A.get(n))
cat = json.load(open(f"{D}/catalog_full.json"))
cat["cross2"] = runs
json.dump(cat, open(f"{D}/catalog_full.json", "w"), indent=1)

ann = sorted(n for n, r in runs.items() if r["ann"] is not None)
perm = [ann[i] for i in np.random.default_rng(0).permutation(len(ann))]
sp = json.load(open(f"{D}/splits.json"))
sp["cross2"] = dict(target_dev=sorted(perm[:2]), target_test=sorted(perm[2:6]), unlabeled=sorted(perm[6:14]))
sp["rule_cross2"] = ("Cross2 (10003): annotated runs sorted + default_rng(0) permutation: first 2 dev, next 4 test, next 8 "
                     "unlabeled (annotations of the unlabeled runs are never read).")
json.dump(sp, open(f"{D}/splits.json", "w"), indent=1)

sel = json.load(open(f"{D}/selected.json"))
with open(f"{RAW}/aria2_cross2.txt", "w") as f:
    for k in ("target_dev", "target_test", "unlabeled"):
        for n in sp["cross2"][k]:
            r = runs[n]
            key = f"{DS}_{n}"
            sel[key] = dict(group="cross2", **r)
            if not os.path.exists(f"{RSD_SCRATCH}/data/vol/{key}.json"):
                f.write(f"{r['url']}\n  out={key}.mrc\n")
json.dump(sel, open(f"{D}/selected.json", "w"), indent=1)
print(json.dumps(sp["cross2"], indent=1))
print("runs", len(runs), "annotated", len(ann), "| example", json.dumps(runs[ann[0]])[:700])
