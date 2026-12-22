"""Stage 6: two more targets, Portal 10001 (group cross3) and 10000 (group cross4), S. pombe.
Split rule as for cross2: annotated runs sorted, default_rng(0).permutation: 2 dev, next 4 test, remaining 4 unlabeled
(annotations of the unlabeled runs are never downloaded). Usage: python stage6_catalog.py DATA_DIR"""
import json, os, sys, urllib.request
import numpy as np
D = sys.argv[1]
URL = "https://graphql.cryoetdataportal.czscience.com/graphql"
def q(s, v):
    r = urllib.request.Request(URL, json.dumps({"query": s, "variables": v}).encode(), {"Content-Type": "application/json", "User-Agent": "python"})
    j = json.load(urllib.request.urlopen(r, timeout=60))
    assert "errors" not in j, j
    return j["data"]
QT = "query($d:Int){ tomograms(where:{run:{datasetId:{_eq:$d}}}, limitOffset:{limit:500}) { id voxelSpacing reconstructionMethod processing ctfCorrected sizeX sizeY sizeZ httpsMrcFile fileSizeMrc run { name } } }"
QL = "query($d:Int){ tiltseries(where:{run:{datasetId:{_eq:$d}}}, limitOffset:{limit:500}) { tiltMin tiltMax tiltAxis run { name } } }"
QA = "query($d:Int){ annotationFiles(where:{annotationShape:{annotation:{run:{datasetId:{_eq:$d}}, objectName:{_ilike:\"%ribosom%\"}}}}, limitOffset:{limit:5000}) { format httpsPath tomogramVoxelSpacing { voxelSpacing } annotationShape { shapeType annotation { id objectName methodType groundTruthStatus objectCount run { name } } } } }"
cat, sp, sel = (json.load(open(f"{D}/{f}.json")) for f in ("catalog_full", "splits", "selected"))
for ds, g in ((10001, "cross3"), (10000, "cross4")):
    TL = {t["run"]["name"]: t for t in q(QL, {"d": ds})["tiltseries"]}
    A = {}
    for f in q(QA, {"d": ds})["annotationFiles"]:
        a = f["annotationShape"]["annotation"]
        if f["annotationShape"]["shapeType"] in ("Point", "OrientedPoint") and a["groundTruthStatus"]:
            assert a["objectName"] == "cytosolic ribosome" and a["run"]["name"] not in A, a
            A[a["run"]["name"]] = dict(url=f["httpsPath"], format=f["format"], ann_id=a["id"], n=a["objectCount"],
                method=a["methodType"], ann_vs=(f.get("tomogramVoxelSpacing") or {}).get("voxelSpacing"), shape=f["annotationShape"]["shapeType"])
    runs = {}
    for t in q(QT, {"d": ds})["tomograms"]:
        n = t["run"]["name"]; assert n not in runs and t["reconstructionMethod"] == "WBP"
        runs[n] = dict(dataset=ds, run=n, voxel=t["voxelSpacing"], url=t["httpsMrcFile"], bytes=t["fileSizeMrc"],
            size_xyz=[t["sizeX"], t["sizeY"], t["sizeZ"]], recon="WBP", processing=t["processing"], ctf=t["ctfCorrected"], tomo_id=t["id"],
            tilt=[TL[n]["tiltMin"], TL[n]["tiltMax"]], tilt_axis=TL[n]["tiltAxis"], ann=A.get(n))
    ann = sorted(n for n, r in runs.items() if r["ann"])
    perm = [ann[i] for i in np.random.default_rng(0).permutation(len(ann))]
    sp[g] = dict(target_dev=sorted(perm[:2]), target_test=sorted(perm[2:6]), unlabeled=sorted(perm[6:]))
    cat[g] = runs
    for part, names in sp[g].items():
        for n in names:
            r = dict(runs[n])
            if part == "unlabeled": r["ann"] = None
            sel[f"{ds}_{n}"] = dict(group=g, **r)
            print(g, part, n, "tilt", r["tilt"], "zdim", r["size_xyz"][2], "n", r["ann"] and r["ann"]["n"], r["ann"] and r["ann"]["shape"])
for f, o in (("catalog_full", cat), ("splits", sp), ("selected", sel)):
    json.dump(o, open(f"{D}/{f}.json", "w"), indent=1)
