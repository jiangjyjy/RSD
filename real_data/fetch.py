"""Write the aria2 input list (priority order) and fetch the small annotation files."""
from paths import RSD_ROOT, RSD_SCRATCH
import json, os, urllib.request, time
D = f"{RSD_ROOT}/data"; RAW = f"{RSD_SCRATCH}/raw"; ANN = f"{D}/ann"
os.makedirs(RAW, exist_ok=True); os.makedirs(ANN, exist_ok=True)
cat = json.load(open(f"{D}/catalog_full.json")); sp = json.load(open(f"{D}/splits.json"))
order = []
c = sp["czii"]
for k in ("source_train", "source_dev", "target_dev", "target_test", "unlabeled"):
    order += [("czii", n) for n in c[k]]
x = sp["cross"]
for k in ("target_dev", "target_test", "unlabeled"):
    order += [("cross", n) for n in x[k]]
sel = {}
with open(f"{RAW}/aria2_input.txt", "w") as f:
    for g, n in order:
        r = cat[g][n]
        fn = f"{r['dataset']}_{n}.mrc"
        sel[f"{r['dataset']}_{n}"] = dict(group=g, **r)
        if os.path.exists(f"{RSD_SCRATCH}/data/vol/{r['dataset']}_{n}.json"):
            continue                                    # already resampled; the MRC was deleted on purpose
        f.write(f"{r['url']}\n  out={fn}\n")
json.dump(sel, open(f"{D}/selected.json", "w"), indent=1)
for key, r in sel.items():
    if r["ann"] and not os.path.exists(f"{ANN}/{key}.ndjson"):
        for t in range(5):
            try:
                urllib.request.urlretrieve(r["ann"]["url"], f"{ANN}/{key}.ndjson"); break
            except Exception as e:
                print("retry", key, e); time.sleep(3)
print(len(sel), "tomograms listed;", len(os.listdir(ANN)), "annotation files")
