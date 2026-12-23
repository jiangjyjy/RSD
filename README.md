<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
  <img src="assets/logo.svg" alt="RSD: cryo-ET picking" width="400">
</picture>

**Realizable Self-Distillation for Cryo-ET Particle Localization**

[![Python](https://img.shields.io/badge/python-%E2%89%A53.10-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

</div>

RSD adapts a particle picker for cryo-electron tomography from labeled source tomograms to a new microscope, tilt range or specimen, using only **unlabeled** target tomograms. An EMA teacher sees the original tomogram; the student sees a copy degraded to a narrower tilt range or more noise, a view that a real acquisition could have produced.

<p align="center">
  <img src="assets/overview.png" width="95%" alt="RSD overview">
</p>

## Why RSD

| Idea | What it means here |
|---|---|
| **Realizable views** | The 90° rotations common in cryo-ET pipelines turn the missing wedge sideways and give volumes no microscope records. RSD only narrows the tilt range, adds noise inside the measured support, and applies the four half-turns that map a slab to itself. |
| **Information ordering** | The teacher always sees at least as much as the student. An optimal teacher then gives the student the right targets, and a fixed imperfect teacher passes on its errors without enlarging them. Swapping the two roles can bias the student. |
| **Exact operators** | Degrading a ±60° tomogram to ±45° is an exact sample of a ±45° acquisition under the forward model, computed with one FFT. |

## Results

Target average precision (AP), radius 3.75 voxels at 20 Å, trained on labeled CZII phantoms. Mean over ten seeds (10426, 10003) or five seeds (10001, 10000). Best mean in bold. 10003, 10001 and 10000 were first spectrally matched to the source with a label-free filter; on the raw 10003 volumes every method has a mean AP of at most 0.001.

| Method | 10426 | 10003 | 10001 | 10000 |
|---|---|---|---|---|
| Source model | 0.122 | 0.064 | 0.062 | 0.107 |
| Supervised fine-tuning | 0.126 | 0.055 | 0.065 | 0.100 |
| Mean Teacher | 0.120 | 0.216 | 0.163 | 0.233 |
| nnU-Net† | 0.126 | 0.072 | 0.056 | 0.052 |
| DeepETPicker† | 0.138 | 0.018 | 0.055 | 0.046 |
| RSD | **0.140** | 0.241 | 0.193 | 0.279 |
| RSD-boost | 0.137 | **0.317** | **0.312** | **0.431** |

† Re-implemented in this pipeline and trained on the labeled source only.

What the ablations say:

- **The ordering matters on three of the four targets.** Reversing teacher and student drops AP from 0.241 to 0.020 (10003), 0.193 to 0.042 (10001) and 0.279 to 0.059 (10000). On 10426 reversal does no harm, and the best methods there are close.
- **Realizability of the student's views brought no gain.** Cube rotations with the support re-imposed, which no microscope could record, beat RSD on 10003, 10001 and 10000. On 10003 they give the highest AP of all (0.424).
- **RSD without the stronger degradation is ahead of Mean Teacher on average, but not significantly** after correction. RSD-boost, which degrades the student more strongly, is ahead of Mean Teacher in every seed on 10003, 10001 and 10000.
- **RSD-boost is less robust to a weak source model.** In the simulated ±35° shift, the weak source model of seed 4 left it at an AP of 0.149, whereas RSD recovered to 0.745.
- **Collapse shows without labels.** Entropy minimization and the TENT-style method end up with fewer peaks than there are ribosomes. Counting peaks on unlabeled tomograms reveals this.
- **Spectral matching is not always useful.** 10003 needs it; on 10001 it lowers the source model's development AP. Test it on a development set first.

## Installation

```bash
git clone https://github.com/jiangjyjy/RSD.git
cd RSD
pip install -r requirements.txt      # install the PyTorch build that matches your CUDA first
pytest -q                            # CPU, no download, under a minute
```

## Quick start

See which transformations of a tomogram a microscope could have recorded (CPU, a few seconds):

```bash
python examples/realizable_views.py views.png
```

Make a student view of your own tomogram. Volumes are indexed `(z, y, x)`, with the beam along `z` and the tilt axis along `y`:

```python
import sys; sys.path.insert(0, "real_data")
import mrcfile, numpy as np
import rsd_ops_ref as R

vol = R.standardize(mrcfile.read("tomogram.mrc").astype(np.float32))
print(R.wedge_profile(vol))                          # check the tilt axis and range first
view = R.degrade(vol, -35, 35, extra_sd=0.5, rng=np.random.default_rng(0))
```

`rsd_torch.py` has the same operators in PyTorch, with batched versions for training. In `rsd_real.py`, `ARM_CFG` lists every method and ablation, and `pretrain` / `finetune` train them.

## Reproducing the study

All tomograms are public on the [CryoET Data Portal](https://cryoetdataportal.czscience.com/) (datasets 10440, 10445, 10426, 10003, 10001, 10000). Training needs one GPU with at least 16 GB. Large files go to `scratch/`; set `RSD_SCRATCH` to put them elsewhere. Run the commands from `real_data/`.

1. **Data.** `python fetch.py` (source and 10426) and `python cross2_catalog.py` (10003) write download lists. Download the tomograms to `scratch/raw`, e.g. with `aria2c -i <list>`, then resample to 20 Å with `python resample.py`. For 10001 and 10000, URLs are in `data/selected_stage6.json`; prepare them with `python stage6_prep.py cross3` and `cross4`.
2. **Targets.** `python prep_manifest.py czii`, `python cross_prep.py`, `python prep_ext.py dose15`, `python prep_ext.py cross2`, then `python spec_match.py spectra` and `python spec_match.py write`.
3. **Training.** Queue jobs with `make_queue.py`, `make_queue_ext.py`, `make_queue_cross2f.py`, `make_queue_s3.py`, `make_queue_s5.py` and `stage6_queue.py`, and run them with `python worker.py --wid 0`. A fine-tuning run takes 3 to 8 minutes on an RTX 4080 SUPER.
4. **Supervised pickers.** `python strong.py run <nnunet|deepetpicker|deepfinder> <seed>`.
5. **Statistics.** `analyze_ext.py`, `strong_compare.py`, `stage5_analyze.py` and `stage6_analyze.py`.

The statistics can be recomputed without a GPU from the per-seed results included here:

```bash
python real_data/stage6_analyze.py results stage6.json      # 10001 and 10000
python real_data/stage5_analyze.py .                        # controls
python synthetic/make_synth_tables.py tables                # synthetic study
```

## Repository layout

| Folder | Contents |
|---|---|
| `real_data/` | Operators (`rsd_ops_ref.py` in NumPy, `rsd_torch.py` in PyTorch), model and training (`rsd_real.py`), job queue, supervised pickers, analysis |
| `synthetic/` | Synthetic study (JAX, CPU) with its results |
| `data/` | Splits, ribosome annotations and metadata from the portal, spectral filters |
| `results/` | One JSON per target, method and seed. `cross` = 10426, `cross2f` = 10003, `cross3f` = 10001, `cross4f` = 10000, `cross2` = 10003 without spectral matching. `invalid/` keeps the first picker runs, which failed on source development data |
| `runs/` | Training schedule and seed map |
| `examples/`, `tests/` | CPU demo and tests |

Comments in the code cite dated entries of `DECISIONS.md`, the study's analysis log. The log and the trained weights are not in this repository yet.

## License

Code is released under the [MIT License](LICENSE). Annotations and metadata in `data/` come from the CryoET Data Portal; please cite the original depositions when you use them.
