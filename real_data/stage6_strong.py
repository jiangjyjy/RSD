"""Stage 6: evaluate the saved stage-4 pickers (seeds 0-4) on a new target; nothing is trained or selected.
Usage: python stage6_strong.py SHIFT. Tomograms are loaded one at a time (memory); metrics as in strong.evaluate."""
import sys, numpy as np, torch
from scipy import ndimage
import rsd_real as M, strong
_load = M.load_tomos


class Lazy:
    def __init__(self, keys, labels=True, prefix=""):
        self.keys, self.prefix = keys, prefix

    def __iter__(self):
        for k in self.keys:
            t = _load([k], prefix=self.prefix)[0]; t.heat = None
            yield t
            del t; torch.cuda.empty_cache()


_post = strong.postproc


def postproc(prob, post):
    """Same output as strong.postproc; connected components are summed over foreground voxels only (speed)."""
    if post != "cc":
        return _post(prob, post)
    p = prob.float().cpu().numpy()
    fg = p > 0.5
    lab, n = ndimage.label(fg, structure=np.ones((3, 3, 3)))
    if n == 0:
        return np.zeros((0, 3), np.float32), np.zeros(0, np.float32)
    ijk = np.nonzero(fg); l = lab[ijk]; v = p[ijk]
    w = np.bincount(l, weights=v, minlength=n + 1)[1:]
    c = np.stack([np.bincount(l, weights=v * g.astype(float), minlength=n + 1)[1:] / w for g in ijk], 1)
    s = np.zeros(n + 1, np.float32); np.maximum.at(s, l, v)
    return c.astype(np.float32), s[1:]


if __name__ == "__main__":
    M.load_tomos = Lazy
    strong.postproc = postproc
    strong.SHIFTS = (sys.argv[1],)
    for m in ("nnunet", "deepetpicker", "deepfinder"):
        for s in range(5):
            strong.run(m, s)
    print("STRONG_DONE", sys.argv[1], flush=True)
