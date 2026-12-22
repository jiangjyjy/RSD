"""Check a GPU port against rsd_ops_ref.py. Run before any long training: `python test_port.py`.

The port must expose, in module `rsd_torch` (or edit PORT below), functions with the same names and arguments as the
reference, taking and returning torch tensors: support_mask, klein, degrade (deterministic when extra_sd=0),
teacher_average, heatmap, detect. Random parts (noise) are checked through their statistics, not values.
"""
import importlib, sys
import numpy as np
import rsd_ops_ref as R

PORT = "rsd_torch"


def main():
    import torch
    T = importlib.import_module(PORT)
    rng = np.random.default_rng(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t = lambda a: torch.as_tensor(np.ascontiguousarray(a), device=dev)
    shape = (64, 64, 64)
    ok = True

    def report(name, a, b, tol):
        nonlocal ok
        err = float(np.max(np.abs(np.asarray(a) - np.asarray(b))))
        print(f"{name:28s} max|diff| = {err:.2e}  {'OK' if err < tol else 'FAIL'}")
        ok &= err < tol

    for lo, hi in [(-60, 60), (-35, 35), (-25, 45)]:
        report(f"support_mask {lo},{hi}", T.support_mask(shape, lo, hi).cpu().numpy(), R.support_mask(shape, lo, hi), 0.5)
    v = R.standardize(rng.normal(size=shape))
    for k in range(4):
        report(f"klein {k}", T.klein(t(v), k).cpu().numpy(), R.klein(v, k), 1e-6)
    report("degrade, no noise", T.degrade(t(v), -35, 35, 0.0, rng).cpu().numpy(),
           R.degrade(v, -35, 35, 0.0, rng), 1e-3)
    d = T.degrade(t(v), -35, 35, 0.5, rng).cpu().numpy()
    leak = np.abs(np.fft.fftn(d))[R.support_mask(shape, -35, 35) == 0].max()
    report("degrade, noise stays in support", leak, 0.0, 1e-2)
    f = lambda x: 1 / (1 + np.exp(-(x + 0.3 * np.roll(x, 3, 0))))       # a non-equivariant stand-in for a network
    ft = lambda x: torch.sigmoid(x + 0.3 * torch.roll(x, 3, 0))
    report("teacher_average", T.teacher_average(ft, t(v)).cpu().numpy(), R.teacher_average(f, v), 1e-5)
    cs = [(10.2, 30.0, 40.5), (50.0, 12.0, 20.0)]
    report("heatmap", T.heatmap(shape, cs, 2.5).cpu().numpy(), R.heatmap(shape, cs, 2.5), 1e-5)
    print("ALL OK" if ok else "PORT DIFFERS FROM REFERENCE")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
