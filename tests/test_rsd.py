"""pytest -q   (the port test needs PyTorch; everything runs on CPU without any download)"""
import json, os, subprocess, sys
import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "real_data"))
import rsd_ops_ref as R


def _outside(v, lo, hi):
    p = np.abs(np.fft.fftn(v - v.mean())) ** 2
    return p[R.support_mask(v.shape, lo, hi) == 0].sum() / p.sum()


def test_degraded_view_stays_inside_narrower_support():
    # odd size: on an even grid the unpaired Nyquist planes leak about 0.1 % when the range is asymmetric
    rng = np.random.default_rng(0)
    u = R.degrade(rng.normal(size=(49, 49, 49)), -60, 60, 0.0, rng)
    assert _outside(R.degrade(u, -35, 40, 0.5, rng), -35, 40) < 1e-6


def test_quarter_turn_leaves_the_support():
    rng = np.random.default_rng(0)
    u = R.degrade(rng.normal(size=(48, 48, 48)), -45, 45, 0.0, rng)
    assert _outside(np.rot90(u, 1, axes=(0, 2)), -45, 45) > 0.5


def test_identity_degradation():
    rng = np.random.default_rng(1)
    u = R.degrade(rng.normal(size=(32, 32, 32)), -50, 50, 0.0, rng)
    assert np.allclose(R.degrade(u, -50, 50, 0.0, rng), u, atol=1e-4)


@pytest.mark.parametrize("k", range(4))
def test_half_turns_are_involutions(k):
    v = np.random.default_rng(2).normal(size=(8, 9, 10))
    assert np.array_equal(R.klein(R.klein(v, k), k), v)


def test_perfect_detections_give_ap_one():
    gt = np.array([[5., 5, 5], [20, 20, 20], [9, 25, 14]])
    s, tp = R.match(gt.copy(), np.array([.9, .8, .7]), gt, 3.75)
    assert R.pooled_metrics([(s, tp, len(gt))])["AP"] == pytest.approx(1.0)


def test_torch_port_matches_reference():
    pytest.importorskip("torch")
    r = subprocess.run([sys.executable, "test_port.py"], cwd=os.path.join(ROOT, "real_data"), capture_output=True, text=True)
    assert r.returncode == 0, r.stdout


def test_stored_statistics_can_be_recomputed(tmp_path):
    pytest.importorskip("scipy")
    out = tmp_path / "s6.json"
    subprocess.run([sys.executable, os.path.join(ROOT, "real_data", "stage6_analyze.py"),
                    os.path.join(ROOT, "results"), str(out)], check=True, capture_output=True)
    ref = json.load(open(os.path.join(ROOT, "results", "stage6", "stage6.json")))
    new = json.load(open(out))

    def same(a, b):
        if isinstance(a, dict): return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
        if isinstance(a, list): return len(a) == len(b) and all(map(same, a, b))
        return a == pytest.approx(b) if isinstance(a, float) else a == b
    assert same(new, ref)
