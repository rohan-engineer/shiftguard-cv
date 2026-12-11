"""Unit tests for ShiftGuard-CV perturbations and robustness suite."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from shiftguard.perturbations import apply_perturbation, evaluate_robustness_suite
import numpy as np


def test_perturbations_preserve_shape_and_bounds() -> None:
    sample = np.ones((4, 8, 8), dtype=np.float64) * 0.5
    for kind, sev in [("shift_x", 1), ("blur", 0.75), ("cutout", 3), ("noise", 0.2), ("contrast", 0.45)]:
        out = apply_perturbation(sample, kind, sev)
        assert out.shape == (4, 8, 8)
        assert float(out.min()) >= 0.0
        assert float(out.max()) <= 1.0


def test_shiftguard_augmentation_beats_clean_only_under_corruptions() -> None:
    res = evaluate_robustness_suite()
    m = res["matrix"]
    assert m["MLP (ShiftGuard Augmented)"]["Mean Perturbed"] > m["MLP (Clean Only)"]["Mean Perturbed"] + 0.12
    assert m["MLP (ShiftGuard Augmented)"]["1px Shift Right"] > m["LogReg (Clean Only)"]["1px Shift Right"] + 0.35
