"""Deterministic image perturbations and robustness benchmarking on scikit-learn digits."""

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter
from sklearn.datasets import load_digits
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier


@dataclass(frozen=True)
class PerturbationSpec:
    """Single visual corruption scenario with severity parameter."""

    name: str
    kind: str
    severity: float
    description: str


SUITE_SPECS: tuple[PerturbationSpec, ...] = (
    PerturbationSpec("Clean", "clean", 0.0, "Unperturbed centered 8x8 test digits"),
    PerturbationSpec("1px Shift Right", "shift_x", 1.0, "1-pixel horizontal camera misalignment"),
    PerturbationSpec("1px Shift Left", "shift_x", -1.0, "1-pixel reverse horizontal shift"),
    PerturbationSpec("Gaussian Blur", "blur", 0.75, "Lens defocus / motion blur (sigma=0.75)"),
    PerturbationSpec("Center Cutout", "cutout", 3.0, "3x3 occlusion patch over digit center"),
    PerturbationSpec("Sensor Noise", "noise", 0.18, "Additive Gaussian sensor noise (std=0.18)"),
    PerturbationSpec("Low Contrast", "contrast", 0.45, "Dimmed illumination (45% dynamic range)"),
)


def apply_perturbation(images: np.ndarray, kind: str, severity: float, seed: int = 42) -> np.ndarray:
    """Apply a deterministic perturbation to a batch of (N, 8, 8) images in [0, 1]."""
    imgs = images.copy()
    if kind == "clean":
        return imgs
    if kind == "shift_x":
        offset = int(round(severity))
        if offset == 0:
            return imgs
        padded = np.pad(imgs, ((0, 0), (0, 0), (abs(offset), abs(offset))))
        start = abs(offset) - offset
        return padded[:, :, start : start + imgs.shape[2]]
    if kind == "blur":
        return np.stack([gaussian_filter(im, sigma=severity) for im in imgs], axis=0)
    if kind == "cutout":
        size = max(1, int(round(severity)))
        c0 = (imgs.shape[1] - size) // 2
        c1 = (imgs.shape[2] - size) // 2
        imgs[:, c0 : c0 + size, c1 : c1 + size] = 0.0
        return imgs
    if kind == "noise":
        rng = np.random.default_rng(seed)
        return np.clip(imgs + rng.normal(0.0, severity, imgs.shape), 0.0, 1.0)
    if kind == "contrast":
        mean_val = np.mean(imgs, axis=(1, 2), keepdims=True)
        return np.clip(mean_val + severity * (imgs - mean_val), 0.0, 1.0)
    raise ValueError(f"Unsupported perturbation kind: {kind}")


def _build_augmented_training_set(train_imgs: np.ndarray, y_train: np.ndarray, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Generate targeted multi-perturbation training set (shifts, blur, cutout, noise, contrast)."""
    batches = [
        train_imgs,
        apply_perturbation(train_imgs, "shift_x", 1.0, seed),
        apply_perturbation(train_imgs, "shift_x", -1.0, seed),
        apply_perturbation(train_imgs, "blur", 0.70, seed),
        apply_perturbation(train_imgs, "cutout", 2.0, seed),
        apply_perturbation(train_imgs, "noise", 0.16, seed + 1),
        apply_perturbation(train_imgs, "contrast", 0.50, seed),
    ]
    x_aug = np.concatenate(batches, axis=0)
    y_aug = np.tile(y_train, len(batches))
    return x_aug, y_aug


def evaluate_robustness_suite(seed: int = 42) -> dict[str, Any]:
    """Train baseline vs hardened models and benchmark accuracy across all 7 corruption suites."""
    raw_imgs, labels = load_digits(return_X_y=True)
    imgs = raw_imgs.reshape(-1, 8, 8) / 16.0
    x_train, x_test, y_train, y_test = train_test_split(
        imgs, labels, stratify=labels, test_size=0.25, random_state=seed
    )

    x_aug, y_aug = _build_augmented_training_set(x_train, y_train, seed=seed)

    models = {
        "LogReg (Clean Only)": LogisticRegression(max_iter=600, random_state=seed).fit(
            x_train.reshape(-1, 64), y_train
        ),
        "MLP (Clean Only)": MLPClassifier(hidden_layer_sizes=(96, 48), max_iter=350, random_state=seed).fit(
            x_train.reshape(-1, 64), y_train
        ),
        "MLP (ShiftGuard Augmented)": MLPClassifier(hidden_layer_sizes=(96, 48), max_iter=350, random_state=seed).fit(
            x_aug.reshape(-1, 64), y_aug
        ),
        "HistGB (ShiftGuard Augmented)": HistGradientBoostingClassifier(max_iter=120, random_state=seed).fit(
            x_aug.reshape(-1, 64), y_aug
        ),
    }

    matrix: dict[str, dict[str, float]] = {}
    for model_name, clf in models.items():
        row: dict[str, float] = {}
        for spec in SUITE_SPECS:
            perturbed = apply_perturbation(x_test, spec.kind, spec.severity, seed=seed)
            acc = float(clf.score(perturbed.reshape(-1, 64), y_test))
            row[spec.name] = round(acc, 4)
        perturbed_vals = [row[s.name] for s in SUITE_SPECS if s.name != "Clean"]
        row["Mean Perturbed"] = round(float(np.mean(perturbed_vals)), 4)
        matrix[model_name] = row

    return {
        "test_samples": len(x_test),
        "specs": [spec.name for spec in SUITE_SPECS],
        "matrix": matrix,
        "sample_digit_index": 0,
        "sample_digit_label": int(y_test[0]),
    }
