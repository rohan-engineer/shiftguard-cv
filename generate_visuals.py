"""Generate ShiftGuard-CV visual perturbation grids, sensitivity heatmap, and Open Graph banner."""

import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from shiftguard.perturbations import SUITE_SPECS, apply_perturbation, evaluate_robustness_suite

BG = "#0F172A"
CARD = "#1E293B"
GRID = "#334155"
TEXT = "#F8FAFC"
MUTED = "#94A3B8"


def plot_perturbation_grid(out_path: Path) -> None:
    """Render side-by-side visual grid of a digit under all 7 real corruptions."""
    raw_imgs, labels = load_digits(return_X_y=True)
    imgs = raw_imgs.reshape(-1, 8, 8) / 16.0
    _, x_test, _, y_test = train_test_split(imgs, labels, stratify=labels, test_size=0.25, random_state=42)

    # Pick clear examples of digits 3 and 8
    idx3 = int(np.where(y_test == 3)[0][0])
    idx8 = int(np.where(y_test == 8)[0][0])
    sample_batch = np.stack([x_test[idx3], x_test[idx8]], axis=0)

    fig, axes = plt.subplots(2, len(SUITE_SPECS), figsize=(13.2, 4.5), facecolor=BG)
    for col, spec in enumerate(SUITE_SPECS):
        corrupted = apply_perturbation(sample_batch, spec.kind, spec.severity, seed=42)
        for row in range(2):
            ax = axes[row, col]
            ax.imshow(corrupted[row], cmap="magma", vmin=0.0, vmax=1.0, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor(GRID)
            if row == 0:
                ax.set_title(spec.name, color=TEXT, fontsize=9.8, fontweight="bold", pad=8)

    axes[0, 0].set_ylabel("Digit '3'", color="#38BDF8", fontsize=10, fontweight="bold")
    axes[1, 0].set_ylabel("Digit '8'", color="#10B981", fontsize=10, fontweight="bold")
    fig.suptitle("ShiftGuard-CV · Seven Realistic Corruptions Applied to Held-Out Vision Inputs", color=TEXT, fontsize=13.5, fontweight="bold", y=0.98)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, facecolor=BG)
    plt.close(fig)


def plot_robustness_heatmap(res: dict, out_path: Path) -> None:
    """Render accuracy heatmap comparing clean-only vs ShiftGuard-augmented models."""
    models = list(res["matrix"].keys())
    cols = res["specs"] + ["Mean Perturbed"]
    data = np.array([[res["matrix"][m][c] * 100.0 for c in cols] for m in models])

    fig, ax = plt.subplots(figsize=(12.4, 5.2), facecolor=BG)
    ax.set_facecolor(CARD)
    im = ax.imshow(data, cmap="RdYlGn", vmin=35, vmax=100, aspect="auto")

    ax.set_xticks(np.arange(len(cols)))
    ax.set_xticklabels(cols, color=TEXT, fontsize=9.8, fontweight="bold", rotation=14, ha="right")
    ax.set_yticks(np.arange(len(models)))
    ax.set_yticklabels(models, color=TEXT, fontsize=10.2, fontweight="bold")

    for r in range(len(models)):
        for c in range(len(cols)):
            val = data[r, c]
            txt_color = "#0B1120" if val >= 52 else "#F8FAFC"
            ax.text(c, r, f"{val:.1f}%", ha="center", va="center", color=txt_color, fontsize=10, fontweight="bold")

    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.03)
    cbar.ax.tick_params(colors=MUTED)
    cbar.set_label("Accuracy (%)", color=MUTED)

    ax.set_title("Model Accuracy Matrix Across Clean & Corrupted Test Suites (450 Held-Out Digits)", color=TEXT, fontsize=13, fontweight="bold", pad=14)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, facecolor=BG)
    plt.close(fig)


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in (
        ["C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf"]
        if bold
        else ["C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf"]
    ):
        if Path(p).exists():
            return ImageFont.truetype(p, size=size)
    return ImageFont.load_default()


def build_social_preview(res: dict, out_path: Path) -> None:
    """Create 1280x640 Open Graph preview banner for ShiftGuard-CV."""
    img = Image.new("RGB", (1280, 640), "#0B1120")
    draw = ImageDraw.Draw(img)
    for gx in range(0, 1280, 64):
        draw.line([(gx, 0), (gx, 640)], fill="#111C33", width=1)
    for gy in range(0, 640, 64):
        draw.line([(0, gy), (1280, gy)], fill="#111C33", width=1)
    draw.rectangle([(0, 0), (14, 640)], fill="#F43F5E")
    draw.rectangle([(14, 0), (22, 640)], fill="#38BDF8")

    draw.rounded_rectangle([(72, 64), (470, 110)], radius=10, fill="#4C0519", outline="#F43F5E", width=2)
    draw.text((92, 74), "COMPUTER VISION ROBUSTNESS LAB", font=_load_font(20, True), fill="#FDA4AF")
    draw.text((72, 136), "ShiftGuard-CV", font=_load_font(62, True), fill="#F8FAFC")
    draw.text((72, 222), "Vision Perturbation & Corruption Stress-Testing Benchmark", font=_load_font(26), fill="#CBD5E1")

    m = res["matrix"]
    clean_mlp = m["MLP (Clean Only)"]["Mean Perturbed"] * 100
    aug_mlp = m["MLP (ShiftGuard Augmented)"]["Mean Perturbed"] * 100
    lr_shift = m["LogReg (Clean Only)"]["1px Shift Right"] * 100
    aug_shift = m["MLP (ShiftGuard Augmented)"]["1px Shift Right"] * 100

    cards = [
        (f"{clean_mlp:.1f}% → {aug_mlp:.1f}%", "Mean Perturbed Accuracy", "#10B981"),
        (f"{lr_shift:.1f}% → {aug_shift:.1f}%", "1px Shift Recovery", "#38BDF8"),
        ("7 Suites", "Shift, Blur, Cutout & Drift", "#F59E0B"),
        ("4 Models", "LogReg, MLP & HistGB", "#818CF8"),
    ]
    for i, (val, lbl, acc) in enumerate(cards):
        cx, y, cw, ch = 72 + i * 289, 345, 265, 165
        draw.rounded_rectangle([(cx, y), (cx + cw, y + ch)], radius=16, fill="#1E293B", outline="#334155", width=2)
        draw.rectangle([(cx + 20, y + 18), (cx + 76, y + 24)], fill=acc)
        sz = 40
        vf = _load_font(sz, True)
        while draw.textlength(val, font=vf) > cw - 38 and sz > 22:
            sz -= 2
            vf = _load_font(sz, True)
        draw.text((cx + 20, y + 48), val, font=vf, fill="#F8FAFC")
        lsz = 19
        lf = _load_font(lsz)
        while draw.textlength(lbl, font=lf) > cw - 36 and lsz > 14:
            lsz -= 1
            lf = _load_font(lsz)
        draw.text((cx + 20, y + 114), lbl, font=lf, fill="#94A3B8")

    draw.text((72, 566), "github.com/rohan-engineer/shiftguard-cv  |  Python · Scikit-learn · SciPy · Streamlit · Pytest", font=_load_font(20), fill="#64748B")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, format="PNG")


def main() -> None:
    res = evaluate_robustness_suite()
    rep = ROOT / "reports" / "robustness_results.json"
    rep.parent.mkdir(parents=True, exist_ok=True)
    rep.write_text(json.dumps(res, indent=2), encoding="utf-8")

    assets = ROOT / "assets"
    plot_perturbation_grid(assets / "perturbation_grid.png")
    plot_robustness_heatmap(res, assets / "robustness_heatmap.png")
    build_social_preview(res, assets / "social_preview.png")
    print("ShiftGuard-CV results:", json.dumps(res["matrix"], indent=2))


if __name__ == "__main__":
    main()
