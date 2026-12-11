"""Interactive Streamlit lab for inspecting CV corruptions and model robustness."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from shiftguard.perturbations import SUITE_SPECS, apply_perturbation, evaluate_robustness_suite

st.set_page_config(page_title="ShiftGuard-CV · Robustness Lab", page_icon="👁️", layout="wide")
st.title("ShiftGuard-CV · Vision Perturbation & Robustness Stress Lab")

tab_matrix, tab_inspect = st.tabs(["7-Corruption Accuracy Matrix", "Interactive Perturbation Lab"])

with tab_matrix:
    res = evaluate_robustness_suite()
    df = pd.DataFrame(res["matrix"]).T * 100.0
    st.dataframe(df.style.format("{:.1f}%"), use_container_width=True)

with tab_inspect:
    raw_imgs, labels = load_digits(return_X_y=True)
    imgs = raw_imgs.reshape(-1, 8, 8) / 16.0
    _, x_test, _, y_test = train_test_split(imgs, labels, stratify=labels, test_size=0.25, random_state=42)

    idx = st.slider("Test sample index", 0, len(x_test) - 1, 0)
    kind = st.selectbox("Perturbation", ["shift_x", "blur", "cutout", "noise", "contrast"])
    sev = st.slider("Severity", -2.0 if kind == "shift_x" else 0.1, 3.0 if kind in ("shift_x", "cutout") else 1.5, 1.0)
    perturbed = apply_perturbation(x_test[idx : idx + 1], kind, sev)[0]

    c1, c2 = st.columns(2)
    c1.image(x_test[idx], caption=f"Clean Digit (label={y_test[idx]})", width=240, clamp=True)
    c2.image(perturbed, caption=f"Perturbed ({kind}, severity={sev})", width=240, clamp=True)
