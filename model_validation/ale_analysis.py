"""
ale_analysis.py

Accumulated Local Effects (ALE) analysis for the final CatBoost
friction-work prediction model.

This script:
- loads the trained CatBoost surrogate model,
- reconstructs the held-out test set,
- computes ALE responses for dominant physical variables,
- generates individual ALE plots,
- creates a 6-panel summary figure,
- and evaluates monotonic physical consistency.

The analysis is used to verify that the model preserves
physically meaningful relationships between vehicle dynamics,
road geometry, and predicted friction work.
"""

from pathlib import Path
import time
import warnings

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from catboost import CatBoostRegressor, Pool
from PyALE import ale
from sklearn.metrics import r2_score

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT_DIR / "datasets"
MODEL_DIR = ROOT_DIR / "saved_models"
OUTPUT_DIR = ROOT_DIR / "plots" / "ale"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "catboost_final_model.cbm"
CLEAN_PATH = DATA_DIR / "final_dataset_clean.parquet"
RAW_PATH = DATA_DIR / "final_dataset.parquet"

# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

TARGET = "Sector_FW_kJ"
RANDOM_SEED = 42
GRID_SIZE = 20

CAT_FEATURES = [
    "Vehicle_ID",
    "Tyre_class",
    "Vehicle_class",
    "Sector_Class",
    "Maneuver_Label",
    "Underground",
    "Label_fuel_efficiency_class",
    "Label_wet_grip_class",
]

FEATURES = [
    ("Corner angle (degrees)", "increase", "Corner Angle (degrees)"),
    ("End speed (m/s)", "increase", "End Speed (m/s)"),
    ("Deceleration constant (m.s^-2)", "increase", "Deceleration (m/s²)"),
    ("Start speed (m/s)", "increase", "Start Speed (m/s)"),
    ("Corner radius (m)", "decrease", "Corner Radius (m)"),
    ("Distance (m)", "increase", "Distance (m)"),
    ("delta_v_ms", "increase", "Speed Change Δv (m/s)"),
    ("RolCoef_u", "increase", "Rolling Resistance (RolCoef_u)"),
    ("Curvature", "increase", "Curvature (1/m)"),
]

SUMMARY_FEATURES = [
    "Corner angle (degrees)",
    "End speed (m/s)",
    "Deceleration constant (m.s^-2)",
    "Start speed (m/s)",
    "Corner radius (m)",
    "Curvature",
]

COLORS = {
    "increase": "#E8631A",
    "decrease": "#7B2D8B",
}

# ---------------------------------------------------------------------
# Load model
# ---------------------------------------------------------------------

model = CatBoostRegressor()
model.load_model(MODEL_PATH)

print("Loaded CatBoost model.")

# ---------------------------------------------------------------------
# Load dataset and reconstruct test split
# ---------------------------------------------------------------------

df = pd.read_parquet(CLEAN_PATH)
df_raw = pd.read_parquet(RAW_PATH, columns=["Run_ID", "Vehicle_ID"])

if "Vehicle_ID" not in df.columns:
    df["Vehicle_ID"] = df_raw["Vehicle_ID"].values

cat_cols = [c for c in CAT_FEATURES if c in df.columns]

df["_run"] = df_raw["Run_ID"].values

batch_cls = (
    df.groupby("_run")["Sector_Class"]
    .agg(lambda x: x.value_counts().index[0])
    .reset_index()
)

batch_cls.columns = ["Run_ID", "dominant"]

test_batches = []

for cls in batch_cls["dominant"].unique():

    batches = batch_cls[
        batch_cls["dominant"] == cls
    ]["Run_ID"].tolist()

    n_test = max(1, int(len(batches) * 0.2))

    np.random.seed(RANDOM_SEED)
    np.random.shuffle(batches)

    test_batches.extend(batches[:n_test])

X_test = df[df["_run"].isin(test_batches)].drop(
    columns=[TARGET, "_run"]
)

y_test = df[df["_run"].isin(test_batches)][TARGET].values

# ---------------------------------------------------------------------
# Verify model performance
# ---------------------------------------------------------------------

X_cb = X_test.copy()

for col in cat_cols:
    X_cb[col] = X_cb[col].astype(str)

cat_idx = [
    X_cb.columns.get_loc(c)
    for c in cat_cols
]

r2 = r2_score(
    y_test,
    model.predict(Pool(X_cb, cat_features=cat_idx))
)

print(f"Test set rows: {len(X_test):,}")
print(f"Test R²: {r2:.4f}")

# ---------------------------------------------------------------------
# CatBoost prediction wrapper for PyALE
# ---------------------------------------------------------------------

class CatBoostPredictor:
    """
    Wrapper enabling CatBoost compatibility with PyALE.
    """

    def __init__(self, model, categorical_columns):
        self.model = model
        self.categorical_columns = categorical_columns

    def predict(self, X):

        X_copy = X.copy()

        for col in self.categorical_columns:
            if col in X_copy.columns:
                X_copy[col] = X_copy[col].astype(str)

        cat_idx = [
            X_copy.columns.get_loc(c)
            for c in self.categorical_columns
            if c in X_copy.columns
        ]

        return self.model.predict(
            Pool(X_copy, cat_features=cat_idx)
        )


predictor = CatBoostPredictor(model, cat_cols)

# ---------------------------------------------------------------------
# Compute ALE responses
# ---------------------------------------------------------------------

results = {}

print("\nComputing ALE responses...\n")

for feature, direction, label in FEATURES:

    start = time.time()

    ale_df = ale(
        X=X_test,
        model=predictor,
        feature=[feature],
        feature_type="continuous",
        grid_size=GRID_SIZE,
        include_CI=True,
        C=0.95,
        plot=False,
    )

    elapsed = time.time() - start

    x = ale_df.index.values.astype(float)
    effect = ale_df["eff"].values

    lower = (
        ale_df["lowerCI_95%"].values
        if "lowerCI_95%" in ale_df.columns
        else effect
    )

    upper = (
        ale_df["upperCI_95%"].values
        if "upperCI_95%" in ale_df.columns
        else effect
    )

    counts = (
        ale_df["size"].values
        if "size" in ale_df.columns
        else None
    )

    diffs = np.diff(
        effect if direction == "increase"
        else effect[::-1]
    )

    monotonic_pct = (
        (diffs >= 0).sum() / len(diffs) * 100
    )

    print(
        f"{label:<35}"
        f"{monotonic_pct:>6.0f}% monotonic"
        f"   ({elapsed:.0f}s)"
    )

    results[feature] = {
        "x": x,
        "effect": effect,
        "lower": lower,
        "upper": upper,
        "counts": counts,
        "direction": direction,
        "label": label,
        "monotonic_pct": monotonic_pct,
    }

# ---------------------------------------------------------------------
# Individual ALE plots
# ---------------------------------------------------------------------

print("\nGenerating individual ALE plots...")

for feature, direction, label in FEATURES:

    result = results[feature]
    color = COLORS[direction]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # ALE curve
    ax = axes[0]

    ax.fill_between(
        result["x"],
        result["lower"],
        result["upper"],
        alpha=0.2,
        color=color,
    )

    ax.plot(
        result["x"],
        result["effect"],
        color=color,
        lw=2,
        marker="o",
        markersize=4,
        markevery=4,
    )

    ax.axhline(
        0,
        color="black",
        lw=0.8,
        linestyle="--",
        alpha=0.4,
    )

    ax.set_xlabel(label)
    ax.set_ylabel("ALE Effect (kJ)")
    ax.set_title(label)

    arrow = "↑" if direction == "increase" else "↓"

    ax.text(
        0.04,
        0.92,
        f"{arrow} {result['monotonic_pct']:.0f}% monotonic",
        transform=ax.transAxes,
        fontsize=9,
        fontweight="bold",
        bbox=dict(
            boxstyle="round,pad=0.3",
            facecolor="white",
            alpha=0.8,
        ),
    )

    ax.spines[["top", "right"]].set_visible(False)
    ax.yaxis.grid(True, alpha=0.3)

    if feature == "Corner radius (m)":
        ax.set_xlim(result["x"].min(), 200)

    # Sample distribution
    ax = axes[1]

    if result["counts"] is not None:

        ax.bar(
            range(len(result["counts"])),
            result["counts"],
            color=color,
            alpha=0.6,
            edgecolor="white",
        )

        ax.set_xticks(range(len(result["counts"])))
        ax.set_xticklabels(
            [f"{v:.2g}" for v in result["x"]],
            rotation=45,
            ha="right",
            fontsize=7,
        )

        ax.set_ylabel("Rows per bin")
        ax.set_title("Sample distribution")

        ax.spines[["top", "right"]].set_visible(False)
        ax.yaxis.grid(True, alpha=0.3)

    else:
        ax.set_visible(False)

    plt.tight_layout()

    safe_name = (
        feature.replace(" ", "_")
        .replace("(", "")
        .replace(")", "")
        .replace("/", "")
        .replace(".", "")
        .replace("^", "")
    )

    plt.savefig(
        OUTPUT_DIR / f"ale_{safe_name}.png",
        dpi=150,
        bbox_inches="tight",
    )

    plt.close()

# ---------------------------------------------------------------------
# Summary ALE figure
# ---------------------------------------------------------------------

print("Generating summary ALE figure...")

fig, axes = plt.subplots(2, 3, figsize=(19, 10))
axes = axes.flatten()

for i, feature in enumerate(SUMMARY_FEATURES):

    result = results[feature]
    color = COLORS[result["direction"]]

    ax = axes[i]

    x_plot = result["x"]
    effect_plot = result["effect"]
    lower_plot = result["lower"]
    upper_plot = result["upper"]

    if feature == "Corner radius (m)":

        mask = x_plot <= 200

        x_plot = x_plot[mask]
        effect_plot = effect_plot[mask]
        lower_plot = lower_plot[mask]
        upper_plot = upper_plot[mask]

    ax.fill_between(
        x_plot,
        lower_plot,
        upper_plot,
        alpha=0.18,
        color=color,
    )

    ax.plot(
        x_plot,
        effect_plot,
        color=color,
        lw=2.5,
        marker="o",
        markersize=3,
        markevery=4,
    )

    ax.axhline(
        0,
        color="black",
        lw=0.7,
        linestyle="--",
        alpha=0.4,
    )

    arrow = (
        "↑"
        if result["direction"] == "increase"
        else "↓"
    )

    ax.text(
        0.05,
        0.90,
        f"{arrow} {result['monotonic_pct']:.0f}% monotonic",
        transform=ax.transAxes,
        fontsize=9,
        fontweight="bold",
        bbox=dict(
            boxstyle="round,pad=0.2",
            facecolor="white",
            alpha=0.85,
        ),
    )

    ax.set_title(result["label"])
    ax.set_xlabel(result["label"])
    ax.set_ylabel("ALE Effect (kJ)")

    ax.spines[["top", "right"]].set_visible(False)
    ax.yaxis.grid(True, alpha=0.3)

plt.suptitle(
    "ALE Analysis — CatBoost Friction-Work Model",
    fontsize=13,
    fontweight="bold",
)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "ale_summary_6panel.png",
    dpi=150,
    bbox_inches="tight",
)

plt.close()

# ---------------------------------------------------------------------
# Console summary
# ---------------------------------------------------------------------

print("\nALE Summary\n")
print(
    f"{'Feature':<35}"
    f"{'Expected':>12}"
    f"{'Monotonic':>14}"
)

print("-" * 65)

for feature, direction, label in FEATURES:

    result = results[feature]

    arrow = (
        "↑"
        if direction == "increase"
        else "↓"
    )

    print(
        f"{label:<35}"
        f"{arrow:>12}"
        f"{result['monotonic_pct']:>12.0f}%"
    )

print("\nDone.")