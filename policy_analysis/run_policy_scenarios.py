"""
run_policy_scenarios.py

Run CatBoost inference on scenario simulation outputs and
aggregate predicted friction-work metrics across policy scenarios.

The script:

- Loads scenario simulation outputs
- Reconstructs model input features
- Applies a trained CatBoost model
- Generates scenario-level summaries
- Produces comparison visualisations

Supported scenario families:
- speed_limit
- fleet
- heavy_share
"""

import argparse
import os
import glob
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from catboost import CatBoostRegressor, Pool
from openpyxl import load_workbook

warnings.filterwarnings("ignore", category=UserWarning)

# =========================================================
# PATHS
# =========================================================
DATA_DIR = os.getenv("DATA_DIR", "data")
MODEL_DIR = os.getenv("MODEL_DIR", "models")
SCENARIO_ROOT = os.path.join(DATA_DIR, "scenario_results")
CLEAN_PATH    = os.path.join(MODEL_DIR, "datasets/final_dataset_clean.parquet")
CB_MODEL_PATH = os.path.join(MODEL_DIR, "catboost_final_model.cbm")

TARGET = "Sector_FW_kJ"

CAT_FEATURES = [
    "Vehicle_ID", "Tyre_class", "Vehicle_class", "Sector_Class",
    "Maneuver_Label", "Underground", "Label_fuel_efficiency_class",
    "Label_wet_grip_class",
]

# Colour palette used across plots
PALETTE = ["#2E9E8F", "#E8C619", "#7B2D8B", "#E8631A", "#3E78B2",
           "#A45A52", "#6F9F4A", "#C2436A"]


# =========================================================
# READ ONE EXCEL FILE → sector-level long frame
# =========================================================
def read_scenario_excel(path):
    """
    Read a single Batch_NNN_Vehicle.xlsx into a per-sector DataFrame.

    Joins Sector data + Maneuver data on Sector number, attaches Vehicle and
    Tyre metadata as repeated columns. The schema matches the *raw* manoeuvre
    output (62 columns before cleaning) so the downstream feature builder
    can compute the same derived columns as the training cleaner.
    """
    try:
        wb = load_workbook(path, read_only=True, data_only=True)
        def sheet(name, required=True):
            if name not in wb.sheetnames:
                if required:
                    raise KeyError(f"sheet '{name}' not in workbook")
                return None
            ws = wb[name]
            rows = list(ws.values)
            if not rows:
                return None
            return pd.DataFrame(rows[1:], columns=rows[0])
        sec  = sheet("Sector data")
        man  = sheet("Maneuver data")
        veh  = sheet("Vehicle data")
        tyr  = sheet("Tyre_data")
        tst  = sheet("Test data")
        edge = sheet("Edge mapping", required=False)  
        wb.close()
    except Exception as e:
        print(f"   ⚠️  Could not read {os.path.basename(path)}: {e}")
        return None

    if sec is None or man is None or len(sec) == 0 or len(man) == 0:
        return None

    # Per-sector join (one maneuver per sector in this pipeline)
    df = sec.merge(man, on="Sector number", how="left",
                   suffixes=("_sec", "_man"))

    # Attach edge mapping if available 
    if edge is not None and len(edge) > 0:
        df = df.merge(edge, on="Sector number", how="left")

    # Broadcast vehicle / tyre / test metadata
    for col in veh.columns:
        df[col] = veh[col].iloc[0]
    for col in tyr.columns:
        df[col] = tyr[col].iloc[0]
    for col in tst.columns:
        if col not in df.columns:
            df[col] = tst[col].iloc[0]

    df["__source_file"] = os.path.basename(path)
    return df


# =========================================================
# FEATURE BUILDER 
# =========================================================
def build_features(df_raw, tyre_lookup):
    """
    Construct model features from raw scenario outputs.

    Applies the same feature transformations used during
    model training and returns a dataframe suitable for
    CatBoost inference.
    """
    df = df_raw.copy()

    # --- Identifier remapping (deterministic, collision-free) ---
    df["Vehicle_ID"] = df_raw["Vehicle type"]

    # Descriptive vehicle class (matches what was in training data)
    DESC_CLASS = {
        "Fiat_500e": "Micro", "VW_Golf_ICE": "Hatchback", "VW_ID3": "Compact_EV",
        "Kia_Niro_EV": "Compact_SUV", "Tesla_ModelY": "Premium_SUV",
        "Audi_eTron": "Luxury_SUV", "BMW_iX": "Luxury_SUV",
        "MB_Sprinter": "Commercial",
    }
    df["Vehicle_class"] = df["Vehicle_ID"].map(DESC_CLASS)

    # Regulatory tyre class (C1/C2) — fixed per vehicle in this study
    TYRE_CLASS_MAP = {
        "Fiat_500e": "C1", "VW_Golf_ICE": "C1", "VW_ID3": "C1",
        "Kia_Niro_EV": "C1", "Tesla_ModelY": "C1", "Audi_eTron": "C1",
        "BMW_iX": "C1", "MB_Sprinter": "C2",
    }
    df["Tyre_class"] = df["Vehicle_ID"].map(TYRE_CLASS_MAP)

    # --- Kinematic derivations ---
    df["Start speed (m/s)"] = pd.to_numeric(df["Start speed (m/s)"], errors="coerce")
    df["End speed (m/s)"]   = pd.to_numeric(df["End speed (m/s)"],   errors="coerce")
    df["Avg_Speed_ms"]      = (df["Start speed (m/s)"] + df["End speed (m/s)"]) / 2.0
    df["delta_v_ms"]        = df["End speed (m/s)"] - df["Start speed (m/s)"]

    df["Distance (m)"]          = pd.to_numeric(df["Distance (m)"], errors="coerce")
    df["Corner radius (m)"]     = pd.to_numeric(df["Corner radius (m)"], errors="coerce")
    df["Corner angle (degrees)"] = pd.to_numeric(df["Corner angle (degrees)"], errors="coerce")

    # Curvature: angle/distance for corners, 0 for straights
    # Curvature in radians/metre (= 1/radius), matching the R training formula.
    # The Excel files store angle in degrees, so we convert before dividing.
    # Curvature in m^-1 (1/radius), matching the R training-time formula.
    # Computed as inverse of corner radius, which is unit-consistent with the
    # training thresholds used in Sector_Class below.
    df["Curvature"] = np.where(
        df["Corner radius (m)"] > 0,
        1.0 / df["Corner radius (m)"].clip(lower=1e-3),
        0.0,
    )
    # Maneuver label + sector class
    df["Maneuver_Label"] = df["Maneuver code"]   # "Corner" / "Straight"
    df["is_corner"]      = (df["Maneuver_Label"] == "Corner").astype(int)
 
    # Sector_Class binning — matches the training-time R rule:
    #   case_when(
    #     grepl("corn", Maneuver_Label) & Curvature > 0.05  -> "Sharp Corner",
    #     grepl("corn", Maneuver_Label) & Curvature > 0.01  -> "Wide Curve",
    #     TRUE                                              -> "Straightaway"
    #   )
    is_corner_mask = df["is_corner"] == 1
    df["Sector_Class"] = np.where(
        is_corner_mask & (df["Curvature"] > 0.05),
        "Sharp Corner",
        np.where(
            is_corner_mask & (df["Curvature"] > 0.01),
            "Wide Curve",
            "Straightaway",
        ),
    )

    # --- Tyre label columns (from tyre sheet) ---
    df["Label_fuel_efficiency_class"] = df_raw["Fuel efficiency class"]
    df["Label_wet_grip_class"]        = df_raw["Wet grip class"]

    # --- Vehicle physical props ---
    df["Mass (kg)"]                  = pd.to_numeric(df_raw["Mass (kg)"], errors="coerce")
    df["Surface_Area (m2)"]          = pd.to_numeric(df_raw["Surface_Area (m2)"], errors="coerce")
    df["Aero_drag_coef (-)"]         = pd.to_numeric(df_raw["Aero_drag_coef (-)"], errors="coerce")
    df["Accel_0_100kph"]             = pd.to_numeric(df_raw["Accel_0_100kph"], errors="coerce")
    df["Vehicle_turning_diameter"]   = pd.to_numeric(df_raw["Vehicle_turning_diameter"], errors="coerce")
    df["Min_turning_radius (m)"]     = pd.to_numeric(df_raw["Min_turning_radius (m)"], errors="coerce")
    df["Total distance (km)"]        = pd.to_numeric(df_raw["Total distance (km)"], errors="coerce")

    # --- Constant + driver-inferred features ---
    df["v_wind"]                  = pd.to_numeric(df_raw["v_wind"], errors="coerce")
    df["Tau_Inferred"]            = pd.to_numeric(df_raw["Tau_Inferred"], errors="coerce")
    df["Sigma_Inferred"]          = pd.to_numeric(df_raw["Sigma_Inferred"], errors="coerce")
    df["SpeedFactor_Inferred"]    = pd.to_numeric(df_raw["SpeedFactor_Inferred"], errors="coerce")
    df["Accel_Effort_Normalised"] = pd.to_numeric(df_raw["Accel_Effort_Normalised"], errors="coerce")
    df["Longitudinal slope (%)"]  = pd.to_numeric(df_raw["Longitudinal slope (%)"], errors="coerce")
    df["Latitudinal slope (%)"]   = pd.to_numeric(df_raw["Latitudinal slope (%)"], errors="coerce")
    df["Underground"]             = df_raw["Underground"]
    df["Acceleration constant (m.s^-2)"] = pd.to_numeric(df_raw["Acceleration constant (m.s^-2)"], errors="coerce")
    df["Deceleration constant (m.s^-2)"] = pd.to_numeric(df_raw["Deceleration constant (m.s^-2)"], errors="coerce")

    # --- R-derived tyre physics columns: join on label triple ---
    key_cols = ["Tyre_class", "Label_fuel_efficiency_class", "Label_wet_grip_class"]
    for c in key_cols:
        df[c] = df[c].astype(str).str.strip()

    df = df.merge(tyre_lookup, on=key_cols, how="left")

    # Diagnostic for unmatched tyre setups
    missing_mask = df["RolCoef_u"].isna()
    if missing_mask.any():
        n_missing = int(missing_mask.sum())
        unmatched = df.loc[missing_mask, key_cols].drop_duplicates()
        print(f"   ⚠️  {n_missing} rows have unmatched tyre setup — filling with training median.")
        print(unmatched.to_string(index=False))
        # Fill with training-set median to keep inference running; tag the rows
        # so the user can decide whether to trust those predictions.
        med = tyre_lookup.drop(columns=key_cols).median(numeric_only=True)
        for c in med.index:
            df[c] = df[c].fillna(med[c])

    return df


# =========================================================
# TYRE LOOKUP BUILT FROM TRAINING DATA
# =========================================================
def build_tyre_lookup(clean_df):
    """
    Construct a lookup table of tyre-related parameters from
    the training dataset.

    The lookup is indexed by tyre class, fuel-efficiency label,
    and wet-grip label, and contains median values of all tyre
    physics parameters required during inference.

    Parameters
    ----------
    clean_df : pandas.DataFrame
        Cleaned training dataset used during model development.

    Returns
    -------
    pandas.DataFrame
        Tyre parameter lookup table.
    """
    cols = [
        "Tyre_class", "Label_fuel_efficiency_class", "Label_wet_grip_class",
        "RolCoef_min", "RolCoef_max", "GripIndex_min", "GripIndex_max",
        "RolCoef_u", "GripIndex_u",
        "Tau_Param", "Sigma_Param",
        "x_correct_mu_max_track_u", "optimal_slip_ratio_track_u",
    ]
    cols = [c for c in cols if c in clean_df.columns]
    grp = clean_df[cols].groupby(
        ["Tyre_class", "Label_fuel_efficiency_class", "Label_wet_grip_class"],
        dropna=False,
    ).median(numeric_only=True).reset_index()
    print(f"   Built tyre lookup with {len(grp)} unique tyre setups.")
    return grp


# =========================================================
# DISCOVERY — find all Excel files in a scenario family
# =========================================================
def discover_scenario_files(family):
    """
    Discover scenario simulation files for a given scenario family.

    Parameters
    ----------
    family : str
        Scenario family name (e.g. speed_limit, fleet,
        heavy_share).

    Returns
    -------
    list[tuple[str, str]]
        List of (scenario_label, file_path) pairs.
    """
    root = os.path.join(SCENARIO_ROOT, family)
    if not os.path.isdir(root):
        return []
    out = []
    for scen in sorted(os.listdir(root)):
        scen_dir = os.path.join(root, scen)
        if not os.path.isdir(scen_dir):
            continue
        for fp in sorted(glob.glob(os.path.join(scen_dir, "Batch_*.xlsx"))):
            out.append((scen, fp))
    return out


# =========================================================
# INFERENCE PER FAMILY
# =========================================================
def run_inference_for_family(family, cb_model, tyre_lookup, feature_names):
    """
    Run CatBoost inference for all simulations within a
    scenario family.

    Simulation outputs are converted into model features,
    passed through the trained CatBoost model, and returned
    as a single aggregated dataframe containing predicted
    friction-work values.

    Parameters
    ----------
    family : str
        Scenario family name.

    cb_model : CatBoostRegressor
        Trained CatBoost model.

    tyre_lookup : pandas.DataFrame
        Tyre parameter lookup table.

    feature_names : list[str]
        Ordered list of model input features expected by
        the CatBoost model.

    Returns
    -------
    pandas.DataFrame or None
        Combined prediction dataframe or None if no valid
        scenario files are available.
    """
    files = discover_scenario_files(family)
    if not files:
        print(f"\n  [skip] no files under scenario_results/{family}/")
        return None

    print(f"\n  Loading {len(files)} files from family '{family}'...")
    rows = []
    for scen, fp in files:
        df_raw = read_scenario_excel(fp)
        if df_raw is None or len(df_raw) == 0:
            continue
        df_feat = build_features(df_raw, tyre_lookup)
        df_feat["__scenario"]    = scen
        df_feat["__source_file"] = os.path.basename(fp)
        df_feat["__batch"]       = os.path.basename(fp).split("_")[1]
        df_feat["__vehicle"]     = df_feat["Vehicle_ID"]
        rows.append(df_feat)

    if not rows:
        print(f"   ⚠️  No usable rows for {family}.")
        return None

    df_all = pd.concat(rows, ignore_index=True)
    print(f"   Assembled {len(df_all):,} sectors across {df_all['__scenario'].nunique()} scenarios.")

    # Build inference matrix in the exact column order CatBoost expects
    missing = [c for c in feature_names if c not in df_all.columns]
    if missing:
        print(f"   ❌ Missing required features: {missing}")
        return None

    X = df_all[feature_names].copy()
    for c in CAT_FEATURES:
        if c in X.columns:
            X[c] = X[c].astype(str)

    cat_idx = [X.columns.get_loc(c) for c in CAT_FEATURES if c in X.columns]
    pool    = Pool(X, cat_features=cat_idx)

    y_pred = cb_model.predict(pool)
    y_pred = np.maximum(0.0, y_pred)
    df_all["FW_pred_kJ"] = y_pred

    # Per-km intensity (kJ / km of sector distance)
    dist_km = pd.to_numeric(df_all["Distance (m)"], errors="coerce") / 1000.0
    df_all["FW_pred_per_km"] = df_all["FW_pred_kJ"] / dist_km.clip(lower=1e-6)

    return df_all


# =========================================================
# AGGREGATION + PLOTS
# =========================================================
def summarise_and_plot(df_all, family, out_root):
    """
    Generate summary statistics and visualisations for a
    scenario family.

    Outputs include:

    - Sector-level prediction data
    - Scenario-level summaries
    - Vehicle-level summaries
    - Sector-class summaries
    - Comparison plots

    Parameters
    ----------
    df_all : pandas.DataFrame
        Sector-level prediction dataframe.

    family : str
        Scenario family name.

    out_root : str
        Root output directory.

    Returns
    -------
    pandas.DataFrame
        Scenario-level summary table.
    """
    out_dir = os.path.join(out_root, family)
    os.makedirs(out_dir, exist_ok=True)

    # --- Save raw long predictions ---
    long_cols = ["__scenario", "__batch", "__vehicle", "__source_file",
                 "Sector number", "Sector_Class", "Maneuver_Label",
                 "Distance (m)", "Avg_Speed_ms", "delta_v_ms",
                 "Corner radius (m)", "Corner angle (degrees)",
                 "Acceleration constant (m.s^-2)",
                 "Deceleration constant (m.s^-2)",
                 "Edge IDs", "Primary edge", "Edge count",  
                 "FW_pred_kJ", "FW_pred_per_km"]
    long_cols = [c for c in long_cols if c in df_all.columns]
    df_all[long_cols].to_parquet(os.path.join(out_dir, "predictions_long.parquet"),
                                  index=False)
    print(f"   Saved: {out_dir}/predictions_long.parquet")

    # --- Scenario-level summary ---
    by_scen = (df_all.groupby("__scenario")
                     .agg(n_sectors=("FW_pred_kJ", "size"),
                          fw_mean_kJ=("FW_pred_kJ", "mean"),
                          fw_sum_kJ=("FW_pred_kJ", "sum"),
                          fw_per_km_mean=("FW_pred_per_km", "mean"),
                          fw_per_km_p95=("FW_pred_per_km",
                                         lambda x: np.percentile(x, 95)))
                     .reset_index()
                     .sort_values("__scenario"))
    by_scen.to_csv(os.path.join(out_dir, "summary.csv"), index=False)
    print(f"   Saved: {out_dir}/summary.csv")

    # --- Scenario × Vehicle summary ---
    by_sv = (df_all.groupby(["__scenario", "__vehicle"])
                  .agg(n=("FW_pred_kJ", "size"),
                       fw_mean=("FW_pred_kJ", "mean"),
                       fw_per_km=("FW_pred_per_km", "mean"))
                  .reset_index())
    by_sv.to_csv(os.path.join(out_dir, "summary_by_vehicle.csv"), index=False)

    # --- Scenario × Sector class summary ---
    by_sc = (df_all.groupby(["__scenario", "Sector_Class"])
                  .agg(n=("FW_pred_kJ", "size"),
                       fw_per_km=("FW_pred_per_km", "mean"))
                  .reset_index())
    by_sc.to_csv(os.path.join(out_dir, "summary_by_sector_class.csv"), index=False)

    # --- Plot 1: mean FW per km by scenario ---
    fig, ax = plt.subplots(figsize=(10, 5))
    scens = by_scen["__scenario"].tolist()
    vals  = by_scen["fw_per_km_mean"].tolist()
    bars = ax.bar(scens, vals,
                  color=PALETTE[:len(scens)], edgecolor="white", alpha=0.9)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() * 1.005,
                f"{v:.2f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_ylabel("Mean predicted FW per km (kJ/km)")
    ax.set_xlabel("Scenario")
    ax.set_title(f"Friction work intensity by scenario — {family}", fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    ax.yaxis.grid(True, alpha=0.3)
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    p1 = os.path.join(out_dir, "fw_per_km.png")
    plt.savefig(p1, dpi=150, bbox_inches="tight"); plt.close()
    print(f"   Saved: {p1}")

    # --- Plot 2: per-vehicle FW per km, grouped by scenario ---
    vehicles = sorted(df_all["__vehicle"].unique())
    pivot = (by_sv.pivot(index="__scenario", columns="__vehicle",
                         values="fw_per_km")
                  .reindex(scens))
    fig, ax = plt.subplots(figsize=(12, 6))
    pivot.plot(kind="bar", ax=ax, edgecolor="white",
               color=PALETTE[:len(vehicles)], width=0.85)
    ax.set_ylabel("Mean FW per km (kJ/km)")
    ax.set_xlabel("Scenario")
    ax.set_title(f"FW per km by vehicle and scenario — {family}", fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    ax.yaxis.grid(True, alpha=0.3)
    ax.legend(title="Vehicle", bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    p2 = os.path.join(out_dir, "fw_by_scenario_vehicle.png")
    plt.savefig(p2, dpi=150, bbox_inches="tight"); plt.close()
    print(f"   Saved: {p2}")

    # --- Plot 3: FW per km by sector class across scenarios ---
    pivot_sc = (by_sc.pivot(index="__scenario", columns="Sector_Class",
                            values="fw_per_km")
                     .reindex(scens))
    fig, ax = plt.subplots(figsize=(11, 5))
    sc_order = [c for c in ["Straightaway", "Wide Curve", "Sharp Corner"]
                if c in pivot_sc.columns]
    pivot_sc[sc_order].plot(kind="bar", ax=ax, edgecolor="white",
                            color=["#2E9E8F", "#E8C619", "#7B2D8B"][:len(sc_order)],
                            width=0.8)
    ax.set_ylabel("Mean FW per km (kJ/km)")
    ax.set_xlabel("Scenario")
    ax.set_title(f"FW per km by sector class — {family}", fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    ax.yaxis.grid(True, alpha=0.3)
    ax.legend(title="Sector class", fontsize=9)
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    p3 = os.path.join(out_dir, "fw_by_sector_class.png")
    plt.savefig(p3, dpi=150, bbox_inches="tight"); plt.close()
    print(f"   Saved: {p3}")

    return by_scen


# =========================================================
# MAIN
# =========================================================
def main():
    """
    Execute the scenario inference pipeline.

    Loads the trained CatBoost model, reconstructs scenario
    features, performs inference across one or more scenario
    families, and generates summary outputs and visualisations.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--family", default="all",
                        choices=["all", "speed_limit", "fleet", "heavy_share"])
    args = parser.parse_args()

    print("=" * 65)
    print("  SCENARIO INFERENCE — CatBoost")
    print(f"  Model : {CB_MODEL_PATH}")
    print(f"  Root  : {SCENARIO_ROOT}")
    print("=" * 65)

    # Load model
    print("\n→ Loading CatBoost model...")
    cb = CatBoostRegressor()
    cb.load_model(CB_MODEL_PATH)
    feature_names = cb.feature_names_
    print(f"   Model expects {len(feature_names)} features.")

    # Build tyre lookup from training data
    print("\n→ Building tyre lookup from training data...")
    clean = pd.read_parquet(CLEAN_PATH)
    tyre_lookup = build_tyre_lookup(clean)

    # Determine families
    families = (["speed_limit", "fleet", "heavy_share"]
                if args.family == "all" else [args.family])

    for fam in families:
        print(f"\n{'═' * 65}")
        print(f"  FAMILY: {fam}")
        print(f"{'═' * 65}")
        df_all = run_inference_for_family(fam, cb, tyre_lookup, feature_names)
        if df_all is None:
            continue
        summary = summarise_and_plot(df_all, fam, SCENARIO_ROOT)
        print(f"\n   Summary ({fam}):")
        print(summary.to_string(index=False))

    print(f"\n{'=' * 65}")
    print("  ✅ INFERENCE COMPLETE")
    print(f"{'=' * 65}")


if __name__ == "__main__":
    main()