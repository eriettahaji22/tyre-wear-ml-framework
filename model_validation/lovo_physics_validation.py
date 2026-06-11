"""
lovo_physics_validation.py

Leave-One-Vehicle-Out (LOVO) evaluation — PHYSICS-ONLY FEATURES.

Leave-One-Group-Out evaluation for friction-work prediction models.

This script evaluates model generalisation to unseen vehicle types by:

- Training on all vehicles except one
- Testing on the held-out vehicle
- Comparing XGBoost, CatBoost and MLP regressors
- Reporting overall and class-specific performance

Vehicle-specific attributes can optionally be excluded to assess
the contribution of physics-based features to model performance.

Outputs include:
- Holdout performance tables
- Prediction and residual plots
- Cross-vehicle summary visualisations
"""

# =============================================================================
# IMPORTS
# =============================================================================
import os
import time
import warnings
import multiprocessing
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.neural_network import MLPRegressor

import xgboost as xgb

try:
    from catboost import CatBoostRegressor, Pool
    CATBOOST_AVAILABLE = True
except ImportError:
    CATBOOST_AVAILABLE = False
    print("CatBoost not installed")

warnings.filterwarnings("ignore")

# =============================================================================
# Data and output paths
# =============================================================================
DATA_DIR = "data"

CLEAN_PATH = os.path.join(DATA_DIR, "final_dataset_clean.parquet")
RAW_PATH   = os.path.join(DATA_DIR, "final_dataset.parquet")
MODEL_DIR  = "/content/holdout_physics_mlp_outputs"
os.makedirs(MODEL_DIR, exist_ok=True)

# =============================================================================
# CONFIG
# =============================================================================
TARGET      = 'Sector_FW_kJ'
RANDOM_SEED = 42
N_CORES     = multiprocessing.cpu_count()

# Categorical features that are safe to keep — they vary within vehicles
CAT_FEATURES = [
    'Sector_Class',
    'Maneuver_Label',
]

DROP_FEATURES = [
    'Vehicle_ID',
    'Vehicle_class',
    'Tyre_class',
    'Label_fuel_efficiency_class',
    'Label_wet_grip_class',
    'Longitudinal slope (%)',
    'Latitudinal slope (%)',
    'Underground',
    'Mass (kg)',
    'Surface_Area (m2)',
    'Aero_drag_coef (-)',
    'Accel_0_100kph',
    'Vehicle_turning_diameter',
    'Min_turning_radius (m)',
    'RolCoef_min',
    'RolCoef_max',
    'GripIndex_min',
    'GripIndex_max',
]

CLASS_WEIGHTS = {
    'Straightaway': 1.0,
    'Wide Curve':   3.0,
    'Sharp Corner': 10.0,
}

# MLP hyperparameters
MLP_PARAMS = {
    'hidden_layer_sizes':  (128, 64),
    'activation':          'relu',
    'solver':              'adam',
    'learning_rate_init':  0.001,
    'max_iter':            200,
    'early_stopping':      True,
    'validation_fraction': 0.1,
    'n_iter_no_change':    15,
    'random_state':        RANDOM_SEED,
    'verbose':             False,
}

MLP_CLASS_WEIGHTS = {
    'Straightaway': 1.0,
    'Wide Curve':   2.0,
    'Sharp Corner': 5.0,
}

COLORS = {
    'Straightaway': '#2E9E8F',
    'Wide Curve':   '#E8C619',
    'Sharp Corner': '#7B2D8B',
}

XGBOOST_PARAMS = {
    'objective':             'reg:squarederror',
    'tree_method':           'hist',
    'device':                'cpu',
    'n_estimators':          2000,
    'learning_rate':         0.05,
    'max_depth':             6,
    'min_child_weight':      5,
    'subsample':             0.8,
    'colsample_bytree':      0.8,
    'gamma':                 0,
    'reg_alpha':             0,
    'reg_lambda':            1,
    'nthread':               N_CORES,
    'random_state':          RANDOM_SEED,
    'early_stopping_rounds': 50,
}

CATBOOST_PARAMS = {
    'iterations':            2000,
    'learning_rate':         0.05,
    'depth':                 6,
    'loss_function':         'RMSE',
    'eval_metric':           'RMSE',
    'random_seed':           RANDOM_SEED,
    'thread_count':          N_CORES,
    'early_stopping_rounds': 50,
    'verbose':               False,
}

# =============================================================================
# HELPERS
# =============================================================================
def compute_metrics(y_true, y_pred):
    """
    Compute regression performance metrics.

    Parameters
    ----------
    y_true : array-like
        Ground-truth target values.

    y_pred : array-like
        Model predictions.

    Returns
    -------
    dict
        Dictionary containing R², RMSE, MAE, and sample count.
    """
    return {
        'r2':   float(r2_score(y_true, y_pred)),
        'rmse': float(np.sqrt(mean_squared_error(y_true, y_pred))),
        'mae':  float(mean_absolute_error(y_true, y_pred)),
        'n':    int(len(y_true)),
    }


def evaluate_all_classes(y_true, y_pred, sector_class, label=''):
    """
    Evaluate model performance overall and for each sector class.

    Parameters
    ----------
    y_true : array-like
        Ground-truth target values.

    y_pred : array-like
        Model predictions.

    sector_class : array-like
        Sector-class labels corresponding to each sample.

    label : str, optional
        Model name used when printing metrics.

    Returns
    -------
    dict
        Nested dictionary containing regression metrics for
        Overall, Straightaway, Wide Curve, and Sharp Corner
        subsets.
    """
    results = {}
    for cls_label, mask in [
        ('Overall',      np.ones(len(y_true), dtype=bool)),
        ('Straightaway', sector_class == 'Straightaway'),
        ('Wide Curve',   sector_class == 'Wide Curve'),
        ('Sharp Corner', sector_class == 'Sharp Corner'),
    ]:
        mask = np.array(mask)
        if mask.sum() == 0:
            continue
        m = compute_metrics(
            np.array(y_true)[mask],
            np.array(y_pred)[mask],
        )
        results[cls_label] = m
        if label:
            print(f"     {cls_label:20s}  R2={m['r2']:.4f}  "
                  f"RMSE={m['rmse']:.4f}  MAE={m['mae']:.4f}  (n={m['n']:,})")
    return results


def build_sample_weights(sector_class_series):
    """
    Construct class-balanced sample weights.

    Parameters
    ----------
    sector_class_series : pandas.Series
        Sector-class labels.

    Returns
    -------
    numpy.ndarray
        Sample weights aligned with the input rows.
    """
    return np.array(
        sector_class_series.map(CLASS_WEIGHTS).fillna(1.0).values,
        dtype=float
    )

def build_mlp_sample_weights(sector_class_series):
    """
    Construct sample weights for MLP training.

    A reduced weighting scheme is used to limit excessive
    dataset growth during oversampling.

    Parameters
    ----------
    sector_class_series : pandas.Series
        Sector-class labels.

    Returns
    -------
    numpy.ndarray
        Sample weights aligned with the input rows.
    """
    return np.array(
        sector_class_series.map(MLP_CLASS_WEIGHTS).fillna(1.0).values,
        dtype=float
    )


def prepare_mlp_data(X_tr, X_val, X_te, cat_cols):
    """
    Label-encode categoricals and standard-scale all features for MLP.
    Uses __unknown__ token for any unseen labels in val/test — safe for LOVO.
    """
    X_tr = X_tr.copy(); X_val = X_val.copy(); X_te = X_te.copy()
    encoders = {}
    for col in cat_cols:
        if col in X_tr.columns:
            le = LabelEncoder()
            train_vals = X_tr[col].astype(str).tolist()
            le.fit(train_vals + ['__unknown__'])
            X_tr[col] = le.transform(X_tr[col].astype(str))

            def safe_transform(series, fitted_le):
                known = set(fitted_le.classes_)
                return fitted_le.transform(
                    series.astype(str).map(
                        lambda v: v if v in known else '__unknown__'
                    )
                )
            X_val[col] = safe_transform(X_val[col], le)
            X_te[col]  = safe_transform(X_te[col],  le)
            encoders[col] = le

    scaler   = StandardScaler()
    X_tr_sc  = scaler.fit_transform(X_tr)
    X_val_sc = scaler.transform(X_val)
    X_te_sc  = scaler.transform(X_te)
    return X_tr_sc, X_val_sc, X_te_sc, scaler, encoders


def apply_sample_weights_oversample(X, y, weights):
    """
    Apply weighted row oversampling for MLP training.

    Since MLPRegressor does not support sample weights,
    observations are duplicated according to their
    class-based weights.

    Parameters
    ----------
    X : array-like
        Feature matrix.

    y : array-like
        Target values.

    weights : array-like
        Sample weights.

    Returns
    -------
    tuple
        Oversampled feature matrix and target vector.
    """
    rng           = np.random.default_rng(RANDOM_SEED)
    w             = np.array(weights, dtype=float)
    norm_w        = w / w.min()
    repeat_counts = np.round(norm_w).astype(int)
    X_rep = np.repeat(X, repeat_counts, axis=0)
    y_rep = np.repeat(
        y.values if hasattr(y, 'values') else y,
        repeat_counts, axis=0
    )
    idx = rng.permutation(len(X_rep))
    return X_rep[idx], y_rep[idx]


def plot_predictions(y_true, y_pred, sector_class, path, title=''):
    """
    Generate prediction and residual diagnostic plots.

    The first panel compares predicted and actual values,
    while the second visualises residuals across sector
    classes.

    Parameters
    ----------
    y_true : array-like
        Ground-truth target values.

    y_pred : array-like
        Model predictions.

    sector_class : array-like
        Sector-class labels.

    path : str
        Output image path.

    title : str, optional
        Figure title.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    ax = axes[0]
    for cls, color in COLORS.items():
        mask = np.array(sector_class == cls)
        if mask.sum() > 0:
            ax.scatter(np.array(y_true)[mask], np.array(y_pred)[mask],
                       alpha=0.3, s=4, color=color, label=cls, rasterized=True)
    lim = max(np.array(y_true).max(), np.array(y_pred).max()) * 1.05
    ax.plot([0, lim], [0, lim], 'k--', lw=1, alpha=0.6)
    ax.set_xlabel('Actual FW (kJ)')
    ax.set_ylabel('Predicted FW (kJ)')
    ax.set_title('Predicted vs Actual', fontweight='bold')
    ax.legend(markerscale=3, fontsize=9)
    ax.spines[['top', 'right']].set_visible(False)

    ax = axes[1]
    residuals = np.array(y_pred) - np.array(y_true)
    for cls, color in COLORS.items():
        mask = np.array(sector_class == cls)
        if mask.sum() > 0:
            ax.scatter(np.array(y_true)[mask], residuals[mask],
                       alpha=0.3, s=4, color=color, label=cls, rasterized=True)
    ax.axhline(0, color='k', lw=1, linestyle='--', alpha=0.6)
    ax.set_xlabel('Actual FW (kJ)')
    ax.set_ylabel('Residual (Predicted - Actual)')
    ax.set_title('Residuals', fontweight='bold')
    ax.legend(markerscale=3, fontsize=9)
    ax.spines[['top', 'right']].set_visible(False)

    plt.suptitle(title, fontsize=13, fontweight='bold', y=1.01)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"   Saved: {path}")


# =============================================================================
# SINGLE HOLD-OUT FOLD
# =============================================================================
def run_holdout_fold(df, held_out_vehicle, cat_cols_present):
    """
    Execute a single leave-one-vehicle-out validation fold.

    A model is trained using data from all vehicles except
    the held-out vehicle and evaluated exclusively on the
    unseen vehicle.

    Parameters
    ----------
    df : pandas.DataFrame
        Dataset containing all available vehicles.

    held_out_vehicle : str
        Vehicle identifier used for testing.

    cat_cols_present : list[str]
        Categorical feature names present in the dataset.

    Returns
    -------
    dict
        Evaluation metrics for all trained models.
    """
    train_mask = df['_Vehicle_ID'] != held_out_vehicle
    test_mask  = df['_Vehicle_ID'] == held_out_vehicle

    X_all = df.drop(columns=[TARGET, '_Vehicle_ID'])
    y_all = df[TARGET]

    X_tr_full = X_all[train_mask]
    y_tr_full = y_all[train_mask]
    X_te      = X_all[test_mask]
    y_te      = y_all[test_mask]
    sec_te    = X_te['Sector_Class'].astype(str)

    print(f"   Train: {len(X_tr_full):,} rows  |  "
          f"Test (held-out: '{held_out_vehicle}'): {len(X_te):,} rows")
    print(f"   Features used: {X_tr_full.shape[1]}")

    X_tr, X_val, y_tr, y_val, w_tr, _ = train_test_split(
        X_tr_full, y_tr_full,
        build_sample_weights(X_tr_full['Sector_Class']),
        test_size=0.1, random_state=RANDOM_SEED
    )

    fold_metrics = {}
    prefix = os.path.join(MODEL_DIR, f"holdout_{held_out_vehicle}")

    # ------------------------------------------------------------------
    # XGBOOST
    # ------------------------------------------------------------------
    print(f"   Training XGBoost...")
    t0 = time.time()
    xgb_model = xgb.XGBRegressor(**XGBOOST_PARAMS, enable_categorical=True)
    xgb_model.fit(
        X_tr, y_tr,
        eval_set=[(X_val, y_val)],
        sample_weight=w_tr,
        verbose=False,
    )
    print(f"   XGBoost done in {time.time()-t0:.1f}s  |  "
          f"Best iter: {xgb_model.best_iteration}")

    y_pred_xgb  = xgb_model.predict(X_te)
    xgb_metrics = evaluate_all_classes(
        y_te.values, y_pred_xgb, sec_te, label='XGBoost'
    )
    plot_predictions(
        y_te.values, y_pred_xgb, sec_te,
        f"{prefix}_xgb_predictions.png",
        title=f"XGBoost - held out: {held_out_vehicle} (Physics-only)"
    )
    fold_metrics['XGBoost'] = xgb_metrics

    # ------------------------------------------------------------------
    # CATBOOST
    # ------------------------------------------------------------------
    if CATBOOST_AVAILABLE:
        print(f"   Training CatBoost...")
        t0 = time.time()

        X_tr_cb  = X_tr.copy()
        X_val_cb = X_val.copy()
        X_te_cb  = X_te.copy()
        for col in cat_cols_present:
            if col in X_tr_cb.columns:
                X_tr_cb[col]  = X_tr_cb[col].astype(str)
                X_val_cb[col] = X_val_cb[col].astype(str)
                X_te_cb[col]  = X_te_cb[col].astype(str)

        cat_indices = [X_tr_cb.columns.get_loc(c)
                       for c in cat_cols_present if c in X_tr_cb.columns]

        train_pool = Pool(X_tr_cb,  y_tr,  cat_features=cat_indices, weight=w_tr)
        val_pool   = Pool(X_val_cb, y_val, cat_features=cat_indices)
        test_pool  = Pool(X_te_cb,  y_te,  cat_features=cat_indices)

        cb_model = CatBoostRegressor(**CATBOOST_PARAMS)
        cb_model.fit(train_pool, eval_set=val_pool)
        print(f"   CatBoost done in {time.time()-t0:.1f}s  |  "
              f"Best iter: {cb_model.best_iteration_}")

        y_pred_cb  = cb_model.predict(test_pool)
        cb_metrics = evaluate_all_classes(
            y_te.values, y_pred_cb, sec_te, label='CatBoost'
        )
        plot_predictions(
            y_te.values, y_pred_cb, sec_te,
            f"{prefix}_catboost_predictions.png",
            title=f"CatBoost - held out: {held_out_vehicle} (Physics-only)"
        )
        fold_metrics['CatBoost'] = cb_metrics

    # ------------------------------------------------------------------
    # MLP
    # ------------------------------------------------------------------
    print(f"   Training MLP (speed-optimised)...")
    t0 = time.time()

    X_tr_sc, X_val_sc, X_te_sc, _, _ = prepare_mlp_data(
        X_tr, X_val, X_te, cat_cols_present
    )

    w_tr_mlp       = build_mlp_sample_weights(X_tr['Sector_Class'])
    X_tr_w, y_tr_w = apply_sample_weights_oversample(X_tr_sc, y_tr, w_tr_mlp)
    print(f"   MLP oversampled: {len(X_tr_w):,} rows (from {len(y_tr):,})")

    mlp_model = MLPRegressor(**MLP_PARAMS)
    mlp_model.fit(X_tr_w, y_tr_w)
    print(f"   MLP done in {time.time()-t0:.1f}s  |  Iters: {mlp_model.n_iter_}")

    y_pred_mlp  = np.maximum(0, mlp_model.predict(X_te_sc))
    mlp_metrics = evaluate_all_classes(
        y_te.values, y_pred_mlp, sec_te, label='MLP'
    )
    plot_predictions(
        y_te.values, y_pred_mlp, sec_te,
        f"{prefix}_mlp_predictions.png",
        title=f"MLP - held out: {held_out_vehicle} (Physics-only)"
    )
    fold_metrics['MLP'] = mlp_metrics

    return fold_metrics


# =============================================================================
# SUMMARY PLOTS
# =============================================================================
def plot_holdout_summary(all_fold_results, path):
    """
    Generate a summary chart of overall LOVO performance.

    The plot compares overall R² scores for each held-out
    vehicle across all evaluated models.

    Parameters
    ----------
    all_fold_results : dict
        LOVO evaluation results.

    path : str
        Output image path.
    """
    vehicles = list(all_fold_results.keys())
    models   = ['XGBoost', 'CatBoost', 'MLP']
    colors   = {'XGBoost': '#2E9E8F', 'CatBoost': '#E8631A', 'MLP': '#7B2D8B'}
    baselines = {'XGBoost': 0.978, 'CatBoost': 0.989}

    x     = np.arange(len(vehicles))
    width = 0.25
    fig, ax = plt.subplots(figsize=(14, 6))

    for j, model_name in enumerate(models):
        r2_vals = [
            all_fold_results[v].get(model_name, {}).get('Overall', {}).get('r2', np.nan)
            for v in vehicles
        ]
        offset = (j - 1) * width
        bars = ax.bar(x + offset, r2_vals, width,
                      label=model_name, color=colors[model_name],
                      alpha=0.85, edgecolor='white')
        for bar in bars:
            h = bar.get_height()
            if not np.isnan(h):
                ax.text(bar.get_x() + bar.get_width()/2, h + 0.002,
                        f'{h:.3f}', ha='center', va='bottom',
                        fontsize=7, fontweight='bold')

    for model_name, r2 in baselines.items():
        ax.axhline(r2, color=colors[model_name], linestyle='--',
                   lw=1.2, alpha=0.5,
                   label=f'{model_name} original split (all features)')

    ax.set_xlabel('Held-Out Vehicle', fontsize=12)
    ax.set_ylabel('Overall R2', fontsize=12)
    ax.set_title(
        'Leave-One-Vehicle-Out: Overall R2 per Fold\n'
        '(Physics-Only Features — XGBoost | CatBoost | MLP)',
        fontsize=13, fontweight='bold'
    )
    ax.set_xticks(x)
    ax.set_xticklabels(vehicles, rotation=15, ha='right')
    ax.set_ylim(0, 1.08)
    ax.legend(fontsize=8, loc='lower right')
    ax.spines[['top', 'right']].set_visible(False)
    ax.yaxis.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n   Summary plot saved: {path}")


def plot_holdout_by_class(all_fold_results, path):
    """
    Generate sector-class LOVO performance plots.

    Separate performance curves are produced for each model,
    showing R² variation across held-out vehicles and sector
    classes.

    Parameters
    ----------
    all_fold_results : dict
        LOVO evaluation results.

    path : str
        Output image path.
    """
    vehicles = list(all_fold_results.keys())
    classes  = ['Overall', 'Straightaway', 'Wide Curve', 'Sharp Corner']
    models   = ['XGBoost', 'CatBoost', 'MLP']
    colors   = ['#444444', '#2E9E8F', '#E8C619', '#7B2D8B']

    fig, axes = plt.subplots(1, len(models), figsize=(20, 6), sharey=True)

    for ax, model_name in zip(axes, models):
        for cls, color in zip(classes, colors):
            r2_vals = [
                all_fold_results[v].get(model_name, {}).get(cls, {}).get('r2', np.nan)
                for v in vehicles
            ]
            ax.plot(vehicles, r2_vals, marker='o', label=cls, color=color, lw=2)

        ax.set_title(f'{model_name} - R2 by Sector Class', fontweight='bold')
        ax.set_xlabel('Held-Out Vehicle')
        ax.set_ylabel('R2')
        ax.set_ylim(0, 1.05)
        ax.axhline(0.95, color='gray', linestyle=':', lw=1, alpha=0.5,
                   label='R2=0.95 reference')
        ax.legend(fontsize=9)
        ax.tick_params(axis='x', rotation=15)
        ax.spines[['top', 'right']].set_visible(False)
        ax.yaxis.grid(True, alpha=0.3)

    plt.suptitle(
        'Leave-One-Vehicle-Out: R2 by Sector Class (Physics-Only Features)',
        fontsize=13, fontweight='bold'
    )
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"   Class breakdown plot saved: {path}")


# =============================================================================
# MAIN
# =============================================================================
print("=" * 65)
print("  LEAVE-ONE-VEHICLE-OUT — PHYSICS-ONLY FEATURES")
print("  Models: XGBoost | CatBoost | MLP")
print(f"  Dropping {len(DROP_FEATURES)} vehicle-fingerprint columns")
print(f"  Output: {MODEL_DIR}")
print("=" * 65)

# -------------------------------------------------------------------------
# LOAD
# -------------------------------------------------------------------------
print(f"\nLoading data...")
df     = pd.read_parquet(CLEAN_PATH)
df_raw = pd.read_parquet(RAW_PATH, columns=['Run_ID', 'Vehicle_ID'])

if 'Vehicle_ID' not in df.columns:
    df['Vehicle_ID'] = df_raw['Vehicle_ID'].values

# Stash Vehicle_ID for fold splitting — will NOT be used as a feature
df['_Vehicle_ID'] = df['Vehicle_ID']

# Drop all fingerprint columns
cols_to_drop = [c for c in DROP_FEATURES if c in df.columns]
df = df.drop(columns=cols_to_drop)

print(f"   {len(df):,} rows")
print(f"   Dropped {len(cols_to_drop)} fingerprint columns:")
for c in cols_to_drop:
    print(f"     - {c}")

remaining = [c for c in df.columns if c not in [TARGET, '_Vehicle_ID']]
print(f"\n   Remaining features ({len(remaining)}):")
for c in remaining:
    print(f"     + {c}")

vehicles         = sorted(df['_Vehicle_ID'].unique())
cat_cols_present = [c for c in CAT_FEATURES if c in df.columns]

print(f"\n   Vehicles ({len(vehicles)}): {vehicles}")
print(f"   Categorical features: {cat_cols_present}")

# -------------------------------------------------------------------------
# LEAVE-ONE-VEHICLE-OUT LOOP
# -------------------------------------------------------------------------
all_fold_results = {}

for i, held_out in enumerate(vehicles):
    print(f"\n{'='*65}")
    print(f"  FOLD {i+1}/{len(vehicles)} — Holding out: {held_out}")
    print(f"{'='*65}")
    fold_metrics = run_holdout_fold(df, held_out, cat_cols_present)
    all_fold_results[held_out] = fold_metrics

# -------------------------------------------------------------------------
# PRINT FULL RESULTS TABLE
# -------------------------------------------------------------------------
classes = ['Overall', 'Straightaway', 'Wide Curve', 'Sharp Corner']
models  = ['XGBoost', 'CatBoost', 'MLP']

for model_name in models:
    print(f"\n{'='*65}")
    print(f"  {model_name} — PHYSICS-ONLY HOLD-OUT RESULTS")
    print(f"{'='*65}")
    print(f"  {'Vehicle':<20}  {'R2':>8}  {'RMSE':>8}  "
          f"{'Straight R2':>11}  {'WideCurve R2':>12}  {'SharpCorner R2':>14}")
    print(f"  {'-'*80}")

    r2_list = []
    for v in vehicles:
        m    = all_fold_results[v].get(model_name, {})
        ov   = m.get('Overall',      {})
        st   = m.get('Straightaway', {})
        wc   = m.get('Wide Curve',   {})
        sc   = m.get('Sharp Corner', {})
        r2   = ov.get('r2',   float('nan'))
        rmse = ov.get('rmse', float('nan'))
        r2_list.append(r2)
        print(f"  {str(v):<20}  {r2:>8.4f}  {rmse:>8.4f}  "
              f"{st.get('r2', float('nan')):>11.4f}  "
              f"{wc.get('r2', float('nan')):>12.4f}  "
              f"{sc.get('r2', float('nan')):>14.4f}")

    print(f"  {'-'*80}")
    print(f"  {'MEAN':<20}  {np.nanmean(r2_list):>8.4f}")
    print(f"  {'STD':<20}  {np.nanstd(r2_list):>8.4f}")
    print(f"  {'MIN':<20}  {np.nanmin(r2_list):>8.4f}")
    print(f"  {'MAX':<20}  {np.nanmax(r2_list):>8.4f}")

# -------------------------------------------------------------------------
# THREE-WAY COMPARISON
# -------------------------------------------------------------------------
xgb_mean = np.nanmean([
    all_fold_results[v].get('XGBoost', {}).get('Overall', {}).get('r2', np.nan)
    for v in vehicles
])
cb_mean = np.nanmean([
    all_fold_results[v].get('CatBoost', {}).get('Overall', {}).get('r2', np.nan)
    for v in vehicles
])
mlp_mean = np.nanmean([
    all_fold_results[v].get('MLP', {}).get('Overall', {}).get('r2', np.nan)
    for v in vehicles
])

print(f"\n{'='*65}")
print(f"  FOUR-WAY COMPARISON (Overall R2)")
print(f"{'='*65}")
print(f"  {'Experiment':<42}  {'XGBoost':>8}  {'CatBoost':>9}  {'MLP':>7}")
print(f"  {'-'*73}")
print(f"  {'Original split (all features)':<42}  {'0.9784':>8}  {'0.9890':>9}  {'0.9940':>7}")
print(f"  {'LOVO hold-out (all features)':<42}  {'0.9003':>8}  {'0.9754':>9}  {'n/a*':>7}")
print(f"  {'LOVO hold-out (physics-only)':<42}  {xgb_mean:>8.4f}  {cb_mean:>9.4f}  {mlp_mean:>7.4f}")
print()
print(f"  * MLP LOVO (all features) result excluded — encoding artefact")
print(f"    caused __unknown__ token leakage (see data leakage section)")

# -------------------------------------------------------------------------
# PLOTS
# -------------------------------------------------------------------------
plot_holdout_summary(
    all_fold_results,
    os.path.join(MODEL_DIR, "physics_only_mlp_overall_r2.png")
)
plot_holdout_by_class(
    all_fold_results,
    os.path.join(MODEL_DIR, "physics_only_mlp_by_class_r2.png")
)

print(f"\nResults saved to: {MODEL_DIR}")