"""
Feature Ablation Analysis

Evaluates the contribution of input features to CatBoost
regression performance by retraining the model after:

- Removing individual features
- Removing vehicle-specific feature groups
- Removing physics-based feature groups

Performance is assessed using overall and class-specific
R² scores to quantify feature importance and model sensitivity.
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
from sklearn.metrics import r2_score

from catboost import CatBoostRegressor, Pool

warnings.filterwarnings("ignore")

# =============================================================================
# Data and output paths
# =============================================================================
DATA_DIR = "data"

CLEAN_PATH = os.path.join(DATA_DIR, "final_dataset_clean.parquet")
RAW_PATH   = os.path.join(DATA_DIR, "final_dataset.parquet")
OUTPUT_DIR = "/content/catboost_full_ablation_outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# =============================================================================
# CONFIG
# =============================================================================
TARGET      = 'Sector_FW_kJ'
RANDOM_SEED = 42
N_CORES     = multiprocessing.cpu_count()

# All categorical features in the original full dataset
CAT_FEATURES = [
    'Vehicle_ID', 'Tyre_class', 'Vehicle_class', 'Sector_Class',
    'Maneuver_Label', 'Underground', 'Label_fuel_efficiency_class',
    'Label_wet_grip_class',
]

CLASS_WEIGHTS = {
    'Straightaway': 1.0,
    'Wide Curve':   3.0,
    'Sharp Corner': 10.0,
}

FINGERPRINT_FEATURES = [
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

PHYSICS_FEATURES = [
    'Maneuver_Label',
    'Sector_Class',
    'Curvature',
    'Tau_Param',
    'Sigma_Param',
    'Start speed (m/s)',
    'End speed (m/s)',
    'Acceleration constant (m.s^-2)',
    'Deceleration constant (m.s^-2)',
    'Distance (m)',
    'Corner radius (m)',
    'Corner angle (degrees)',
    'RolCoef_u',
    'GripIndex_u',
    'x_correct_mu_max_track_u',
    'optimal_slip_ratio_track_u',
    'delta_v_ms',
]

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

COLORS = {
    'Straightaway': '#2E9E8F',
    'Wide Curve':   '#E8C619',
    'Sharp Corner': '#7B2D8B',
}

# =============================================================================
# HELPERS
# =============================================================================
def build_sample_weights(sector_class_series):
    """
    Construct class-balanced sample weights.

    Sector classes with lower representation and higher
    physical importance are assigned larger weights during
    model training.

    Parameters
    ----------
    sector_class_series : pandas.Series
        Sector class labels.

    Returns
    -------
    numpy.ndarray
        Sample weights aligned with the input rows.
    """
    return np.array(
        sector_class_series.map(CLASS_WEIGHTS).fillna(1.0).values,
        dtype=float
    )


def get_class_r2(y_true, y_pred, sector_class):
    """
    Compute R² scores for the overall dataset and for each
    individual sector class.

    Parameters
    ----------
    y_true : array-like
        Ground-truth target values.

    y_pred : array-like
        Model predictions.

    sector_class : array-like
        Sector-class labels corresponding to each sample.

    Returns
    -------
    dict
        Dictionary containing Overall, Straightaway,
        Wide Curve, and Sharp Corner R² scores.
    """
    results = {'Overall': float(r2_score(y_true, y_pred))}
    for cls in ['Straightaway', 'Wide Curve', 'Sharp Corner']:
        mask = np.array(sector_class == cls)
        if mask.sum() > 0:
            results[cls] = float(r2_score(
                np.array(y_true)[mask],
                np.array(y_pred)[mask]
            ))
        else:
            results[cls] = float('nan')
    return results


def train_and_eval_catboost(X_tr, y_tr, X_val, y_val, X_te, y_te,
                             w_tr, sec_te, cat_cols):
    """
    Train a CatBoost model and evaluate its predictive
    performance on the test set.

    Parameters
    ----------
    X_tr, y_tr
        Training data.

    X_val, y_val
        Validation data used for early stopping.

    X_te, y_te
        Test data used for evaluation.

    w_tr : array-like
        Training sample weights.

    sec_te : pandas.Series
        Sector-class labels for test samples.

    cat_cols : list[str]
        Names of categorical features.

    Returns
    -------
    tuple
        Dictionary of class-specific R² scores and
        training time in seconds.
    """
    X_tr_cb  = X_tr.copy()
    X_val_cb = X_val.copy()
    X_te_cb  = X_te.copy()

    for col in cat_cols:
        if col in X_tr_cb.columns:
            X_tr_cb[col]  = X_tr_cb[col].astype(str)
            X_val_cb[col] = X_val_cb[col].astype(str)
            X_te_cb[col]  = X_te_cb[col].astype(str)

    cat_idx    = [X_tr_cb.columns.get_loc(c) for c in cat_cols
                  if c in X_tr_cb.columns]
    train_pool = Pool(X_tr_cb,  y_tr,  cat_features=cat_idx, weight=w_tr)
    val_pool   = Pool(X_val_cb, y_val, cat_features=cat_idx)
    test_pool  = Pool(X_te_cb,  y_te,  cat_features=cat_idx)

    t0    = time.time()
    model = CatBoostRegressor(**CATBOOST_PARAMS)
    model.fit(train_pool, eval_set=val_pool)
    y_pred = model.predict(test_pool)

    return get_class_r2(y_te.values, y_pred, sec_te), time.time() - t0


# =============================================================================
# PLOTS
# =============================================================================
def plot_ablation_bar(results, feature_names, baseline_r2,
                      fingerprint_features, path):
    """
    Generate a horizontal feature-ablation chart.

    Features are ranked according to the reduction in
    overall R² observed when each feature is removed.
    Vehicle-fingerprint and physics-based features are
    visually distinguished.

    Parameters
    ----------
    results : dict
        Ablation results dictionary.

    feature_names : list[str]
        Feature names.

    baseline_r2 : dict
        Baseline model R² scores.

    fingerprint_features : list[str]
        Vehicle-fingerprint features.

    path : str
        Output image path.
    """
    drops = [results[f]['drop']['Overall'] for f in feature_names]
    order = np.argsort(drops)[::-1]

    fp_set = set(fingerprint_features)
    colors = ['#C0392B' if feature_names[i] in fp_set else '#E8631A'
              for i in order]

    fig, ax = plt.subplots(figsize=(11, max(7, len(feature_names) * 0.45)))
    ax.barh(
        [feature_names[i] for i in order[::-1]],
        [drops[i] for i in order[::-1]],
        color=colors[::-1], alpha=0.85
    )
    ax.axvline(0, color='black', lw=0.8, alpha=0.5)

    # Legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='#C0392B', alpha=0.85, label='Vehicle fingerprint'),
        Patch(facecolor='#E8631A', alpha=0.85, label='Physics feature'),
    ]
    ax.legend(handles=legend_elements, fontsize=9, loc='lower right')

    ax.set_xlabel('R² Drop when feature removed\n(higher = more important)',
                  fontsize=11)
    ax.set_title(
        f'CatBoost — Full Feature Ablation (35 features)\n'
        f'Baseline Overall R²={baseline_r2["Overall"]:.4f}',
        fontsize=13, fontweight='bold'
    )
    ax.spines[['top', 'right']].set_visible(False)
    ax.xaxis.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"   Saved: {path}")


def plot_ablation_by_class(results, feature_names,
                            fingerprint_features, path):
    """
    Visualise feature-ablation impacts across sector classes.

    Features are ordered by overall importance and grouped
    according to the reduction in R² observed for each
    sector class.

    Parameters
    ----------
    results : dict
        Ablation results dictionary.

    feature_names : list[str]
        Feature names.

    fingerprint_features : list[str]
        Vehicle-fingerprint features.

    path : str
        Output image path.
    """
    classes      = ['Overall', 'Straightaway', 'Wide Curve', 'Sharp Corner']
    class_colors = ['#444444', '#2E9E8F', '#E8C619', '#7B2D8B']

    overall_drops = [results[f]['drop']['Overall'] for f in feature_names]
    order         = np.argsort(overall_drops)[::-1]
    sorted_feats  = [feature_names[i] for i in order]

    x     = np.arange(len(sorted_feats))
    width = 0.2
    fig, ax = plt.subplots(figsize=(18, 6))

    for j, (cls, color) in enumerate(zip(classes, class_colors)):
        drops = [results[f]['drop'].get(cls, float('nan'))
                 for f in sorted_feats]
        ax.bar(x + j * width, drops, width,
               label=cls, color=color, alpha=0.85)

    # Mark fingerprint features with a light background
    fp_set = set(fingerprint_features)
    for xi, feat in enumerate(sorted_feats):
        if feat in fp_set:
            ax.axvspan(xi - 0.1, xi + 4 * width + 0.1,
                       alpha=0.06, color='#C0392B', zorder=0)

    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(sorted_feats, rotation=45, ha='right', fontsize=8)
    ax.set_ylabel('R² Drop when feature removed', fontsize=11)
    ax.set_title(
        'CatBoost — Full Ablation R² Drop by Sector Class\n'
        '(Red shading = vehicle fingerprint features)',
        fontsize=13, fontweight='bold'
    )
    ax.axhline(0, color='black', lw=0.8, alpha=0.4)
    ax.legend(fontsize=9)
    ax.spines[['top', 'right']].set_visible(False)
    ax.yaxis.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"   Saved: {path}")


def plot_group_ablation(baseline_r2, fp_r2, physics_r2,
                        physics_only_lovo_r2, path):
    """
    Bar chart comparing four R² values:
      1. Full model baseline
      2. Fingerprints only (physics features dropped)
      3. Physics only (fingerprints dropped) — same as LOVO physics-only
      4. Physics-only LOVO mean (reference from LOVO experiment)

    Decomposes the original R² into physics-driven vs identity-driven components.
    """
    labels = [
        'Full model\n(35 features)',
        'Fingerprints only\n(physics dropped)',
        'Physics only\n(fingerprints dropped)',
        'Physics-only\nLOVO mean',
    ]
    values = [
        baseline_r2['Overall'],
        fp_r2['Overall'],
        physics_r2['Overall'],
        physics_only_lovo_r2,
    ]
    colors = ['#2C3E50', '#C0392B', '#E8631A', '#2E9E8F']

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(labels, values, color=colors, alpha=0.85, width=0.5)

    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + 0.003,
                f'{val:.4f}', ha='center', va='bottom',
                fontsize=11, fontweight='bold')

    # Annotate the gap between full model and physics-only
    gap = baseline_r2['Overall'] - physics_r2['Overall']
    ax.annotate(
        f'Leakage contribution\n≈ {gap:.4f} R²',
        xy=(0, baseline_r2['Overall']),
        xytext=(1.5, baseline_r2['Overall'] - gap / 2),
        fontsize=9, color='#C0392B',
        arrowprops=dict(arrowstyle='->', color='#C0392B', lw=1.5),
        ha='center'
    )

    ax.set_ylabel('Overall R²', fontsize=12)
    ax.set_ylim(0.5, 1.05)
    ax.set_title(
        'CatBoost — Decomposing R² into Physics vs Vehicle Identity\n'
        '(Full model vs group ablations vs LOVO reference)',
        fontsize=13, fontweight='bold'
    )
    ax.spines[['top', 'right']].set_visible(False)
    ax.yaxis.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"   Saved: {path}")


def plot_r2_trajectory(results, feature_names,
                        baseline_r2, fingerprint_features, path):
    """
    Plot model performance after removing individual features.

    Features are ordered by importance and the resulting
    overall R² is shown after each feature is excluded.
    Vehicle-fingerprint features are highlighted separately.

    Parameters
    ----------
    results : dict
        Ablation results dictionary.

    feature_names : list[str]
        Feature names.

    baseline_r2 : dict
        Baseline model R² scores.

    fingerprint_features : list[str]
        Vehicle-fingerprint features.

    path : str
        Output image path.
    """
    overall_drops = [results[f]['drop']['Overall'] for f in feature_names]
    order         = np.argsort(overall_drops)[::-1]
    sorted_feats  = [feature_names[i] for i in order]
    sorted_r2     = [results[f]['r2']['Overall'] for f in sorted_feats]

    fp_set = set(fingerprint_features)
    x_colors = ['#C0392B' if f in fp_set else '#2C3E50'
                for f in sorted_feats]

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(range(len(sorted_feats)), sorted_r2,
            marker='o', color='#E8631A', lw=2, markersize=6, zorder=3)

    # Color x-axis labels by feature type
    ax.set_xticks(range(len(sorted_feats)))
    ax.set_xticklabels(sorted_feats, rotation=45, ha='right', fontsize=8)
    for tick, color in zip(ax.get_xticklabels(), x_colors):
        tick.set_color(color)

    ax.axhline(baseline_r2['Overall'], color='#2C3E50',
               linestyle='--', lw=1.5, alpha=0.7,
               label=f'Baseline R²={baseline_r2["Overall"]:.4f}')

    ax.set_ylabel('Overall R² (after dropping feature)', fontsize=11)
    ax.set_title(
        'CatBoost — R² When Each Feature Is Dropped (Full Model)\n'
        '(Red labels = vehicle fingerprint features)',
        fontsize=13, fontweight='bold'
    )
    ax.legend(fontsize=9)
    ax.spines[['top', 'right']].set_visible(False)
    ax.yaxis.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"   Saved: {path}")


# =============================================================================
# LOAD + PREPARE DATA (full 35-feature set, no fingerprints dropped)
# =============================================================================
print("=" * 65)
print("  CATBOOST FULL FEATURE ABLATION (35 features)")
print(f"  Output: {OUTPUT_DIR}")
print("=" * 65)

print("\nLoading data...")
df     = pd.read_parquet(CLEAN_PATH)
df_raw = pd.read_parquet(RAW_PATH, columns=['Run_ID', 'Vehicle_ID'])

if 'Vehicle_ID' not in df.columns:
    df['Vehicle_ID'] = df_raw['Vehicle_ID'].values

print(f"   {len(df):,} rows x {len(df.columns)} columns")

# Batch-stratified split — same logic as original train_models_colab.py
df['_Run_ID'] = df_raw['Run_ID'].values
batch_classes = (df.groupby('_Run_ID')['Sector_Class']
                   .agg(lambda x: x.value_counts().index[0])
                   .reset_index())
batch_classes.columns = ['Run_ID', 'dominant_class']
train_batches, test_batches = [], []
for cls in batch_classes['dominant_class'].unique():
    cls_b  = batch_classes[batch_classes['dominant_class'] == cls]['Run_ID'].tolist()
    n_test = max(1, int(len(cls_b) * 0.2))
    np.random.seed(RANDOM_SEED)
    np.random.shuffle(cls_b)
    test_batches.extend(cls_b[:n_test])
    train_batches.extend(cls_b[n_test:])

strat_tr = df['_Run_ID'].isin(train_batches)
strat_te = df['_Run_ID'].isin(test_batches)
df = df.drop(columns=['_Run_ID'])

X_all = df.drop(columns=[TARGET]);  y_all = df[TARGET]
X_tr_full = X_all[strat_tr];        y_tr_full = y_all[strat_tr]
X_te      = X_all[strat_te];        y_te      = y_all[strat_te]
sec_te    = X_te['Sector_Class'].astype(str)

feature_names    = list(X_tr_full.columns)
cat_cols_present = [c for c in CAT_FEATURES if c in X_tr_full.columns]

# Resolve fingerprint and physics feature lists against actual columns
fp_present      = [f for f in FINGERPRINT_FEATURES if f in feature_names]
physics_present = [f for f in PHYSICS_FEATURES     if f in feature_names]

w_all = build_sample_weights(X_tr_full['Sector_Class'])
X_tr, X_val, y_tr, y_val, w_tr, _ = train_test_split(
    X_tr_full, y_tr_full, w_all,
    test_size=0.1, random_state=RANDOM_SEED
)

print(f"   Train: {len(X_tr):,}  Val: {len(X_val):,}  Test: {len(X_te):,}")
print(f"   Total features: {len(feature_names)}")
print(f"   Fingerprint features: {len(fp_present)}")
print(f"   Physics features:     {len(physics_present)}")

# =============================================================================
# BASELINE — ALL 35 FEATURES
# =============================================================================
print(f"\n{'='*65}")
print("  BASELINE — All 35 features")
print(f"{'='*65}")
baseline_r2, t = train_and_eval_catboost(
    X_tr, y_tr, X_val, y_val, X_te, y_te,
    w_tr, sec_te, cat_cols_present
)
print(f"   Done in {t:.1f}s")
print(f"   Overall R²      = {baseline_r2['Overall']:.4f}")
print(f"   Straightaway R² = {baseline_r2['Straightaway']:.4f}")
print(f"   Wide Curve R²   = {baseline_r2['Wide Curve']:.4f}")
print(f"   Sharp Corner R² = {baseline_r2['Sharp Corner']:.4f}")

# =============================================================================
# GROUP ABLATION 1 — Drop ALL fingerprint features together
# =============================================================================
print(f"\n{'='*65}")
print("  GROUP ABLATION 1 — All fingerprint features dropped together")
print(f"  ({len(fp_present)} features removed, {len(physics_present)} remain)")
print(f"{'='*65}")

fp_dropped_cols = [f for f in feature_names if f not in fp_present]
fp_cats         = [c for c in cat_cols_present if c not in fp_present]

physics_r2, t = train_and_eval_catboost(
    X_tr[fp_dropped_cols], y_tr,
    X_val[fp_dropped_cols], y_val,
    X_te[fp_dropped_cols],  y_te,
    w_tr, sec_te, fp_cats
)
fp_drop = {cls: baseline_r2[cls] - physics_r2[cls] for cls in baseline_r2}
print(f"   Done in {t:.1f}s")
print(f"   Overall R²      = {physics_r2['Overall']:.4f}  "
      f"(drop = {fp_drop['Overall']:+.4f})")
print(f"   Straightaway R² = {physics_r2['Straightaway']:.4f}  "
      f"(drop = {fp_drop['Straightaway']:+.4f})")
print(f"   Wide Curve R²   = {physics_r2['Wide Curve']:.4f}  "
      f"(drop = {fp_drop['Wide Curve']:+.4f})")
print(f"   Sharp Corner R² = {physics_r2['Sharp Corner']:.4f}  "
      f"(drop = {fp_drop['Sharp Corner']:+.4f})")

# =============================================================================
# GROUP ABLATION 2 — Drop ALL physics features together (fingerprints only)
# =============================================================================
print(f"\n{'='*65}")
print("  GROUP ABLATION 2 — All physics features dropped (fingerprints only)")
print(f"  ({len(physics_present)} features removed, {len(fp_present)} remain)")
print(f"{'='*65}")

phys_dropped_cols = [f for f in feature_names if f not in physics_present]
phys_cats         = [c for c in cat_cols_present if c not in physics_present]

fp_only_r2, t = train_and_eval_catboost(
    X_tr[phys_dropped_cols], y_tr,
    X_val[phys_dropped_cols], y_val,
    X_te[phys_dropped_cols],  y_te,
    w_tr, sec_te, phys_cats
)
phys_drop = {cls: baseline_r2[cls] - fp_only_r2[cls] for cls in baseline_r2}
print(f"   Done in {t:.1f}s")
print(f"   Overall R²      = {fp_only_r2['Overall']:.4f}  "
      f"(drop = {phys_drop['Overall']:+.4f})")
print(f"   Straightaway R² = {fp_only_r2['Straightaway']:.4f}  "
      f"(drop = {phys_drop['Straightaway']:+.4f})")
print(f"   Wide Curve R²   = {fp_only_r2['Wide Curve']:.4f}  "
      f"(drop = {phys_drop['Wide Curve']:+.4f})")
print(f"   Sharp Corner R² = {fp_only_r2['Sharp Corner']:.4f}  "
      f"(drop = {phys_drop['Sharp Corner']:+.4f})")

# =============================================================================
# INDIVIDUAL ABLATION — Drop one feature at a time
# =============================================================================
print(f"\n{'='*65}")
print(f"  INDIVIDUAL ABLATION — {len(feature_names)} retraining runs")
print(f"  Estimated time: ~{len(feature_names) * 3} min")
print(f"{'='*65}")

ablation_results = {}
total_t0 = time.time()

for i, feat in enumerate(feature_names):
    cols = [f for f in feature_names if f != feat]
    cats = [c for c in cat_cols_present if c != feat]

    r2_dict, elapsed = train_and_eval_catboost(
        X_tr[cols], y_tr,
        X_val[cols], y_val,
        X_te[cols],  y_te,
        w_tr, sec_te, cats
    )
    drop = {cls: baseline_r2[cls] - r2_dict[cls] for cls in r2_dict}
    ablation_results[feat] = {'r2': r2_dict, 'drop': drop}

    fp_tag    = '[FP]' if feat in fp_present else '[PH]'
    remaining = (len(feature_names) - i - 1) * elapsed / 60
    print(f"   [{i+1:2d}/{len(feature_names)}] {fp_tag} '{feat}'  "
          f"R²={r2_dict['Overall']:.4f}  "
          f"Drop={drop['Overall']:+.4f}  "
          f"({elapsed:.0f}s | ~{remaining:.0f} min left)")

total_min = (time.time() - total_t0) / 60
print(f"\n   Total ablation time: {total_min:.1f} min")

# =============================================================================
# PRINT RESULTS TABLE
# =============================================================================
overall_drops  = [ablation_results[f]['drop']['Overall'] for f in feature_names]
ablation_order = np.argsort(overall_drops)[::-1]

print(f"\n{'='*65}")
print(f"  INDIVIDUAL ABLATION RESULTS — Ranked by Overall R² Drop")
print(f"  Baseline: R²={baseline_r2['Overall']:.4f}  "
      f"[FP]=fingerprint  [PH]=physics")
print(f"{'='*65}")
print(f"  {'Rank':<5}  {'Type':<5}  {'Feature':<35}  {'Overall':>8}  "
      f"{'Straight':>9}  {'WCurve':>7}  {'SCorner':>8}")
print(f"  {'-'*85}")

for rank, idx in enumerate(ablation_order, 1):
    feat   = feature_names[idx]
    d      = ablation_results[feat]['drop']
    fp_tag = '[FP]' if feat in fp_present else '[PH]'
    print(f"  {rank:<5}  {fp_tag:<5}  {feat:<35}  "
          f"{d['Overall']:>+8.4f}  "
          f"{d.get('Straightaway', float('nan')):>+9.4f}  "
          f"{d.get('Wide Curve', float('nan')):>+7.4f}  "
          f"{d.get('Sharp Corner', float('nan')):>+8.4f}")

# =============================================================================
# SUMMARY
# =============================================================================
print(f"\n{'='*65}")
print(f"  R² DECOMPOSITION SUMMARY")
print(f"{'='*65}")
print(f"  Full model (35 features):             {baseline_r2['Overall']:.4f}")
print(f"  Physics only (fingerprints dropped):  {physics_r2['Overall']:.4f}  "
      f"(leakage contribution = {fp_drop['Overall']:+.4f})")
print(f"  Fingerprints only (physics dropped):  {fp_only_r2['Overall']:.4f}  "
      f"(physics contribution = {phys_drop['Overall']:+.4f})")
print(f"  Physics-only LOVO mean (reference):   0.9175")
print()
print(f"  Leakage as % of full model R²:  "
      f"{fp_drop['Overall'] / baseline_r2['Overall'] * 100:.1f}%")
print(f"  Physics as % of full model R²:  "
      f"{(1 - fp_drop['Overall'] / baseline_r2['Overall']) * 100:.1f}%")
print()

# Fingerprint vs physics contribution ranking
fp_total   = sum(max(0, ablation_results[f]['drop']['Overall'])
                 for f in fp_present if f in ablation_results)
phys_total = sum(max(0, ablation_results[f]['drop']['Overall'])
                 for f in physics_present if f in ablation_results)
total_imp  = fp_total + phys_total

print(f"  Sum of individual fingerprint drops:  {fp_total:.4f}  "
      f"({fp_total/total_imp*100:.1f}% of total importance)")
print(f"  Sum of individual physics drops:      {phys_total:.4f}  "
      f"({phys_total/total_imp*100:.1f}% of total importance)")

# =============================================================================
# PLOTS
# =============================================================================
print(f"\n{'='*65}")
print("  SAVING PLOTS")
print(f"{'='*65}")

plot_ablation_bar(
    ablation_results, feature_names, baseline_r2, fp_present,
    os.path.join(OUTPUT_DIR, 'full_ablation_bar.png')
)

plot_ablation_by_class(
    ablation_results, feature_names, fp_present,
    os.path.join(OUTPUT_DIR, 'full_ablation_by_class.png')
)

plot_group_ablation(
    baseline_r2, fp_only_r2, physics_r2,
    physics_only_lovo_r2=0.9175,   # from previous LOVO experiment
    path=os.path.join(OUTPUT_DIR, 'group_ablation_decomposition.png')
)

plot_r2_trajectory(
    ablation_results, feature_names, baseline_r2, fp_present,
    os.path.join(OUTPUT_DIR, 'full_ablation_r2_trajectory.png')
)

print(f"\nAll outputs saved to: {OUTPUT_DIR}")
print(f"Done.")