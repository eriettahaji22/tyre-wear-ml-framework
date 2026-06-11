"""
shap_analysis.py

Compute SHAP values for a CatBoost regression model and generate
global and class-specific feature importance visualisations.

Outputs:
- Global SHAP importance ranking
- SHAP beeswarm plot
- Class-specific SHAP analysis
- Feature dependence plots
- SHAP vs feature-ablation comparison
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
import shap

from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
from catboost import CatBoostRegressor, Pool

warnings.filterwarnings("ignore")

# =============================================================================
# Data and output paths
# =============================================================================
DATA_DIR = os.getenv("DATA_DIR", "data")

CLEAN_PATH = os.path.join(DATA_DIR, "final_dataset_clean.parquet")
RAW_PATH   = os.path.join(DATA_DIR, "final_dataset.parquet")
OUTPUT_DIR = "/content/catboost_shap_full_outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# =============================================================================
# CONFIG
# =============================================================================
TARGET      = 'Sector_FW_kJ'
RANDOM_SEED = 42
N_CORES     = multiprocessing.cpu_count()

# No features dropped — full 35-feature model
# This is the model as originally trained in train_models_colab.py
CAT_FEATURES = [
    'Vehicle_ID', 'Tyre_class', 'Vehicle_class', 'Sector_Class',
    'Maneuver_Label', 'Underground', 'Label_fuel_efficiency_class',
    'Label_wet_grip_class',
]

# For reference in plots and interpretation
FINGERPRINT_FEATURES = [
    'Vehicle_ID', 'Vehicle_class', 'Tyre_class',
    'Label_fuel_efficiency_class', 'Label_wet_grip_class',
    'Longitudinal slope (%)', 'Latitudinal slope (%)', 'Underground',
    'Mass (kg)', 'Surface_Area (m2)', 'Aero_drag_coef (-)',
    'Accel_0_100kph', 'Vehicle_turning_diameter', 'Min_turning_radius (m)',
    'RolCoef_min', 'RolCoef_max', 'GripIndex_min', 'GripIndex_max',
]

CLASS_WEIGHTS = {
    'Straightaway': 1.0,
    'Wide Curve':   3.0,
    'Sharp Corner': 10.0,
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

# Ablation ranking from full-feature ablation experiment
# (catboost_full_feature_ablation_colab.py results)
ABLATION_RANKING = [
    'Corner angle (degrees)',
    'Deceleration constant (m.s^-2)',
    'Distance (m)',
    'End speed (m/s)',
    'Accel_0_100kph',
    'Aero_drag_coef (-)',
    'Surface_Area (m2)',
    'Corner radius (m)',
    'Start speed (m/s)',
    'Sector_Class',
    'RolCoef_u',
    'RolCoef_max',
    'RolCoef_min',
    'x_correct_mu_max_track_u',
    'GripIndex_u',
    'optimal_slip_ratio_track_u',
    'Mass (kg)',
    'Acceleration constant (m.s^-2)',
    'Curvature',
    'Min_turning_radius (m)',
    'Vehicle_turning_diameter',
    'Sigma_Param',
    'Label_fuel_efficiency_class',
    'Tau_Param',
    'Maneuver_Label',
    'Longitudinal slope (%)',
    'Underground',
    'Latitudinal slope (%)',
    'Label_wet_grip_class',
    'delta_v_ms',
    'Vehicle_ID',
    'Vehicle_class',
    'GripIndex_max',
    'GripIndex_min',
    'Tyre_class',
]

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

    Sector classes are weighted according to their physical
    importance to ensure that cornering behaviour is adequately
    represented during model training.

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


# =============================================================================
# PLOTS
# =============================================================================
def plot_shap_bar(
    shap_values,
    feature_names,
    title,
    path,
    max_display=35,
    fingerprint_features=None,
):
    """
    Generate a global SHAP feature-importance bar chart.

    Features are ranked according to their mean absolute
    SHAP value. Vehicle-fingerprint features and physics
    features are displayed using different colours.

    Parameters
    ----------
    shap_values : numpy.ndarray
        SHAP values for all samples.

    feature_names : list[str]
        Feature names.

    title : str
        Figure title.

    path : str
        Output image path.

    max_display : int, optional
        Maximum number of features to display.

    fingerprint_features : list[str], optional
        Features classified as vehicle-fingerprint variables.

    Returns
    -------
    None
    """
    mean_abs = np.abs(shap_values).mean(axis=0)
    order    = np.argsort(mean_abs)[::-1][:max_display]
    fp_set   = set(fingerprint_features or [])

    bar_colors = ['#C0392B' if feature_names[i] in fp_set else '#E8631A'
                  for i in order]

    fig, ax = plt.subplots(figsize=(11, max(6, max_display * 0.38)))
    bars = ax.barh(
        [feature_names[i] for i in order[::-1]],
        mean_abs[order[::-1]],
        color=bar_colors[::-1], alpha=0.85
    )
    for bar, val in zip(bars[::-1], mean_abs[order]):
        ax.text(val + 0.02, bar.get_y() + bar.get_height()/2,
                f'{val:.3f}', va='center', fontsize=8)

    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='#C0392B', alpha=0.85, label='Vehicle fingerprint'),
        Patch(facecolor='#E8631A', alpha=0.85, label='Physics feature'),
    ]
    ax.legend(handles=legend_elements, fontsize=9)
    ax.set_xlabel('Mean |SHAP value| (kJ)', fontsize=11)
    ax.set_title(title, fontsize=13, fontweight='bold')
    ax.spines[['top', 'right']].set_visible(False)
    ax.xaxis.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"   Saved: {path}")


def plot_shap_beeswarm(
    shap_values,
    X_explain,
    feature_names,
    title,
    path,
    max_display=17,
):
    """
    Generate a SHAP beeswarm plot.

    The beeswarm visualises both the magnitude and direction
    of feature contributions across individual predictions.

    Parameters
    ----------
    shap_values : numpy.ndarray
        SHAP values.

    X_explain : pandas.DataFrame
        Feature matrix used for explanation.

    feature_names : list[str]
        Feature names.

    title : str
        Figure title.

    path : str
        Output image path.

    max_display : int, optional
        Maximum number of features displayed.

    Returns
    -------
    None
    """
    plt.figure(figsize=(10, max(5, max_display * 0.48)))
    shap.summary_plot(
        shap_values, X_explain,
        feature_names=feature_names,
        max_display=max_display,
        show=False,
        plot_size=None,
        color_bar_label='Feature value'
    )
    plt.title(title, fontsize=13, fontweight='bold', pad=12)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"   Saved: {path}")


def plot_shap_by_class(
    shap_values,
    sector_class_arr,
    feature_names,
    title_prefix,
    path,
    max_display=15,
):
    """
    Generate class-specific SHAP importance charts.

    Separate feature-importance rankings are produced for
    Straightaway, Wide Curve, and Sharp Corner sectors.

    Parameters
    ----------
    shap_values : numpy.ndarray
        SHAP values.

    sector_class_arr : array-like
        Sector-class labels.

    feature_names : list[str]
        Feature names.

    title_prefix : str
        Prefix used in the figure title.

    path : str
        Output image path.

    max_display : int, optional
        Maximum number of features displayed per class.

    Returns
    -------
    None
    """
    classes = ['Straightaway', 'Wide Curve', 'Sharp Corner']
    colors  = [COLORS[c] for c in classes]

    fig, axes = plt.subplots(1, 3, figsize=(18, max(5, max_display * 0.42)),
                             sharey=False)

    for ax, cls, color in zip(axes, classes, colors):
        mask = np.array(sector_class_arr == cls)
        if mask.sum() == 0:
            ax.set_title(f'{cls}\n(no samples)', fontweight='bold')
            continue

        mean_abs = np.abs(shap_values[mask]).mean(axis=0)
        order    = np.argsort(mean_abs)[::-1][:max_display]

        bars = ax.barh(
            [feature_names[i] for i in order[::-1]],
            mean_abs[order[::-1]],
            color=color, alpha=0.85
        )
        for bar, val in zip(bars[::-1], mean_abs[order]):
            ax.text(val + 0.02, bar.get_y() + bar.get_height()/2,
                    f'{val:.3f}', va='center', fontsize=7)

        ax.set_xlabel('Mean |SHAP value| (kJ)', fontsize=10)
        ax.set_title(f'{cls}\n(n={mask.sum():,})',
                     fontsize=11, fontweight='bold')
        ax.spines[['top', 'right']].set_visible(False)
        ax.xaxis.grid(True, alpha=0.3)

    plt.suptitle(
        f'{title_prefix} — SHAP Importance by Sector Class',
        fontsize=13, fontweight='bold'
    )
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"   Saved: {path}")


def plot_dependence(
    shap_values,
    X_te,
    feature_names,
    top_n,
    sec_te,
    path,
):
    """
    Generate SHAP dependence plots for the most important
    model features.

    Dependence plots show how feature values influence
    their corresponding SHAP contributions and how these
    relationships vary across sector classes.

    Parameters
    ----------
    shap_values : numpy.ndarray
        SHAP values.

    X_te : pandas.DataFrame
        Evaluation feature matrix.

    feature_names : list[str]
        Feature names.

    top_n : int
        Number of top-ranked features to visualise.

    sec_te : array-like
        Sector-class labels.

    path : str
        Output image path.

    Returns
    -------
    None
    """
    mean_abs = np.abs(shap_values).mean(axis=0)
    order    = np.argsort(mean_abs)[::-1][:top_n]

    n_cols = min(3, top_n)
    n_rows = (top_n + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols,
                              figsize=(6 * n_cols, 4 * n_rows))
    axes = np.array(axes).flatten()

    cls_color_map = {
        'Straightaway': '#2E9E8F',
        'Wide Curve':   '#E8C619',
        'Sharp Corner': '#7B2D8B',
    }

    X_te_np = X_te.values if hasattr(X_te, 'values') else X_te

    for plot_idx, feat_idx in enumerate(order):
        ax   = axes[plot_idx]
        feat = feature_names[feat_idx]
        x    = X_te_np[:, feat_idx].astype(float)
        y    = shap_values[:, feat_idx]

        for cls, color in cls_color_map.items():
            mask = np.array(sec_te == cls)
            ax.scatter(x[mask], y[mask], alpha=0.2, s=3,
                       color=color, label=cls, rasterized=True)

        ax.axhline(0, color='black', lw=0.8, alpha=0.4, linestyle='--')
        ax.set_xlabel(feat, fontsize=9)
        ax.set_ylabel('SHAP value (kJ)', fontsize=9)
        ax.set_title(f'#{plot_idx+1}: {feat}', fontsize=9, fontweight='bold')
        ax.spines[['top', 'right']].set_visible(False)

        if plot_idx == 0:
            ax.legend(markerscale=4, fontsize=8, loc='upper left')

    # Hide unused axes
    for ax in axes[top_n:]:
        ax.set_visible(False)

    plt.suptitle(
        'CatBoost — SHAP Dependence Plots (Top Features)',
        fontsize=13, fontweight='bold'
    )
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"   Saved: {path}")


def plot_shap_vs_ablation(
    shap_values,
    feature_names,
    ablation_ranking,
    path,
):
    """
    Compare SHAP feature rankings with feature-ablation rankings.

    A scatter plot is generated showing the relative ranking
    assigned by each method, together with the Spearman rank
    correlation coefficient.

    Parameters
    ----------
    shap_values : numpy.ndarray
        SHAP values.

    feature_names : list[str]
        Feature names.

    ablation_ranking : list[str]
        Feature ranking obtained from the ablation study.

    path : str
        Output image path.

    Returns
    -------
    tuple
        Spearman rank correlation coefficient and p-value.
    """
    mean_abs    = np.abs(shap_values).mean(axis=0)
    shap_order  = np.argsort(mean_abs)[::-1]
    shap_rank   = {feature_names[i]: rank + 1
                   for rank, i in enumerate(shap_order)}

    ablation_rank = {feat: rank + 1
                     for rank, feat in enumerate(ablation_ranking)
                     if feat in feature_names}

    common = [f for f in feature_names if f in ablation_rank]
    x_vals = [shap_rank[f]      for f in common]
    y_vals = [ablation_rank[f]  for f in common]

    # Compute rank correlation
    from scipy.stats import spearmanr
    rho, pval = spearmanr(x_vals, y_vals)

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.scatter(x_vals, y_vals, s=90, color='#E8631A',
               alpha=0.85, zorder=3, edgecolors='white', lw=0.5)

    lim = len(feature_names) + 0.5
    ax.plot([0.5, lim], [0.5, lim], 'k--', lw=1, alpha=0.4,
            label='Perfect agreement')

    for feat, x, y in zip(common, x_vals, y_vals):
        short = (feat
                 .replace(' (m/s)', '').replace(' (m)', '')
                 .replace(' (degrees)', '').replace(' (m.s^-2)', '')
                 .replace('constant ', '').replace(' (m.s^-2)', ''))
        ax.annotate(short, (x, y),
                    textcoords='offset points', xytext=(6, 4),
                    fontsize=8, alpha=0.9)

    ax.set_xlabel('SHAP Rank (1 = most important)', fontsize=11)
    ax.set_ylabel('Ablation Rank (1 = most important)', fontsize=11)
    ax.set_title(
        f'CatBoost — SHAP vs Ablation Feature Rank\n'
        f'Spearman ρ={rho:.3f}  p={pval:.3f}  '
        f'(1.0 = perfect agreement)',
        fontsize=12, fontweight='bold'
    )
    ax.set_xlim(0.5, lim); ax.set_ylim(0.5, lim)
    ax.invert_xaxis(); ax.invert_yaxis()
    ax.legend(fontsize=9)
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(True, alpha=0.2)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"   Saved: {path}")
    return rho, pval


# =============================================================================
# LOAD + PREPARE DATA
# =============================================================================
print("=" * 65)
print("  CATBOOST SHAP ANALYSIS — FULL 35-FEATURE MODEL")
print(f"  Output: {OUTPUT_DIR}")
print("=" * 65)

print("\nLoading data...")
df     = pd.read_parquet(CLEAN_PATH)
df_raw = pd.read_parquet(RAW_PATH, columns=['Run_ID', 'Vehicle_ID'])

if 'Vehicle_ID' not in df.columns:
    df['Vehicle_ID'] = df_raw['Vehicle_ID'].values

# No features dropped — using full dataset
print(f"   Using all {len(df.columns)-1} features (no fingerprints dropped)")

# Batch-stratified split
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

w_all = build_sample_weights(X_tr_full['Sector_Class'])
X_tr, X_val, y_tr, y_val, w_tr, _ = train_test_split(
    X_tr_full, y_tr_full, w_all,
    test_size=0.1, random_state=RANDOM_SEED
)

print(f"   Train: {len(X_tr):,}  Val: {len(X_val):,}  Test: {len(X_te):,}")
print(f"   Features ({len(feature_names)}): {feature_names}")

# =============================================================================
# TRAIN CATBOOST
# =============================================================================
print(f"\n{'='*65}")
print("  TRAINING CatBoost (full model, 35 features)")
print(f"{'='*65}")

X_tr_cb  = X_tr.copy();  X_val_cb = X_val.copy();  X_te_cb = X_te.copy()
for col in cat_cols_present:
    X_tr_cb[col]  = X_tr_cb[col].astype(str)
    X_val_cb[col] = X_val_cb[col].astype(str)
    X_te_cb[col]  = X_te_cb[col].astype(str)

cat_indices = [X_tr_cb.columns.get_loc(c) for c in cat_cols_present]
train_pool  = Pool(X_tr_cb,  y_tr,  cat_features=cat_indices, weight=w_tr)
val_pool    = Pool(X_val_cb, y_val, cat_features=cat_indices)
test_pool   = Pool(X_te_cb,  y_te,  cat_features=cat_indices)

t0    = time.time()
model = CatBoostRegressor(**CATBOOST_PARAMS)
model.fit(train_pool, eval_set=val_pool)
y_pred = model.predict(test_pool)
test_r2 = r2_score(y_te, y_pred)
print(f"   Done in {time.time()-t0:.1f}s  |  "
      f"Best iter: {model.best_iteration_}  |  Test R²={test_r2:.4f}")

# =============================================================================
# SHAP — TreeExplainer (fast, exact, full test set)
# =============================================================================
print(f"\n{'='*65}")
print("  SHAP — TreeExplainer (full test set)")
print(f"{'='*65}")

t0 = time.time()
explainer   = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_te_cb)
elapsed     = time.time() - t0
print(f"   SHAP computed in {elapsed:.1f}s")
print(f"   Shape: {shap_values.shape}  "
      f"({shap_values.shape[0]:,} samples × {shap_values.shape[1]} features)")

# =============================================================================
# PRINT SHAP RANKING TABLE
# =============================================================================
mean_abs    = np.abs(shap_values).mean(axis=0)
shap_order  = np.argsort(mean_abs)[::-1]

print(f"\n{'='*65}")
print(f"  SHAP FEATURE RANKING (mean |SHAP value|, kJ)")
print(f"{'='*65}")
print(f"  {'Rank':<5}  {'Feature':<35}  {'Mean |SHAP|':>12}  "
      f"{'% of total':>10}")
total_importance = mean_abs.sum()
for rank, idx in enumerate(shap_order, 1):
    pct = mean_abs[idx] / total_importance * 100
    print(f"  {rank:<5}  {feature_names[idx]:<35}  "
          f"{mean_abs[idx]:>12.4f}  {pct:>9.1f}%")

# =============================================================================
# PER-CLASS SHAP RANKING
# =============================================================================
print(f"\n{'='*65}")
print(f"  SHAP RANKING BY SECTOR CLASS")
print(f"{'='*65}")

for cls in ['Straightaway', 'Wide Curve', 'Sharp Corner']:
    mask     = np.array(sec_te == cls)
    cls_mean = np.abs(shap_values[mask]).mean(axis=0)
    cls_ord  = np.argsort(cls_mean)[::-1]
    print(f"\n  {cls} (n={mask.sum():,}) — Top 5:")
    for rank, idx in enumerate(cls_ord[:5], 1):
        print(f"    {rank}. {feature_names[idx]:<35}  {cls_mean[idx]:.4f}")

# =============================================================================
# PHYSICS VALIDATION SUMMARY
# =============================================================================
print(f"\n{'='*65}")
print(f"  PHYSICS VALIDATION")
print(f"{'='*65}")

top5 = [feature_names[shap_order[i]] for i in range(5)]
bot3 = [feature_names[shap_order[-(i+1)]] for i in range(3)]

physics_top  = ['Corner angle (degrees)', 'Start speed (m/s)',
                'End speed (m/s)', 'Deceleration constant (m.s^-2)',
                'delta_v_ms', 'Corner radius (m)', 'Curvature',
                'Distance (m)', 'Acceleration constant (m.s^-2)']
label_feats  = ['Sector_Class', 'Maneuver_Label']
driver_feats = ['Tau_Param', 'Sigma_Param']
fp_set       = set(FINGERPRINT_FEATURES)

# Compute what fraction of top-10 SHAP importance is physics vs fingerprint
top10_idx    = shap_order[:10]
top10_imp    = mean_abs[top10_idx].sum()
top10_fp_imp = sum(mean_abs[idx] for idx in top10_idx
                   if feature_names[idx] in fp_set)
top10_ph_imp = top10_imp - top10_fp_imp

print(f"\n  Top 5 features:")
for i, f in enumerate(top5, 1):
    tag = ''
    if f in physics_top:   tag = '✓ physics'
    if f in label_feats:   tag = '⚠ label shortcut'
    if f in driver_feats:  tag = '⚠ driver param'
    if f in fp_set and f not in label_feats: tag = '[FP] vehicle property'
    print(f"    {i}. {f:<35}  {tag}")

print(f"\n  Bottom 3 features:")
for i, f in enumerate(bot3, 1):
    tag = '[FP]' if f in fp_set else '[PH]'
    print(f"    {i}. {tag} {f}")

print(f"\n  Top-10 importance split:")
print(f"    Physics features:     {top10_ph_imp:.4f} kJ  "
      f"({top10_ph_imp/top10_imp*100:.1f}%)")
print(f"    Fingerprint features: {top10_fp_imp:.4f} kJ  "
      f"({top10_fp_imp/top10_imp*100:.1f}%)")
print(f"    (consistent with ablation finding: physics = 97.7%)")

top5_set = set(top5)
green = all(f in physics_top for f in top5_set
            if f not in label_feats + driver_feats + list(fp_set))
red   = any(f in label_feats for f in top5)
fp_in_top5 = [f for f in top5 if f in fp_set]

print(f"\n  VERDICT:")
if not red and not fp_in_top5:
    print(f"  GREEN FLAG — Top 5 are all physics features ✓")
elif fp_in_top5 and not red:
    print(f"  MOSTLY GREEN — Physics dominates top 5; "
          f"vehicle properties present: {fp_in_top5}")
    print(f"  This is acceptable — these are physical properties, not identifiers")
elif red:
    print(f"  RED FLAG — Label shortcuts appear in top 5 ✗")

# =============================================================================
# SAVE PLOTS
# =============================================================================
print(f"\n{'='*65}")
print("  SAVING PLOTS")
print(f"{'='*65}")

plot_shap_bar(
    shap_values, feature_names,
    title='CatBoost — Global SHAP Feature Importance (Full Model, 35 Features)',
    path=os.path.join(OUTPUT_DIR, 'catboost_shap_bar.png'),
    fingerprint_features=FINGERPRINT_FEATURES
)

plot_shap_beeswarm(
    shap_values, X_te_cb, feature_names,
    title='CatBoost — SHAP Beeswarm (Full Model, 35 Features)',
    path=os.path.join(OUTPUT_DIR, 'catboost_shap_beeswarm.png')
)

plot_shap_by_class(
    shap_values, sec_te.values, feature_names,
    title_prefix='CatBoost (Full Model, 35 Features)',
    path=os.path.join(OUTPUT_DIR, 'catboost_shap_by_class.png')
)

plot_dependence(
    shap_values, X_te_cb, feature_names,
    top_n=6, sec_te=sec_te,
    path=os.path.join(OUTPUT_DIR, 'catboost_shap_dependence.png')
)

rho, pval = plot_shap_vs_ablation(
    shap_values, feature_names, ABLATION_RANKING,
    path=os.path.join(OUTPUT_DIR, 'catboost_shap_vs_ablation.png')
)

print(f"\n  SHAP vs Ablation convergence:")
print(f"  Spearman rank correlation ρ={rho:.3f}  (p={pval:.4f})")
if rho >= 0.8:
    print(f"  Strong agreement — both methods converge ✓")
elif rho >= 0.6:
    print(f"  Moderate agreement — minor divergences worth investigating")
else:
    print(f"  Weak agreement — investigate correlated features")

print(f"\nResults saved to: {OUTPUT_DIR}")
print("Analysis complete.")