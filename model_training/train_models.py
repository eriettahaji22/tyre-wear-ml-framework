"""
train_models.py

Training and evaluation pipeline for sector-level tyre friction-work prediction.

This script:
- trains XGBoost, CatBoost, and MLP surrogate models,
- applies class-weighted learning for high-wear manoeuvres,
- performs optional Optuna hyperparameter optimisation,
- evaluates performance across manoeuvre classes,
- and generates comparison metrics and visualisations.

All models are evaluated using identical train/validation/test splits
to enable direct architectural comparison.
"""

from pathlib import Path
import argparse
import multiprocessing
import time
import warnings

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import LabelEncoder, StandardScaler

# ---------------------------------------------------------------------
# Optional dependencies
# ---------------------------------------------------------------------

try:
    from catboost import CatBoostRegressor, Pool
    CATBOOST_AVAILABLE = True
except ImportError:
    CATBOOST_AVAILABLE = False
    print("Warning: CatBoost not installed.")

try:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    OPTUNA_AVAILABLE = True
except ImportError:
    OPTUNA_AVAILABLE = False
    print("Warning: Optuna not installed.")

warnings.filterwarnings("ignore", category=UserWarning)

# ---------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parent

DATA_DIR = ROOT_DIR / "datasets"
MODEL_DIR = ROOT_DIR / "saved_models"
PLOT_DIR = ROOT_DIR / "plots"
METRIC_DIR = ROOT_DIR / "metrics"

MODEL_DIR.mkdir(exist_ok=True)
PLOT_DIR.mkdir(exist_ok=True)
METRIC_DIR.mkdir(exist_ok=True)

CLEAN_PATH = DATA_DIR / "final_dataset_clean.parquet"
RAW_PATH = DATA_DIR / "final_dataset.parquet"

# ---------------------------------------------------------------------
# Experiment configuration
# ---------------------------------------------------------------------

TARGET = "Sector_FW_kJ"
RANDOM_SEED = 42
N_CORES = multiprocessing.cpu_count()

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

CLASS_WEIGHTS = {
    "Straightaway": 1.0,
    "Wide Curve": 3.0,
    "Sharp Corner": 10.0,
}

PLOT_COLORS = {
    "Straightaway": "#2E9E8F",
    "Wide Curve": "#E8C619",
    "Sharp Corner": "#7B2D8B",
}

# ---------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------

def compute_metrics(y_true, y_pred):
    """
    Compute regression metrics for model evaluation.

    Returns:
        dict: RMSE, MAE, and R² metrics.
    """
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def evaluate_all_classes(y_true, y_pred, sector_class, label=""):
    """
    Evaluate prediction performance across manoeuvre classes.

    Args:
        y_true (array-like): Ground-truth values.
        y_pred (array-like): Predicted values.
        sector_class (pd.Series): Sector manoeuvre labels.
        label (str): Optional console label.

    Returns:
        dict: Metrics grouped by sector class.
    """
    results = {}

    evaluation_groups = [
        ("Overall", np.ones(len(y_true), dtype=bool)),
        ("Straightaway", sector_class == "Straightaway"),
        ("Wide Curve", sector_class == "Wide Curve"),
        ("Sharp Corner", sector_class == "Sharp Corner"),
    ]

    for class_name, mask in evaluation_groups:

        if mask.sum() == 0:
            continue

        metrics = compute_metrics(y_true[mask], y_pred[mask])
        results[class_name] = metrics

        if label:
            print(
                f"{label:<15}"
                f"{class_name:<18}"
                f"RMSE={metrics['rmse']:.4f}  "
                f"MAE={metrics['mae']:.4f}  "
                f"R²={metrics['r2']:.4f}  "
                f"(n={mask.sum():,})"
            )

    return results


def build_sample_weights(sector_class_series):
    """
    Construct class-balanced sample weights.

    Sharp Corner sectors are intentionally upweighted
    due to their higher physical importance and lower representation.

    Returns:
        np.ndarray: Sample weights.
    """
    weights = (
        sector_class_series
        .map(CLASS_WEIGHTS)
        .fillna(1.0)
        .values
    )

    print("\nSample weighting:")
    for cls, weight in CLASS_WEIGHTS.items():
        n_samples = (sector_class_series == cls).sum()
        print(f"  {cls:<18} weight={weight:<4} samples={n_samples:,}")

    return weights


def save_metrics(metrics_dict, output_path):
    """
    Save evaluation metrics to a text file.
    """
    with open(output_path, "w") as file:
        for label, metrics in metrics_dict.items():

            file.write(f"{label}\n")

            for metric_name, value in metrics.items():
                file.write(f"  {metric_name}: {value:.6f}\n")

            file.write("\n")

    print(f"Saved metrics: {output_path}")

def plot_predictions(y_test, y_pred, sector_class, path, title=''):
    """
    Generate prediction and residual diagnostic plots.

    The first subplot compares predicted and actual friction-work
    values, while the second visualises residuals grouped by
    sector class.

    Parameters
    ----------
    y_test : array-like
        Ground-truth target values.

    y_pred : array-like
        Model predictions.

    sector_class : pandas.Series
        Sector class labels used for colouring points.

    path : str
        Output image path.

    title : str, optional
        Figure title.

    Returns
    -------
    None
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    ax = axes[0]
    for cls, color in COLORS.items():
        mask = sector_class == cls
        if mask.sum() > 0:
            ax.scatter(y_test[mask], y_pred[mask],
                       alpha=0.3, s=4, color=color, label=cls, rasterized=True)
    lim = max(y_test.max(), y_pred.max()) * 1.05
    ax.plot([0, lim], [0, lim], 'k--', lw=1, alpha=0.6)
    ax.set_xlabel('Actual FW (kJ)'); ax.set_ylabel('Predicted FW (kJ)')
    ax.set_title('Predicted vs Actual', fontweight='bold')
    ax.legend(markerscale=3, fontsize=9)
    ax.spines[['top', 'right']].set_visible(False)

    ax = axes[1]
    residuals = y_pred - y_test
    for cls, color in COLORS.items():
        mask = sector_class == cls
        if mask.sum() > 0:
            ax.scatter(y_test[mask], residuals[mask],
                       alpha=0.3, s=4, color=color, label=cls, rasterized=True)
    ax.axhline(0, color='k', lw=1, linestyle='--', alpha=0.6)
    ax.set_xlabel('Actual FW (kJ)'); ax.set_ylabel('Residual (Predicted − Actual)')
    ax.set_title('Residuals', fontweight='bold')
    ax.legend(markerscale=3, fontsize=9)
    ax.spines[['top', 'right']].set_visible(False)

    plt.suptitle(title, fontsize=13, fontweight='bold', y=1.01)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"   Saved: {path}")


def plot_comparison_table(all_results, path):
    """
    Create a model comparison chart showing R² performance
    across sector classes.

    Parameters
    ----------
    all_results : dict
        Dictionary containing evaluation metrics for each model.

    path : str
        Output image path.

    Returns
    -------
    None
    """
    classes   = ['Overall', 'Straightaway', 'Wide Curve', 'Sharp Corner']
    models    = list(all_results.keys())
    x         = np.arange(len(classes))
    width     = 0.25
    fig, ax   = plt.subplots(figsize=(12, 6))
    colors    = ['#2E9E8F', '#E8631A', '#7B2D8B']

    for i, (model_name, metrics) in enumerate(all_results.items()):
        r2_vals = [metrics.get(c, {}).get('r2', 0) for c in classes]
        bars = ax.bar(x + i * width, r2_vals, width, label=model_name,
                      color=colors[i], alpha=0.85, edgecolor='white')
        for bar, val in zip(bars, r2_vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
                    f'{val:.3f}', ha='center', va='bottom', fontsize=8, fontweight='bold')

    ax.set_xlabel('Sector Class', fontsize=12)
    ax.set_ylabel('R²', fontsize=12)
    ax.set_title('Model Comparison — R² by Sector Class', fontsize=13, fontweight='bold')
    ax.set_xticks(x + width)
    ax.set_xticklabels(classes)
    ax.set_ylim(0.88, 1.01)
    ax.legend(fontsize=10)
    ax.spines[['top', 'right']].set_visible(False)
    ax.yaxis.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"   Saved: {path}")


# =============================================================================
# BUILD SPLITS
# =============================================================================
def build_splits(df, df_raw):
    """
    Construct train and test splits at the simulation-batch level.

    Batches are stratified according to their dominant sector
    class to preserve manoeuvre distributions across splits.

    Parameters
    ----------
    df : pandas.DataFrame
        Cleaned modelling dataset.

    df_raw : pandas.DataFrame
        Raw dataset containing batch and vehicle identifiers.

    Returns
    -------
    tuple[pandas.Series, pandas.Series]
        Boolean masks defining train and test rows.
    """
    df['_Run_ID']     = df_raw['Run_ID'].values
    df['_Vehicle_ID'] = df_raw['Vehicle_ID'].values

    batch_classes = (df.groupby('_Run_ID')['Sector_Class']
                       .agg(lambda x: x.value_counts().index[0])
                       .reset_index())
    batch_classes.columns = ['Run_ID', 'dominant_class']
    train_batches, test_batches = [], []
    for cls in batch_classes['dominant_class'].unique():
        cls_b = batch_classes[batch_classes['dominant_class'] == cls]['Run_ID'].tolist()
        n_test = max(1, int(len(cls_b) * 0.2))
        np.random.seed(RANDOM_SEED)
        np.random.shuffle(cls_b)
        test_batches.extend(cls_b[:n_test])
        train_batches.extend(cls_b[n_test:])

    strat_train = df['_Run_ID'].isin(train_batches)
    strat_test  = df['_Run_ID'].isin(test_batches)
    df.drop(columns=['_Run_ID', '_Vehicle_ID'], inplace=True)

    return strat_train, strat_test


# =============================================================================
# PREPARE DATA FOR MLP (needs encoded categoricals + scaled numerics)
# =============================================================================
def prepare_mlp_data(X_tr, X_val, X_te, cat_cols):
    """
    Prepare datasets for MLP training.

    Categorical features are label encoded and all features
    are standardised using statistics computed from the
    training set.

    Parameters
    ----------
    X_tr : pandas.DataFrame
        Training features.

    X_val : pandas.DataFrame
        Validation features.

    X_te : pandas.DataFrame
        Test features.

    cat_cols : list[str]
        Names of categorical columns.

    Returns
    -------
    tuple
        Scaled training, validation, and test matrices,
        along with the fitted scaler and encoders.
    """
    X_tr  = X_tr.copy()
    X_val = X_val.copy()
    X_te  = X_te.copy()

    encoders = {}
    for col in cat_cols:
        if col in X_tr.columns:
            le = LabelEncoder()
            X_tr[col]  = le.fit_transform(X_tr[col].astype(str))
            X_val[col] = le.transform(X_val[col].astype(str))
            X_te[col]  = le.transform(X_te[col].astype(str))
            encoders[col] = le

    scaler   = StandardScaler()
    X_tr_sc  = scaler.fit_transform(X_tr)
    X_val_sc = scaler.transform(X_val)
    X_te_sc  = scaler.transform(X_te)

    return X_tr_sc, X_val_sc, X_te_sc, scaler, encoders


# =============================================================================
# XGBOOST
# =============================================================================
def train_xgboost(X_tr, y_tr, X_val, y_val, X_te, y_te,
                  sec_te, weights, tune, n_trials, prefix):
    """
    Train and evaluate an XGBoost regression model.

    Optionally performs Optuna hyperparameter optimisation
    before training a tuned model.

    Parameters
    ----------
    X_tr, y_tr
        Training data.

    X_val, y_val
        Validation data used for early stopping.

    X_te, y_te
        Test data used for evaluation.

    sec_te : pandas.Series
        Sector-class labels for the test set.

    weights : array-like
        Sample weights.

    tune : bool
        Whether to perform hyperparameter optimisation.

    n_trials : int
        Number of Optuna trials.

    prefix : str
        Output file prefix.

    Returns
    -------
    dict
        Evaluation metrics grouped by sector class.
    """
    print(f"\n{'─'*55}")
    print(f"  XGBOOST BASELINE")
    t0 = time.time()

    base_params = {
        'objective': 'reg:squarederror', 'tree_method': 'hist',
        'device': 'cpu', 'n_estimators': 2000, 'learning_rate': 0.05,
        'max_depth': 6, 'min_child_weight': 5, 'subsample': 0.8,
        'colsample_bytree': 0.8, 'gamma': 0, 'reg_alpha': 0,
        'reg_lambda': 1, 'nthread': N_CORES, 'random_state': RANDOM_SEED,
        'early_stopping_rounds': 50,
    }
    model = xgb.XGBRegressor(**base_params, enable_categorical=True)
    model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)],
              sample_weight=weights, verbose=False)
    print(f"  Time: {time.time()-t0:.1f}s  |  Best iter: {model.best_iteration}")

    y_pred   = model.predict(X_te)
    metrics  = evaluate_all_classes(y_te.values, y_pred, sec_te, label='XGBoost')
    save_metrics(metrics, f"{prefix}_xgb_baseline_metrics.txt")
    model.save_model(f"{prefix}_xgb_baseline.json")
    plot_predictions(y_te.values, y_pred, sec_te,
                     f"{prefix}_xgb_predictions.png", title='XGBoost')

    if tune and OPTUNA_AVAILABLE:
        print(f"\n  XGBOOST TUNING — {n_trials} trials")
        t0 = time.time()

        def objective(trial):
            p = {
                'objective': 'reg:squarederror', 'tree_method': 'hist',
                'device': 'cpu', 'nthread': N_CORES, 'random_state': RANDOM_SEED,
                'early_stopping_rounds': 50,
                'n_estimators':     trial.suggest_int('n_estimators', 500, 3000),
                'learning_rate':    trial.suggest_float('learning_rate', 0.005, 0.2, log=True),
                'max_depth':        trial.suggest_int('max_depth', 3, 10),
                'min_child_weight': trial.suggest_int('min_child_weight', 1, 20),
                'subsample':        trial.suggest_float('subsample', 0.5, 1.0),
                'colsample_bytree': trial.suggest_float('colsample_bytree', 0.4, 1.0),
                'gamma':            trial.suggest_float('gamma', 0, 5),
                'reg_alpha':        trial.suggest_float('reg_alpha', 1e-8, 10, log=True),
                'reg_lambda':       trial.suggest_float('reg_lambda', 1e-8, 10, log=True),
            }
            m = xgb.XGBRegressor(**p, enable_categorical=True)
            m.fit(X_tr, y_tr, eval_set=[(X_val, y_val)],
                  sample_weight=weights, verbose=False)
            return np.sqrt(mean_squared_error(y_val, m.predict(X_val)))

        study = optuna.create_study(
            direction='minimize', study_name='xgboost',
            sampler=optuna.samplers.TPESampler(seed=RANDOM_SEED),
            pruner=optuna.pruners.MedianPruner(n_startup_trials=10),
        )
        study.optimize(objective, n_trials=n_trials,
                       n_jobs=min(N_CORES, 8), show_progress_bar=True)
        print(f"  Tuning time: {(time.time()-t0)/60:.1f} min")
        print(f"  Best RMSE: {study.best_value:.6f}")

        best = study.best_params
        best.update({'objective': 'reg:squarederror', 'tree_method': 'hist',
                     'device': 'cpu', 'nthread': N_CORES, 'random_state': RANDOM_SEED,
                     'early_stopping_rounds': 50})
        tuned = xgb.XGBRegressor(**best, enable_categorical=True)
        tuned.fit(X_tr, y_tr, eval_set=[(X_val, y_val)],
                  sample_weight=weights, verbose=False)

        y_pred_t = tuned.predict(X_te)
        metrics  = evaluate_all_classes(y_te.values, y_pred_t, sec_te, label='XGBoost Tuned')
        save_metrics(metrics, f"{prefix}_xgb_tuned_metrics.txt")
        tuned.save_model(f"{prefix}_xgb_tuned.json")
        plot_predictions(y_te.values, y_pred_t, sec_te,
                         f"{prefix}_xgb_tuned_predictions.png", title='XGBoost Tuned')

    return metrics


# =============================================================================
# CATBOOST
# =============================================================================
def train_catboost(X_tr, y_tr, X_val, y_val, X_te, y_te,
                   sec_te, weights, tune, n_trials, prefix, cat_features):
    """
    Train and evaluate a CatBoost regression model.

    Optionally performs Optuna hyperparameter optimisation
    before training a tuned model.

    Parameters
    ----------
    ...
    
    Returns
    -------
    dict
        Evaluation metrics grouped by sector class.
    """
    if not CATBOOST_AVAILABLE:
        print("  ⚠️  CatBoost not available — skipping")
        return {}

    # CatBoost needs cat feature indices, not names
    X_tr_cb  = X_tr.copy()
    X_val_cb = X_val.copy()
    X_te_cb  = X_te.copy()

    # Convert categoricals to string for CatBoost
    for col in cat_features:
        if col in X_tr_cb.columns:
            X_tr_cb[col]  = X_tr_cb[col].astype(str)
            X_val_cb[col] = X_val_cb[col].astype(str)
            X_te_cb[col]  = X_te_cb[col].astype(str)

    cat_indices = [X_tr_cb.columns.get_loc(c)
                   for c in cat_features if c in X_tr_cb.columns]

    print(f"\n{'─'*55}")
    print(f"  CATBOOST BASELINE")
    t0 = time.time()

    train_pool = Pool(X_tr_cb, y_tr,
                      cat_features=cat_indices, weight=np.array(weights, dtype=float))
    val_pool   = Pool(X_val_cb, y_val, cat_features=cat_indices)
    test_pool  = Pool(X_te_cb,  y_te,  cat_features=cat_indices)

    model = CatBoostRegressor(
        iterations=2000, learning_rate=0.05, depth=6,
        loss_function='RMSE', eval_metric='RMSE',
        random_seed=RANDOM_SEED, thread_count=N_CORES,
        early_stopping_rounds=50, verbose=False,
    )
    model.fit(train_pool, eval_set=val_pool)
    print(f"  Time: {time.time()-t0:.1f}s  |  Best iter: {model.best_iteration_}")

    y_pred  = model.predict(test_pool)
    metrics = evaluate_all_classes(y_te.values, y_pred, sec_te, label='CatBoost')
    save_metrics(metrics, f"{prefix}_catboost_baseline_metrics.txt")
    model.save_model(f"{prefix}_catboost_baseline.cbm")
    plot_predictions(y_te.values, y_pred, sec_te,
                     f"{prefix}_catboost_predictions.png", title='CatBoost')

    if tune and OPTUNA_AVAILABLE:
        print(f"\n  CATBOOST TUNING — {n_trials} trials")
        t0 = time.time()

        def objective(trial):
            p = dict(
                iterations          = trial.suggest_int('iterations', 500, 3000),
                learning_rate       = trial.suggest_float('learning_rate', 0.005, 0.2, log=True),
                depth               = trial.suggest_int('depth', 4, 10),
                l2_leaf_reg         = trial.suggest_float('l2_leaf_reg', 1e-3, 10, log=True),
                bagging_temperature = trial.suggest_float('bagging_temperature', 0, 1),
                random_strength     = trial.suggest_float('random_strength', 0, 10),
                loss_function='RMSE', eval_metric='RMSE',
                random_seed=RANDOM_SEED, thread_count=N_CORES,
                early_stopping_rounds=50, verbose=False,
            )
            m = CatBoostRegressor(**p)
            m.fit(train_pool, eval_set=val_pool)
            return np.sqrt(mean_squared_error(y_val, m.predict(val_pool)))

        study = optuna.create_study(
            direction='minimize', study_name='catboost',
            sampler=optuna.samplers.TPESampler(seed=RANDOM_SEED),
        )
        study.optimize(objective, n_trials=n_trials,
                       n_jobs=1, show_progress_bar=True)
        print(f"  Tuning time: {(time.time()-t0)/60:.1f} min")
        print(f"  Best RMSE: {study.best_value:.6f}")

        best = study.best_params
        best.update({'loss_function': 'RMSE', 'eval_metric': 'RMSE',
                     'random_seed': RANDOM_SEED, 'thread_count': N_CORES,
                     'early_stopping_rounds': 50, 'verbose': False})
        tuned = CatBoostRegressor(**best)
        tuned.fit(train_pool, eval_set=val_pool)

        y_pred_t = tuned.predict(test_pool)
        metrics  = evaluate_all_classes(y_te.values, y_pred_t, sec_te, label='CatBoost Tuned')
        save_metrics(metrics, f"{prefix}_catboost_tuned_metrics.txt")
        tuned.save_model(f"{prefix}_catboost_tuned.cbm")
        plot_predictions(y_te.values, y_pred_t, sec_te,
                         f"{prefix}_catboost_tuned_predictions.png", title='CatBoost Tuned')

    return metrics


# =============================================================================
# MLP
# =============================================================================
def train_mlp(X_tr_sc, y_tr, X_val_sc, y_val, X_te_sc, y_te,
              sec_te, weights, tune, n_trials, prefix):
    """
    Train and evaluate a multilayer perceptron regressor.

    Optionally performs Optuna hyperparameter optimisation
    before training a tuned model.

    Parameters
    ----------
    ...
    
    Returns
    -------
    dict
        Evaluation metrics grouped by sector class.
    """
    print(f"\n{'─'*55}")
    print(f"  MLP BASELINE")
    t0 = time.time()

    model = MLPRegressor(
        hidden_layer_sizes=(256, 128, 64),
        activation='relu', solver='adam',
        learning_rate_init=0.001, max_iter=500,
        early_stopping=True, validation_fraction=0.1,
        n_iter_no_change=20, random_state=RANDOM_SEED,
        verbose=False,
    )
    model.fit(X_tr_sc, y_tr, sample_weight=weights)
    print(f"  Time: {time.time()-t0:.1f}s  |  Iters: {model.n_iter_}")

    y_pred  = np.maximum(0, model.predict(X_te_sc))   # clamp negatives
    metrics = evaluate_all_classes(y_te.values, y_pred, sec_te, label='MLP')
    save_metrics(metrics, f"{prefix}_mlp_baseline_metrics.txt")
    plot_predictions(y_te.values, y_pred, sec_te,
                     f"{prefix}_mlp_predictions.png", title='MLP')

    if tune and OPTUNA_AVAILABLE:
        print(f"\n  MLP TUNING — {n_trials} trials")
        t0 = time.time()

        def objective(trial):
            n_layers = trial.suggest_int('n_layers', 2, 4)
            layer_sz = trial.suggest_int('layer_size', 64, 512)
            layers   = tuple([layer_sz] * n_layers)
            p = dict(
                hidden_layer_sizes  = layers,
                activation          = trial.suggest_categorical('activation', ['relu', 'tanh']),
                learning_rate_init  = trial.suggest_float('lr', 1e-4, 1e-2, log=True),
                alpha               = trial.suggest_float('alpha', 1e-5, 1e-2, log=True),
                max_iter            = 500,
                early_stopping      = True,
                validation_fraction = 0.1,
                n_iter_no_change    = 20,
                random_state        = RANDOM_SEED,
                verbose             = False,
            )
            m = MLPRegressor(**p)
            m.fit(X_tr_sc, y_tr, sample_weight=weights)
            preds = np.maximum(0, m.predict(X_val_sc))
            return np.sqrt(mean_squared_error(y_val, preds))

        study = optuna.create_study(
            direction='minimize', study_name='mlp',
            sampler=optuna.samplers.TPESampler(seed=RANDOM_SEED),
        )
        study.optimize(objective, n_trials=n_trials,
                       n_jobs=1, show_progress_bar=True)
        print(f"  Tuning time: {(time.time()-t0)/60:.1f} min")
        print(f"  Best RMSE: {study.best_value:.6f}")

        bp = study.best_params
        n_layers = bp.pop('n_layers')
        layer_sz = bp.pop('layer_size')
        bp['hidden_layer_sizes']  = tuple([layer_sz] * n_layers)
        bp['learning_rate_init']  = bp.pop('lr')
        bp['alpha']               = bp.get('alpha', 1e-4)
        bp.update({'max_iter': 500, 'early_stopping': True,
                   'validation_fraction': 0.1, 'n_iter_no_change': 20,
                   'random_state': RANDOM_SEED, 'verbose': False})

        tuned = MLPRegressor(**bp)
        tuned.fit(X_tr_sc, y_tr, sample_weight=weights)

        y_pred_t = np.maximum(0, tuned.predict(X_te_sc))
        metrics  = evaluate_all_classes(y_te.values, y_pred_t, sec_te, label='MLP Tuned')
        save_metrics(metrics, f"{prefix}_mlp_tuned_metrics.txt")
        plot_predictions(y_te.values, y_pred_t, sec_te,
                         f"{prefix}_mlp_tuned_predictions.png", title='MLP Tuned')

    return metrics


# =============================================================================
# MAIN
# =============================================================================
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--tune',   action='store_true')
    parser.add_argument('--trials', type=int, default=100,
                        help='Optuna trials per model (default 100)')
    args = parser.parse_args()

    print("=" * 60)
    print("  MODEL COMPARISON: XGBoost vs CatBoost vs MLP")
    print(f"  Mode   : {'TUNING (' + str(args.trials) + ' trials each)' if args.tune else 'BASELINE ONLY'}")
    print(f"  Weights: Sharp Corner=10x  Wide Curve=3x  Straightaway=1x")
    print(f"  Output : {MODEL_DIR}")
    print("=" * 60)

    # -------------------------------------------------------------------------
    # LOAD
    # -------------------------------------------------------------------------
    print(f"\nLoading data...")
    df     = pd.read_parquet(CLEAN_PATH)
    df_raw = pd.read_parquet(RAW_PATH, columns=['Run_ID', 'Vehicle_ID'])
    print(f"   {len(df):,} rows x {len(df.columns)} columns")

    strat_tr, strat_te = build_splits(df, df_raw)

    X_all = df.drop(columns=[TARGET])
    y_all = df[TARGET]

    # Build weights from training set
    all_weights = build_sample_weights(df['Sector_Class'])

    # -------------------------------------------------------------------------
    # SPLITS
    # -------------------------------------------------------------------------
    X_tr_full = X_all[strat_tr];  y_tr_full = y_all[strat_tr]
    X_te      = X_all[strat_te];  y_te      = y_all[strat_te]
    sec_te    = X_te['Sector_Class'].astype(str)

    # Train/val split for early stopping
    X_tr, X_val, y_tr, y_val, w_tr, _ = train_test_split(
        X_tr_full, y_tr_full, all_weights[strat_tr],
        test_size=0.1, random_state=RANDOM_SEED
    )
    print(f"   Train: {len(X_tr):,}  Val: {len(X_val):,}  Test: {len(X_te):,}")

    # Prepare scaled data for MLP
    cat_cols_present = [c for c in CAT_FEATURES if c in X_tr.columns]
    X_tr_sc, X_val_sc, X_te_sc, _, _ = prepare_mlp_data(
        X_tr, X_val, X_te, cat_cols_present
    )

    prefix = f"{MODEL_DIR}/comparison"
    all_results = {}

    # -------------------------------------------------------------------------
    # RUN MODELS
    # -------------------------------------------------------------------------
    print(f"\n{'='*60}")
    print(f"  1/3  XGBOOST")
    print(f"{'='*60}")
    xgb_metrics = train_xgboost(
        X_tr, y_tr, X_val, y_val, X_te, y_te,
        sec_te, w_tr, args.tune, args.trials, prefix
    )
    all_results['XGBoost'] = xgb_metrics

    print(f"\n{'='*60}")
    print(f"  2/3  CATBOOST")
    print(f"{'='*60}")
    cb_metrics = train_catboost(
        X_tr, y_tr, X_val, y_val, X_te, y_te,
        sec_te, w_tr, args.tune, args.trials, prefix, cat_cols_present
    )
    if cb_metrics:
        all_results['CatBoost'] = cb_metrics

    print(f"\n{'='*60}")
    print(f"  3/3  MLP")
    print(f"{'='*60}")
    mlp_metrics = train_mlp(
        X_tr_sc, y_tr, X_val_sc, y_val, X_te_sc, y_te,
        sec_te, w_tr, args.tune, args.trials, prefix
    )
    all_results['MLP'] = mlp_metrics

    # -------------------------------------------------------------------------
    # COMPARISON SUMMARY
    # -------------------------------------------------------------------------
    print(f"\n{'='*60}")
    print(f"  COMPARISON SUMMARY")
    print(f"{'='*60}")
    classes = ['Overall', 'Straightaway', 'Wide Curve', 'Sharp Corner']
    header  = f"  {'Model':<12}" + "".join(f"  {c:>14}" for c in classes)
    print(header)
    print(f"  {'-'*70}")
    for model_name, metrics in all_results.items():
        row = f"  {model_name:<12}"
        for cls in classes:
            r2 = metrics.get(cls, {}).get('r2', float('nan'))
            row += f"  {r2:>14.4f}"
        print(row)

    plot_comparison_table(all_results, f"{prefix}_r2_comparison.png")

    print(f"\nAll outputs saved to: {MODEL_DIR}")
    print(f"Done.")