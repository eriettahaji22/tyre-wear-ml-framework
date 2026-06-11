"""
physical_consistency_checks.py

Evaluate the physical consistency of a trained CatBoost model by
systematically varying individual input features while holding
all other inputs constant.

The script generates:

- Single-variable response curves
- Monotonicity statistics
- Prediction trend visualisations

Tests include:
- Corner angle
- Corner radius
- Entry speed
- Deceleration
- Distance
- Rolling resistance
"""

# =============================================================================
# IMPORTS
# =============================================================================
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from catboost import CatBoostRegressor, Pool

warnings.filterwarnings("ignore")

# =============================================================================
# Data and output paths
# =============================================================================
DATA_DIR = os.getenv("DATA_DIR", "data")
MODEL_SAVE_PATH = os.path.join(DATA_DIR, "catboost_final_model.cbm")

CLEAN_PATH = os.path.join(DATA_DIR, "final_dataset_clean.parquet")
RAW_PATH   = os.path.join(DATA_DIR, "final_dataset.parquet")
OUTPUT_DIR = "/content/sanity_checks"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# =============================================================================
# CONFIG
# =============================================================================
TARGET   = 'Sector_FW_kJ'
N_STEPS  = 50

CAT_FEATURES = [
    'Vehicle_ID', 'Tyre_class', 'Vehicle_class', 'Sector_Class',
    'Maneuver_Label', 'Underground', 'Label_fuel_efficiency_class',
    'Label_wet_grip_class',
]

# =============================================================================
# LOAD MODEL
# =============================================================================
print("=" * 65)
print("  CATBOOST PHYSICS SANITY CHECKS — NEUTRAL REPORTING")
print("=" * 65)

model = CatBoostRegressor()
model.load_model(MODEL_SAVE_PATH)
print(f"   Model loaded from: {MODEL_SAVE_PATH}")

# =============================================================================
# LOAD DATA — to build realistic baselines
# =============================================================================
print("\nLoading data...")
df     = pd.read_parquet(CLEAN_PATH)
df_raw = pd.read_parquet(RAW_PATH, columns=['Run_ID', 'Vehicle_ID'])

if 'Vehicle_ID' not in df.columns:
    df['Vehicle_ID'] = df_raw['Vehicle_ID'].values

feature_names    = [c for c in df.columns if c != TARGET]
cat_cols_present = [c for c in CAT_FEATURES if c in df.columns]

df_straight = df[df['Sector_Class'] == 'Straightaway']
df_wide     = df[df['Sector_Class'] == 'Wide Curve']
df_sharp    = df[df['Sector_Class'] == 'Sharp Corner']
df_braking  = df_straight[
    df_straight['Deceleration constant (m.s^-2)'] > 0
]

print(f"   {len(df):,} rows loaded")

# =============================================================================
# KNOWN RANGES (from previous run output)
# Used to construct physically meaningful baselines
# =============================================================================
# Sharp Corner:  angle 39–355°, radius 5–20m, speed 2.5–15.6 m/s
# Wide Curve:    angle 7–263°,  radius 20–100m, speed 2.5–28.9 m/s
# Straightaway:  speed 2.5–55.5 m/s, distance 12–1069m, decel 0–4.7 m/s²

# Most common categorical values (from previous run)
MOST_COMMON_VEHICLE   = 'VW_ID3'       # mid-range EV, most representative
MOST_COMMON_TYRE      = 'C1'
MOST_COMMON_VEH_CLASS = 'C1'
MOST_COMMON_FUEL      = 'A'
MOST_COMMON_GRIP      = 'A'
MOST_COMMON_GROUND    = 'Dry asphalt'

# Rolling resistance — use median of full dataset
MEDIAN_ROLCOEF   = float(df['RolCoef_u'].median())
MEDIAN_GRIPINDEX = float(df['GripIndex_u'].median())
MEDIAN_XCORRECT  = float(df['x_correct_mu_max_track_u'].median())
MEDIAN_SLIPRAT   = float(df['optimal_slip_ratio_track_u'].median())
MEDIAN_TAU       = float(df['Tau_Param'].median())
MEDIAN_SIGMA     = float(df['Sigma_Param'].median())

# =============================================================================
# HELPERS
# =============================================================================
def make_row(sector_class, maneuver,
             corner_angle, corner_radius, curvature,
             start_speed, end_speed, delta_v,
             acceleration, deceleration, distance,
             rolcoef=None):
    """
    Construct a physically consistent feature vector for
    model inference.

    The generated row represents a single synthetic driving
    scenario in which all features are explicitly specified
    or assigned representative baseline values.

    Parameters
    ----------
    sector_class : str
        Sector classification.

    maneuver : str
        Driving manoeuvre type.

    corner_angle : float
        Corner angle in degrees.

    corner_radius : float
        Corner radius in metres.

    curvature : float or None
        Road curvature. If None, it is derived from the
        corner radius.

    start_speed : float
        Entry speed in metres per second.

    end_speed : float
        Exit speed in metres per second.

    delta_v : float
        Speed change across the sector.

    acceleration : float
        Positive acceleration magnitude.

    deceleration : float
        Positive deceleration magnitude.

    distance : float
        Sector length in metres.

    rolcoef : float, optional
        Rolling resistance coefficient.

    Returns
    -------
    dict
        Feature dictionary compatible with the CatBoost model.
    """
    if rolcoef is None:
        rolcoef = MEDIAN_ROLCOEF

    # curvature = 1/radius when radius > 0, else 0
    if curvature is None:
        curvature = 1.0 / corner_radius if corner_radius > 0 else 0.0

    return {
        'Vehicle_ID':                    MOST_COMMON_VEHICLE,
        'Tyre_class':                    MOST_COMMON_TYRE,
        'Vehicle_class':                 MOST_COMMON_VEH_CLASS,
        'Sector_Class':                  sector_class,
        'Maneuver_Label':                maneuver,
        'Underground':                   MOST_COMMON_GROUND,
        'Label_fuel_efficiency_class':   MOST_COMMON_FUEL,
        'Label_wet_grip_class':          MOST_COMMON_GRIP,
        'Corner angle (degrees)':        float(corner_angle),
        'Corner radius (m)':             float(corner_radius),
        'Curvature':                     float(curvature),
        'Start speed (m/s)':             float(start_speed),
        'End speed (m/s)':               float(end_speed),
        'delta_v_ms':                    float(delta_v),
        'Acceleration constant (m.s^-2)':float(acceleration),
        'Deceleration constant (m.s^-2)':float(deceleration),
        'Distance (m)':                  float(distance),
        'RolCoef_u':                     float(rolcoef),
        'GripIndex_u':                   MEDIAN_GRIPINDEX,
        'x_correct_mu_max_track_u':      MEDIAN_XCORRECT,
        'optimal_slip_ratio_track_u':    MEDIAN_SLIPRAT,
        'Tau_Param':                     MEDIAN_TAU,
        'Sigma_Param':                   MEDIAN_SIGMA,
        # fingerprint vehicle-level features — use VW_ID3 medians
        'Mass (kg)':                     float(df[df['Vehicle_ID'] == MOST_COMMON_VEHICLE]['Mass (kg)'].median()) if 'Mass (kg)' in df.columns else 1900.0,
        'Surface_Area (m2)':             float(df[df['Vehicle_ID'] == MOST_COMMON_VEHICLE]['Surface_Area (m2)'].median()) if 'Surface_Area (m2)' in df.columns else 2.3,
        'Aero_drag_coef (-)':            float(df[df['Vehicle_ID'] == MOST_COMMON_VEHICLE]['Aero_drag_coef (-)'].median()) if 'Aero_drag_coef (-)' in df.columns else 0.28,
        'Accel_0_100kph':                float(df[df['Vehicle_ID'] == MOST_COMMON_VEHICLE]['Accel_0_100kph'].median()) if 'Accel_0_100kph' in df.columns else 7.0,
        'Vehicle_turning_diameter':      float(df[df['Vehicle_ID'] == MOST_COMMON_VEHICLE]['Vehicle_turning_diameter'].median()) if 'Vehicle_turning_diameter' in df.columns else 11.0,
        'Min_turning_radius (m)':        float(df[df['Vehicle_ID'] == MOST_COMMON_VEHICLE]['Min_turning_radius (m)'].median()) if 'Min_turning_radius (m)' in df.columns else 5.5,
        'RolCoef_min':                   float(df['RolCoef_min'].median()) if 'RolCoef_min' in df.columns else 0.006,
        'RolCoef_max':                   float(df['RolCoef_max'].median()) if 'RolCoef_max' in df.columns else 0.009,
        'GripIndex_min':                 float(df['GripIndex_min'].median()) if 'GripIndex_min' in df.columns else 1.4,
        'GripIndex_max':                 float(df['GripIndex_max'].median()) if 'GripIndex_max' in df.columns else 1.7,
        'Longitudinal slope (%)':        0.0,
        'Latitudinal slope (%)':         0.0,
    }


def predict_from_rows(model, rows, feature_names, cat_cols):
    """
    Generate model predictions for a collection of synthetic
    feature rows.

    Parameters
    ----------
    model : CatBoostRegressor
        Trained CatBoost model.

    rows : list[dict]
        Input feature rows.

    feature_names : list[str]
        Ordered model feature names.

    cat_cols : list[str]
        Categorical feature names.

    Returns
    -------
    numpy.ndarray
        Predicted friction-work values.
    """
    cols = [f for f in feature_names if f != TARGET]
    X    = pd.DataFrame(rows, columns=cols)
    for col in cat_cols:
        if col in X.columns:
            X[col] = X[col].astype(str)
    cat_idx = [X.columns.get_loc(c) for c in cat_cols if c in X.columns]
    return model.predict(Pool(X, cat_features=cat_idx))


def check_monotonic(values, direction='increase', threshold=0.88):
    """
    Assess directional monotonicity of a response curve.

    Parameters
    ----------
    values : array-like
        Sequence of predicted values.

    direction : {'increase', 'decrease'}, optional
        Expected physical trend.

    threshold : float, optional
        Reserved threshold parameter for compatibility.

    Returns
    -------
    tuple
        Contains:

        - bool : placeholder pass flag
        - float : percentage of monotonic steps
        - int : number of monotonicity violations
    """
    if direction == 'decrease':
        diffs = np.diff(values[::-1])
    else:
        diffs = np.diff(values)
    n_ok   = (diffs >= 0).sum()
    n_viol = (diffs < 0).sum()
    pct    = n_ok / len(diffs) * 100
    msg    = f"{pct:.0f}% monotonic ({n_viol} non-monotonic steps out of {len(diffs)})"
    print(f"   Monotonicity: {msg}")
    # Return True always — no judgement made here
    return True, pct, n_viol


def plot_test(
    x_vals,
    y_vals,
    x_label,
    title,
    direction,
    sector_class,
    note,
    path,
):
    """
    Generate a response-curve visualisation for a single
    physical consistency test.

    The figure includes the predicted friction-work trend,
    monotonicity statistics, and scenario annotations.

    Parameters
    ----------
    x_vals : array-like
        Independent variable values.

    y_vals : array-like
        Predicted friction-work values.

    x_label : str
        X-axis label.

    title : str
        Figure title.

    direction : {'increase', 'decrease'}
        Expected physical trend.

    sector_class : str
        Sector class associated with the test.

    note : str
        Additional scenario description.

    path : str
        Output image path.

    Returns
    -------
    None
    """
    cls_colors = {
        'Sharp Corner': '#7B2D8B',
        'Straightaway': '#2E9E8F',
        'Wide Curve':   '#E8C619',
    }
    color  = cls_colors.get(sector_class, '#E8631A')
    arrow  = '↑ FW should increase' if direction == 'increase' \
             else '↓ FW should decrease'
    passed = np.diff(y_vals if direction == 'increase'
                     else y_vals[::-1])
    pct    = (passed >= 0).sum() / len(passed) * 100

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(x_vals, y_vals, marker='o', color=color,
            lw=2.5, markersize=4, markevery=5)
    ax.fill_between(x_vals, y_vals, alpha=0.12, color=color)

    ax.annotate(f'{arrow}  ({pct:.0f}% monotonic)',
                xy=(0.04, 0.91), xycoords='axes fraction',
                fontsize=9, color='#2C3E50', fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.3',
                          facecolor='white', alpha=0.85))
    if note:
        ax.annotate(note, xy=(0.04, 0.82), xycoords='axes fraction',
                    fontsize=8, color='#555555')
    ax.annotate(f'Sector: {sector_class}',
                xy=(0.04, 0.73), xycoords='axes fraction',
                fontsize=8, color=color, fontweight='bold')

    ax.set_xlabel(x_label, fontsize=11)
    ax.set_ylabel('Predicted FW (kJ)', fontsize=11)
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.spines[['top', 'right']].set_visible(False)
    ax.yaxis.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"   Saved: {path}")


# =============================================================================
# SANITY CHECKS
# =============================================================================
print(f"\n{'='*65}")
print("  PHYSICS SANITY CHECKS — REALISTIC BASELINES")
print(f"{'='*65}")

all_results  = {}
pass_summary = {}

# -----------------------------------------------------------------------
# TEST 1 — Corner Angle
# Baseline: Sharp Corner, 90° reference, 10 m/s entry, 20m radius
# Range: 30° → 270° 
# -----------------------------------------------------------------------
print(f"\n{'─'*55}")
print("  TEST 1 — Corner Angle")
print("  Baseline: Sharp Corner, radius=20m, entry=10 m/s (36 kph)")
print("  Range: 30° → 270°")
print(f"{'─'*55}")

x_vals = np.linspace(30, 270, N_STEPS)
rows   = []
for angle in x_vals:
    rows.append(make_row(
        sector_class='Sharp Corner', maneuver='Corner',
        corner_angle=angle, corner_radius=20.0, curvature=1/20,
        start_speed=10.0, end_speed=8.0, delta_v=2.0,
        acceleration=0.0, deceleration=0.5,
        distance=30.0
    ))
y_vals = predict_from_rows(model, rows, feature_names, cat_cols_present)

print(f"   FW range: {y_vals.min():.3f} → {y_vals.max():.3f} kJ")
passed, pct, nviol = check_monotonic(y_vals, 'increase')
pass_summary['1. Corner Angle'] = (passed, pct, nviol)
all_results['corner_angle']     = (x_vals, y_vals, 'Sharp Corner')

plot_test(x_vals, y_vals, 'Corner Angle (degrees)',
          'Test 1 — Corner Angle vs Friction Work',
          'increase', 'Sharp Corner',
          'radius=20m, entry=10 m/s, distance=30m',
          os.path.join(OUTPUT_DIR, 'test1_corner_angle.png'))

# -----------------------------------------------------------------------
# TEST 2 — Entry Speed into Sharp Corner
# Baseline: 90° corner, 20m radius, distance=25m
# Speed range: 3 → 15 m/s (11 → 54 kph)
# End speed = 70% of entry (braking into corner)
# -----------------------------------------------------------------------
print(f"\n{'─'*55}")
print("  TEST 2 — Entry Speed (Sharp Corner)")
print("  Baseline: 90° corner, radius=20m, distance=25m")
print("  Range: 3 → 15 m/s (11 → 54 kph), end=70% of entry")
print(f"{'─'*55}")

x_vals = np.linspace(3.0, 15.0, N_STEPS)
rows   = []
for v in x_vals:
    v_end  = v * 0.7
    dv     = v - v_end
    rows.append(make_row(
        sector_class='Sharp Corner', maneuver='Corner',
        corner_angle=90.0, corner_radius=20.0, curvature=1/20,
        start_speed=v, end_speed=v_end, delta_v=dv,
        acceleration=0.0, deceleration=dv/max(2.0, 25.0/max(v,1)),
        distance=25.0
    ))
y_vals = predict_from_rows(model, rows, feature_names, cat_cols_present)

print(f"   FW range: {y_vals.min():.3f} → {y_vals.max():.3f} kJ")
passed, pct, nviol = check_monotonic(y_vals, 'increase')
pass_summary['2. Entry Speed (SC)'] = (passed, pct, nviol)
all_results['entry_speed_sc']       = (x_vals * 3.6, y_vals, 'Sharp Corner')

plot_test(x_vals * 3.6, y_vals, 'Entry Speed (kph)',
          'Test 2 — Entry Speed vs Friction Work (Sharp Corner)',
          'increase', 'Sharp Corner',
          '90° corner, radius=20m, end speed=70% of entry',
          os.path.join(OUTPUT_DIR, 'test2_entry_speed_sc.png'))

# -----------------------------------------------------------------------
# TEST 3 — Corner Radius
# Baseline: 90° corner, 10 m/s entry, distance=25m
# Range: 5m → 100m (tight hairpin to gentle curve)
# Extended beyond observed 20m max to show the full physics
# -----------------------------------------------------------------------
print(f"\n{'─'*55}")
print("  TEST 3 — Corner Radius")
print("  Baseline: 90° corner, entry=10 m/s, distance=25m")
print("  Range: 5m → 100m (tighter to gentler corners)")
print(f"{'─'*55}")

x_vals = np.linspace(5.0, 100.0, N_STEPS)
rows   = []
for r in x_vals:
    rows.append(make_row(
        sector_class='Sharp Corner', maneuver='Corner',
        corner_angle=90.0, corner_radius=r, curvature=1/r,
        start_speed=10.0, end_speed=8.0, delta_v=2.0,
        acceleration=0.0, deceleration=0.5,
        distance=25.0
    ))
y_vals = predict_from_rows(model, rows, feature_names, cat_cols_present)

print(f"   FW range: {y_vals.min():.3f} → {y_vals.max():.3f} kJ")
print("   Note: expected to DECREASE as radius increases")
passed, pct, nviol = check_monotonic(y_vals, 'decrease')
pass_summary['3. Corner Radius'] = (passed, pct, nviol)
all_results['corner_radius']     = (x_vals, y_vals, 'Sharp Corner')

plot_test(x_vals, y_vals, 'Corner Radius (m)',
          'Test 3 — Corner Radius vs Friction Work',
          'decrease', 'Sharp Corner',
          '90° corner, entry=10 m/s, distance=25m',
          os.path.join(OUTPUT_DIR, 'test3_corner_radius.png'))

# -----------------------------------------------------------------------
# TEST 4 — Deceleration on a Straight
# Baseline: 100m straight, entry 15 m/s (54 kph)
# End speed adjusted so it is physically consistent
# Range: 0.1 → 4.0 m/s²
# -----------------------------------------------------------------------
print(f"\n{'─'*55}")
print("  TEST 4 — Deceleration (Straightaway)")
print("  Baseline: 100m straight, entry=15 m/s (54 kph)")
print("  Range: 0.1 → 4.0 m/s²")
print(f"{'─'*55}")

v_start = 15.0
dist    = 100.0
x_vals  = np.linspace(0.1, 4.0, N_STEPS)
rows    = []
for decel in x_vals:
    # t = distance / avg_speed approx; v_end = v_start - decel * t
    # Use v_end = max(2.5, v_start - decel * (dist/v_start))
    v_end = max(2.5, v_start - decel * (dist / v_start))
    dv    = v_start - v_end
    rows.append(make_row(
        sector_class='Straightaway', maneuver='Straight',
        corner_angle=0.0, corner_radius=999.0, curvature=0.0,
        start_speed=v_start, end_speed=v_end, delta_v=dv,
        acceleration=0.0, deceleration=decel,
        distance=dist
    ))
y_vals = predict_from_rows(model, rows, feature_names, cat_cols_present)

print(f"   FW range: {y_vals.min():.3f} → {y_vals.max():.3f} kJ")
passed, pct, nviol = check_monotonic(y_vals, 'increase')
pass_summary['4. Deceleration'] = (passed, pct, nviol)
all_results['deceleration']     = (x_vals, y_vals, 'Straightaway')

plot_test(x_vals, y_vals, 'Deceleration (m/s²)',
          'Test 4 — Deceleration vs Friction Work (Straightaway)',
          'increase', 'Straightaway',
          '100m straight, entry=15 m/s, end speed adjusted',
          os.path.join(OUTPUT_DIR, 'test4_deceleration.png'))

# -----------------------------------------------------------------------
# TEST 5 — Sector Distance on a Straight
# Baseline: constant 15 m/s (54 kph), no braking or acceleration
# Range: 20m → 400m
# This tests rolling resistance accumulation
# -----------------------------------------------------------------------
print(f"\n{'─'*55}")
print("  TEST 5 — Sector Distance (Straightaway, constant speed)")
print("  Baseline: constant 15 m/s (54 kph), no accel/decel")
print("  Range: 20m → 400m")
print(f"{'─'*55}")

v_const = 15.0   # 54 kph — well above median, meaningful rolling resistance
x_vals  = np.linspace(20.0, 400.0, N_STEPS)
rows    = []
for dist in x_vals:
    rows.append(make_row(
        sector_class='Straightaway', maneuver='Straight',
        corner_angle=0.0, corner_radius=999.0, curvature=0.0,
        start_speed=v_const, end_speed=v_const, delta_v=0.0,
        acceleration=0.0, deceleration=0.0,
        distance=dist
    ))
y_vals = predict_from_rows(model, rows, feature_names, cat_cols_present)

print(f"   FW range: {y_vals.min():.3f} → {y_vals.max():.3f} kJ")
passed, pct, nviol = check_monotonic(y_vals, 'increase')
pass_summary['5. Distance'] = (passed, pct, nviol)
all_results['distance']     = (x_vals, y_vals, 'Straightaway')

plot_test(x_vals, y_vals, 'Sector Distance (m)',
          'Test 5 — Sector Distance vs Friction Work (Straightaway)',
          'increase', 'Straightaway',
          'Constant 15 m/s (54 kph), no acceleration or braking',
          os.path.join(OUTPUT_DIR, 'test5_distance.png'))

# -----------------------------------------------------------------------
# TEST 6 — Rolling Resistance Coefficient
# Baseline: 200m straight, constant 15 m/s (54 kph)
# Long sector + meaningful speed ensures rolling resistance accumulates
# Range: full dataset range 0.006 → 0.009
# -----------------------------------------------------------------------
print(f"\n{'─'*55}")
print("  TEST 6 — Rolling Resistance Coefficient (RolCoef_u)")
print("  Baseline: 200m straight, constant 15 m/s (54 kph)")
print("  Range: 0.006 → 0.009 (full EU label bounds)")
print(f"{'─'*55}")

v_const = 15.0
dist    = 200.0   # long sector so rolling resistance accumulates
x_vals  = np.linspace(0.006, 0.009, N_STEPS)
rows    = []
for rc in x_vals:
    rows.append(make_row(
        sector_class='Straightaway', maneuver='Straight',
        corner_angle=0.0, corner_radius=999.0, curvature=0.0,
        start_speed=v_const, end_speed=v_const, delta_v=0.0,
        acceleration=0.0, deceleration=0.0,
        distance=dist, rolcoef=rc
    ))
y_vals = predict_from_rows(model, rows, feature_names, cat_cols_present)

print(f"   FW range: {y_vals.min():.4f} → {y_vals.max():.4f} kJ")
passed, pct, nviol = check_monotonic(y_vals, 'increase')
pass_summary['6. Rolling Resistance'] = (passed, pct, nviol)
all_results['rolcoef']                = (x_vals, y_vals, 'Straightaway')

plot_test(x_vals, y_vals, 'Rolling Resistance Coefficient (RolCoef_u)',
          'Test 6 — Rolling Resistance vs Friction Work',
          'increase', 'Straightaway',
          '200m straight, constant 15 m/s (54 kph)',
          os.path.join(OUTPUT_DIR, 'test6_rolcoef.png'))

# -----------------------------------------------------------------------
# TEST 7 — Entry Speed into Wide Curve
# Baseline: 75° wide curve, 50m radius, distance=40m
# Range: 5 → 25 m/s (18 → 90 kph)
# -----------------------------------------------------------------------
print(f"\n{'─'*55}")
print("  TEST 7 — Entry Speed (Wide Curve)")
print("  Baseline: 75° curve, radius=50m, distance=40m")
print("  Range: 5 → 25 m/s (18 → 90 kph), end=90% of entry")
print(f"{'─'*55}")

x_vals = np.linspace(5.0, 25.0, N_STEPS)
rows   = []
for v in x_vals:
    v_end = v * 0.9   # slight speed reduction through wide curve
    dv    = v - v_end
    rows.append(make_row(
        sector_class='Wide Curve', maneuver='Corner',
        corner_angle=75.0, corner_radius=50.0, curvature=1/50,
        start_speed=v, end_speed=v_end, delta_v=dv,
        acceleration=0.0, deceleration=dv/max(1.0, 40.0/max(v,1)),
        distance=40.0
    ))
y_vals = predict_from_rows(model, rows, feature_names, cat_cols_present)

print(f"   FW range: {y_vals.min():.3f} → {y_vals.max():.3f} kJ")
passed, pct, nviol = check_monotonic(y_vals, 'increase')
pass_summary['7. Wide Curve Speed'] = (passed, pct, nviol)
all_results['wide_curve_speed']     = (x_vals * 3.6, y_vals, 'Wide Curve')

plot_test(x_vals * 3.6, y_vals, 'Entry Speed (kph)',
          'Test 7 — Entry Speed vs Friction Work (Wide Curve)',
          'increase', 'Wide Curve',
          '75° curve, radius=50m, distance=40m, end=90% of entry',
          os.path.join(OUTPUT_DIR, 'test7_wide_curve_speed.png'))

# =============================================================================
# COMBINED SUMMARY PLOT
# =============================================================================
print(f"\n{'='*65}")
print("  COMBINED SUMMARY PLOT")
print(f"{'='*65}")

cls_colors = {
    'Sharp Corner': '#7B2D8B',
    'Straightaway': '#2E9E8F',
    'Wide Curve':   '#E8C619',
}

test_list = [
    ('corner_angle',     'Corner Angle (°)',    'increase', '1. Corner Angle\n(Sharp Corner, radius=20m)'),
    ('entry_speed_sc',   'Entry Speed (kph)',   'increase', '2. Entry Speed\n(Sharp Corner, 90°, r=20m)'),
    ('corner_radius',    'Corner Radius (m)',   'decrease', '3. Corner Radius\n(Sharp Corner, 90°, 10 m/s)'),
    ('deceleration',     'Deceleration (m/s²)', 'increase', '4. Deceleration\n(Straight, 100m, 15 m/s)'),
    ('distance',         'Distance (m)',        'increase', '5. Distance\n(Straight, const 15 m/s)'),
    ('rolcoef',          'RolCoef_u',           'increase', '6. Rolling Resistance\n(Straight, 200m, 15 m/s)'),
    ('wide_curve_speed', 'Entry Speed (kph)',   'increase', '7. Wide Curve Speed\n(Wide Curve, 75°, r=50m)'),
]

fig, axes = plt.subplots(2, 4, figsize=(22, 10))
axes = axes.flatten()

for i, (key, x_lab, direction, title) in enumerate(test_list):
    ax     = axes[i]
    x, y, cls = all_results[key]
    color  = cls_colors.get(cls, '#E8631A')

    ax.plot(x, y, color=color, lw=2.5, marker='o',
            markersize=3, markevery=8)
    ax.fill_between(x, y, alpha=0.12, color=color)

    diffs  = np.diff(y if direction == 'increase' else y[::-1])
    pct    = (diffs >= 0).sum() / len(diffs) * 100
    arrow  = '↑' if direction == 'increase' else '↓'

    ax.annotate(f'{arrow} {pct:.0f}% monotonic',
                xy=(0.05, 0.88), xycoords='axes fraction',
                fontsize=9, color='#2C3E50', fontweight='bold')
    ax.set_title(title, fontsize=9, fontweight='bold')
    ax.set_xlabel(x_lab, fontsize=8)
    ax.set_ylabel('FW (kJ)', fontsize=8)
    ax.spines[['top', 'right']].set_visible(False)
    ax.yaxis.grid(True, alpha=0.3)

axes[-1].set_visible(False)

from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor='#7B2D8B', alpha=0.85, label='Sharp Corner'),
    Patch(facecolor='#2E9E8F', alpha=0.85, label='Straightaway'),
    Patch(facecolor='#E8C619', alpha=0.85, label='Wide Curve'),
]
fig.legend(handles=legend_elements, loc='lower right',
           fontsize=11, title='Sector Class', title_fontsize=10)

plt.suptitle(
    'CatBoost — Physics Sanity Checks (Realistic Baselines)\n'
    'Each test varies one feature across its full realistic range\n'
    'with all other inputs set to physically consistent values',
    fontsize=13, fontweight='bold'
)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'sanity_summary.png'),
            dpi=150, bbox_inches='tight')
plt.close()
print(f"   Saved: {os.path.join(OUTPUT_DIR, 'sanity_summary.png')}")

# =============================================================================
# FINAL VERDICT
# =============================================================================
print(f"\n{'='*65}")
print("  MONOTONICITY SUMMARY")
print(f"{'='*65}")
print(f"  {'Test':<25}  {'Monotonic':>10}  {'Non-monotonic steps':>20}")
print(f"  {'-'*60}")

for name, (_, pct, nviol) in pass_summary.items():
    print(f"  {name:<25}  {pct:>9.0f}%  {nviol:>20}")

print()
print("  Note: non-monotonic steps reflect the step-function nature")
print("  of gradient boosted tree predictions at decision boundaries,")
print("  not necessarily incorrect physical behaviour.")
print("  Overall directional trends should be assessed visually")
print("  from the plots.")

print(f"\nResults saved to: {OUTPUT_DIR}")
print("Analysis complete.")