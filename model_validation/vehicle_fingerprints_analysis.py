"""
vehicle_fingerprints_analysis.py

Identify features that may act as vehicle identifiers by
measuring how much each feature varies within individual vehicles.

Features that remain constant within every vehicle are flagged
as potential vehicle-specific attributes and can be reviewed
for exclusion from generalisation experiments.
"""
import os
import numpy as np
import pandas as pd

# =============================================================================
# Data and output paths
# =============================================================================
DATA_DIR = os.getenv("DATA_DIR", "data")
CLEAN_PATH     = os.path.join(DATA_DIR, "final_dataset_clean.parquet")
RAW_PATH       = os.path.join(DATA_DIR, "final_dataset.parquet")

# =============================================================================
# LOAD
# =============================================================================
print("Loading data...")
df     = pd.read_parquet(CLEAN_PATH)
df_raw = pd.read_parquet(RAW_PATH, columns=['Run_ID', 'Vehicle_ID'])

if 'Vehicle_ID' not in df.columns:
    df['Vehicle_ID'] = df_raw['Vehicle_ID'].values

print(f"   {len(df):,} rows x {len(df.columns)} columns")
print(f"   Vehicles: {sorted(df['Vehicle_ID'].unique())}\n")

n_vehicles = df['Vehicle_ID'].nunique()

# =============================================================================
# CHECK EVERY COLUMN
# =============================================================================
fingerprints    = []   # exactly 1 unique value per vehicle → drop
near_unique     = []   # almost unique (≤2 values per vehicle) → suspicious
safe            = []   # varies within vehicles → safe to keep

for col in df.columns:
    if col == 'Vehicle_ID':
        continue

    # Number of unique values per vehicle
    unique_per_vehicle = df.groupby('Vehicle_ID')[col].nunique()

    max_unique  = unique_per_vehicle.max()
    mean_unique = unique_per_vehicle.mean()

    if max_unique == 1:
        # Constant within every vehicle — perfect fingerprint
        fingerprints.append({
            'column':            col,
            'dtype':             str(df[col].dtype),
            'unique_per_vehicle': 1,
            'global_unique':     df[col].nunique(),
        })
    elif mean_unique <= 2:
        # Low variance within vehicle — suspicious
        near_unique.append({
            'column':             col,
            'dtype':              str(df[col].dtype),
            'mean_unique_per_v':  round(mean_unique, 2),
            'max_unique_per_v':   max_unique,
            'global_unique':      df[col].nunique(),
        })
    else:
        safe.append({
            'column':            col,
            'dtype':             str(df[col].dtype),
            'mean_unique_per_v': round(mean_unique, 1),
            'global_unique':     df[col].nunique(),
        })

# =============================================================================
# PRINT RESULTS
# =============================================================================
print("=" * 65)
print(f"  🔴 VEHICLE FINGERPRINTS — drop these (1 unique value per vehicle)")
print("=" * 65)
if fingerprints:
    df_fp = pd.DataFrame(fingerprints)
    print(df_fp.to_string(index=False))
else:
    print("  None found.")

print()
print("=" * 65)
print(f"  🟡 SUSPICIOUS — low variance within vehicle (mean ≤ 2 unique)")
print("=" * 65)
if near_unique:
    df_nu = pd.DataFrame(near_unique)
    print(df_nu.to_string(index=False))
else:
    print("  None found.")

print()
print("=" * 65)
print(f"  🟢 SAFE — varies within vehicles")
print("=" * 65)
if safe:
    df_safe = pd.DataFrame(safe)
    print(df_safe.to_string(index=False))
else:
    print("  None found.")

# =============================================================================
# SUMMARY + SUGGESTED DROP_FEATURES
# =============================================================================
print()
print("=" * 65)
print("  SUGGESTED DROP_FEATURES LIST")
print("=" * 65)
drop_cols = [f['column'] for f in fingerprints]
print("DROP_FEATURES = [")
for col in drop_cols:
    print(f"    '{col}',")
print("]")
print()
print(f"  Total columns to drop:  {len(drop_cols)}")
print(f"  Total columns to keep:  {len(safe) + len(near_unique)}")
print()
print("  NOTE: also review the 🟡 suspicious columns above.")
print("  If any map 1:1 to vehicle identity, add them to DROP_FEATURES too.")