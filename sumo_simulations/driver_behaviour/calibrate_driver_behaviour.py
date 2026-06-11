"""
calibrate_driver_behaviour.py

Calibrate driver-behaviour parameter distributions from
background traffic within the InTAS Ingolstadt scenario.

Estimated parameters:

- tau_effective : effective time headway
- sigma         : acceleration variability proxy
- speed_factor  : speed-limit adherence ratio

The resulting distributions can be used to sample realistic
driver personalities in downstream SUMO simulations.
"""

import os
import sys
import numpy as np
import pandas as pd
from tqdm import trange
import warnings

warnings.filterwarnings("ignore")

# =========================================================
# 1. SUMO SETUP
# =========================================================
SUMO_HOME = os.environ.get("SUMO_HOME")
if not SUMO_HOME:
    raise EnvironmentError("SUMO_HOME environment variable is not set.")
os.environ["SUMO_HOME"] = SUMO_HOME
sys.path.append(os.path.join(SUMO_HOME, "tools"))
import traci

INTAS_DIR = os.getenv("INTAS_DIR", "scenario")
OUT_DIR = os.getenv("OUTPUT_DIR", "outputs")

CONFIG_FILE = os.path.join(INTAS_DIR, "InTAS_buildings.sumocfg")
os.makedirs(OUT_DIR, exist_ok=True)

# =========================================================
# 2. CALIBRATION CONSTANTS
# =========================================================
N_RUNS          = 2        # Number of independent simulation runs
MAX_STEPS       = 8000      # Steps per run (~13 min of simulated time at 0.1s)
MIN_SPEED_MS    = 2.5       # Minimum speed to record speed ratio (excludes stopped vehicles)
MIN_TAU_SPEED   = 5.0       # Minimum speed to record tau (following behaviour only)
TAU_MIN         = 0.3       # Physical minimum realistic headway (s)
TAU_MAX         = 5.0       # Physical maximum realistic headway (s)
MAX_ACCEL_ABS   = 4.0       # Clip extreme acceleration noise (m/s^2)
CONST_SPEED_TOL = 0.3       # Max speed change (m/s) to count as "constant speed" for ratio

SUMO_CMD = [
    "sumo",
    "-c", CONFIG_FILE,
    "--step-length", "0.1",
    "--quit-on-end",
    "--no-warnings",
    "--no-step-log"
]

# =========================================================
# 3. EDGE SPEED LIMIT CACHE
# =========================================================
def build_lane_speed_cache():
    """
    Build a lookup table of lane speed limits.

    The cache avoids repeated TraCI calls during simulation
    and improves calibration performance.

    Returns
    -------
    dict
        Mapping from lane identifier to speed limit in m/s.
    """
    cache = {}
    for edge_id in traci.edge.getIDList():
        if edge_id.startswith(":"):
            continue
        n_lanes = traci.edge.getLaneNumber(edge_id)
        for i in range(n_lanes):
            lane_id = f"{edge_id}_{i}"
            try:
                spd = traci.lane.getMaxSpeed(lane_id)
                if spd > 0:
                    cache[lane_id] = spd
            except traci.TraCIException:
                continue
    return cache


# =========================================================
# 4. PER-VEHICLE OBSERVATION
# =========================================================
def observe_vehicle(veh_id, lane_cache, prev_speeds,
                    tau_samples, sigma_samples, speed_ratio_samples):
    """
    Observe a single background vehicle for one timestep and record
    behavioural parameters if conditions are met.

    Parameters
    ----------
    veh_id             : str   — SUMO vehicle ID
    lane_cache         : dict  — pre-cached lane speed limits
    prev_speeds        : dict  — {veh_id: speed from previous step}
    tau_samples        : list  — accumulator for tau observations
    sigma_samples      : list  — accumulator for sigma (accel variability) observations
    speed_ratio_samples: list  — accumulator for speed factor observations
    """
    try:
        v        = traci.vehicle.getSpeed(veh_id)
        a        = traci.vehicle.getAcceleration(veh_id)
        edge_id  = traci.vehicle.getRoadID(veh_id)
        lane_idx = traci.vehicle.getLaneIndex(veh_id)
    except traci.TraCIException:
        return

    # Skip vehicles on internal junction edges
    if not edge_id or edge_id.startswith(":"):
        return

    lane_id = f"{edge_id}_{lane_idx}"

    # --- 1. Tau (time headway) ---
    # Only record in following situations at meaningful speed
    if v > MIN_TAU_SPEED:
        try:
            leader = traci.vehicle.getLeader(veh_id)
            if leader is not None:
                gap = leader[1]
                tau_eff = gap / v
                if TAU_MIN < tau_eff < TAU_MAX:
                    tau_samples.append(tau_eff)
        except traci.TraCIException:
            pass

    # --- 2. Sigma (acceleration variability proxy) ---
    # Record normalised acceleration when not at extremes (avoids braking events)
    if abs(a) < MAX_ACCEL_ABS:
        sigma_samples.append(a)

    # --- 3. Speed factor (moving vehicles at roughly constant speed only) ---
    # Constant speed check: compare to previous step to exclude braking/accelerating
    if v > MIN_SPEED_MS and lane_id in lane_cache:
        speed_limit = lane_cache[lane_id]
        prev_v      = prev_speeds.get(veh_id, None)
        if prev_v is not None and abs(v - prev_v) < CONST_SPEED_TOL:
            speed_ratio_samples.append(v / speed_limit)

    # Update previous speed
    prev_speeds[veh_id] = v


# =========================================================
# 5. MAIN CALIBRATION LOOP
# =========================================================
def run_calibration(n_runs=N_RUNS, max_steps=MAX_STEPS):
    """
    Run N independent SUMO simulations and observe all background vehicles
    to build empirical distributions of driver behaviour parameters.

    The InTAS background fleet (InTAS_001.rou.xml ... InTAS_022.rou.xml)
    was calibrated to real Ingolstadt traffic counts, making these observations
    empirically grounded rather than synthetic.

    Returns
    -------
    tau_samples         : np.array of time headway observations (s)
    sigma_samples       : np.array of acceleration variability observations (m/s^2)
    speed_ratio_samples : np.array of speed/speed_limit ratios (-)
    """
    tau_samples          = []
    sigma_samples        = []
    speed_ratio_samples  = []

    print(f"\n🚦 Observing InTAS background traffic fleet")
    print(f"   Runs: {n_runs} | Max steps/run: {max_steps}")
    print(f"   Approach: fleet-wide observation (not single synthetic vehicle)\n")

    for run in trange(n_runs, desc="Calibration runs"):
        try:
            traci.start(SUMO_CMD)
        except Exception as e:
            print(f"\n❌ SUMO failed to start on run {run}: {e}")
            continue

        try:
            # Build speed limit cache once per run after network loads
            lane_cache  = build_lane_speed_cache()
            prev_speeds = {}   # {veh_id: speed_last_step}

            for step in range(max_steps):
                traci.simulationStep()

                # Observe ALL active background vehicles this step
                active_vehicles = traci.vehicle.getIDList()

                for veh_id in active_vehicles:
                    observe_vehicle(
                        veh_id, lane_cache, prev_speeds,
                        tau_samples, sigma_samples, speed_ratio_samples
                    )

                # Remove departed vehicles from prev_speeds to save memory
                departed = set(prev_speeds.keys()) - set(active_vehicles)
                for veh_id in departed:
                    del prev_speeds[veh_id]

        except traci.TraCIException as e:
            print(f"\n⚠️  TraCI error on run {run}: {e}")
        except Exception as e:
            print(f"\n⚠️  Unexpected error on run {run}: {e}")
        finally:
            try:
                traci.close()
            except Exception:
                pass

        # Progress update
        tqdm_desc = (
            f"  τ n={len(tau_samples):,} | "
            f"σ n={len(sigma_samples):,} | "
            f"v_f n={len(speed_ratio_samples):,}"
        )
        trange(0, desc=tqdm_desc)   # just for display — doesn't iterate

    return (
        np.array(tau_samples),
        np.array(sigma_samples),
        np.array(speed_ratio_samples)
    )


# =========================================================
# 6. DISTRIBUTION SUMMARY
# =========================================================
def summarise_distribution(data, name):
    """
    Compute descriptive statistics for a parameter distribution.

    Parameters
    ----------
    data : array-like
        Observed parameter samples.

    name : str
        Parameter name.

    Returns
    -------
    dict
        Summary statistics including mean, standard deviation,
        median, selected percentiles, and sample count.
    """
    if len(data) == 0:
        print(f"⚠️  WARNING: No samples collected for {name}")
        return {
            "parameter": name, "mean": np.nan, "std": np.nan,
            "p5": np.nan, "p95": np.nan, "n_samples": 0
        }
    return {
        "parameter": name,
        "mean":      float(np.mean(data)),
        "std":       float(np.std(data)),
        "p5":        float(np.percentile(data, 5)),
        "p95":       float(np.percentile(data, 95)),
        "median":    float(np.median(data)),
        "n_samples": int(len(data))
    }


# =========================================================
# 7. MAIN
# =========================================================
if __name__ == "__main__":

    tau, sigma, speed_ratio = run_calibration()

    print("\n📊 CALIBRATION RESULTS")
    print("=" * 60)

    summary = [
        summarise_distribution(tau,         "tau_effective"),
        summarise_distribution(sigma,        "acceleration_variability"),
        summarise_distribution(speed_ratio,  "speed_factor")
    ]

    df = pd.DataFrame(summary)
    print(df.to_string(index=False))

    # Validate speed_factor p5 — must be > 0 to prevent simulation failures
    sf_row = df[df["parameter"] == "speed_factor"]
    if not sf_row.empty and sf_row["p5"].values[0] < 0.3:
        print(f"\n⚠️  speed_factor p5 = {sf_row['p5'].values[0]:.3f} — still low.")
        print(f"   This may cause route failures. Consider flooring at 0.5 in simulation script.")
    else:
        print(f"\n✅ speed_factor p5 looks healthy — no floor needed.")

    out_file = os.path.join(OUT_DIR, "driver_parameter_distributions.csv")
    df.to_csv(out_file, index=False)
    print(f"\n✅ Saved to: {out_file}")
    print("\n🏁 CALIBRATION COMPLETE")