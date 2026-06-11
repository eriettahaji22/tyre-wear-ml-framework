"""
tyre_reward_function.py

Reward functions for reinforcement-learning traffic signal control.

Includes:
- Tyre particulate emission reward
- Acceleration penalty reward
- Deceleration penalty reward
- Stop-rate penalty reward

The tyre-emission reward estimates friction-work generation using
a trained CatBoost model and vehicle trajectory history.
"""

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
import os

# =========================================================
# CONFIGURATION
# =========================================================
DEBUG = True
DEBUG_EVERY = 200      # print every N timesteps
DEBUG_VEHICLES = 2

# =========================================================
# MODEL SETTINGS
# =========================================================
MODEL_PATH = os.getenv(
    "CATBOOST_MODEL_PATH",
    "models/catboost_final_model.cbm"
)

FEATURE_COLUMNS = [
    "Maneuver_Label",
    "Sector_Class",
    "Curvature",
    "Start speed (m/s)",
    "End speed (m/s)",
    "Acceleration constant (m.s^-2)",
    "Deceleration constant (m.s^-2)",
    "Distance (m)",
    "Corner radius (m)",
    "Corner angle (degrees)",
    "delta_v_ms",
    "Mass (kg)",
    "Aero_drag_coef (-)",
]

# =========================================================
# VEHICLE PARAMETERS
# =========================================================
VEHICLE_PARAMS = {
    "passenger": {"Mass (kg)": 1800, "Aero_drag_coef (-)": 0.27},
    "bus":       {"Mass (kg)": 2500, "Aero_drag_coef (-)": 0.35},
    "truck":     {"Mass (kg)": 3000, "Aero_drag_coef (-)": 0.40},
}
DEFAULT_VEHICLE = "passenger"

# =========================================================
# CONFIG
# =========================================================
MAX_HISTORY = 15
MIN_HISTORY = 5

MIN_MEAN_SPEED = 1.0   
MIN_DISTANCE = 0.5
MAX_DELTA_V = 8.0

IDLE_SPEED_THRESHOLD = 0.5
IDLE_PENALTY = 0.05

REWARD_SCALE = 5.0    
DT = 0.1

# =========================================================
# LOAD MODEL
# =========================================================
_model = CatBoostRegressor()
_model.load_model(MODEL_PATH)

# =========================================================
# STATE
# =========================================================
_state = {}

def _get_state(ts):
    """
    Retrieve or initialise reward-tracking state for a traffic signal.

    The state stores per-vehicle trajectory histories and a
    timestep counter used for reward computation and debugging.

    Parameters
    ----------
    ts
        SUMO-RL traffic signal object.

    Returns
    -------
    dict
        State dictionary associated with the traffic signal.
    """
    key = id(ts)
    if key not in _state:
        _state[key] = {"history": {}, "step": 0}
    return _state[key]

# =========================================================
# FEATURE BUILDER
# =========================================================
def _build_features(ts, vid, history):
    """
    Construct model input features from recent vehicle behaviour.

    Vehicle trajectories are accumulated over a rolling history
    window and converted into the feature representation expected
    by the trained CatBoost friction-work model.

    Parameters
    ----------
    ts
        SUMO-RL traffic signal object.

    vid : str
        SUMO vehicle identifier.

    history : dict
        Dictionary storing per-vehicle trajectory histories.

    Returns
    -------
    dict or None
        Feature dictionary compatible with FEATURE_COLUMNS,
        or None if insufficient history is available or the
        vehicle does not satisfy filtering criteria.
    """
    sumo = ts.sumo

    try:
        v = sumo.vehicle.getSpeed(vid)
        a = sumo.vehicle.getAcceleration(vid)
        angle = sumo.vehicle.getAngle(vid)
        dist = sumo.vehicle.getDistance(vid)

        vtype = sumo.vehicle.getTypeID(vid)
        params = VEHICLE_PARAMS.get(vtype, VEHICLE_PARAMS[DEFAULT_VEHICLE])
    except:
        return None

    hist = history.setdefault(vid, [])
    hist.append((v, a, angle, dist))

    if len(hist) > MAX_HISTORY:
        hist.pop(0)

    if len(hist) < MIN_HISTORY:
        return None

    speeds = np.array([h[0] for h in hist])
    angles = np.unwrap(np.deg2rad([h[2] for h in hist]))
    dists  = np.array([h[3] for h in hist])

    # --- relaxed filters ---
    if np.mean(speeds) < MIN_MEAN_SPEED:
        return None

    dist_m = float(dists[-1] - dists[0])
    if dist_m < MIN_DISTANCE:
        return None

    v0, v1 = speeds[0], speeds[-1]
    delta_v = v1 - v0

    if abs(delta_v) > MAX_DELTA_V:
        return None

    dt = len(hist) * DT
    acc = delta_v / max(dt, 1e-3)

    angle_change = np.rad2deg(angles[-1] - angles[0])
    curvature = abs(angle_change) / max(dist_m, 1e-6)

    if curvature > 0.015:
        maneuver = "Corner"
        sector = "Sharp Corner" if curvature > 0.03 else "Wide Curve"
        radius = max(dist_m / (np.deg2rad(abs(angle_change)) + 1e-6), 1.0)
        angle_swept = abs(angle_change)
    else:
        maneuver = "Straight"
        sector = "Straightaway"
        radius = 0.0
        angle_swept = 0.0

    return {
        "Maneuver_Label": maneuver,
        "Sector_Class": sector,
        "Curvature": float(curvature),
        "Start speed (m/s)": float(v0),
        "End speed (m/s)": float(v1),
        "Acceleration constant (m.s^-2)": float(max(acc, 0.0)),
        "Deceleration constant (m.s^-2)": float(abs(min(acc, 0.0))),
        "Distance (m)": float(dist_m),
        "Corner radius (m)": float(radius),
        "Corner angle (degrees)": float(angle_swept),
        "delta_v_ms": float(delta_v),
        "Mass (kg)": float(params["Mass (kg)"]),
        "Aero_drag_coef (-)": float(params["Aero_drag_coef (-)"]),
    }

# =========================================================
# REWARD
# =========================================================
def tyre_pm_reward(ts):
    """
    Estimate tyre particulate generation from active vehicles
    and return a reward suitable for RL optimisation.

    Parameters
    ----------
    ts
        SUMO-RL traffic signal environment.

    Returns
    -------
    float
        Reward value in the range [-1, 0].
    """
    sumo = ts.sumo
    state = _get_state(ts)
    history = state["history"]
    state["step"] += 1

    vids = list(set(
        vid
        for lane in ts.lanes
        for vid in sumo.lane.getLastStepVehicleIDs(lane)
    ))

    rows = []
    valid_vids = []
    idle_count = 0

    for vid in vids:
        try:
            v = sumo.vehicle.getSpeed(vid)
            if v < IDLE_SPEED_THRESHOLD:
                idle_count += 1

            feat = _build_features(ts, vid, history)
            if feat:
                rows.append(feat)
                valid_vids.append(vid)
        except:
            continue

    if not rows:
        return 0.0

    df = pd.DataFrame(rows)[FEATURE_COLUMNS]
    fw_preds = _model.predict(df)

    fw_total = 0.0

    for i, vid in enumerate(valid_vids):
        hist = history[vid]
        if len(hist) < 2:
            continue

        prev_d = hist[-2][3]
        curr_d = hist[-1][3]

        ds = max(curr_d - prev_d, 0.0)
        if ds < 1e-4:
            continue

        L = max(df.iloc[i]["Distance (m)"], 1e-3)

        fw_raw = max(fw_preds[i], 0.0) 
        fw_scaled = fw_raw * (ds / L)

        fw_total += fw_scaled

        if DEBUG and state["step"] % DEBUG_EVERY == 0 and i < DEBUG_VEHICLES:
            print("\n[DEBUG VEHICLE]")
            print(f"fw_raw={fw_raw:.3f}, ds={ds:.3f}, L={L:.2f}")
            print(f"scaled={fw_scaled:.3f}")

    # =========================
    # NORMALISATION 
    # =========================
    num_total = max(len(vids), 1)

    fw_avg = fw_total 
    idle_ratio = idle_count / num_total
    idle_penalty = idle_ratio * IDLE_PENALTY

    total_cost = fw_avg + idle_penalty
    ts.last_fw = total_cost

    if DEBUG and state["step"] % DEBUG_EVERY == 0:
        print("\n========== REWARD DEBUG ==========")
        print(f"total={len(vids)}, valid={len(valid_vids)}, idle={idle_count}")
        print(f"fw_total={fw_total:.3f}")
        print(f"fw_avg={fw_avg:.3f}")
        print(f"idle_penalty={idle_penalty:.3f}")
        print(f"total_cost={total_cost:.3f}")
        print("=================================\n")

    return -np.tanh(total_cost / REWARD_SCALE)

def accel_reward(ts):
    """
    Penalise high vehicle accelerations.

    The reward is defined as the negative mean absolute
    acceleration across all vehicles currently present
    in the controlled lanes.

    Parameters
    ----------
    ts
        SUMO-RL traffic signal object.

    Returns
    -------
    float
        Negative mean absolute acceleration. Returns 0.0
        when no vehicle data are available.
    """
    sumo = ts.sumo
    accels = []

    for lane in ts.lanes:
        for vid in sumo.lane.getLastStepVehicleIDs(lane):
            try:
                a = sumo.vehicle.getAcceleration(vid)
                accels.append(abs(a))
            except:
                pass

    if not accels:
        return 0.0

    return -np.mean(accels)

def stop_reward(ts):
    """
    Penalise stopped vehicles.

    The reward is defined as the negative proportion of
    vehicles travelling below a near-zero speed threshold
    within the controlled lanes.

    Parameters
    ----------
    ts
        SUMO-RL traffic signal object.

    Returns
    -------
    float
        Negative stop ratio. Returns 0.0 when no vehicles
        are present.
    """
    sumo = ts.sumo
    stopped = 0
    total = 0

    for lane in ts.lanes:
        for vid in sumo.lane.getLastStepVehicleIDs(lane):
            total += 1
            try:
                if sumo.vehicle.getSpeed(vid) < 0.1:
                    stopped += 1
            except:
                pass

    if total == 0:
        return 0.0

    return -(stopped / total)

def decel_reward(ts):
    """
    Penalise vehicle deceleration events.

    The reward is defined as the negative mean magnitude
    of all negative accelerations observed across vehicles
    in the controlled lanes.

    Parameters
    ----------
    ts
        SUMO-RL traffic signal object.

    Returns
    -------
    float
        Negative mean deceleration magnitude. Returns 0.0
        when no deceleration events are observed.
    """
    sumo = ts.sumo
    decels = []

    for lane in ts.lanes:
        for vid in sumo.lane.getLastStepVehicleIDs(lane):
            try:
                a = sumo.vehicle.getAcceleration(vid)
                if a < 0:
                    decels.append(abs(a))
            except:
                pass

    if not decels:
        return 0.0

    return -np.mean(decels)