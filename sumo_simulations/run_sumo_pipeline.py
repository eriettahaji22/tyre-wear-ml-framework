"""
run_sumo_pipeline.py

Generate vehicle trajectories within the InTAS urban traffic
network using SUMO and TraCI.

The pipeline:

- Samples calibrated driver personalities
- Generates shared urban routes
- Simulates multiple vehicle types
- Segments trajectories into manoeuvre sectors
- Extracts geometric and kinematic features
- Exports physics-ready datasets for downstream modelling

Outputs are written as structured Excel files compatible
with the LEON-T friction-work pipeline.
"""

import os
import sys
import random
import warnings
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
import multiprocessing as mp
from functools import partial

warnings.filterwarnings("ignore", category=RuntimeWarning)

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
CONFIG_FILE = os.path.join(INTAS_DIR, "InTAS_buildings.sumocfg")
OUT_DIR = os.getenv("OUTPUT_DIR", "outputs")
os.makedirs(OUT_DIR, exist_ok=True)
CALIB_FILE = os.getenv(
    "CALIBRATION_FILE",
    "driver_parameter_distributions.csv"
)

# =========================================================
# 2. SIMULATION CONSTANTS
# =========================================================
STEP_LENGTH      = 0.1          # SUMO timestep (s)
MAX_STEPS        = 12000        # Maximum simulation steps per run (~20 min)
MIN_SPEED_MS     = 2.5          # Minimum speed to include in trajectory (m/s)
MIN_SEG_POINTS   = 5            # Minimum datapoints to form a valid segment
MIN_SEG_DIST_M   = 12.0         # Minimum segment distance (m)
MIN_ACCEL_EFF    = 0.1          # Minimum effective acceleration (m/s^2) for segment inclusion
CORNER_CURV_THRESH = 0.015      # Curvature threshold for corner classification (deg/m)
MAX_CORNER_ANGLE = 360.0        # Physical cap on swept corner angle (degrees)
SAVGOL_SPEED_WIN = 11           # Savitzky-Golay window for speed smoothing
SAVGOL_ANG_WIN   = 21           # Savitzky-Golay window for angle smoothing
SAVGOL_POLY      = 2            # Savitzky-Golay polynomial order

# =========================================================
# 3. VEHICLE LIBRARY
# =========================================================
# Each vehicle entry contains:
#   mass  : Kerb weight (kg)
#   sa    : Frontal surface area (m^2)
#   cd    : Aerodynamic drag coefficient (-)
#   td    : Turning diameter (m) — used to floor corner radius estimates
#   accel : 0-100 kph time (s) — proxy for max acceleration capability
#   class : Descriptive vehicle class
#   tyre_class  : EU tyre class (C1/C2/C3) for rolling resistance lookup
#   tyre_label  : EU fuel efficiency label (A-E) for rolling resistance lookup
#   wet_label   : EU wet grip label (A-F) for grip index lookup

VEHICLE_LIBRARY = {
    "Fiat_500e":    {
        "mass": 1365, "sa": 2.15, "cd": 0.320, "td": 9.7,
        "accel": 9.0,  "class": "Micro",
        "tyre_class": "C1", "tyre_label": "B", "wet_label": "A"
    },
    "VW_Golf_ICE":  {
        "mass": 1255, "sa": 2.21, "cd": 0.270, "td": 11.1,
        "accel": 8.5,  "class": "Hatchback",
        "tyre_class": "C1", "tyre_label": "C", "wet_label": "A"
    },
    "VW_ID3":       {
        "mass": 1812, "sa": 2.36, "cd": 0.267, "td": 10.3,
        "accel": 7.3,  "class": "Compact_EV",
        "tyre_class": "C1", "tyre_label": "A", "wet_label": "A"
    },
    "Kia_Niro_EV":  {
        "mass": 1739, "sa": 2.44, "cd": 0.290, "td": 10.6,
        "accel": 7.8,  "class": "Compact_SUV",
        "tyre_class": "C1", "tyre_label": "B", "wet_label": "A"
    },
    "Tesla_ModelY": {
        "mass": 2003, "sa": 2.54, "cd": 0.230, "td": 12.1,
        "accel": 5.0,  "class": "Premium_SUV",
        "tyre_class": "C1", "tyre_label": "A", "wet_label": "A"
    },
    "Audi_eTron":   {
        "mass": 2565, "sa": 2.65, "cd": 0.270, "td": 12.2,
        "accel": 5.7,  "class": "Luxury_SUV",
        "tyre_class": "C1", "tyre_label": "A", "wet_label": "A"
    },
    "BMW_iX":       {
        "mass": 2510, "sa": 2.82, "cd": 0.250, "td": 12.8,
        "accel": 4.6,  "class": "Luxury_SUV",
        "tyre_class": "C1", "tyre_label": "A", "wet_label": "A"
    },
    "MB_Sprinter":  {
        "mass": 2245, "sa": 4.65, "cd": 0.320, "td": 13.3,
        "accel": 14.5, "class": "Commercial",
        "tyre_class": "C2", "tyre_label": "C", "wet_label": "A"
    },
}

# =========================================================
# 4. DRIVER CALIBRATION
# =========================================================
CALIB_FILE = "/Users/eriettahaji/Desktop/Masters/inTAS/InTAS_Calibration/v2/driver_parameter_distributions.csv"
calib       = pd.read_csv(CALIB_FILE).set_index("parameter")
tau_stats   = calib.loc["tau_effective"]
speed_stats = calib.loc["speed_factor"]


def clip_normal(mean, std, lo, hi):
    """Sample from a normal distribution clipped to [lo, hi]."""
    return float(np.clip(np.random.normal(mean, std), lo, hi))


def sample_driver_population():
    """
    Sample a driver profile from calibrated behavioural
    parameter distributions.

    Returns
    -------
    tuple
        Time headway, driver imperfection, and
        speed-factor parameters.
    """
    tau          = clip_normal(tau_stats["mean"],   tau_stats["std"],   tau_stats["p5"],   tau_stats["p95"])
    sigma        = clip_normal(0.45, 0.2, 0.1, 0.9)
    speed_factor = clip_normal(speed_stats["mean"], speed_stats["std"],
                           speed_stats["p5"],
                           speed_stats["p95"])
    return tau, sigma, speed_factor


# =========================================================
# 5. ROUTE SELECTION
# =========================================================
def get_random_valid_route(min_edges=3, max_tries=15):
    """
    Find a valid route through the network between two random edges.
    
    Filters out internal junction edges (prefixed with ':') and 
    edges with no lanes. Retries up to max_tries times.
    """
    edges = [
        e for e in traci.edge.getIDList()
        if not e.startswith(":") and traci.edge.getLaneNumber(e) > 0
    ]
    for _ in range(max_tries):
        try:
            start, end = random.sample(edges, 2)
            route = traci.simulation.findRoute(start, end)
            if route.edges and len(route.edges) > min_edges:
                return route.edges
        except Exception:
            continue
    return None


# =========================================================
# 6. SIMULATION RUN
# =========================================================
def run_simulation(vehicle, veh_id, params, route_edges, port):
    """
    Run a single SUMO simulation for one vehicle with given driver parameters.

    Parameters
    ----------
    vehicle      : dict  — vehicle physics properties from VEHICLE_LIBRARY
    veh_id       : str   — SUMO vehicle identifier
    params       : tuple(tau, sigma, speed_factor) — driver personality
    route_edges  : tuple — shared route edges pre-generated once per batch,
                           ensuring all vehicles drive identical road geometry
                           so friction work differences reflect vehicle type only

    Returns
    -------
    pd.DataFrame with columns: dist, v, a, angle, slope
    Returns empty DataFrame if simulation fails or produces no valid data.
    """
    sumo_cmd = [
        "sumo", "-c", CONFIG_FILE,
        "--step-length", str(STEP_LENGTH),
        "--quit-on-end",
        "--no-warnings",
        "--collision.action", "warn",
        "--start"
    ]

    traci.start(sumo_cmd, port=port)
    tau, sigma, speed_factor = params

    try:
        traci.route.add("r_cont", route_edges)
        traci.vehicle.add(
            veh_id, "r_cont",
            depart="now", departLane="best", departSpeed="desired"
        )
        traci.vehicle.setMass(veh_id, vehicle["mass"])
        traci.vehicle.setTau(veh_id, tau)
        traci.vehicle.setImperfection(veh_id, sigma)
        traci.vehicle.setSpeedFactor(veh_id, speed_factor)

    except Exception as e:
        print(f"\n      ❌ TraCI init error: {e}")
        traci.close()
        return pd.DataFrame()

    data       = []
    step_count = 0

    try:
        while traci.simulation.getMinExpectedNumber() > 0 and step_count < MAX_STEPS:
            traci.simulationStep()
            step_count += 1

            if veh_id in traci.vehicle.getIDList():
                data.append({
                    "dist":  traci.vehicle.getDistance(veh_id),
                    "v":     traci.vehicle.getSpeed(veh_id),
                    "a":     traci.vehicle.getAcceleration(veh_id),
                    "angle": traci.vehicle.getAngle(veh_id),
                    "slope": traci.vehicle.getSlope(veh_id)
                })
            elif step_count > 150:
                break

    except Exception as e:
        print(f"\n      ⚠️  Simulation interrupted: {e}")
    finally:
        traci.close()

    return pd.DataFrame(data)


# =========================================================
# 7. GEOMETRY HELPERS
# =========================================================
def compute_corner_radius(dist_m, angle_swept_deg, min_radius_m):
    """
    Compute corner radius from arc length and swept angle.
    
    Uses the arc-length formula: r = arc / theta (theta in radians).
    Floored by the vehicle's minimum turning radius (td / 2) to prevent
    physically impossible estimates from noisy trajectory data.
    
    Parameters
    ----------
    dist_m        : float — arc length of the corner segment (m)
    angle_swept_deg : float — total angle swept through the corner (degrees)
    min_radius_m  : float — vehicle minimum turning radius = td / 2 (m)
    
    Returns
    -------
    float — corner radius in metres
    """
    angle_rad = abs(np.deg2rad(angle_swept_deg)) + 1e-6   # avoid div/0
    radius    = dist_m / angle_rad
    return max(round(radius, 2), min_radius_m)


def compute_normalised_accel_effort(c_accel_ms2, accel_0_100_s):
    """
    Compute normalised acceleration effort as fraction of vehicle capability.
    
    Converts 0-100 kph time to peak acceleration (m/s^2), then expresses
    the observed SUMO acceleration as a fraction of that peak.
    A value of 1.0 means the driver is accelerating at the vehicle's limit.
    
    Parameters
    ----------
    c_accel_ms2    : float — observed acceleration from trajectory (m/s^2)
    accel_0_100_s  : float — manufacturer 0-100 kph time (s)
    
    Returns
    -------
    float — normalised effort in [0, 1], clipped to prevent >1 from noise
    """
    peak_accel = (100 / 3.6) / accel_0_100_s   # 100 kph in m/s / time
    effort     = c_accel_ms2 / peak_accel
    return round(float(np.clip(effort, 0.0, 1.0)), 4)


# =========================================================
# 8. SEGMENTATION & EXPORT
# =========================================================
def segment_and_export(df, vehicle, vehicle_name, params, batch_id):
    """
    Segment a vehicle trajectory into maneuvers, compute physics parameters,
    and export to structured Excel for the R friction work pipeline.
    
    Segmentation logic:
      - Trajectory is split into corner and straight segments using 
        smoothed curvature (deg/m) with threshold CORNER_CURV_THRESH.
      - Segments shorter than MIN_SEG_DIST_M or with negligible speed 
        change are discarded.
      - Corner angle is the total heading change through the segment (capped
        at 360 degrees to prevent unwrapping artefacts).
      - Corner radius is derived from arc-length geometry and floored by
        the vehicle's minimum turning radius.
      - Normalised acceleration effort is computed from manufacturer 0-100
        kph time and included as an ML feature.
    
    Parameters
    ----------
    df           : pd.DataFrame — raw SUMO trajectory
    vehicle      : dict — vehicle properties from VEHICLE_LIBRARY
    vehicle_name : str  — key from VEHICLE_LIBRARY
    params       : tuple(tau, sigma, speed_factor)
    batch_id     : int  — batch identifier for filename
    """
    if df.empty or len(df) < 50:
        print("⚠️  Too few datapoints — skipping.")
        return

    # --- Deduplication & speed filter ---
    df = df.drop_duplicates("dist").reset_index(drop=True)
    df = df[df["v"] > MIN_SPEED_MS].reset_index(drop=True)
    if len(df) < 20:
        print("⚠️  Insufficient data after filtering — skipping.")
        return

    # --- Smooth speed and compute curvature from heading ---
    df["v"]     = savgol_filter(df["v"], SAVGOL_SPEED_WIN, SAVGOL_POLY)
    angles_rad  = np.unwrap(np.deg2rad(df["angle"].values))
    smooth_ang  = savgol_filter(np.rad2deg(angles_rad), SAVGOL_ANG_WIN, SAVGOL_POLY)
    curvature   = np.gradient(smooth_ang, df["dist"].values)
    is_corner   = np.abs(curvature) > CORNER_CURV_THRESH

    # --- Segment the trajectory ---
    segments = []
    i = 0
    while i < len(df):
        s, mode = i, is_corner[i]
        while i < len(df) and is_corner[i] == mode:
            i += 1
        seg_temp = df.iloc[s:i]
        if len(seg_temp) <= MIN_SEG_POINTS:
            continue
        dist_seg = seg_temp["dist"].iloc[-1] - seg_temp["dist"].iloc[0]
        v0, v1   = seg_temp["v"].iloc[0], seg_temp["v"].iloc[-1]
        dur      = len(seg_temp) * STEP_LENGTH
        a_eff    = abs((v1 - v0) / max(dur, 0.1))

        # Include segment if long enough AND either has speed change OR is a corner
        if dist_seg > MIN_SEG_DIST_M and (a_eff > MIN_ACCEL_EFF or mode):
            segments.append((s, i, mode))

    if not segments:
        print("⚠️  No valid segments found — skipping.")
        return

    # --- Build sector and maneuver records ---
    min_radius_m = vehicle["td"] / 2   # physical minimum turning radius

    sec_meta, man_data = [], []

    for idx, (s, e, mode) in enumerate(segments, 1):
        seg    = df.iloc[s:e]
        dist_m = seg["dist"].iloc[-1] - seg["dist"].iloc[0]
        v0, v1 = float(seg["v"].iloc[0]), float(seg["v"].iloc[-1])
        dur    = dist_m / max((v0 + v1) / 2, 0.5)
        acc    = (v1 - v0) / dur if dur > 0 else 0.0

        # --- Corner geometry using segment-local angles ---
        seg_angles    = smooth_ang[s:e]
        angle_swept   = min(abs(float(seg_angles[-1]) - float(seg_angles[0])), MAX_CORNER_ANGLE)

        if mode:
            corner_radius = compute_corner_radius(dist_m, angle_swept, min_radius_m)
            corner_angle  = round(angle_swept, 2)
        else:
            corner_radius = 0       # R handles r_corner==0 → zero centripetal force
            corner_angle  = 0

        # --- Normalised acceleration effort (fraction of vehicle capability) ---
        c_accel     = round(max(acc, 0.0), 4)
        c_decel     = round(abs(min(acc, 0.0)), 4)

        # Snap near-zero speed changes to constant speed to avoid
        # physics-breaking tiny acceleration values in R
        if c_accel < 0.05 and v1 > v0:
            v1 = v0
            c_accel = 0.0
        if c_decel < 0.05 and v0 > v1:
            v0 = v1
            c_decel = 0.0

        accel_effort = compute_normalised_accel_effort(c_accel, vehicle["accel"])

        # --- Sector data (geometric & road properties) ---
        sec_meta.append({
            "Track":                    "Ingolstadt",
            "Sector number":            idx,
            "Sector name":              f"S{idx}",
            "Distance (m)":             round(dist_m, 2),
            "Longitudinal slope (%)":   round(float(seg["slope"].mean()), 2),
            "Latitudinal slope (%)":    0,          # SUMO does not provide lateral slope
            "Corner radius (m)":        corner_radius,
            "Corner angle (degrees)":   corner_angle,
            "Underground":              "Dry asphalt"
        })

        # --- Maneuver data (kinematic & driver features) ---
        man_data.append({
            "Track":                            "Ingolstadt",
            "Test section":                     "City",
            "Sector number":                    idx,
            "Maneuver number":                  1,
            "Maneuver code":                    "Corner" if mode else "Straight",
            "Maneuver repeats":                 1,
            "Start speed (m/s)":                round(v0, 2),
            "End speed (m/s)":                  round(v1, 2),
            "Acceleration constant (m.s^-2)":   c_accel,
            "Deceleration constant (m.s^-2)":   c_decel,
            "v_wind":                           0,
            # Driver personality features (from calibrated Ingolstadt distributions)
            "Tau_Inferred":                     round(params[0], 4),
            "Sigma_Inferred":                   round(params[1], 4),
            "SpeedFactor_Inferred":             round(params[2], 4),
            # Physics-grounded ML feature: how hard is the driver pushing this vehicle
            "Accel_Effort_Normalised":          accel_effort
        })

    # --- Vehicle data ---
    vehicle_df = pd.DataFrame([{
        "Vehicle brand":            vehicle_name.split("_")[0],
        "Vehicle type":             vehicle_name,
        "Scenario":                 f"Tau_{round(params[0], 2)}_Sig_{round(params[1], 2)}",
        "Mass (kg)":                vehicle["mass"],
        "Surface_Area (m2)":        vehicle["sa"],
        "Aero_drag_coef (-)":       vehicle["cd"],
        "Accel_0_100kph":           vehicle["accel"],
        "Vehicle_class":            vehicle["class"],
        "Vehicle_turning_diameter": vehicle["td"],
        "Min_turning_radius (m)":   vehicle["td"] / 2      # explicit for R pipeline
    }])

    # --- Tyre data ---
    tyre_df = pd.DataFrame([{
        "Tyre_brand":           "Generic_Eco" if vehicle["tyre_class"] == "C1" else "Generic_Van",
        "Tyre_name":            "Standard_Test",
        "Tyre_id":              "T01",
        "Fuel efficiency class": vehicle["tyre_label"],
        "Wet grip class":        vehicle["wet_label"],
        "Vehicle_class":         vehicle["tyre_class"]
    }])

    # --- Test metadata ---
    test_df = pd.DataFrame([{
        "Section name":         "Ingolstadt_Full",
        "Test section":         "City",
        "AbrasionTest":         "Urban",
        "Track":                "Ingolstadt",
        "Number of laps":       1,
        "Total distance (km)":  round(float(df["dist"].max()) / 1000, 3)
    }])

    # --- Physical constants ---
    # All constants used by the R base functions are defined here centrally.
    # Wet-surface slip constants retained for future wet-road scenario extension.
    constants_df = pd.DataFrame([
        {"Name": "grav_constant",               "value": 9.81},
        {"Name": "rho_air",                     "value": 1.205},
        {"Name": "min_rotating_fraction",       "value": 0.13},
        {"Name": "max_rotating_fraction",       "value": 0.15},
        {"Name": "mu_max_ref_tyre_wet",         "value": 0.85},
        {"Name": "c_brake_ref_tyre_wet",        "value": 0.68},
        {"Name": "x_correct_mu_max_wet2dry_min","value": 1.07},
        {"Name": "x_correct_mu_max_wet2dry_max","value": 1.47},
        {"Name": "optimal_slip_dry_min",        "value": 0.15},
        {"Name": "optimal_slip_dry_max",        "value": 0.20},
        {"Name": "optimal_slip_wet_min",        "value": 0.08},
        {"Name": "optimal_slip_wet_max",        "value": 0.12}
    ])

    # --- Export to Excel ---
    fname = f"Batch_{batch_id:03d}_{vehicle_name}.xlsx"
    fpath = os.path.join(OUT_DIR, fname)

    with pd.ExcelWriter(fpath, engine="xlsxwriter") as w:
        pd.DataFrame(sec_meta).to_excel(w, "Sector data",   index=False)
        pd.DataFrame(man_data).to_excel(w, "Maneuver data", index=False)
        vehicle_df.to_excel(            w, "Vehicle data",  index=False)
        tyre_df.to_excel(               w, "Tyre_data",     index=False)
        test_df.to_excel(               w, "Test data",      index=False)
        constants_df.to_excel(          w, "Constants",      index=False)

    n_corners   = sum(1 for _, _, m in segments if m)
    n_straights = sum(1 for _, _, m in segments if not m)
    print(f"✅ {fname} | {len(segments)} segments ({n_corners} corners, {n_straights} straights)")

def simulate_vehicle(args):
    """
    Execute a simulation for a single vehicle.

    Each worker launches an independent SUMO instance
    on a dedicated TraCI port, runs the simulation,
    segments the resulting trajectory, and exports
    the processed dataset.

    Parameters
    ----------
    args : tuple
        Vehicle configuration and simulation settings.

    Returns
    -------
    tuple
        Vehicle name and success flag.
    """
    vehicle_name, vehicle, params, route_edges, batch_id, port = args

    print(f"  🚗 [{port}] Starting {vehicle_name}", flush=True)

    try:
        df_sim = run_simulation(vehicle, "veh0", params, route_edges, port)
        if not df_sim.empty:
            segment_and_export(df_sim, vehicle, vehicle_name, params, batch_id)
            print(f"  ✅ [{port}] Done: {vehicle_name}", flush=True)
            return vehicle_name, True
        else:
            print(f"  ⚠️  [{port}] No data: {vehicle_name}", flush=True)
            return vehicle_name, False
    except Exception as e:
        print(f"  ❌ [{port}] Error {vehicle_name}: {e}", flush=True)
        try:
            traci.close()
        except Exception:
            pass
        return vehicle_name, False

# =========================================================
# 9. MAIN
# =========================================================
if __name__ == "__main__":

    NUM_BATCHES = 130
    base = 71
    BASE_PORT   = 8870   # starting port — workers use 8870, 8871, ..., 8877
    N_WORKERS   = 4      # use 4 performance cores; leave 4 efficiency cores free

    print("=" * 65)
    print("  SUMO TYRE ABRASION SIMULATION — INGOLSTADT (InTAS)")
    print(f"  Output   : {OUT_DIR}")
    print(f"  Vehicles : {len(VEHICLE_LIBRARY)} | Batches: {NUM_BATCHES}")
    print(f"  Workers  : {N_WORKERS} parallel SUMO instances per batch")
    print("=" * 65)

    total_exported = 0
    total_skipped  = 0

    for batch_id in range(base, base + NUM_BATCHES):

        tau_val, sigma_val, speed_val = sample_driver_population()
        current_params = (tau_val, sigma_val, speed_val)

        print(f"\n{'─' * 65}")
        print(f"  BATCH {batch_id:03d} | "
              f"τ={tau_val:.3f}  σ={sigma_val:.3f}  v_factor={speed_val:.3f}")
        print(f"{'─' * 65}")

        # --- Generate shared route ---
        sumo_cmd = [
            "sumo", "-c", CONFIG_FILE,
            "--step-length", str(STEP_LENGTH),
            "--quit-on-end", "--no-warnings", "--start"
        ]
        traci.start(sumo_cmd, port=BASE_PORT - 1)
        batch_route = get_random_valid_route()
        traci.close()

        if not batch_route:
            print(f"  ⚠️  No valid route found — skipping batch.")
            total_skipped += len(VEHICLE_LIBRARY)
            continue

        print(f"  Shared route: {len(batch_route)} edges")

        # --- Build args for each vehicle with unique port ---
        vehicle_args = [
            (veh_name, veh, current_params, batch_route,
             batch_id, BASE_PORT + i)
            for i, (veh_name, veh) in enumerate(VEHICLE_LIBRARY.items())
        ]

        # --- Run vehicles in parallel ---
        with mp.Pool(processes=N_WORKERS) as pool:
            results = pool.map(simulate_vehicle, vehicle_args)

        for veh_name, success in results:
            if success:
                total_exported += 1
            else:
                total_skipped += 1

    print(f"\n{'=' * 65}")
    print(f"  ✅ SIMULATION COMPLETE")
    print(f"  Exported : {total_exported} files")
    print(f"  Skipped  : {total_skipped} files")
    print(f"{'=' * 65}")