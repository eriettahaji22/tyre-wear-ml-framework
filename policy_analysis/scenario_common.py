"""
scenario_common.py

Shared utilities, configuration, and simulation logic used by
all scenario-generation experiments.

Provides:

- Vehicle library definitions
- Fleet grouping utilities
- Driver parameter sampling
- Route generation
- SUMO simulation execution
- Trajectory segmentation
- Excel export utilities

Used by:
- speed_cap_scenarios.py
- fleet_composition_scenarios.py
- heavy_vehicle_share_scenarios.py
"""

import os
import sys
import random
import warnings
import numpy as np
import pandas as pd
from collections import Counter
from scipy.signal import savgol_filter

warnings.filterwarnings("ignore", category=RuntimeWarning)

# =========================================================
# SUMO / PATHS
# =========================================================
SUMO_HOME = "/Library/Frameworks/EclipseSUMO.framework/Versions/1.24.0/EclipseSUMO"
os.environ["SUMO_HOME"] = SUMO_HOME
sys.path.append(os.path.join(SUMO_HOME, "tools"))
import traci  

INTAS_DIR   = "/Users/eriettahaji/Desktop/Masters/inTAS/InTAS-master/scenario/"
CONFIG_FILE = os.path.join(INTAS_DIR, "InTAS_buildings.sumocfg")

SCENARIO_ROOT = "/Users/eriettahaji/Desktop/Masters/Data Generation/scenario_results"
os.makedirs(SCENARIO_ROOT, exist_ok=True)

CALIB_FILE = "/Users/eriettahaji/Desktop/Masters/Data Generation/InTAS_Calibration/driver_parameter_distributions.csv"

# =========================================================
# SIMULATION CONSTANTS  
# =========================================================
STEP_LENGTH         = 0.1
MAX_STEPS           = 12000
MIN_SPEED_MS        = 2.5
MIN_SEG_POINTS      = 5
MIN_SEG_DIST_M      = 12.0
MIN_ACCEL_EFF       = 0.1
CORNER_CURV_THRESH  = 0.015
MAX_CORNER_ANGLE    = 360.0
SAVGOL_SPEED_WIN    = 11
SAVGOL_ANG_WIN      = 21
SAVGOL_POLY         = 2

# =========================================================
# VEHICLE LIBRARY
# =========================================================
VEHICLE_LIBRARY = {
    "Fiat_500e":    {"mass": 1365, "sa": 2.15, "cd": 0.320, "td":  9.7,
                     "accel":  9.0, "class": "Micro",
                     "tyre_class": "C1", "tyre_label": "B", "wet_label": "A",
                     "body": "sedan"},
    "VW_Golf_ICE":  {"mass": 1255, "sa": 2.21, "cd": 0.270, "td": 11.1,
                     "accel":  8.5, "class": "Hatchback",
                     "tyre_class": "C1", "tyre_label": "C", "wet_label": "A",
                     "body": "sedan"},
    "VW_ID3":       {"mass": 1812, "sa": 2.36, "cd": 0.267, "td": 10.3,
                     "accel":  7.3, "class": "Compact_EV",
                     "tyre_class": "C1", "tyre_label": "A", "wet_label": "A",
                     "body": "sedan"},
    "Kia_Niro_EV":  {"mass": 1739, "sa": 2.44, "cd": 0.290, "td": 10.6,
                     "accel":  7.8, "class": "Compact_SUV",
                     "tyre_class": "C1", "tyre_label": "B", "wet_label": "A",
                     "body": "suv"},
    "Tesla_ModelY": {"mass": 2003, "sa": 2.54, "cd": 0.230, "td": 12.1,
                     "accel":  5.0, "class": "Premium_SUV",
                     "tyre_class": "C1", "tyre_label": "A", "wet_label": "A",
                     "body": "suv"},
    "Audi_eTron":   {"mass": 2565, "sa": 2.65, "cd": 0.270, "td": 12.2,
                     "accel":  5.7, "class": "Luxury_SUV",
                     "tyre_class": "C1", "tyre_label": "A", "wet_label": "A",
                     "body": "suv"},
    "BMW_iX":       {"mass": 2510, "sa": 2.82, "cd": 0.250, "td": 12.8,
                     "accel":  4.6, "class": "Luxury_SUV",
                     "tyre_class": "C1", "tyre_label": "A", "wet_label": "A",
                     "body": "suv"},
    "MB_Sprinter":  {"mass": 2245, "sa": 4.65, "cd": 0.320, "td": 13.3,
                     "accel": 14.5, "class": "Commercial",
                     "tyre_class": "C2", "tyre_label": "C", "wet_label": "A",
                     "body": "van"},
}

# ----- Body-type groupings -----
SEDAN_VEHICLES = [k for k, v in VEHICLE_LIBRARY.items() if v["body"] == "sedan"]
SUV_VEHICLES   = [k for k, v in VEHICLE_LIBRARY.items() if v["body"] == "suv"]
VAN_VEHICLES   = [k for k, v in VEHICLE_LIBRARY.items() if v["body"] == "van"]

# ----- Mass-threshold groupings -----
MASS_THRESHOLD_KG = 1700
LIGHT_VEHICLES = sorted(
    [k for k, v in VEHICLE_LIBRARY.items() if v["mass"] < MASS_THRESHOLD_KG],
    key=lambda k: VEHICLE_LIBRARY[k]["mass"],
)
HEAVY_VEHICLES = sorted(
    [k for k, v in VEHICLE_LIBRARY.items() if v["mass"] >= MASS_THRESHOLD_KG],
    key=lambda k: VEHICLE_LIBRARY[k]["mass"],
)


def _print_pools():
    """
    Display the vehicle pools used for scenario generation.

    Prints body-type and mass-based vehicle groupings to aid
    verification of scenario configuration before simulation.
    """
    print("\n  Vehicle pools (this run):")
    print(f"    SEDAN   : {SEDAN_VEHICLES}")
    print(f"    SUV     : {SUV_VEHICLES}")
    print(f"    VAN     : {VAN_VEHICLES}")
    print(f"    LIGHT  (<{MASS_THRESHOLD_KG}kg): {LIGHT_VEHICLES}")
    print(f"    HEAVY  (>={MASS_THRESHOLD_KG}kg): {HEAVY_VEHICLES}")


# =========================================================
# DRIVER CALIBRATION
# =========================================================
_calib       = pd.read_csv(CALIB_FILE).set_index("parameter")
_tau_stats   = _calib.loc["tau_effective"]
_speed_stats = _calib.loc["speed_factor"]


def clip_normal(mean, std, lo, hi):
    """
    Sample a value from a clipped normal distribution.

    Parameters
    ----------
    mean : float
        Distribution mean.

    std : float
        Distribution standard deviation.

    lo : float
        Lower bound.

    hi : float
        Upper bound.

    Returns
    -------
    float
        Random sample constrained to the specified bounds.
    """
    return float(np.clip(np.random.normal(mean, std), lo, hi))


# Hard floors to prevent SUMO insertion failures:
# - speed_factor < ~0.5 means the vehicle wants to crawl, and SUMO
#   may reject it as having "no valid route".
# - tau < 0.5 produces collisions and is physically unrealistic.
# These floors are tighter than the CSV's p5 / p95 bounds.
MIN_SPEED_FACTOR = 0.5
MIN_TAU          = 0.5


def sample_driver_population():
    """
    Sample (tau, sigma, speed_factor) for one driver from the calibration.
    Each parameter is drawn from a clipped normal whose mean/std/p5/p95
    come from the CSV, with additional hard floors applied so SUMO never
    receives a degenerate driver (e.g. speed_factor=0).
    """
    tau   = clip_normal(_tau_stats["mean"],   _tau_stats["std"],
                        max(_tau_stats["p5"], MIN_TAU),
                        _tau_stats["p95"])
    sigma = clip_normal(0.45, 0.2, 0.1, 0.9)
    sf    = clip_normal(_speed_stats["mean"], _speed_stats["std"],
                        max(_speed_stats["p5"], MIN_SPEED_FACTOR),
                        _speed_stats["p95"])
    return tau, sigma, sf


# =========================================================
# ROUTE SELECTION
# =========================================================
def get_random_valid_route(min_edges=3, max_tries=15):
    """
    Generate a random valid route within the SUMO network.

    Routes are sampled between random origin and destination
    edges until a valid route satisfying the minimum length
    requirement is found.

    Parameters
    ----------
    min_edges : int, optional
        Minimum number of edges required in the route.

    max_tries : int, optional
        Maximum number of route-generation attempts.

    Returns
    -------
    list[str] or None
        Sequence of edge identifiers representing the route,
        or None if no valid route is found.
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
# SCENARIO ENFORCEMENT HOOKS
# =========================================================
def apply_speed_limit_to_network(cap_ms):
    """
    Apply a maximum speed limit to all eligible network edges.

    Internal junction edges are excluded from modification.

    Parameters
    ----------
    cap_ms : float
        Speed limit in metres per second.

    Returns
    -------
    int
        Number of edges whose speed limit was modified.
    """
    n_changed = 0
    for e in traci.edge.getIDList():
        if e.startswith(":"):
            continue
        try:
            current = traci.lane.getMaxSpeed(f"{e}_0")
        except Exception:
            continue
        if current > cap_ms:
            traci.edge.setMaxSpeed(e, cap_ms)
            n_changed += 1
    return n_changed


# =========================================================
# CORE SIMULATION   
# =========================================================
def run_simulation(vehicle, veh_id, params, route_edges, pre_step_hook=None):
    """
    Execute a SUMO simulation for a single vehicle and route.

    Parameters
    ----------
    vehicle : dict
        Vehicle parameter dictionary.

    veh_id : str
        SUMO vehicle identifier.

    params : tuple
        Driver behaviour parameters in the form
        (tau, sigma, speed_factor).

    route_edges : list[str]
        Route edge sequence.

    pre_step_hook : callable, optional
        Function executed after SUMO startup and before
        vehicle insertion.

    Returns
    -------
    pandas.DataFrame
        Time-series vehicle trajectory data collected during
        the simulation.
    """
    sumo_cmd = [
        "sumo", "-c", CONFIG_FILE,
        "--step-length", str(STEP_LENGTH),
        "--quit-on-end",
        "--no-warnings",
        "--collision.action", "warn",
        "--start"
    ]
    traci.start(sumo_cmd)
    tau, sigma, speed_factor = params

    try:
        if pre_step_hook is not None:
            pre_step_hook()

        traci.route.add("r_cont", route_edges)
        traci.vehicle.add(veh_id, "r_cont",
                          depart="now", departLane="best", departSpeed="desired")
        traci.vehicle.setMass(veh_id, vehicle["mass"])
        traci.vehicle.setTau(veh_id, tau)
        traci.vehicle.setImperfection(veh_id, sigma)
        traci.vehicle.setSpeedFactor(veh_id, speed_factor)
    except Exception as e:
        print(f"\n      TraCI init error: {e}")
        traci.close()
        return pd.DataFrame()

    data, step_count = [], 0
    try:
        while traci.simulation.getMinExpectedNumber() > 0 and step_count < MAX_STEPS:
            traci.simulationStep()
            step_count += 1
            if veh_id in traci.vehicle.getIDList():
                try:
                    edge = traci.vehicle.getRoadID(veh_id)
                except Exception:
                    edge = ""
                data.append({
                    "dist":  traci.vehicle.getDistance(veh_id),
                    "v":     traci.vehicle.getSpeed(veh_id),
                    "a":     traci.vehicle.getAcceleration(veh_id),
                    "angle": traci.vehicle.getAngle(veh_id),
                    "slope": traci.vehicle.getSlope(veh_id),
                    "edge":  edge,
                })
            elif step_count > 150:
                break
    except Exception as e:
        print(f"\n      Simulation interrupted: {e}")
    finally:
        traci.close()

    return pd.DataFrame(data)


# =========================================================
# GEOMETRY / EXPORT
# =========================================================
def compute_corner_radius(dist_m, angle_swept_deg, min_radius_m):
    """
    Estimate corner radius from travelled distance and
    swept turning angle.

    Parameters
    ----------
    dist_m : float
        Distance travelled through the corner.

    angle_swept_deg : float
        Swept corner angle in degrees.

    min_radius_m : float
        Minimum allowable radius.

    Returns
    -------
    float
        Estimated corner radius in metres.
    """
    angle_rad = abs(np.deg2rad(angle_swept_deg)) + 1e-6
    return max(round(dist_m / angle_rad, 2), min_radius_m)


def compute_normalised_accel_effort(c_accel_ms2, accel_0_100_s):
    """
    Normalise acceleration relative to vehicle capability.

    Parameters
    ----------
    c_accel_ms2 : float
        Observed acceleration.

    accel_0_100_s : float
        Vehicle 0–100 km/h acceleration time.

    Returns
    -------
    float
        Normalised acceleration effort bounded between 0 and 1.
    """
    peak = (100 / 3.6) / accel_0_100_s
    return round(float(np.clip(c_accel_ms2 / peak, 0.0, 1.0)), 4)


def segment_and_export(...):
    """
    Segment a vehicle trajectory into manoeuvre sectors and
    export the resulting dataset to an Excel workbook.

    The exported workbook contains sector, manoeuvre, vehicle,
    tyre, test, and configuration data required for downstream
    analysis.

    Parameters
    ----------
    df : pandas.DataFrame
        Vehicle trajectory data.

    vehicle : dict
        Vehicle parameter dictionary.

    vehicle_name : str
        Vehicle identifier.

    params : tuple
        Driver behaviour parameters.

    batch_id : int
        Batch identifier.

    out_dir : str
        Output directory.

    Returns
    -------
    bool
        True if export succeeds, otherwise False.
    """
    if "edge" not in df_seg.columns:
        return "", "", 0
    edges = [e for e in df_seg["edge"].tolist()
             if e and not str(e).startswith(":")]
    if not edges:
        return "", "", 0
    cnt = Counter(edges)
    unique_in_order = list(dict.fromkeys(edges))
    primary = cnt.most_common(1)[0][0]
    return "|".join(unique_in_order), primary, len(unique_in_order)


def segment_and_export(df, vehicle, vehicle_name, params, batch_id, out_dir):
    """
    Verbatim segmentation + Excel export, with one addition: a new
    'Edge mapping' sheet links each sector to the SUMO edges it traversed.
    """
    if df.empty or len(df) < 50:
        print("Too few datapoints - skipping.")
        return False

    df = df.drop_duplicates("dist").reset_index(drop=True)
    df = df[df["v"] > MIN_SPEED_MS].reset_index(drop=True)
    if len(df) < 20:
        print("Insufficient data after filtering - skipping.")
        return False

    df["v"]     = savgol_filter(df["v"], SAVGOL_SPEED_WIN, SAVGOL_POLY)
    angles_rad  = np.unwrap(np.deg2rad(df["angle"].values))
    smooth_ang  = savgol_filter(np.rad2deg(angles_rad), SAVGOL_ANG_WIN, SAVGOL_POLY)
    curvature   = np.gradient(smooth_ang, df["dist"].values)
    is_corner   = np.abs(curvature) > CORNER_CURV_THRESH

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
        if dist_seg > MIN_SEG_DIST_M and (a_eff > MIN_ACCEL_EFF or mode):
            segments.append((s, i, mode))

    if not segments:
        print("No valid segments found - skipping.")
        return False

    min_radius_m = vehicle["td"] / 2
    sec_meta, man_data, edge_data = [], [], []

    for idx, (s, e, mode) in enumerate(segments, 1):
        seg    = df.iloc[s:e]
        dist_m = seg["dist"].iloc[-1] - seg["dist"].iloc[0]
        v0, v1 = float(seg["v"].iloc[0]), float(seg["v"].iloc[-1])
        dur    = dist_m / max((v0 + v1) / 2, 0.5)
        acc    = (v1 - v0) / dur if dur > 0 else 0.0

        seg_angles    = smooth_ang[s:e]
        angle_swept   = min(abs(float(seg_angles[-1]) - float(seg_angles[0])),
                            MAX_CORNER_ANGLE)
        if mode:
            corner_radius = compute_corner_radius(dist_m, angle_swept, min_radius_m)
            corner_angle  = round(angle_swept, 2)
        else:
            corner_radius, corner_angle = 0, 0

        c_accel = round(max(acc, 0.0), 4)
        c_decel = round(abs(min(acc, 0.0)), 4)
        accel_effort = compute_normalised_accel_effort(c_accel, vehicle["accel"])

        sec_meta.append({
            "Track": "Ingolstadt", "Sector number": idx, "Sector name": f"S{idx}",
            "Distance (m)": round(dist_m, 2),
            "Longitudinal slope (%)": round(float(seg["slope"].mean()), 2),
            "Latitudinal slope (%)": 0,
            "Corner radius (m)": corner_radius,
            "Corner angle (degrees)": corner_angle,
            "Underground": "Dry asphalt",
        })
        man_data.append({
            "Track": "Ingolstadt", "Test section": "City",
            "Sector number": idx, "Maneuver number": 1,
            "Maneuver code": "Corner" if mode else "Straight",
            "Maneuver repeats": 1,
            "Start speed (m/s)": round(v0, 2),
            "End speed (m/s)": round(v1, 2),
            "Acceleration constant (m.s^-2)": c_accel,
            "Deceleration constant (m.s^-2)": c_decel,
            "v_wind": 0,
            "Tau_Inferred":          round(params[0], 4),
            "Sigma_Inferred":        round(params[1], 4),
            "SpeedFactor_Inferred":  round(params[2], 4),
            "Accel_Effort_Normalised": accel_effort,
        })

        edge_ids, primary, n_edges = _edges_for_segment(seg)
        edge_data.append({
            "Sector number": idx,
            "Edge IDs":      edge_ids,
            "Primary edge":  primary,
            "Edge count":    n_edges,
        })

    vehicle_df = pd.DataFrame([{
        "Vehicle brand": vehicle_name.split("_")[0], "Vehicle type": vehicle_name,
        "Scenario": f"Tau_{round(params[0], 2)}_Sig_{round(params[1], 2)}",
        "Mass (kg)": vehicle["mass"], "Surface_Area (m2)": vehicle["sa"],
        "Aero_drag_coef (-)": vehicle["cd"], "Accel_0_100kph": vehicle["accel"],
        "Vehicle_class": vehicle["class"],
        "Vehicle_turning_diameter": vehicle["td"],
        "Min_turning_radius (m)": vehicle["td"] / 2,
    }])
    tyre_df = pd.DataFrame([{
        "Tyre_brand": "Generic_Eco" if vehicle["tyre_class"] == "C1" else "Generic_Van",
        "Tyre_name": "Standard_Test", "Tyre_id": "T01",
        "Fuel efficiency class": vehicle["tyre_label"],
        "Wet grip class": vehicle["wet_label"],
        "Vehicle_class": vehicle["tyre_class"],
    }])
    test_df = pd.DataFrame([{
        "Section name": "Ingolstadt_Full", "Test section": "City",
        "AbrasionTest": "Urban", "Track": "Ingolstadt", "Number of laps": 1,
        "Total distance (km)": round(float(df["dist"].max()) / 1000, 3),
    }])
    constants_df = pd.DataFrame([
        {"Name": "grav_constant", "value": 9.81},
        {"Name": "rho_air", "value": 1.205},
        {"Name": "min_rotating_fraction", "value": 0.13},
        {"Name": "max_rotating_fraction", "value": 0.15},
        {"Name": "mu_max_ref_tyre_wet", "value": 0.85},
        {"Name": "c_brake_ref_tyre_wet", "value": 0.68},
        {"Name": "x_correct_mu_max_wet2dry_min", "value": 1.07},
        {"Name": "x_correct_mu_max_wet2dry_max", "value": 1.47},
        {"Name": "optimal_slip_dry_min", "value": 0.15},
        {"Name": "optimal_slip_dry_max", "value": 0.20},
        {"Name": "optimal_slip_wet_min", "value": 0.08},
        {"Name": "optimal_slip_wet_max", "value": 0.12},
    ])

    os.makedirs(out_dir, exist_ok=True)
    fname = f"Batch_{batch_id:03d}_{vehicle_name}.xlsx"
    fpath = os.path.join(out_dir, fname)
    with pd.ExcelWriter(fpath, engine="xlsxwriter") as w:
        pd.DataFrame(sec_meta).to_excel(w, "Sector data",   index=False)
        pd.DataFrame(man_data).to_excel(w, "Maneuver data", index=False)
        vehicle_df.to_excel(  w, "Vehicle data",  index=False)
        tyre_df.to_excel(     w, "Tyre_data",     index=False)
        test_df.to_excel(     w, "Test data",     index=False)
        constants_df.to_excel(w, "Constants",     index=False)
        # NEW sheet -- joinable to Sector data on "Sector number"
        pd.DataFrame(edge_data).to_excel(w, "Edge mapping", index=False)

    n_c = sum(1 for _, _, m in segments if m)
    n_s = sum(1 for _, _, m in segments if not m)
    print(f"OK {fname} | {len(segments)} segs ({n_c}C / {n_s}S)")
    return True


# =========================================================
# DRIVER + ROUTE PER BATCH
# =========================================================
def sample_shared_route_for_batch():
    """
    Generate a route to be shared across all vehicles
    within a simulation batch.

    A temporary SUMO session is created solely for route
    generation and closed immediately afterwards.

    Returns
    -------
    list[str] or None
        Route edge sequence or None if no valid route
        can be generated.
    """
    sumo_cmd = [
        "sumo", "-c", CONFIG_FILE,
        "--step-length", str(STEP_LENGTH),
        "--quit-on-end", "--no-warnings", "--start"
    ]
    traci.start(sumo_cmd)
    route = get_random_valid_route()
    traci.close()
    return route


def run_batch(batch_id, fleet, out_dir, pre_step_hook=None, label="",
              max_resamples=3):
    """
    Execute a simulation batch for a fleet of vehicles.

    A shared driver profile and route are sampled for the
    batch and applied to every vehicle in the fleet. If the
    initial simulation fails, the driver profile and route
    may be resampled and retried.

    Parameters
    ----------
    batch_id : int
        Batch identifier.

    fleet : list[str]
        Vehicle names to simulate.

    out_dir : str
        Output directory.

    pre_step_hook : callable, optional
        Function executed before vehicle insertion.

    label : str, optional
        Descriptive label used for logging.

    max_resamples : int, optional
        Maximum number of batch retries.

    Returns
    -------
    tuple[int, int]
        Number of exported simulations and skipped simulations.
    """
    for attempt in range(max_resamples + 1):
        tau, sigma, sf = sample_driver_population()
        params = (tau, sigma, sf)

        attempt_tag = f" (retry {attempt})" if attempt > 0 else ""
        print(f"\n  BATCH {batch_id:03d} | tau={tau:.3f}  sig={sigma:.3f}  "
              f"sf={sf:.3f}  {label}{attempt_tag}")

        route = sample_shared_route_for_batch()
        if not route:
            print(f"  No valid route for batch {batch_id} - resampling.")
            continue

        exported, skipped = 0, 0
        first_failed = False
        for vi, vname in enumerate(fleet):
            v = VEHICLE_LIBRARY[vname]
            print(f"  {vname:<16}", end=" ", flush=True)
            try:
                df_sim = run_simulation(v, "veh0", params, route, pre_step_hook)
                if not df_sim.empty:
                    ok = segment_and_export(df_sim, v, vname, params,
                                            batch_id, out_dir)
                    exported += int(ok); skipped += int(not ok)
                else:
                    print("no data"); skipped += 1
                    if vi == 0:
                        first_failed = True
                        break
            except Exception as e:
                print(f"ERR {e}"); skipped += 1
                try: traci.close()
                except Exception: pass
                if vi == 0:
                    first_failed = True
                    break

        if first_failed and attempt < max_resamples:
            # Likely a bad route or driver combination — resample
            print(f"  First vehicle failed; resampling driver+route...")
            continue

        return exported, skipped

    # All retries exhausted
    return 0, len(fleet)