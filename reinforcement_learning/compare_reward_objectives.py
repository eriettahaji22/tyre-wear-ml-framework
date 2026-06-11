"""
compare_reward_objectives.py

Evaluate trained PPO policies under multiple reward objectives
and compare their behavioural performance.

The script:

- Loads trained PPO checkpoints
- Runs evaluation episodes
- Computes aggregate performance metrics
- Compares policies against a baseline controller
- Generates summary plots and result files
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import ray
import json

# =========================
# SUMO SETUP (MUST BE FIRST)
# =========================
SUMO_HOME = os.environ.get("SUMO_HOME")
if not SUMO_HOME:
    raise EnvironmentError(
        "SUMO_HOME environment variable is not set."
    )
os.environ["SUMO_HOME"] = SUMO_HOME
os.environ["PATH"] += os.pathsep + os.path.join(SUMO_HOME, "bin")
sys.path.append(os.path.join(SUMO_HOME, "tools"))

# =========================
# IMPORTS AFTER SUMO SETUP
# =========================
from ray.rllib.algorithms.ppo import PPO
from ray.tune.registry import register_env
from env_setup_rl import make_rllib_env

# =========================
# CONFIG
# =========================
NUM_EPISODES = 15  

CHECKPOINT_DIR = os.getenv(
    "CHECKPOINT_DIR",
    "checkpoints"
)

CHECKPOINTS = {
    "tyre": os.path.join(CHECKPOINT_DIR, "ppo_tyre"),
    "accel": os.path.join(CHECKPOINT_DIR, "ppo_accel"),
    "decel": os.path.join(CHECKPOINT_DIR, "ppo_decel"),
    "stop": os.path.join(CHECKPOINT_DIR, "ppo_stop"),
}

OUTPUT_DIR = "results_plots"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# =========================
# INIT
# =========================
ray.init(ignore_reinit_error=True)
register_env("env", make_rllib_env)

# =========================
# LOAD PPO MODELS
# =========================
def load_policy(checkpoint):
    """
    Load a trained PPO policy from a checkpoint.

    Parameters
    ----------
    checkpoint : str
        Path to a PPO checkpoint directory.

    Returns
    -------
    PPO
        Restored PPO algorithm instance.
    """
    algo = PPO(config={
        "env": "env",
        "disable_env_checking": True,
        "_enable_rl_module_api": False,
        "_enable_learner_api": False,
    })
    algo.restore(checkpoint)
    return algo


# =========================
# RUN ONE EPISODE
# =========================
def run_episode(env, policy=None):
    """
    Execute a single evaluation episode.

    Parameters
    ----------
    env
        RLlib-compatible SUMO environment.

    policy : PPO or None, optional
        Trained policy to evaluate. If None, a fixed baseline
        controller is used.

    Returns
    -------
    tuple
        Episode reward, vehicle speeds, accelerations,
        and stop count.
    """
    import traci

    obs, _ = env.reset()

    total_reward = 0
    done = False

    speeds = []
    accels = []
    stops = 0
    prev_stopped = {}

    while not done:
        actions = {}

        for agent_id, agent_obs in obs.items():
            if policy is None:
                actions[agent_id] = 0  # baseline
            else:
                result = policy.compute_single_action(agent_obs)
                actions[agent_id] = result[0] if isinstance(result, tuple) else result

        obs, rewards, terminations, truncations, _ = env.step(actions)

        step_reward = np.mean(list(rewards.values()))
        total_reward += step_reward

        # =========================
        # Behaviour tracking (traci)
        # =========================
        for veh_id in traci.vehicle.getIDList():
            try:
                v = traci.vehicle.getSpeed(veh_id)
                a = traci.vehicle.getAcceleration(veh_id)

                speeds.append(v)
                accels.append(a)

                was_stopped = prev_stopped.get(veh_id, False)
                is_stopped = v < 0.1

                if is_stopped and not was_stopped:
                    stops += 1

                prev_stopped[veh_id] = is_stopped
            except:
                continue

        done = all(terminations.values()) or all(truncations.values())

    return total_reward, speeds, accels, stops


# =========================
# EVALUATE POLICY
# =========================
def evaluate(name, policy=None):
    """
    Evaluate a policy across multiple episodes.

    Parameters
    ----------
    name : str
        Policy identifier.

    policy : PPO or None, optional
        Trained PPO policy. If None, the baseline controller
        is evaluated.

    Returns
    -------
    dict
        Aggregate evaluation metrics.
    """
    print(f"\n🚀 Evaluating {name.upper()}")

    rewards, speeds_all, accels_all, stops_all = [], [], [], []

    for ep in range(NUM_EPISODES):
        env = make_rllib_env({})

        r, s, a, st = run_episode(env, policy)

        env.close()

        rewards.append(r)
        speeds_all.append(s)
        accels_all.append(a)
        stops_all.append(st)

    rewards = np.array(rewards)
    speeds_all = np.concatenate(speeds_all) if speeds_all else []
    accels_all = np.concatenate(accels_all) if accels_all else []

    return {
        "reward_mean": rewards.mean(),
        "reward_std": rewards.std(),
        "fw_mean": -rewards.mean(), 
        "fw_std": rewards.std(),
        "accel": np.mean(np.abs(accels_all)) if len(accels_all) else 0,
        "decel": np.mean(np.clip(-accels_all, 0, None)) if len(accels_all) else 0,
        "stops": np.mean(stops_all),
    }


# =========================
# RUN ALL
# =========================
results = {}

# PPO policies
for name, ckpt in CHECKPOINTS.items():
    policy = load_policy(ckpt)
    results[name] = evaluate(name, policy)

# Baseline
results["baseline"] = evaluate("baseline", None)


# =========================
# PRINT RESULTS
# =========================
print("\n================ FINAL RESULTS ================")

for k, v in results.items():
    print(f"\n{k.upper()}")
    print(f"Reward mean : {v['reward_mean']:.4f} ± {v['reward_std']:.4f}")
    print(f"FW mean     : {v['fw_mean']:.4f} ± {v['fw_std']:.4f}")
    print(f"Acceleration: {v['accel']:.4f}")
    print(f"Deceleration: {v['decel']:.4f}")
    print(f"Stops       : {v['stops']:.2f}")


# =========================
# IMPROVEMENT
# =========================
baseline_fw = results["baseline"]["fw_mean"]

print("\n🚀 IMPROVEMENT VS BASELINE")

for k, v in results.items():
    if k == "baseline":
        continue

    improvement = 100 * (baseline_fw - v["fw_mean"]) / baseline_fw
    print(f"{k.upper()} reduces FW by {improvement:.2f}%")


# =========================
# SAVE RESULTS
# =========================
with open(f"{OUTPUT_DIR}/results.json", "w") as f:
    json.dump(results, f, indent=4)


# =========================
# PLOTS
# =========================
labels = list(results.keys())

# FW plot
fw = [results[k]["fw_mean"] for k in labels]
fw_std = [results[k]["fw_std"] for k in labels]

plt.figure()
plt.bar(labels, fw, yerr=fw_std)
plt.title("Friction Work Comparison")
plt.ylabel("FW")
plt.savefig(f"{OUTPUT_DIR}/fw_comparison.png", dpi=300)

# Acceleration
acc = [results[k]["accel"] for k in labels]
plt.figure()
plt.bar(labels, acc)
plt.title("Acceleration Comparison")
plt.savefig(f"{OUTPUT_DIR}/acceleration.png", dpi=300)

# Stops
stops = [results[k]["stops"] for k in labels]
plt.figure()
plt.bar(labels, stops)
plt.title("Stops Comparison")
plt.savefig(f"{OUTPUT_DIR}/stops.png", dpi=300)

# Improvement plot
improvements = [
    100 * (baseline_fw - results[k]["fw_mean"]) / baseline_fw
    if k != "baseline" else 0
    for k in labels
]

plt.figure()
plt.bar(labels, improvements)
plt.title("FW Reduction vs Baseline (%)")
plt.ylabel("% Reduction")
plt.savefig(f"{OUTPUT_DIR}/improvement.png", dpi=300)

print("\n✅ Results and plots saved in:", OUTPUT_DIR)