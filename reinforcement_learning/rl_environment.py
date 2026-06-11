"""
rl_environment.py

Environment construction utilities for reinforcement-learning
experiments using SUMO-RL and RLlib.

Provides:

- Reward selection
- SUMO environment configuration
- PettingZoo wrappers
- RLlib-compatible environment creation
"""

import os
import sys
import sumo_rl
import supersuit as ss
from ray.rllib.env.wrappers.pettingzoo_env import ParallelPettingZooEnv

from tyre_reward_rl import (
    tyre_pm_reward,
    accel_reward,
    decel_reward,
    stop_reward,
)

# =========================
# SUMO SETUP
# =========================
SUMO_HOME = os.environ.get("SUMO_HOME")
if not SUMO_HOME:
    raise EnvironmentError(
        "SUMO_HOME environment variable is not set."
    )

sys.path.append(os.path.join(SUMO_HOME, "tools"))

BASE_DIR = os.getenv("SUMO_RL_DIR", ".")

NET_FILE = os.path.join(
    BASE_DIR,
    "nets",
    "RESCO",
    "ingolstadt7",
    "ingolstadt7.net.xml",
)

ROUTE_FILE = os.path.join(
    BASE_DIR,
    "nets",
    "RESCO",
    "ingolstadt7",
    "ingolstadt7.rou.xml",
)

# GUI off by default so the 5-policy batch run doesn't open 5 windows.
# Set SUMO_GUI=1 in the shell if you want to watch one run.
USE_GUI = os.environ.get("SUMO_GUI", "1") == "1"


# =========================
# UNWRAP HELPER (shared)
# =========================
def unwrap_sumo_env(env):
    """
    Retrieve the underlying SUMO-RL environment from a wrapped
    PettingZoo, SuperSuit, or RLlib environment stack.

    The function traverses common wrapper attributes until it
    reaches the base SumoEnvironment instance, which provides
    direct access to the SUMO connection and traffic signal
    objects.

    Parameters
    ----------
    env
        Wrapped environment instance.

    Returns
    -------
    SumoEnvironment
        The underlying SUMO-RL environment.

    Raises
    ------
    RuntimeError
        If the base SumoEnvironment cannot be located.
    """
    current = env
    seen = set()
    while id(current) not in seen:
        seen.add(id(current))
        nxt = None
        for attr in ("par_env", "aec_env", "env"):  # RLlib -> SuperSuit -> PZ -> SumoEnv
            cand = getattr(current, attr, None)
            if cand is not None and cand is not current and id(cand) not in seen:
                nxt = cand
                break
        if nxt is None:
            break
        current = nxt
    if not (hasattr(current, "sumo") or hasattr(current, "traffic_signals")):
        raise RuntimeError("Could not locate SumoEnvironment (no .sumo / .traffic_signals)")
    return current


# =========================
# REWARD FUNCTION
# =========================
def reward_fn(ts):
    """
    Dispatch the selected reward function for a traffic signal.

    The reward mode is controlled through the REWARD_MODE
    environment variable and can be one of:

    - tyre  : tyre particulate emission reward
    - accel : acceleration penalty reward
    - decel : deceleration penalty reward
    - stop  : stopped-vehicle penalty reward

    The most recent friction-work estimate is stored on both
    the traffic signal object and the parent environment for
    logging and evaluation purposes.

    Parameters
    ----------
    ts
        SUMO-RL traffic signal object.

    Returns
    -------
    float
        Reward value for the current timestep.
    """
    mode = os.environ.get("REWARD_MODE", "tyre")

    if mode == "tyre":
        r = tyre_pm_reward(ts)
    elif mode == "accel":
        r = accel_reward(ts)
    elif mode == "decel":
        r = decel_reward(ts)
    elif mode == "stop":
        r = stop_reward(ts)
    else:
        r = 0.0

    ts.last_fw = getattr(ts, "last_fw", 0.0)
    if hasattr(ts, "env"):              # ts.env is the SumoEnvironment
        ts.env.last_fw = ts.last_fw
    return r


# =========================
# ENV CREATION
# =========================
def make_env():
    """
    Create and configure a SUMO-RL multi-agent environment.

    The environment uses the Ingolstadt RESCO network and
    applies the reward function specified by REWARD_MODE.
    Additional wrappers are added to ensure consistent
    observation and action spaces across agents.

    The environment is extended to expose the latest
    friction-work estimate through the info dictionary
    returned at each step.

    Returns
    -------
    ParallelEnv
        PettingZoo-compatible parallel multi-agent environment.
    """
    env = sumo_rl.parallel_env(
        net_file=NET_FILE,
        route_file=ROUTE_FILE,
        use_gui=USE_GUI,
        begin_time=60250,
        num_seconds=25,
        delta_time=5,
        yellow_time=2,
        min_green=5,
        max_green=50,
        reward_fn=reward_fn,
        sumo_warnings=False,
        additional_sumo_cmd="--delay 2" if USE_GUI else None,
    )

    inner_holder = {"env": None}

    original_step = env.step

    def step_with_fw(actions):
        """
        Execute one environment step and attach friction-work
        information to agent info dictionaries.

        The friction-work value is obtained from the underlying
        SUMO traffic signal objects and is shared across all
        agents for logging and evaluation.

        Parameters
        ----------
        actions : dict
            Agent action dictionary.

        Returns
        -------
        tuple
            Observation, reward, termination, truncation,
            and info dictionaries following the PettingZoo
            parallel environment API.
        """
        obs, rewards, terminations, truncations, infos = original_step(actions)

        if inner_holder["env"] is None:
            inner_holder["env"] = unwrap_sumo_env(env)
        inner = inner_holder["env"]

        fw = 0.0
        for ts in inner.traffic_signals.values():  # Shared reward metric across all agents.
            fw = getattr(ts, "last_fw", 0.0)
            break

        for agent_id in infos:
            if isinstance(infos[agent_id], dict):
                infos[agent_id]["fw"] = fw
            else:
                infos[agent_id] = {"fw": fw}

        return obs, rewards, terminations, truncations, infos

    env.step = step_with_fw

    env = ss.pad_observations_v0(env)
    env = ss.pad_action_space_v0(env)
    return env


# =========================
# RLlib WRAPPER
# =========================
def make_rllib_env(_):
    """
    Create an RLlib-compatible wrapper around the
    SUMO-RL PettingZoo environment.

    This adapter allows the environment to be registered
    and used directly with RLlib multi-agent algorithms
    such as PPO and DQN.

    Parameters
    ----------
    _
        Unused RLlib environment configuration argument.

    Returns
    -------
    ParallelPettingZooEnv
        RLlib-compatible environment wrapper.
    """
    return ParallelPettingZooEnv(make_env())