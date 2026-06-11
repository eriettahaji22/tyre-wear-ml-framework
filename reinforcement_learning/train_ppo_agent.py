"""
train_ppo_agent.py

Train PPO agents using SUMO-RL and RLlib under multiple
reward formulations.

A separate training run is executed for each configured
reward objective, with checkpoints and training metrics
saved for later evaluation and comparison.
"""
import ray
from ray import tune
from ray.rllib.algorithms.ppo import PPOConfig
from ray.tune.registry import register_env
from env_setup_rl import make_rllib_env
import os

ENV_NAME = "env"

RESULTS_DIR = os.getenv("RAY_RESULTS_DIR", "ray_results")
TEMP_DIR = os.getenv("RAY_TEMP_DIR", "ray_tmp")

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(TEMP_DIR, exist_ok=True)

register_env(ENV_NAME, make_rllib_env)

ray.init(
    ignore_reinit_error=True,
    _temp_dir=TEMP_DIR,
)

# =========================
# PPO CONFIG
# =========================
config = (
    PPOConfig()
    .environment(env=ENV_NAME, disable_env_checking=True)

    .rollouts(
        num_rollout_workers=2,
        rollout_fragment_length=240,
        batch_mode="complete_episodes",
    )

    .training(
        train_batch_size=4096,
        sgd_minibatch_size=256,
        num_sgd_iter=15,
        lr=1e-4,
        gamma=0.99,
        lambda_=0.95,
        clip_param=0.2,
        entropy_coeff=0.001,
        vf_loss_coeff=0.5,
    )

    .framework("torch")

    .rl_module(_enable_rl_module_api=False)
    .training(_enable_learner_api=False)
)

# =========================
# OBJECTIVES
# =========================
OBJECTIVES = ["tyre", "accel", "decel", "stop"]

# =========================
# TRAIN LOOP
# =========================
for obj in OBJECTIVES:
    print(f"\n🔥 Training for: {obj}")

    os.environ["REWARD_MODE"] = obj

    tune.run(
        "PPO",
        name=f"ppo_{obj}",

        # SAVE TO NEW FOLDER
        local_dir=RESULTS_DIR,

        config=config.to_dict(),

        # TRAIN LENGTH
        stop={"timesteps_total": 200_000},

        # CHECKPOINTING
        checkpoint_freq=5,
        checkpoint_at_end=True,
        keep_checkpoints_num=10,

        # for selecting best later
        metric="episode_reward_mean",
        mode="max",

        verbose=1,
    )

# CLEAN SHUTDOWN
ray.shutdown()