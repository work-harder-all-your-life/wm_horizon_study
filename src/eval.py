import os
import csv
import torch
import numpy as np
import time

from src.envs.wrap import make_env, obs_to_vec
from src.world_model.pets import PETSEnsemble
from src.planning.cem import cem_plan
from src.metrics.metrics import jerk, lateral_error_from_env

H_GRID = [1, 2, 3, 5, 10, 20, 50]
SCENARIOS = ["low", "high"]
WM_SEEDS = [0, 1, 2]
ENV_SEEDS = list(range(10))
EPISODE_LEN = 200
CARS = {"low": 10, "high": 20}

POP = 200
ITERS = 5
ELITE = 20
ACT_LOW, ACT_HIGH, ACT_DIM = -1.0, 1.0, 2


def safe_lateral_error(env):
    try:
        return lateral_error_from_env(env)
    except Exception:
        return float("nan")


def run_episode(policy_fn, env, env_seed):
    obs, _ = env.reset(seed=env_seed)
    obs_vec = obs_to_vec(obs)
    actions, rewards, lateral_errors, speeds = [], [], [], []
    crashed = False

    for _ in range(EPISODE_LEN):
        action = policy_fn(obs_vec)
        next_obs, reward, term, trunc, info = env.step(action)

        actions.append(action)
        rewards.append(float(reward))
        lateral_errors.append(safe_lateral_error(env))
        speeds.append(float(info.get("speed", 0.0)))
        obs_vec = obs_to_vec(next_obs)

        if term or trunc:
            crashed = bool(info.get("crashed", False))
            break
    return {
        "crashed": crashed,
        "length": len(actions),
        "cumulative_reward": float(sum(rewards)),
        "jerk": jerk(np.asarray(actions)),
        "lateral_error_mean": (
            float(np.nanmean(lateral_errors)) if lateral_errors else float("nan")
        ),
        "average_speed": float(np.mean(speeds)) if speeds else float("nan"),
    }


if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    rows = []

    print("Random baseline")
    for scenario in SCENARIOS:
        for env_seed in ENV_SEEDS:
            env = make_env("highway-v0", seed=env_seed, cars=CARS[scenario])
            result = run_episode(
                lambda _, e=env: e.action_space.sample(), env, env_seed
            )
            rows.append(
                {
                    "policy": "random",
                    "scenario": scenario,
                    "wm_seed": -1,
                    "H": 0,
                    "env_seed": env_seed,
                    "time": 0.0,
                    **result,
                }
            )
            env.close()
            print(
                f"  [{scenario}, {env_seed}] "
                f'crash={result["crashed"]}, reward={result["cumulative_reward"]:.2f}'
            )

    for scenario in SCENARIOS:
        for wm_seed in WM_SEEDS:
            checkpoint = torch.load(
                f"checkpoints/wm_highway_{scenario}_seed_{wm_seed}.pt",
                map_location="cpu",
                weights_only=False,
            )
            d = np.load(f"data/highway_{scenario}_seed_{wm_seed}.npz")

            wm = PETSEnsemble(obs_dim=d["obs"].shape[1], act_dim=d["action"].shape[1])
            wm.load_state_dict(checkpoint["state_dict"])
            wm.eval()
            print(f"\nScenario: {scenario}, wm_seed: {wm_seed}")

            for H in H_GRID:
                for env_seed in ENV_SEEDS:
                    env = make_env("highway-v0", seed=env_seed, cars=CARS[scenario])

                    def policy_fn(obs_vec, _wm=wm, _H=H):
                        obs_t = torch.tensor(obs_vec, dtype=torch.float32)
                        a = cem_plan(
                            _wm,
                            obs_t,
                            _H,
                            pop=POP,
                            iters=ITERS,
                            elite=ELITE,
                            act_low=ACT_LOW,
                            act_high=ACT_HIGH,
                            act_dim=ACT_DIM,
                        )
                        return a.cpu().numpy()

                    t_0 = time.time()
                    result = run_episode(policy_fn, env, env_seed)
                    result_time = time.time() - t_0
                    rows.append(
                        {
                            "policy": "cem",
                            "scenario": scenario,
                            "wm_seed": wm_seed,
                            "H": H,
                            "env_seed": env_seed,
                            "time": result_time,
                            **result,
                        }
                    )
                    env.close()
                    print(
                        f"  [H={H:>2}, {env_seed}] "
                        f'crash={result["crashed"]} '
                        f'reward={result["cumulative_reward"]:>6.2f} '
                        f'jerk={result["jerk"]:.3f} '
                        f'len={result["length"]:>3d} '
                        f"time={result_time:5.1f}s"
                    )
    csv_path = "results/closed_loop_metrics.csv"
    fieldnames = [
        "policy",
        "scenario",
        "wm_seed",
        "H",
        "env_seed",
        "time",
        "crashed",
        "length",
        "cumulative_reward",
        "jerk",
        "lateral_error_mean",
        "average_speed",
    ]
    with open(csv_path, "w") as file:
        w = csv.DictWriter(file, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    print(f"\nSaved in {csv_path}")
