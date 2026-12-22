import gymnasium as gym
import highway_env
import numpy as np


def make_env(env_id: str, seed: int, cars: int = 20):
    config = {
        "observation": {
            "type": "Kinematics",
            "features": ["presence", "x", "y", "vx", "vy"],
            "vehicles_count": cars,
            "normalize": True,
        },
        "action": {"type": "ContinuousAction"},
        "duration": 200 / 5,
        "policy_frequency": 5,
        "simulation_frequency": 15,
        "lanes_count": 4,
        "vehicles_count": cars,
        "initial_spacing": 2,
        "collision_reward": -1.0,
        "high_speed_reward": 0.4,
        "right_lane_reward": 0.1,
        "lane_change_reward": 0.0,
        "reward_speed_range": [20, 30],
        "normalize_reward": True,
    }
    env = gym.make(env_id, config=config)
    env.reset(seed=seed)
    return env


def obs_to_vec(obs: np.ndarray) -> np.ndarray:
    return np.asarray(obs, dtype=np.float32).reshape(-1)
