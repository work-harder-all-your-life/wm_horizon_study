import argparse, os, numpy as np
from tqdm import tqdm
from src.envs.wrap import make_env, obs_to_vec


def collect(env_id, seed, n_episodes, episode_len, out_path, policy="random", cars=20):
    env = make_env(env_id, seed, cars=cars)
    rng = np.random.default_rng(seed)
    data = {i: [] for i in ["obs", "action", "reward", "next_obs", "done"]}
    for epoh in tqdm(range(n_episodes), desc=f"{env_id} seed={seed}"):
        obs, _ = env.reset(seed=seed + epoh)
        obs = obs_to_vec(obs)
        for _ in range(episode_len):
            if policy == "random":
                action = env.action_space.sample()
            else:
                raise NotImplementedError
            next_obs, reward, term, trunc, _ = env.step(action)
            next_obs = obs_to_vec(next_obs)
            data["obs"].append(obs)
            data["action"].append(np.asarray(action, dtype=np.float32))
            data["reward"].append(float(reward))
            data["next_obs"].append(next_obs)
            data["done"].append(float(term or trunc))
            if term or trunc:
                break
    for j in data:
        data[j] = np.asarray(data[j], dtype=np.float32)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    np.savez_compressed(out_path, **data)
    print("Saved in", out_path, {k: v.shape for k, v in data.items()})


if __name__ == "__main__":
    arg_parser = argparse.ArgumentParser()
    arg_parser.add_argument("--env", default="highway-v0")
    arg_parser.add_argument("--cars", type=int, default=20)
    arg_parser.add_argument("--seed", type=int, default=0)
    arg_parser.add_argument("--episodes", type=int, default=300)
    arg_parser.add_argument("--len", type=int, default=200)
    arg_parser.add_argument("--out", default="data/highway_seed_0.npz")
    args = arg_parser.parse_args()
    collect(args.env, args.seed, args.episodes, args.len, args.out, cars=args.cars)
