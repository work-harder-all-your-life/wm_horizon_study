import numpy as np
import torch


def collision_rate(infos):
    return float(
        np.mean([1.0 if info.get("crashed", False) else 0.0 for info in infos])
    )


def safe_completion_rate(infos, lengths, max_len):
    return float(
        np.mean(
            [
                (not info.get("crashed", False)) and (L >= max_len)
                for info, L in zip(infos, lengths)
            ]
        )
    )


def jerk(actions, dt=0.2):
    a = np.asarray(actions)
    if len(a) < 2:
        return 0.0
    j = np.diff(a, axis=0) / dt
    return float(np.mean(np.abs(j)))


def lateral_error_from_env(env):
    v = env.unwrapped.vehicle
    lane = env.unwrapped.road.network.get_lane(v.lane_index)
    centerline = np.asarray(lane.centerline)
    position = np.asarray(v.position)[:2]
    d = np.linalg.norm(centerline[:, :2] - position, axis=1)
    nearest = centerline[np.argmin(d), :2]
    return float(np.linalg.norm(position - nearest))


def reconstruct_episodes(obs, action, done):
    ends = list(np.where(done > 0.5)[0] + 1)
    starts = [0] + ends
    ends = ends + [len(obs)]
    return [(s, e) for s, e in zip(starts, ends) if e - s >= 2]


@torch.no_grad()
def prediction_mse(
    wm, data, H, device="cpu", episode_ids=None, max_starts_per_ep=50, batch_starts=512
):
    wm.eval()
    episodes = reconstruct_episodes(data["obs"], data["action"], data["done"])
    if episode_ids is not None:
        test_episodes = [episodes[i] for i in episode_ids]
    else:
        test_episodes = episodes[-60:]

    start_indices_list = []
    for s, e in test_episodes:
        T = e - s - 1
        if T < H:
            continue
        n_starts = min(max_starts_per_ep, T - H + 1)
        rel_starts = np.linspace(0, T - H, num=n_starts, dtype=int)
        start_indices_list.append(s + rel_starts)

    if not start_indices_list:
        return [float("nan")] * H

    start_indices = np.concatenate(start_indices_list)
    total = len(start_indices)

    obs_t = torch.as_tensor(data["obs"], dtype=torch.float32, device=device)
    acts_t = torch.as_tensor(data["action"], dtype=torch.float32, device=device)

    mse_sum = np.zeros(H, dtype=np.float64)

    for cs in range(0, total, batch_starts):
        chunk = start_indices[cs : cs + batch_starts]
        ct = torch.as_tensor(chunk, dtype=torch.long, device=device)

        current = obs_t[ct]
        for k in range(H):
            a_k = acts_t[ct + k]
            current, _ = wm.step(current, a_k, sample=False)
            actual_k = obs_t[ct + k + 1]
            mse_k = (current - actual_k).pow(2).mean(dim=1)
            mse_sum[k] += mse_k.sum().item()
    return [float(m / total) for m in mse_sum]
