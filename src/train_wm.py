import torch
import argparse
import numpy as np
from torch.utils.data import TensorDataset, DataLoader
from src.world_model.pets import PETSEnsemble
from src.metrics.metrics import reconstruct_episodes


def _make_target(obs, next_obs, reward):
    return np.concatenate([next_obs - obs, reward[:, None]], axis=1)


def nll(pred, target):
    mean = pred[..., : target.shape[-1]]
    log_std = pred[..., target.shape[-1] :].clamp(-6, 2)
    inv_var = torch.exp(-2 * log_std)
    return 0.5 * ((target.unsqueeze(0) - mean).pow(2) * inv_var + 2 * log_std).mean()


def train(
    npz_path,
    output_checkpoint,
    train_steps=200000,
    early_stop_patience=5000,
    batch=256,
    lr=1e-3,
    device="cpu",
    seed=0,
):
    torch.manual_seed(seed)

    d = np.load(npz_path)
    obs, act = d["obs"], d["action"]
    next_obs, reward, done = d["next_obs"], d["reward"], d["done"]
    target = _make_target(obs, next_obs, reward)

    episodes = reconstruct_episodes(obs, act, done)
    n_episodes = len(episodes)
    n_test_episodes = 60
    n_val_episodes = max(1, int((n_episodes - n_test_episodes) * 0.1))

    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_episodes)

    test_ids = perm[:n_test_episodes]
    val_ids = perm[n_test_episodes : n_test_episodes + n_val_episodes]
    train_ids = perm[n_test_episodes + n_val_episodes :]

    def steps_of(ids):
        return np.concatenate([np.arange(episodes[i][0], episodes[i][1]) for i in ids])

    train_idx = steps_of(train_ids)
    val_idx = steps_of(val_ids)

    def to_t(a):
        return torch.tensor(a, dtype=torch.float32)

    train_ds = TensorDataset(
        to_t(obs[train_idx]), to_t(act[train_idx]), to_t(target[train_idx])
    )
    val_ds = TensorDataset(
        to_t(obs[val_idx]), to_t(act[val_idx]), to_t(target[val_idx])
    )
    train_dl = DataLoader(train_ds, batch_size=batch, shuffle=True, drop_last=True)
    val_dl = DataLoader(val_ds, batch_size=batch, shuffle=True)

    wm = PETSEnsemble(obs.shape[1], act.shape[1]).to(device)
    optimizer = torch.optim.Adam(wm.parameters(), lr=lr)

    def val_loss():
        wm.eval()
        total, counter = 0.0, 0
        with torch.no_grad():
            for o, a, t in val_dl:
                o, a, t = o.to(device), a.to(device), t.to(device)
                total += nll(wm(o, a), t).item() * len(o)
                counter += len(o)
        wm.train()
        return total / max(counter, 1)

    step = 0
    best_val = float("inf")
    best_state = None
    since_best = 0
    train_iter = iter(train_dl)
    while step < train_steps:
        try:
            o, a, t = next(train_iter)
        except StopIteration:
            train_iter = iter(train_dl)
            o, a, t = next(train_iter)
        o, a, t = o.to(device), a.to(device), t.to(device)
        loss = nll(wm(o, a), t)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        step += 1
        if step % 1000 == 0:
            val = val_loss()
            print(f"Step {step} | train: {loss.item():.4f} | val: {val:.4f}")
            if val < best_val - 1e-4:
                best_val = val
                since_best = 0
                best_state = {
                    k: v.detach().cpu().clone() for k, v in wm.state_dict().items()
                }
            else:
                since_best += 1000
                if since_best >= early_stop_patience:
                    print(f"Early stop at step {step}")
                    break

    if best_state is not None:
        wm.load_state_dict(best_state)
    torch.save(
        {
            "state_dict": wm.state_dict(),
            "test_episode_ids": test_ids.tolist(),
        },
        output_checkpoint,
    )
    print(f"Saved in {output_checkpoint}, best val: {best_val:.4f}")


if __name__ == "__main__":
    arg_parser = argparse.ArgumentParser()
    arg_parser.add_argument("--data", default="data/highway_seed_0.npz")
    arg_parser.add_argument("--out", default="checkpoints/wm_highway_seed_0.pt")
    arg_parser.add_argument("--steps", type=int, default=200000)
    arg_parser.add_argument("--patience", type=int, default=5000)
    arg_parser.add_argument("--seed", type=int, default=0)
    args = arg_parser.parse_args()
    train(
        args.data,
        args.out,
        train_steps=args.steps,
        early_stop_patience=args.patience,
        seed=args.seed,
    )
