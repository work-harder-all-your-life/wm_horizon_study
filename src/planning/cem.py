import torch


@torch.no_grad()
def cem_plan(
    wm, obs, H, pop=200, iters=5, elite=20, act_low=-1.0, act_high=1.0, act_dim=2
):
    device = next(wm.parameters()).device
    obs_b = obs.unsqueeze(0).to(device)
    mu = torch.zeros(H, act_dim, device=device)
    sigma = torch.ones(H, act_dim, device=device) * 0.5

    for _ in range(iters):
        actions = mu + sigma * torch.randn(pop, H, act_dim, device=device)
        actions = actions.clamp(act_low, act_high)

        current = obs_b.expand(pop, -1).clone()
        total = torch.zeros(pop, device=device)

        for i in range(H):
            a_i = actions[:, i, :]
            current, r = wm.step(current, a_i, sample=False)
            total += r
        top = total.topk(elite).indices
        mu = actions[top].mean(0)
        sigma = actions[top].std(0) + 1e-3
    return mu[0]
