import torch
import torch.nn as nn


class MLP(nn.Module):
    def __init__(self, input_dim, output_dim, hidden=(256, 256, 256)):
        super().__init__()
        layers, d = [], input_dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.SiLU()]
            d = h
        layers += [nn.Linear(d, output_dim)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class PETSEnsemble(nn.Module):
    def __init__(self, obs_dim, act_dim, ensemble_size=5, hidden=(256, 256, 256)):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.mean_dim = obs_dim + 1
        self.log_std_dim = obs_dim + 1
        self.output_dim = self.mean_dim + self.log_std_dim
        self.members = nn.ModuleList(
            [
                MLP(obs_dim + act_dim, self.output_dim, hidden)
                for _ in range(ensemble_size)
            ]
        )

    def forward(self, obs, act):
        x = torch.cat([obs, act], dim=-1)
        return torch.stack([m(x) for m in self.members], dim=0)

    @torch.no_grad()
    def step(self, obs, act, sample=False, sample_ensemble=False):
        out = self.forward(obs, act)

        if sample_ensemble:
            E, B = out.shape[0], out.shape[1]
            idx = torch.randint(0, E, (B,), device=out.device)
            pred = out[idx, torch.arange(B, device=out.device)]
        else:
            pred = out.mean(0)

        mean = pred[..., : self.mean_dim]
        log_std = pred[..., self.mean_dim :].clamp(-6, 2)

        if sample:
            mean = mean + torch.randn_like(mean) * log_std.exp()

        delta_obs = mean[..., : self.obs_dim]
        reward = mean[..., self.obs_dim]
        next_obs = obs + delta_obs
        return next_obs, reward
