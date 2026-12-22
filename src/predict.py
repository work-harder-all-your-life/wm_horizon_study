import os
import csv
import numpy as np
import torch
from src.world_model.pets import PETSEnsemble
from src.metrics.metrics import prediction_mse

H_GRID = [1, 2, 3, 5, 10, 20, 50]
H_MAX = max(H_GRID)

os.makedirs("results", exist_ok=True)

rows = []
full_curves = {}

for scenario in ["low", "high"]:
    for seed in [0, 1, 2]:
        data_path = f"data/highway_{scenario}_seed_{seed}.npz"
        checkpoint_path = f"checkpoints/wm_highway_{scenario}_seed_{seed}.pt"

        d = np.load(data_path)
        wm = PETSEnsemble(obs_dim=d["obs"].shape[1], act_dim=d["action"].shape[1])

        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        wm.load_state_dict(checkpoint["state_dict"])
        test_ids = checkpoint["test_episode_ids"]

        full_curve = prediction_mse(wm, d, H=H_MAX, episode_ids=test_ids)
        full_curves[(scenario, seed)] = full_curve

        print(f"\nScenario: {scenario}, seed: {seed} | test_ep={len(test_ids)}")
        for H in H_GRID:
            curve_h = full_curve[:H]
            row = {
                "scenario": scenario,
                "seed": seed,
                "H": H,
                "mse_k1": float(curve_h[0]),
                "mse_kH": float(curve_h[-1]),
                "mse_mean": float(np.mean(curve_h)),
            }
            rows.append(row)
            print(
                f'    H={H:>2} | mse(k=1): {row["mse_k1"]:.5f} '
                f'| MSE(k=H): {row["mse_kH"]:.5f} | mean: {row["mse_mean"]:.5f}'
            )

output_csv = "results/prediction_mse_summary.csv"
with open(output_csv, "w") as file:
    w = csv.DictWriter(
        file, fieldnames=["scenario", "seed", "H", "mse_k1", "mse_kH", "mse_mean"]
    )
    w.writeheader()
    w.writerows(rows)
print(f"\nSaved in {output_csv}")

full_csv = "results/prediction_mse_full_curves.csv"
with open(full_csv, "w") as file:
    w = csv.writer(file)
    w.writerow(["scenario", "seed", "k", "mse"])
    for (scenario, seed), curve in full_curves.items():
        for k, v in enumerate(curve, start=1):
            w.writerow([scenario, seed, k, float(v)])
print(f"\nSaved in {full_csv}")
