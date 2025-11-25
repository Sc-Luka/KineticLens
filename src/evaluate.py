import torch
import numpy as np
import time
import dataset
from model import ProjectileMLP
from config import SimulationConfig as config


def evaluation():
    model = ProjectileMLP().to(config.device)
    try:
        model.load_state_dict(torch.load(
            "model/projectile_model.pth", weights_only=True))
        model.eval()
    except Exception as e:
        print(f"Error loading model weights: {e}")
        exit()

    np.random.seed(int(time.time()))
    v0 = np.random.uniform(10, 50, config.TEST_SAMPLES)
    theta = np.random.uniform(0, 90, config.TEST_SAMPLES)
    mass = np.random.uniform(1, 25, config.TEST_SAMPLES)
    wind = np.random.uniform(-5, 5, config.TEST_SAMPLES)

    test_inputs = torch.tensor(
        np.stack([v0, theta, mass, wind], axis=1),
        dtype=torch.float32
    ).to(config.device)

    with torch.no_grad():
        X_test_norm = (test_inputs - dataset.X_mean) / dataset.X_std
        Y_pred_norm = model(X_test_norm)
        Y_pred_physical = (Y_pred_norm * dataset.Y_std) + dataset.Y_mean

    pred_h = Y_pred_physical[:, 0]
    pred_d = Y_pred_physical[:, 1]

    v0_t = test_inputs[:, 0]
    theta_rad = torch.deg2rad(test_inputs[:, 1])
    wind_t = test_inputs[:, 3]

    actual_h = (v0_t**2 * torch.sin(theta_rad)**2) / (2 * config.g)
    actual_d = (v0_t**2 * torch.sin(2 * theta_rad)) / config.g + wind_t

    actual_norm = (torch.stack([actual_h, actual_d],
                   dim=1) - dataset.Y_mean) / dataset.Y_std
    test_loss = torch.nn.functional.mse_loss(Y_pred_norm, actual_norm)

    return (pred_h.cpu().numpy(), pred_d.cpu().numpy(),
            actual_h.cpu().numpy(), actual_d.cpu().numpy(),
            config.TEST_SAMPLES, test_loss.item(),
            v0, theta, mass, wind)
