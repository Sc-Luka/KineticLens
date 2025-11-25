import torch
import math
from config import SimulationConfig as config


v0 = (torch.rand(config.N_SAMPLES) *
      (config.v0_range[1] - config.v0_range[0]) + config.v0_range[0]).to(config.device)
theta = (torch.rand(config.N_SAMPLES) *
         (config.theta_range[1] - config.theta_range[0]) + config.theta_range[0]).to(config.device)
m = (torch.rand(config.N_SAMPLES) *
     (config.m_range[1] - config.m_range[0]) + config.m_range[0]).to(config.device)
w = (torch.rand(config.N_SAMPLES) *
     (config.w_range[1] - config.w_range[0]) + config.w_range[0]).to(config.device)

X = torch.stack([v0, theta, m, w], dim=1).float().to(config.device)

X_mean = X.mean(dim=0, keepdim=True)
X_std = X.std(dim=0, keepdim=True)
X_norm = (X - X_mean) / X_std

theta_rad = theta * math.pi / 180


h_max = ((v0**2 * torch.sin(theta_rad)**2) / (2*config.g)) + \
    torch.randn(config.N_SAMPLES).to(config.device) * 0.1
d = ((v0**2 * torch.sin(2*theta_rad))/config.g + w) + \
    torch.randn(config.N_SAMPLES).to(config.device) * 0.1


Y = torch.stack([h_max, d], dim=1).float().to(config.device)

Y_mean = Y.mean(dim=0, keepdim=True)
Y_std = Y.std(dim=0, keepdim=True)


Y_norm = (Y - Y_mean) / Y_std
