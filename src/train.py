import torch
import torch.nn as nn
import torch.optim as optim
import dataset
from torch.optim.lr_scheduler import StepLR
from model import ProjectileMLP
from config import SimulationConfig as config


model = ProjectileMLP().to(config.device)

criterion = nn.MSELoss()
optimizer = optim.Adam(
    model.parameters(), lr=config.LEARNING_RATE, weight_decay=config.WEIGHT_DECAY)
scheduler = StepLR(optimizer, step_size=100, gamma=0.5)


for epoch in range(config.EPOCHS):

    pred = model(dataset.X_norm)
    loss = criterion(pred, dataset.Y_norm)

    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

    optimizer.step()
    scheduler.step()

    if (epoch + 1) % 10 == 0:
        print(f"Epoch [{epoch+1}] | Loss: {loss.item():.6f} | ")

print("Training finished.")

torch.save(model.state_dict(), "model/projectile_model.pth")
print("Model saved to projectile_model.pth")
