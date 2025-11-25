import torch


class SimulationConfig:
    # --- Physics constants ---
    g = 9.81                        # Gravity (m/s²)

    # --- Input ranges ---
    v0_range = [10, 50]             # Initial velocity (m/s)
    theta_range = [0, 90]           # Launch angle (degrees)
    m_range = [1, 25]               # Mass (kg)
    w_range = [-5, 5]               # Wind factor

    # --- Dataset / sampling ---
    N_SAMPLES = 200_000             # Training dataset size
    TEST_SAMPLES = 25               # Number of random test samples

    # --- Device ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # --- Training hyperparameters ---
    EPOCHS = 300                     # Number of training epochs
    LEARNING_RATE = 0.001            # Optimizer learning rate
    WEIGHT_DECAY = 1e-4              # prevents overfitting.
    TRAJECTORY_SAMPLES = 5           # Number trajectory
