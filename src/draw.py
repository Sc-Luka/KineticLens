import matplotlib.pyplot as plt
import numpy as np
from config import SimulationConfig as config


def calculate_trajectory(v0, theta_deg):

    theta_rad = np.deg2rad(theta_deg)

    T = (2 * v0 * np.sin(theta_rad)) / config.g

    t = np.linspace(0, T, num=100)

    x = v0 * np.cos(theta_rad) * t
    y = v0 * np.sin(theta_rad) * t - 0.5 * config.g * t**2

    return x, y, T


def predicted_trajectory_curve(H, D, num_points=200):
    x = np.linspace(0, D, num_points)
    y = -4 * H / (D ** 2) * x * (x - D)
    return x, y


def draw(pred_h, pred_d, actual_h, actual_d, TEST_SAMPLES, loss,
         v0_list=None, theta_list=None, mass_list=None, wind_list=None, sample_indices=None):

    if sample_indices is None:
        sample_indices = range(min(3, TEST_SAMPLES))

    indices = np.arange(TEST_SAMPLES)

    fig = plt.figure(figsize=(18, 10))
    plt.suptitle(f"Model Evaluation — Normalized MSE: {loss:.6f}", fontsize=16)

    height_errors = np.array(pred_h) - np.array(actual_h)
    distance_errors = np.array(pred_d) - np.array(actual_d)

    # -------- Plot 1: Max Height Comparison --------
    ax1 = plt.subplot(2, 3, 1)
    ax1.set_facecolor('#8b8a8a')

    plt.plot(indices, actual_h, color='blue',
             alpha=0.4, linestyle='--', linewidth=1)
    plt.plot(indices, pred_h, color='red',
             alpha=0.4, linestyle='--', linewidth=1)
    plt.scatter(indices, actual_h, color='blue',
                s=50, alpha=0.8, label='Actual h')
    plt.scatter(indices, pred_h, color='red', marker='x', s=50, label='Pred h')

    plt.title("Max Height Comparison")
    plt.xlabel("Sample Index")
    plt.ylabel("Height (m)")
    plt.grid(True, linestyle=':', alpha=0.7)
    plt.legend()

    # -------- Plot 2: Range Comparison --------
    ax2 = plt.subplot(2, 3, 2)
    ax2.set_facecolor('#8b8a8a')

    plt.plot(indices, actual_d, color='green',
             alpha=0.4, linestyle='--', linewidth=1)
    plt.plot(indices, pred_d, color='darkorange',
             alpha=0.4, linestyle='--', linewidth=1)
    plt.scatter(indices, actual_d, color='green',
                s=50, alpha=0.8, label='Actual d')
    plt.scatter(indices, pred_d, color='darkorange',
                marker='x', s=50, label='Pred d')

    plt.title("Range Comparison")
    plt.xlabel("Sample Index")
    plt.ylabel("Distance (m)")
    plt.grid(True, linestyle=':', alpha=0.7)
    plt.legend()

    # -------- Plot 3: Error Distribution --------
    ax3 = plt.subplot(2, 3, 3)
    ax3.set_facecolor('#8b8a8a')

    all_errors = np.concatenate([height_errors, distance_errors])
    bins = np.linspace(all_errors.min(), all_errors.max(), 20)

    plt.hist(height_errors, bins=bins, alpha=0.8, histtype='stepfilled',
             label=f'Height Error (μ={np.mean(height_errors):.3f})', color='tab:blue')
    plt.hist(distance_errors, bins=bins, alpha=0.6,
             label=f'Distance Error (μ={np.mean(distance_errors):.3f})', color='tab:orange')

    plt.axvline(0, color='black', linestyle='--', linewidth=1)
    plt.title("Error Distribution (Predicted - Actual)")
    plt.xlabel("Error (m)")
    plt.ylabel("Frequency")
    plt.grid(True, linestyle=':', alpha=0.7)
    plt.legend()

    # -------- Plot 6: Residual Plot --------
    ax6 = plt.subplot(2, 3, 6)
    ax6.set_facecolor('#8b8a8a')

    plt.scatter(pred_h, height_errors, color='tab:blue', alpha=0.6, s=20)
    plt.scatter(pred_d, distance_errors, color='tab:orange', alpha=0.6, s=20)

    plt.axhline(0, color='black', linestyle='-', linewidth=1)
    plt.axhline(np.mean(height_errors), color='tab:blue',
                linestyle='--', linewidth=1)
    plt.axhline(np.mean(distance_errors), color='tab:orange',
                linestyle='--', linewidth=1)

    plt.title("Residual Analysis (Error vs. Predicted Value)")
    plt.xlabel("Predicted Value (m)")
    plt.ylabel("Residual Error (Predicted - Actual)")
    plt.grid(True, linestyle=':', alpha=0.7)

    # -------- Trajectory Plots --------
    if v0_list is not None and theta_list is not None:

        for i, sample_idx in enumerate(sample_indices[:2]):
            ax = plt.subplot(2, 3, 4 + i)
            ax.set_facecolor('#8b8a8a')

            if sample_idx < len(v0_list):

                v0 = v0_list[sample_idx]
                theta = theta_list[sample_idx]
                wind = wind_list[sample_idx] if wind_list is not None else 0
                mass = mass_list[sample_idx] if mass_list is not None else 1

                # Ideal physics trajectory
                x_ideal, y_ideal, T_ideal = calculate_trajectory(v0, theta)
                theta_rad = np.deg2rad(theta)

                actual_range_pure = (v0**2 * np.sin(2 * theta_rad)) / config.g
                actual_max_height_pure = (
                    v0**2 * np.sin(theta_rad)**2) / (2 * config.g)

                pred_range = float(pred_d[sample_idx])
                pred_max_height = float(pred_h[sample_idx])

                # ---- Ideal curve
                plt.plot(x_ideal, y_ideal, 'b-', linewidth=2,
                         alpha=0.7, label='Ideal Trajectory')

                # ---- PREDICTED TRAJECTORY CURVE (NEW)
                x_pred, y_pred = predicted_trajectory_curve(
                    pred_max_height, pred_range)
                plt.plot(x_pred, y_pred, 'r--', linewidth=2,
                         alpha=0.9, label='Predicted Trajectory')

                # Key points: ideal
                max_h_idx = np.argmax(y_ideal)
                plt.scatter(x_ideal[max_h_idx], y_ideal[max_h_idx], color='blue', s=80,
                            label=f'Ideal Max H: {actual_max_height_pure:.1f}m')
                plt.scatter(actual_range_pure, 0, color='cyan', s=80,
                            label=f'Ideal Range: {actual_range_pure:.1f}m')

                # Actual physics output
                plt.scatter(actual_d[sample_idx], 0, color='green', s=100, marker='*',
                            label=f'Actual Range: {actual_d[sample_idx]:.1f}m')
                plt.scatter(actual_d[sample_idx]/2, actual_h[sample_idx], color='green', s=100, marker='*',
                            label=f'Actual Max H: {actual_h[sample_idx]:.1f}m')

                # Predicted output markers
                plt.scatter(pred_range, 0, color='red', s=100, marker='X',
                            label=f'Pred Range: {pred_range:.1f}m')
                plt.scatter(pred_range/2, pred_max_height, color='red', s=100, marker='X',
                            label=f'Pred Max H: {pred_max_height:.1f}m')

                # Wind arrow
                if wind != 0:
                    wind_color = 'red' if wind > 0 else 'blue'
                    plt.arrow(actual_d[sample_idx]/2, actual_h[sample_idx]*1.1, wind/2, 0,
                              head_width=actual_h[sample_idx]*0.05, head_length=abs(wind)/4,
                              fc=wind_color, ec=wind_color)

                plt.title(
                    f"Sample {sample_idx}\nv₀={v0:.1f}m/s, θ={theta:.1f}°, m={mass:.1f}kg")
                plt.xlabel("Distance (m)")
                plt.ylabel("Height (m)")
                plt.grid(True, linestyle=':', alpha=0.6)
                plt.legend(fontsize=7)

                max_height = max(
                    np.max(y_ideal), actual_h[sample_idx], pred_max_height)
                max_range = max(actual_range_pure,
                                actual_d[sample_idx], pred_range)

                plt.ylim(0, max_height * 1.2)
                plt.xlim(0, max_range * 1.1)

    plt.tight_layout()
    plt.show()
