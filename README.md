# 🚀 KineticLens: Physics-Informed Neural Network for Projectile Motion  
**Predicting projectile trajectories with 99.9% accuracy using PINNs + PyTorch**

KineticLens is a **Physics-Informed Neural Network (PINN)** designed to model classical projectile motion, including real-world factors such as **mass**, **wind**, and non-linear kinematics.  
The goal: replace complex analytical equations with a fast, highly accurate, data-driven model.

---

## 🎯 Project Highlights

### 🔥 Near-Perfect Prediction Accuracy  
The model achieves a **0.000789 normalized MSE on unseen test data**, delivering over **99.9% fidelity** when predicting:

- Maximum height  
- Horizontal range  
- Trajectory shape  

This demonstrates a neural network learning physics-level behavior without explicitly encoding equations.

---

## 🧠 Model Architecture

A custom deep MLP built in PyTorch:

Input (4) → 128 → 256 → 128 → 64 → Output (2)

**Activation:** GELU  
**Loss Function:** MSE  
**Training Samples:** 200,000 simulated projectiles (fully normalized)

The architecture is designed to learn trigonometric, quadratic, and multi-variable dependencies present in projectile motion.

---

## 📊 Output Visualization

The repository includes sample plots showing:

- **Predicted vs. True trajectories**  
- **Residual patterns**  
- **Bias correction applied to Range predictions**  

These visualizations confirm the model’s precision and reliability across diverse launch conditions.

---

## 🧪 Bias Correction

Residual analysis revealed a slight systematic bias (≈ –0.355) in the range output.  
A **post-processing bias correction** was introduced to center predictions, removing the systematic drift and improving stability.

---

## 💻 Training Hardware

All experiments were trained **at home on a modest GPU**, *not* a 3060 Ti.  
This demonstrates that physics-accurate deep learning models can be built efficiently even without high-end hardware.

---

## 📄 Documentation

The repository includes:

- Full **PDF report** with methodology, math, experiment design, and evaluation  
- Training pipeline  
- Dataset generation scripts  
- Model definitions  
- Visualization tools  

---

## 🚀 Why This Matters

KineticLens shows how machine learning can:

- Simplify traditionally complex physics modeling  
- Enable fast simulations for robotics, aerospace, and games  
- Offer interpretable predictions grounded in real physics  
- Run efficiently on consumer hardware  

---

## 🧩 Tech Stack

- **Python**  
- **PyTorch**  
- **NumPy**  
- **Matplotlib**  
- **Physics-informed data generation**
