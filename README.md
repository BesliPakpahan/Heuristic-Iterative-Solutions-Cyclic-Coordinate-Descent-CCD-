<div align="center">

<h1>🦾 Heuristic Iterative Solutions</h1>
<h2>Cyclic Coordinate Descent (CCD)</h2>
<h3>2D Inverse Kinematics Simulator</h3>

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-3.x-orange?logo=matplotlib&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-Active-brightgreen)
![Algorithm](https://img.shields.io/badge/Algorithm-CCD%20IK-blueviolet)

<br/>

<img src="demo.gif" alt="CCD Inverse Kinematics Demo" width="540"/>

*Click anywhere in the simulation window to move the target — the arm follows in real-time.*

</div>

---

## 📌 Overview

This project implements a **real-time 2D Inverse Kinematics (IK) solver** using the **Cyclic Coordinate Descent (CCD)** algorithm. Instead of specifying joint angles directly, you give the arm a **target position** and the algorithm iteratively adjusts every joint so the end-effector reaches it.

| Property | Value |
|---|---|
| **Algorithm** | Cyclic Coordinate Descent (CCD) |
| **Kinematics type** | 2D Inverse Kinematics |
| **Degrees of freedom** | 4 joints (configurable) |
| **Interactivity** | Click-to-move target |
| **Visualization** | Real-time Matplotlib animation |

---

## ✨ Features

- 🎯 **Interactive** — click anywhere in the window to relocate the target
- ⚡ **Real-time** — the arm chases the target frame-by-frame using CCD iterations
- 🔒 **Joint limits** — configurable angular constraints per joint
- 📊 **Live status** — iteration counter and Euclidean error displayed each frame
- 🗺️ **Reachability check** — targets outside total arm reach are projected onto the maximum radius
- 🧮 **Clean math** — uses dot product (angle magnitude) and 2D cross product (rotation direction)

---

## 🏗️ Architecture

```
┌──────────────────────────────────────────────────────┐
│                  run_simulation()                       │
│                                                          │
│  ┌───────────────┐      ┌─────────────────────────────┐ │
│  │  Mouse Click  │─────▶│  on_click()  →  new target  │ │
│  └───────────────┘      └─────────────────────────────┘ │
│                                      │                   │
│                                      ▼                   │
│  ┌─────────────────────────────────────────────────────┐ │
│  │            FuncAnimation  (every 140 ms)             │ │
│  │                                                       │ │
│  │   update(frame)                                       │ │
│  │      │                                                │ │
│  │      ├──▶  ccd_iteration()   ◀─── Core Algorithm     │ │
│  │      │        │                                       │ │
│  │      │        ├── for each joint (tip → base):        │ │
│  │      │        │      dot product  → angle magnitude   │ │
│  │      │        │      cross product → rotation sign    │ │
│  │      │        │      clamp → joint limit              │ │
│  │      │        └── forward_kinematics() → new points   │ │
│  │      │                                                │ │
│  │      └──▶  draw arm + target + status text           │ │
│  └─────────────────────────────────────────────────────┘ │
└──────────────────────────────────────────────────────┘
```

---

## 🧮 Mathematical Foundations

### Forward Kinematics — joint positions from angles

$$
\begin{aligned}
x_{k+1} &= x_k + L_k \cos\!\left(\textstyle\sum_{i=1}^{k}\theta_i\right) \\
y_{k+1} &= y_k + L_k \sin\!\left(\textstyle\sum_{i=1}^{k}\theta_i\right)
\end{aligned}
$$

### Euclidean Error

$$
e = \sqrt{(x_{\text{ee}} - x_{\text{target}})^2 + (y_{\text{ee}} - y_{\text{target}})^2}
$$

### Rotation Angle (Dot Product)

$$
\theta_{\text{rot}} = \cos^{-1}(\hat{u} \cdot \hat{v})
\quad\text{where}\quad
\hat{u} = \frac{\vec{v}_{\text{end}}}{\|\vec{v}_{\text{end}}\|},\;
\hat{v} = \frac{\vec{v}_{\text{target}}}{\|\vec{v}_{\text{target}}\|}
$$

### Rotation Direction (2D Cross Product)

$$
\text{sign} = \text{sign}(\hat{u}_x \hat{v}_y - \hat{u}_y \hat{v}_x)
$$

- $> 0$ → rotate counter-clockwise  
- $< 0$ → rotate clockwise

---

## 🔄 How CCD Works — Step by Step

```
For each animation frame:
  ┌─────────────────────────────────────────────────────────┐
  │  Start from the joint closest to the end-effector (tip)  │
  │                                                           │
  │  For joint j = (n-1) down to 0:                          │
  │    1. Compute vector:  joint → end-effector              │
  │    2. Compute vector:  joint → target                    │
  │    3. Normalize both vectors                             │
  │    4. dot  = u⃗ · v⃗              → rotation magnitude    │
  │    5. cross = u⃗ × v⃗             → rotation direction    │
  │    6. Δθ = acos(dot) × sign(cross) × gain               │
  │    7. θⱼ += Δθ   (clamped to angle_limit)               │
  │    8. Recompute forward kinematics                        │
  │                                                           │
  │  Repeat next frame until error < tolerance               │
  └─────────────────────────────────────────────────────────┘
```

---

## ⚙️ Key Parameters

| Parameter | Location | Default | Effect |
|---|---|---|---|
| `lengths` | `CCD.py:140` | `[2.0, 1.6, 1.2, 1.0]` | Segment lengths → total reach = 5.8 |
| `angles` | `CCD.py:142` | `[0.2, -0.5, 0.3, 0.1]` | Initial joint angles (radians) |
| `angle_limit` | `CCD.py:148` | `(-180, 180)` | Per-joint angular bounds |
| `rotation_gain` | `CCD.py:217` | `0.35` | Step size — lower = smoother, slower |
| `interval` | `CCD.py:241` | `140` ms | Animation tick speed |
| `max_steps` | `CCD.py:151` | `180` | Frames per animation cycle |
| `tolerance` | `CCD.py:153` | `0.01` | Error threshold to stop iterating |

> **Tuning tip:** Increase `rotation_gain` for faster convergence; decrease it for smoother, more natural-looking motion.

---

## ⚖️ CCD vs Optimization-Based IK

| Criterion | CCD (this project) | Optimization-Based (e.g. SQP) |
|---|---|---|
| **Implementation** | ✅ Simple | ❌ Complex |
| **Compute cost** | ✅ O(n²) per iteration, very fast | ❌ Higher — requires Jacobian/gradient |
| **Real-time** | ✅ Excellent | ⚠️ May need approximations |
| **Global optimum** | ❌ Not guaranteed | ✅ Better convergence guarantees |
| **Complex constraints** | ⚠️ Limited | ✅ Systematic constraint handling |
| **Suitable for** | Interactive demos, games, robotics prototyping | Precision control, multi-objective tasks |

---

## 🧩 Code Structure

```
TIM2/
├── CCD.py           # Main simulation (run this)
├── neumerical.py    # Numerical/reference utilities
├── gif_recorder.py  # Headless GIF recorder (demo.gif)
├── demo.gif         # Animated demo (used in README)
└── README.md        # This file
```

### Core Functions

| Function | Line | Description |
|---|---|---|
| `distance(a, b)` | 19 | Euclidean distance between two 2D points |
| `clamp(v, lo, hi)` | 29 | Clamp value to a range |
| `forward_kinematics(...)` | 41 | Compute joint positions from angles |
| `ccd_iteration(...)` | 61 | Run one full CCD pass (tip → base) |
| `run_simulation()` | 133 | Set up canvas, animation loop, mouse events |
| `on_click(event)` | 191 | Move target on mouse click |
| `update(frame)` | 207 | Per-frame: run CCD + redraw |

---

## 🚀 Getting Started

### Prerequisites

```bash
pip install matplotlib
```

### Run the Simulation

```bash
# Activate your virtual environment (if applicable)
source .venv/bin/activate

# Launch the interactive simulation
python CCD.py
```

### Controls

| Action | Effect |
|---|---|
| **Left-click** inside the plot | Move the target to cursor position |
| Close the window | Exit simulation |

---

## 📐 Complexity

- **Per-frame cost:** O(n²) — for each of `n` joints, forward kinematics is recomputed (O(n)), so a full CCD pass is O(n²).
- **Convergence:** Not guaranteed in a fixed number of iterations, but in practice converges quickly for n ≤ 10.
- **Real-time suitability:** Excellent for small-to-medium chains (n ≤ ~20) at standard animation framerates.

---

## 📝 License

This project is released under the [MIT License](https://opensource.org/licenses/MIT).

---

<div align="center">

Made with ❤️ · Semester 6 Legged Robot Project · TIM2

</div>
