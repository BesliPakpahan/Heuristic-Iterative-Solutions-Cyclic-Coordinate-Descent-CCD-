"""neumerical.py

Simulasi Inverse Kinematics 2D dengan metode Numerical Solutions: Optimization-Based.

Catatan:
- Nilai parameter utama disamakan dengan CCD.py.
- Metode update sudut diganti dari CCD ke optimisasi numerik (projected gradient descent).
"""

import math
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation


def distance(point_a, point_b):
    dx = point_b[0] - point_a[0]
    dy = point_b[1] - point_a[1]
    return math.sqrt(dx * dx + dy * dy)


def clamp(value, minimum, maximum):
    if value < minimum:
        return minimum
    if value > maximum:
        return maximum
    return value


def forward_kinematics(base_x, base_y, angles, lengths):
    points = [(base_x, base_y)]
    total_angle = 0.0
    for angle, length in zip(angles, lengths):
        total_angle += angle
        new_x = points[-1][0] + length * math.cos(total_angle)
        new_y = points[-1][1] + length * math.sin(total_angle)
        points.append((new_x, new_y))
    return points


def objective(angles, lengths, target, base_x, base_y):
    # Objective sederhana: minimasi error kuadrat posisi end-effector ke target.
    points = forward_kinematics(base_x, base_y, angles, lengths)
    end_effector = points[-1]
    dx = end_effector[0] - target[0]
    dy = end_effector[1] - target[1]
    return dx * dx + dy * dy


def numerical_gradient(angles, lengths, target, base_x, base_y, epsilon=1e-6):
    grad = [0.0] * len(angles)
    for i in range(len(angles)):
        original = angles[i]

        angles[i] = original + epsilon
        plus = objective(angles, lengths, target, base_x, base_y)

        angles[i] = original - epsilon
        minus = objective(angles, lengths, target, base_x, base_y)

        angles[i] = original
        grad[i] = (plus - minus) / (2.0 * epsilon)

    return grad


def optimization_iteration(
    angles,
    lengths,
    target,
    base_x,
    base_y,
    angle_limit=None,
    learning_rate=0.08,
    inner_steps=8,
):
    # Satu frame animasi menjalankan beberapa langkah gradient descent.
    for _ in range(inner_steps):
        grad = numerical_gradient(angles, lengths, target, base_x, base_y)

        for i in range(len(angles)):
            angles[i] -= learning_rate * grad[i]
            if angle_limit is not None:
                lower_bound, upper_bound = angle_limit
                angles[i] = clamp(angles[i], lower_bound, upper_bound)

    points = forward_kinematics(base_x, base_y, angles, lengths)
    return angles, points


def run_simulation():
    # Nilai dibuat sama dengan CCD.py.
    base_x = 0.0
    base_y = 0.0

    lengths = [2.0, 1.6, 1.2, 1.0]
    angles = [0.2, -0.5, 0.3, 0.1]

    target_state = {"x": 4.0, "y": 3.0}
    angle_limit = (-180, 180)

    max_steps = 180
    tolerance = 0.01

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-5, 5)
    ax.set_ylim(-5, 5)
    ax.grid(True, linestyle="--", alpha=0.4)

    arm_line, = ax.plot([], [], "o-", linewidth=4, markersize=8)
    target_point, = ax.plot([], [], "r*", markersize=15)
    status_text = ax.text(0.02, 0.98, "", transform=ax.transAxes, va="top")

    total_length = sum(lengths)
    target_distance = distance((base_x, base_y), (target_state["x"], target_state["y"]))

    if target_distance > total_length:
        scale = total_length / target_distance
        target_state["x"] = base_x + (target_state["x"] - base_x) * scale
        target_state["y"] = base_y + (target_state["y"] - base_y) * scale

    state = {"step": 0, "reached": False}

    def on_click(event):
        if event.inaxes != ax:
            return
        target_state["x"] = float(event.xdata)
        target_state["y"] = float(event.ydata)
        state["step"] = 0
        state["reached"] = False

    fig.canvas.mpl_connect("button_press_event", on_click)

    def update(frame):
        nonlocal angles
        target = (target_state["x"], target_state["y"])

        if state["reached"]:
            points = forward_kinematics(base_x, base_y, angles, lengths)
        else:
            angles, points = optimization_iteration(
                angles,
                lengths,
                target,
                base_x,
                base_y,
                angle_limit=angle_limit,
                learning_rate=0.08,
                inner_steps=8,
            )

        xs = [point[0] for point in points]
        ys = [point[1] for point in points]
        arm_line.set_data(xs, ys)
        target_point.set_data([target[0]], [target[1]])

        current_error = distance(points[-1], target)
        if current_error <= tolerance:
            current_error = 0.0
            state["reached"] = True
        status_text.set_text(
            f"Optimization Iteration: {state['step']}\nError: {current_error:.4f}\nTolerance: {tolerance}"
        )

        if not state["reached"]:
            state["step"] += 1
        return arm_line, target_point, status_text

    animation = FuncAnimation(fig, update, frames=max_steps, interval=140, blit=False, repeat=True)
    ax.set_title("Simulasi Numerical Optimization-Based IK 2D")
    plt.show()


if __name__ == "__main__":
    run_simulation()
