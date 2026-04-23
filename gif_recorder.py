"""gif_recorder.py

Records the CCD Inverse Kinematics simulation to an animated GIF (demo.gif).
Runs fully headless using the Agg backend — no display needed.
"""

import math
import io
import matplotlib
matplotlib.use("Agg")                        # headless — no GUI window
import matplotlib.pyplot as plt
from PIL import Image

# ── core CCD functions ────────────────────────────────────────────────────────

def _distance(a, b):
    return math.sqrt((b[0]-a[0])**2 + (b[1]-a[1])**2)

def _clamp(v, lo, hi):
    return max(lo, min(hi, v))

def _fk(bx, by, angles, lengths):
    """Forward kinematics: angles+lengths → list of joint positions."""
    pts = [(bx, by)]
    total = 0.0
    for ang, ln in zip(angles, lengths):
        total += ang
        pts.append((pts[-1][0] + ln*math.cos(total),
                    pts[-1][1] + ln*math.sin(total)))
    return pts

def _ccd_step(angles, lengths, target, bx, by, gain=0.40):
    """One CCD pass from tip to base. Returns updated angles and joint points."""
    pts = _fk(bx, by, angles, lengths)
    ee  = pts[-1]
    for j in range(len(angles)-1, -1, -1):
        jp = pts[j]
        ex, ey = ee[0]-jp[0], ee[1]-jp[1]
        tx, ty = target[0]-jp[0], target[1]-jp[1]
        el = math.sqrt(ex*ex + ey*ey)
        tl = math.sqrt(tx*tx + ty*ty)
        if el < 1e-9 or tl < 1e-9:
            continue
        ex /= el; ey /= el
        tx /= tl; ty /= tl
        dot  = _clamp(ex*tx + ey*ty, -1.0, 1.0)
        rot  = math.acos(dot)
        if ex*ty - ey*tx < 0:
            rot = -rot
        angles[j] = _clamp(angles[j] + rot*gain, -math.pi, math.pi)
        pts = _fk(bx, by, angles, lengths)
        ee  = pts[-1]
    return angles, pts

# ── simulation parameters ─────────────────────────────────────────────────────

BASE    = (0.0, 0.0)
LENGTHS = [2.0, 1.6, 1.2, 1.0]
angles  = [0.2, -0.5, 0.3, 0.1]          # mutable, updated each step

# Waypoints the arm will chase in order
WAYPOINTS = [
    (4.0,  2.0),
    (2.5,  4.5),
    (-3.0, 3.0),
    (-4.0,-1.0),
    (1.5, -4.0),
    (3.5, -2.5),
    (4.0,  1.5),   # loop back close to start
]

STEPS_PER_TARGET = 30
TOTAL_FRAMES     = len(WAYPOINTS) * STEPS_PER_TARGET

# ── colours ───────────────────────────────────────────────────────────────────

BG_COLOR    = "#0d1117"
GRID_COLOR  = "#21262d"
JOINT_COLOR = "#e3b341"
EE_COLOR    = "#f78166"
TGT_COLOR   = "#3fb950"
TEXT_COLOR  = "#c9d1d9"
TRACE_COLOR = "#388bfd"

# ── capture frames ─────────────────────────────────────────────────────────────

frames: list[Image.Image] = []
ee_trace: list[tuple]     = []

print(f"Recording {TOTAL_FRAMES} frames …")

for frame_idx in range(TOTAL_FRAMES):
    wp_idx     = frame_idx // STEPS_PER_TARGET
    step_in_wp = frame_idx %  STEPS_PER_TARGET
    target     = WAYPOINTS[wp_idx]

    angles, pts = _ccd_step(angles, LENGTHS, target, BASE[0], BASE[1])

    ee_trace.append(pts[-1])
    if len(ee_trace) > 80:
        ee_trace.pop(0)

    # ── draw ──────────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(6, 6), facecolor=BG_COLOR)
    ax.set_facecolor(BG_COLOR)
    ax.set_xlim(-5.5, 5.5)
    ax.set_ylim(-5.5, 5.5)
    ax.set_aspect("equal")
    ax.grid(True, color=GRID_COLOR, linewidth=0.6)
    ax.tick_params(colors=TEXT_COLOR)
    for spine in ax.spines.values():
        spine.set_edgecolor(GRID_COLOR)

    # fading end-effector trail
    if len(ee_trace) > 1:
        for i in range(1, len(ee_trace)):
            alpha = (i / len(ee_trace)) * 0.6
            ax.plot([ee_trace[i-1][0], ee_trace[i][0]],
                    [ee_trace[i-1][1], ee_trace[i][1]],
                    color=TRACE_COLOR, linewidth=1.4, alpha=alpha)

    # arm segments (gradient blue → red)
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    n  = len(xs) - 1
    for i in range(n):
        t = i / max(1, n-1)
        r = int(0x58 + t*(0xf7-0x58))
        g = int(0xa6 + t*(0x81-0xa6))
        b = int(0xff + t*(0x66-0xff))
        seg_col = "#{:02x}{:02x}{:02x}".format(
            _clamp(r,0,255), _clamp(g,0,255), _clamp(b,0,255))
        ax.plot(xs[i:i+2], ys[i:i+2],
                color=seg_col, linewidth=6, solid_capstyle="round")

    # base (square marker)
    ax.plot(xs[0], ys[0], "s", color="#8b949e", markersize=12, zorder=6)
    # joints
    ax.plot(xs[1:-1], ys[1:-1], "o", color=JOINT_COLOR,
            markersize=9, zorder=7)
    # end-effector
    ax.plot(xs[-1], ys[-1], "o", color=EE_COLOR,
            markersize=13, markeredgecolor="white", markeredgewidth=1.5, zorder=8)

    # target star
    ax.plot(target[0], target[1], "*", color=TGT_COLOR,
            markersize=20, markeredgecolor="white", markeredgewidth=1, zorder=9)
    ax.annotate("Target", xy=target,
                xytext=(target[0]+0.3, target[1]+0.3),
                color=TGT_COLOR, fontsize=8.5, fontweight="bold")

    # status box
    err = _distance(pts[-1], target)
    ax.text(0.02, 0.98,
            f"  Frame         : {frame_idx+1:>3}/{TOTAL_FRAMES}\n"
            f"  CCD Iteration : {step_in_wp+1:>3}/{STEPS_PER_TARGET}\n"
            f"  Error         : {err:>7.4f}\n"
            f"  Waypoint      : {wp_idx+1}/{len(WAYPOINTS)}",
            transform=ax.transAxes, va="top",
            fontsize=8.5, color=TEXT_COLOR, fontfamily="monospace",
            bbox=dict(boxstyle="round,pad=0.45",
                      facecolor="#161b22", edgecolor=GRID_COLOR, alpha=0.90))

    ax.set_title("CCD Inverse Kinematics  —  2D Simulation",
                 color=TEXT_COLOR, fontsize=11, fontweight="bold", pad=10)
    ax.set_xlabel("X axis", color="#8b949e", fontsize=8)
    ax.set_ylabel("Y axis", color="#8b949e", fontsize=8)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=95,
                bbox_inches="tight", facecolor=BG_COLOR)
    plt.close(fig)
    buf.seek(0)
    frames.append(Image.open(buf).copy())
    buf.close()

    if (frame_idx+1) % 30 == 0:
        print(f"  ✔  frame {frame_idx+1}/{TOTAL_FRAMES}")

# ── save GIF ─────────────────────────────────────────────────────────────────

out = "demo.gif"
frames[0].save(
    out,
    save_all=True,
    append_images=frames[1:],
    loop=0,
    duration=75,          # ms per frame  ≈ 13 fps
    optimize=True,
)
print(f"\n✅  Saved  →  {out}   ({len(frames)} frames, ~{len(frames)*75//1000}s loop)")
