"""
Clean concentric-arc overtake simulation with unified parameters.

Road:
    Two concentric circular lanes centred at (0, 0)

        R_inner = R - lane_sep/2    # truck lane
        R_outer = R + lane_sep/2    # ego + oncoming B lane

Parameterisation:
    s = arc-length along the lane
    theta(s) = -pi/2 + s / R

    x = R cos(theta)
    y = R sin(theta)
    psi = theta + pi/2       # heading along increasing s

Vehicles:
    Truck T : inner lane (R_inner), +s direction
    Ego A   : outer lane (R_outer), +s direction
    Car B   : outer lane (R_outer), -s direction (oncoming)

Abort model (ego):
    Stage 1: Brake on outer lane with steering matched to R_outer,
             decel = abort_params.decel_stage1.
             When ego-front is within early_merge_offset [m] of T-rear along
             the local tangent, switch to Stage 2.

    Stage 2: Gradually increase steering to max_steer_deg over
             steering_ramp_time seconds (smooth cosine ramp),
             no extra braking. When radius <= R_inner + r_margin,
             switch to Stage 3 (animation only) or declare success
             (deadline).

    Stage 3 (animation only): Pure pursuit towards inner lane centreline
             with lookahead distance; just for a clean-looking merge.

Deadline:
    For each candidate bail_slot (checked backwards), simulate Stage1+2+3 with
    T on inner lane and B on outer. If ego reaches R_inner+r_margin and no
    collision occurs through the simulation horizon, that bail_slot is SAFE.
    Last SAFE bail_slot is the deadline.

Animation:
    - Before bail: A, T, B move using Ackermann bicycle model (constant speeds)
    - After bail: A, T, B follow the precomputed abort trajectory
                  (Stage1+2+3). Ego speed is taken from this trajectory.
"""

from __future__ import annotations
from math import e
import numpy as np
from ProtocolBase import acrlnc_overtake, sr_arq_overtake
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib import animation, patches
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.animation import PillowWriter
from dataclasses import dataclass

seed = 5
np.random.seed(seed)

# ======================================================================
# Geometry helpers
# ======================================================================

def lane_theta(s: float, r: float) -> float:
    """Angle on circle for given arc length s and radius r."""
    return -np.pi / 2.0 + s / r


def lane_xy(r: float, s: float, cx: float = 0.0, cy: float = 0.0):
    """World (x, y) on a circle of radius r at arc length s."""
    th = lane_theta(s, r)
    x = cx + r * np.cos(th)
    y = cy + r * np.sin(th)
    return x, y


def yaw_on_lane(r: float, s: float) -> float:
    """Heading along lane direction (increasing s)."""
    th = lane_theta(s, r)
    return th + np.pi / 2.0


# ======================================================================
# Drawing helpers
# ======================================================================

def make_block(ax, L, W, color, z=7):
    """Rectangle footprint; local +y is forward, +x is left."""
    rect = patches.Rectangle(
        (-W / 2.0, -L / 2.0), W, L,
        linewidth=2.0, edgecolor="black",
        facecolor=color, zorder=z
    )
    ax.add_patch(rect)
    return rect


def set_pose(ax, rect, x, y, yaw_patch):
    rect.set_transform(
        plt.matplotlib.transforms.Affine2D()
        .rotate(yaw_patch)
        .translate(x, y)
        + ax.transData
    )


# ======================================================================
# Collision (OBB)
# ======================================================================

def rect_corners(x: float, y: float, yaw_patch: float, L: float, W: float):
    c_local = np.array([
        [-W / 2.0, -L / 2.0],
        [-W / 2.0, +L / 2.0],
        [+W / 2.0, +L / 2.0],
        [+W / 2.0, -L / 2.0],
    ])
    ca = np.cos(yaw_patch)
    sa = np.sin(yaw_patch)
    Rm = np.array([[ca, -sa],
                   [sa,  ca]])
    corners = (Rm @ c_local.T).T
    corners[:, 0] += x
    corners[:, 1] += y
    return corners


def _proj(corners: np.ndarray, axis: np.ndarray):
    p = corners @ axis
    return p.min(), p.max()


def obb_intersect(x1, y1, yaw1, L1, W1, x2, y2, yaw2, L2, W2):
    c1 = rect_corners(x1, y1, yaw1, L1, W1)
    c2 = rect_corners(x2, y2, yaw2, L2, W2)

    axes = []
    for c in (c1, c2):
        for i in range(4):
            p1 = c[i]
            p2 = c[(i + 1) % 4]
            edge = p2 - p1
            n = np.array([-edge[1], edge[0]], dtype=float)
            norm = np.linalg.norm(n)
            if norm < 1e-9:
                continue
            n /= norm
            axes.append(n)

    for axis in axes:
        a1, b1 = _proj(c1, axis)
        a2, b2 = _proj(c2, axis)
        if b1 < a2 or b2 < a1:
            return False
    return True


# ======================================================================
# Dynamics
# ======================================================================

def step_ackermann(x, y, psi, v, delta, a, L_wb, dt):
    """Single bicycle model step."""
    v_new = max(0.0, v + a * dt)
    psi_new = psi + (v_new / L_wb) * np.tan(delta) * dt
    x_new = x + v_new * np.cos(psi_new) * dt
    y_new = y + v_new * np.sin(psi_new) * dt
    return x_new, y_new, psi_new, v_new


def lane_delta(L_wb: float, R: float, direction: int) -> float:
    """
    Steering angle that yields curvature 1/R for bicycle model.
    direction: +1 CCW, -1 CW
    """
    return direction * np.arctan(L_wb / R)


# ======================================================================
# Unified abort parameters
# ======================================================================

@dataclass
class AbortParams:
    decel_stage1: float = 6.0         # braking in stage 1 [m/s^2]
    early_merge_offset: float = 1.5   # start steering when A-front is this
                                      # many meters *ahead* of T-rear along tangent
    max_steer_deg: float = 30.0       # target steering in stage 2
    steering_ramp_time: float = 0.7   # time to ramp from delta1 to max [s]
    r_margin: float = 0.25            # tolerance on inner lane radius [m]
    require_all_corners_inner: bool = True  # also require full footprint in inner lane
    lane_boundary_margin: float = 0.10      # margin from lane boundary radius R [m]
    lookahead: float = 15.0           # pure-pursuit lookahead [m]
    extra_time: float = 4.0           # horizon extension for deadline [s]


# ======================================================================
# Abort sim for deadline
# ======================================================================

def rollout_to_bail_slot(
    bail_slot: int,
    *,
    dt: float,
    R_inner: float,
    R_outer: float,
    sA0: float,
    sT0: float,
    sB0: float,
    vA0: float,
    vT0: float,
    vB0: float,
    car_L: float,
    truck_L: float,
):
    """
    Roll the initial scenario forward to bail_slot using Ackermann lane-following.
    """
    dt = float(dt)

    L_wb_A = 0.6 * car_L
    L_wb_T = 0.6 * truck_L
    L_wb_B = 0.6 * car_L

    xA, yA = lane_xy(R_outer, sA0)
    xT, yT = lane_xy(R_inner, sT0)
    xB, yB = lane_xy(R_outer, sB0)

    psiA = yaw_on_lane(R_outer, sA0)
    psiT = yaw_on_lane(R_inner, sT0)
    psiB = yaw_on_lane(R_outer, sB0) + np.pi

    vA = float(vA0)
    vT = float(vT0)
    vB = float(vB0)

    deltaA_lane = lane_delta(L_wb_A, R_outer, +1)
    deltaT_lane = lane_delta(L_wb_T, R_inner, +1)
    deltaB_lane = lane_delta(L_wb_B, R_outer, -1)

    for _ in range(bail_slot):
        xA, yA, psiA, vA = step_ackermann(
            xA, yA, psiA, vA,
            deltaA_lane, 0.0, L_wb_A, dt
        )
        xT, yT, psiT, vT = step_ackermann(
            xT, yT, psiT, vT,
            deltaT_lane, 0.0, L_wb_T, dt
        )
        xB, yB, psiB, vB = step_ackermann(
            xB, yB, psiB, vB,
            deltaB_lane, 0.0, L_wb_B, dt
        )

    return {
        "A": (xA, yA, psiA, vA),
        "T": (xT, yT, psiT, vT),
        "B": (xB, yB, psiB, vB),
    }


def simulate_abort_from_slot(
    bail_slot: int,
    *,
    Tslots: int,
    dt: float,
    R_inner: float,
    R_outer: float,
    sA0: float,
    sT0: float,
    sB0: float,
    vA0: float,
    vT0: float,
    vB0: float,
    car_L: float,
    car_W: float,
    truck_L: float,
    truck_W: float,
    abort_params: AbortParams,
):
    """
    Abort simulation for one candidate bail_slot.

    IMPORTANT: This simulation is used for the deadline computation.
    It simulates Stage 1 + Stage 2 only (brake + steering return)
    and returns success once the ego is back in the inner lane by the chosen criterion.
    """
    if bail_slot >= Tslots:
        return False

    if sA0 >= sB0:
        return False

    dt = float(dt)
    ap = abort_params

    L_wb_A = 0.6 * car_L
    L_wb_T = 0.6 * truck_L
    L_wb_B = 0.6 * car_L

    max_steer = np.deg2rad(ap.max_steer_deg)

    # --- real initial state at bail: rolled forward with Ackermann ---
    init_state = rollout_to_bail_slot(
        bail_slot,
        dt=dt,
        R_inner=R_inner,
        R_outer=R_outer,
        sA0=sA0,
        sT0=sT0,
        sB0=sB0,
        vA0=vA0,
        vT0=vT0,
        vB0=vB0,
        car_L=car_L,
        truck_L=truck_L,
    )

    xA, yA, psiA, vA = init_state["A"]
    xT, yT, psiT, vT = init_state["T"]
    xB, yB, psiB, vB = init_state["B"]

    # stage flags
    stage1 = True
    stage2 = False
    t_stage2 = 0.0

    # steering
    delta1 = lane_delta(L_wb_A, R_outer, +1)  # matches outer lane curvature (CCW)
    delta2_final = max_steer
    target_r = R_inner + ap.r_margin

    # Truck + oncoming steering (lane-following)
    deltaT_lane = lane_delta(L_wb_T, R_inner, +1)  # CCW
    deltaB_lane = lane_delta(L_wb_B, R_outer, -1)  # CW

    for step in range(bail_slot, Tslots):

        # --- move truck and B with Ackermann (FIXED) ---
        xT, yT, psiT, vT = step_ackermann(
            xT, yT, psiT, vT,
            deltaT_lane, 0.0, L_wb_T, dt
        )
        xB, yB, psiB, vB = step_ackermann(
            xB, yB, psiB, vB,
            deltaB_lane, 0.0, L_wb_B, dt
        )

        if stage1:
            # braking on outer lane
            xA, yA, psiA, vA = step_ackermann(
                xA, yA, psiA, vA,
                delta1, -ap.decel_stage1, L_wb_A, dt
            )
            # check local front/back along tangent
            e_long = np.array([np.cos(psiA), np.sin(psiA)])
            pA_front = np.array([xA, yA]) + 0.5 * car_L * e_long
            pT_back = np.array([xT, yT]) - 0.5 * truck_L * np.array([np.cos(psiT), np.sin(psiT)])
            sA_front = float(pA_front @ e_long)
            sT_back = float(pT_back @ e_long)

            merge_condition = (sA_front <= sT_back + ap.early_merge_offset)
            speed_condition = (vA <= vT - 0.5)     # ego must be slow enough

            if merge_condition and speed_condition:
                stage1 = False
                stage2 = True
                t_stage2 = 0.0

        elif stage2:
            # smooth steering ramp from delta1 to delta2_final
            t_stage2 += dt
            u = min(1.0, t_stage2 / ap.steering_ramp_time)
            # cosine easing for smoothness
            alpha = 0.5 - 0.5 * np.cos(np.pi * u)
            delta2 = delta1 + alpha * (delta2_final - delta1)

            xA, yA, psiA, vA = step_ackermann(
                xA, yA, psiA, vA,
                delta2, 0.0, L_wb_A, dt
            )
            rA = np.hypot(xA, yA)
            if rA <= target_r:
                # Minimal-but-correct merge condition:
                # (1) center crossed the inner-radius threshold, AND
                # (2) optionally, the full footprint is inside the inner lane.
                ok = True
                if ap.require_all_corners_inner:
                    R_mid = 0.5 * (R_inner + R_outer)  # lane boundary radius
                    yawA_tmp = psiA - np.pi / 2.0
                    cA = rect_corners(xA, yA, yawA_tmp, car_L, car_W)
                    max_r = float(np.max(np.hypot(cA[:, 0], cA[:, 1])))
                    ok = (max_r <= (R_mid - ap.lane_boundary_margin))

                if ok:
                    return True  # STOP HERE (NO STAGE 3)
        # collision check
        yawA = psiA - np.pi / 2.0
        yawT = psiT - np.pi / 2.0
        yawB = psiB - np.pi / 2.0

        if obb_intersect(xA, yA, yawA, car_L, car_W,
                         xT, yT, yawT, truck_L, truck_W):
            return False
        if obb_intersect(xA, yA, yawA, car_L, car_W,
                         xB, yB, yawB, car_L, car_W):
            return False

    # Success only if we actually reached the inner lane radius threshold.
    return False




def compute_deadline_slot(
    *,
    Tslots: int,
    dt: float,
    R: float,
    lane_sep: float,
    sA0: float,
    sT0: float,
    sB0: float,
    vA0: float,
    vT0: float,
    vB0: float,
    car_L: float,
    car_W: float,
    truck_L: float,
    truck_W: float,
    meet_slots_target: int,
    abort_params: AbortParams,

):
    """Backwards search for last bail slot with a safe abort."""
    n = Tslots
    dt = float(dt)
    ap = abort_params

    R_inner = R - lane_sep / 2.0
    R_outer = R + lane_sep / 2.0

    if sA0 >= sB0:
        return 0

    extra_slots = int(ap.extra_time / dt)
    horizon = n + extra_slots

    latest_candidate = max(0, n - meet_slots_target)
    last_safe = 0

    for bail_slot in range(latest_candidate, -1, -1):
        ok = simulate_abort_from_slot(
            bail_slot,
            Tslots=horizon,
            dt=dt,
            R_inner=R_inner,
            R_outer=R_outer,
            sA0=sA0,
            sT0=sT0,
            sB0=sB0,
            vA0=vA0,
            vT0=vT0,
            vB0=vB0,
            car_L=car_L,
            car_W=car_W,
            truck_L=truck_L,
            truck_W=truck_W,
            abort_params=ap,
        )
        if ok:
            last_safe = bail_slot
            break

    return last_safe


# ======================================================================
# Abort trajectory for animation (Stage1+2+3)
# ======================================================================

def generate_abort_trajectory(
    bail_slot: int,
    *,
    Tslots: int,
    dt: float,
    R_inner: float,
    R_outer: float,
    sA0: float,
    sT0: float,
    sB0: float,
    vA0: float,
    vT0: float,
    vB0: float,
    car_L: float,
    truck_L: float,
    abort_params: AbortParams,
    init_state: dict | None = None,   # NEW: allow starting from current sim state
):
    """
    Precompute full abort trajectory (Stage1+2+3) from bail_slot to end of sim.
    """

    n = Tslots
    dt = float(dt)
    ap = abort_params
    steps = n - bail_slot
    if steps <= 0:
        raise ValueError("bail_slot must be < Tslots")

    L_wb_A = 0.6 * car_L
    L_wb_T = 0.6 * truck_L
    L_wb_B = 0.6 * car_L

    max_steer = np.deg2rad(ap.max_steer_deg)

    # --- initial state at bail ---
    if init_state is None:
        init_state = rollout_to_bail_slot(
            bail_slot,
            dt=dt,
            R_inner=R_inner,
            R_outer=R_outer,
            sA0=sA0,
            sT0=sT0,
            sB0=sB0,
            vA0=vA0,
            vT0=vT0,
            vB0=vB0,
            car_L=car_L,
            truck_L=truck_L,
        )

    xA, yA, psiA, vA = init_state["A"]
    xT, yT, psiT, vT = init_state["T"]
    xB, yB, psiB, vB = init_state["B"]

    Ax = np.zeros(steps); Ay = np.zeros(steps); Apsi = np.zeros(steps); Av = np.zeros(steps)
    Tx = np.zeros(steps); Ty = np.zeros(steps); Tpsi = np.zeros(steps)
    Bx = np.zeros(steps); By = np.zeros(steps); Bpsi = np.zeros(steps)

    Ax[0], Ay[0], Apsi[0], Av[0] = xA, yA, psiA, vA
    Tx[0], Ty[0], Tpsi[0] = xT, yT, psiT
    Bx[0], By[0], Bpsi[0] = xB, yB, psiB

    stage1 = True
    stage2 = False
    stage3 = False
    t_stage2 = 0.0

    delta1 = lane_delta(L_wb_A, R_outer, +1)
    delta2_final = max_steer
    target_r = R_inner + ap.r_margin

    # lane-following deltas for truck and B
    deltaT_lane = lane_delta(L_wb_T, R_inner, +1)
    deltaB_lane = lane_delta(L_wb_B, R_outer, -1)

    for k in range(1, steps):
        # --- truck & B use Ackermann now (FIXED) ---
        xT, yT, psiT, vT = step_ackermann(
            xT, yT, psiT, vT,
            deltaT_lane, 0.0, L_wb_T, dt
        )
        xB, yB, psiB, vB = step_ackermann(
            xB, yB, psiB, vB,
            deltaB_lane, 0.0, L_wb_B, dt
        )

        if stage1:
            xA, yA, psiA, vA = step_ackermann(
                xA, yA, psiA, vA,
                delta1, -ap.decel_stage1, L_wb_A, dt
            )
            e_long = np.array([np.cos(psiA), np.sin(psiA)])
            pA_front = np.array([xA, yA]) + 0.5 * car_L * e_long
            pT_back = np.array([xT, yT]) - 0.5 * truck_L * np.array([np.cos(psiT), np.sin(psiT)])
            sA_front = float(pA_front @ e_long)
            sT_back = float(pT_back @ e_long)
            merge_condition = (sA_front <= sT_back + ap.early_merge_offset)
            speed_condition = (vA <= vT - 0.5)

            if merge_condition and speed_condition:
                stage1 = False
                stage2 = True
                t_stage2 = 0.0

        elif stage2:
            t_stage2 += dt
            u = min(1.0, t_stage2 / ap.steering_ramp_time)
            alpha = 0.5 - 0.5 * np.cos(np.pi * u)
            delta2 = delta1 + alpha * (delta2_final - delta1)

            xA, yA, psiA, vA = step_ackermann(
                xA, yA, psiA, vA,
                delta2, 0.0, L_wb_A, dt
            )
            rA = np.hypot(xA, yA)
            if rA <= target_r:
                stage2 = False
                stage3 = True

        else:
            # Stage 3: pure pursuit to inner lane
            thetaA = np.arctan2(yA, xA)
            theta_wp = thetaA + ap.lookahead / R_inner
            x_wp = R_inner * np.cos(theta_wp)
            y_wp = R_inner * np.sin(theta_wp)

            dx = x_wp - xA
            dy = y_wp - yA
            dx_ego = np.cos(psiA) * dx + np.sin(psiA) * dy
            dy_ego = -np.sin(psiA) * dx + np.cos(psiA) * dy

            if dx_ego <= 1e-6:
                delta_pp = 0.0
            else:
                alpha_pp = np.arctan2(dy_ego, dx_ego)
                delta_pp = np.arctan2(2.0 * L_wb_A * np.sin(alpha_pp), ap.lookahead)

            xA, yA, psiA, vA = step_ackermann(
                xA, yA, psiA, vA,
                delta_pp, 0.0, L_wb_A, dt
            )

        Ax[k], Ay[k], Apsi[k], Av[k] = xA, yA, psiA, vA
        Tx[k], Ty[k], Tpsi[k] = xT, yT, psiT
        Bx[k], By[k], Bpsi[k] = xB, yB, psiB

    return {
        "A": {"x": Ax, "y": Ay, "yaw": Apsi, "v": Av},
        "T": {"x": Tx, "y": Ty, "yaw": Tpsi},
        "B": {"x": Bx, "y": By, "yaw": Bpsi},
    }


# ======================================================================
# Main simulation
# ======================================================================

def ArcOvertakeSim(
    arrival_times,
    protocol_name="UDP",
    *,
    Tslots=150,
    dt=0.05,
    msg_required=25,
    meet_slots_target=22,
    R=900.0,
    lane_sep=3.5,
    vA0=28.0,
    vT0=24.0,
    vB0=28.0,
    legend_text=None,
    save_anim=False,
    abort_params: AbortParams | None = None,
    save_slot: int | None = None,
    save_filename: str | None = None
):

    """
    Main entry point. All behaviour is controlled from here,
    including abort parameters via AbortParams.
    """
    if abort_params is None:
        abort_params = AbortParams()

    n = Tslots
    dt = float(dt)
    ap = abort_params

    # flag to avoid saving multiple times
    saved = False

    def save_frame_now():
        nonlocal saved
        if saved:
            return
        fname = save_filename
        if fname is None:
            fname = f"overtake_slot{save_slot}.pdf"
        with PdfPages(fname) as pdf:
            pdf.savefig(fig)
        print(f"[SAVED] frame at slot {save_slot} -> {fname}")
        saved = True

    # vehicle sizes
    car_L, car_W = 4.5, 1.9
    truck_L, truck_W = 12.0, 2.6

    R_inner = R - lane_sep / 2.0
    R_outer = R + lane_sep / 2.0

    # build arrival_slots from per-slot delays
    delays = np.asarray(arrival_times, dtype=int)
    if delays.shape[0] != n:
        raise ValueError(f"arrival_times length {delays.shape[0]} != {n}")
    arrival_slots = []
    for i, d in enumerate(delays):
        if d >= 0:
            j = i + int(d)
            if 0 <= j < n:
                arrival_slots.append(j)
    arrival_slots = np.sort(np.array(arrival_slots, dtype=int))

    # initial arc positions chosen so meet happens near end of sim
    t_meet = (n - meet_slots_target) * dt
    sA0 = -vA0 * t_meet        # ego (outer)
    sB0 = +vB0 * t_meet        # oncoming (outer)
    sT0 = -vT0 * t_meet - 5.0  # truck (inner), small lead

    # deadline based on abort_params
    deadline_slot = compute_deadline_slot(
        Tslots=n,
        dt=dt,
        R=R,
        lane_sep=lane_sep,
        sA0=sA0,
        sT0=sT0,
        sB0=sB0,
        vA0=vA0,
        vT0=vT0,
        vB0=vB0,
        car_L=car_L,
        car_W=car_W,
        truck_L=truck_L,
        truck_W=truck_W,
        meet_slots_target=meet_slots_target,
        abort_params=ap,
    )
    print(f'computed deadline slot: {deadline_slot} (time {deadline_slot*dt:.2f} s)')
    danger_last = n - deadline_slot

    # road drawing range (just enough to cover motion)
    T_total = n * dt
    sA_min = sA0
    sA_max = sA0 + vA0 * T_total
    sB_min = sB0 - vB0 * T_total
    sB_max = sB0
    sT_min = sT0
    sT_max = sT0 + vT0 * T_total
    margin = 20.0
    s_min = min(sA_min, sB_min, sT_min) - margin
    s_max = max(sA_max, sB_max, sT_max) + margin

    s_draw = np.linspace(s_min, s_max, 1000)
    th_inner = lane_theta(s_draw, R_inner)
    th_outer = lane_theta(s_draw, R_outer)
    x_inner = R_inner * np.cos(th_inner)
    y_inner = R_inner * np.sin(th_inner)
    x_outer = R_outer * np.cos(th_outer)
    y_outer = R_outer * np.sin(th_outer)

    fig, ax = plt.subplots(figsize=(14, 3.5))
    ax.set_aspect("equal", adjustable="box")
    ax.plot(x_inner, y_inner, "--k", lw=3.0)
    ax.plot(x_outer, y_outer, "--k", lw=3.0)
    xs = np.concatenate([x_inner, x_outer])
    ys = np.concatenate([y_inner, y_outer])
    pad_y = 20.0
    pad_x = 5.0
    ax.set_xlim(xs.min() - pad_x, xs.max() + pad_x)
    ax.set_ylim(ys.min() - pad_x, ys.max() + pad_y)
    ax.set_xticks([])
    ax.set_yticks([])
    if legend_text is not None:
        dummy = Line2D([], [], linestyle="none")
        ax.legend([dummy], [legend_text], handlelength=0, handletextpad=0)

    follow_enabled = False
    follow_span_x = 60.0
    follow_span_y = 20.0

    show_late_band = True
    show_hud = True

    def on_key(event):
        nonlocal follow_enabled, show_late_band, show_hud

        if event.key in ("z", "Z"):
            follow_enabled = not follow_enabled

        elif event.key in ("l", "L"):
            show_late_band = not show_late_band
            late_band.set_alpha(0.08 if show_late_band else 0.0)
            ax.set_xscale("linear")
            ax.set_yscale("linear")
            ax.set_xticks([])
            ax.set_yticks([])

        elif event.key in ("h", "H"):
            show_hud = not show_hud
            hud.set_visible(show_hud)

        fig.canvas.draw_idle()

    fig.canvas.mpl_connect("key_press_event", on_key)

    YMIN, YMAX = ax.get_ylim()
    XMIN, XMAX = ax.get_xlim()
    band_y0 = YMAX - 0.32 * (YMAX - YMIN)
    late_band = ax.fill_between(
        [XMIN, XMAX], band_y0, YMAX,
        color="red", alpha=0.08,
    )

    # vehicles
    scale = 1.5
    T_blk = make_block(ax, truck_L * scale, truck_W * scale, "#f39c12", z=7)
    B_blk = make_block(ax, car_L * scale, car_W * scale, "#27ae60", z=6)
    A_blk = make_block(ax, car_L * scale, car_W * scale, "#e74c3c", z=8)

    lineA, = ax.plot([], [], c="#e74c3c", lw=3.0)
    lineT, = ax.plot([], [], c="#f39c12", lw=3.0)
    lineB, = ax.plot([], [], c="#27ae60", lw=3.0)

    msg_sc = ax.scatter([], [], s=28, c="b", zorder=9)
    warn_sc = ax.scatter([], [], s=40, c="r", marker="x", zorder=9)
    hud = ax.text(0.01, 0.98, "", transform=ax.transAxes,
                  va="top", ha="left", fontsize=11)

    # ==========================================================
    # State: use x/y/psi state and step with Ackermann
    # ==========================================================

    L_wb_A = 0.6 * car_L
    L_wb_T = 0.6 * truck_L
    L_wb_B = 0.6 * car_L

    deltaA_lane = lane_delta(L_wb_A, R_outer, +1)
    deltaT_lane = lane_delta(L_wb_T, R_inner, +1)
    deltaB_lane = lane_delta(L_wb_B, R_outer, -1)

    xA, yA = lane_xy(R_outer, sA0)
    xT, yT = lane_xy(R_inner, sT0)
    xB, yB = lane_xy(R_outer, sB0)

    psiA = yaw_on_lane(R_outer, sA0)
    psiT = yaw_on_lane(R_inner, sT0)
    psiB = yaw_on_lane(R_outer, sB0) + np.pi

    vA = float(vA0)
    vT = float(vT0)
    vB = float(vB0)

    returning = False
    msgs = 0
    next_msg = 0
    bail_slot = None
    bail_time = None
    collided = False

    Ax_hist, Ay_hist, Tx_hist, Ty_hist, Bx_hist, By_hist = [], [], [], [], [], []
    Mx, My, Wx, Wy = [], [], [], []

    abort_traj = None

    stop_animation = False

    def frame_generator():
        nonlocal stop_animation
        for slot in range(n):
            if stop_animation:
                break
            yield slot
            
    def update(slot):
        nonlocal xA, yA, psiA, vA
        nonlocal xT, yT, psiT, vT
        nonlocal xB, yB, psiB, vB
        nonlocal returning, msgs, next_msg
        nonlocal bail_slot, bail_time, collided, abort_traj
        nonlocal XMIN, XMAX, YMIN, YMAX
        nonlocal saved, save_slot, save_filename, stop_animation

        if not returning:
            # --- Ackermann motion at constant speeds (FIXED) ---
            xA, yA, psiA, vA = step_ackermann(
                xA, yA, psiA, vA,
                deltaA_lane, 0.0, L_wb_A, dt
            )
            xT, yT, psiT, vT = step_ackermann(
                xT, yT, psiT, vT,
                deltaT_lane, 0.0, L_wb_T, dt
            )
            xB, yB, psiB, vB = step_ackermann(
                xB, yB, psiB, vB,
                deltaB_lane, 0.0, L_wb_B, dt
            )
        else:
            k = slot - bail_slot
            if k >= abort_traj["A"]["x"].shape[0]:
                return A_blk, T_blk, B_blk, lineA, lineT, lineB, msg_sc, warn_sc, hud

            xA = abort_traj["A"]["x"][k]
            yA = abort_traj["A"]["y"][k]
            psiA = abort_traj["A"]["yaw"][k]
            vA = abort_traj["A"]["v"][k]

            xT = abort_traj["T"]["x"][k]
            yT = abort_traj["T"]["y"][k]
            psiT = abort_traj["T"]["yaw"][k]

            xB = abort_traj["B"]["x"][k]
            yB = abort_traj["B"]["y"][k]
            psiB = abort_traj["B"]["yaw"][k]

        yawA = psiA - np.pi / 2.0
        yawT = psiT - np.pi / 2.0
        yawB = psiB - np.pi / 2.0

        # message arrivals
        while next_msg < len(arrival_slots) and slot >= arrival_slots[next_msg]:
            msgs += 1
            Mx.append(xA)
            My.append(yA)
            next_msg += 1
            if msgs >= msg_required and bail_slot is None:
                bail_slot = slot
                bail_time = slot * dt

        # bail decision BEFORE deadline
        if (not returning) and (bail_slot is not None) and bail_slot < deadline_slot:
            returning = True
            abort_traj = generate_abort_trajectory(
                bail_slot=bail_slot,
                Tslots=n,
                dt=dt,
                R_inner=R_inner,
                R_outer=R_outer,
                sA0=sA0,
                sT0=sT0,
                sB0=sB0,
                vA0=vA0,
                vT0=vT0,
                vB0=vB0,
                car_L=car_L,
                truck_L=truck_L,
                abort_params=ap,
                init_state={
                    "A": (xA, yA, psiA, vA),
                    "T": (xT, yT, psiT, vT),
                    "B": (xB, yB, psiB, vB),
                }
            )

        # late-window warning positions
        if (not returning) and slot >= deadline_slot:
            Wx.append(xA)
            Wy.append(yA)

        # collision checks (nominal + after bail)
        if obb_intersect(xA, yA, yawA, car_L, car_W,
                         xB, yB, yawB, car_L, car_W) or \
           obb_intersect(xA, yA, yawA, car_L, car_W,
                         xT, yT, yawT, truck_L, truck_W):
            collided = True

        # drawing
        set_pose(ax, A_blk, xA, yA, yawA)
        set_pose(ax, T_blk, xT, yT, yawT)
        set_pose(ax, B_blk, xB, yB, yawB)

        Ax_hist.append(xA); Ay_hist.append(yA)
        Tx_hist.append(xT); Ty_hist.append(yT)
        Bx_hist.append(xB); By_hist.append(yB)
        lineA.set_data(Ax_hist, Ay_hist)
        lineT.set_data(Tx_hist, Ty_hist)
        lineB.set_data(Bx_hist, By_hist)

        if Mx:
            msg_sc.set_offsets(np.column_stack([Mx, My]))
        if Wx:
            warn_sc.set_offsets(np.column_stack([Wx, Wy]))

        deadline_text = f"Computed deadline: slot {deadline_slot} (t={deadline_slot*dt:.2f}s)"
        if bail_slot is None:
            abort_trigger_text = "Abort trigger: Not triggered yet (not enough packets received)"
        else:
            abort_trigger_text = f"Abort trigger: Triggered at slot {bail_slot} (t={bail_slot*dt:.2f}s)"

        hud.set_text(
            f"Slot {slot}/{n}  |  Packets received {msgs}/{msg_required}\n"
            f"{deadline_text}  | {abort_trigger_text}  |  Speeds A/T={vA:.1f}/{vT0:.1f} m/s"
        )

        # camera follow
        if follow_enabled:
            ax.set_xlim(xA - follow_span_x, xA + follow_span_x)
            ax.set_ylim(yA - follow_span_y, yA + follow_span_y)
        else:
            ax.set_xlim(XMIN, XMAX)
            ax.set_ylim(YMIN, YMAX)

        # save frame
        if (save_slot is not None) and (slot == save_slot):
            late_band.set_alpha(0.0)
            hud.set_visible(False)
            save_frame_now()

        if collided or slot >= n - 1:
            stop_animation = True
            if anim.event_source is not None:
                anim.event_source.stop()

        return A_blk, T_blk, B_blk, lineA, lineT, lineB, msg_sc, warn_sc, hud

    anim = animation.FuncAnimation(
        fig, update,
        frames=frame_generator,
        interval=int(dt * 1000),
        blit=False,
        repeat=False,
        save_count=n
    )
    
    if save_anim:
        late_band.set_alpha(0.0)
        hud.set_visible(False)

        writer = PillowWriter(fps=20)

        anim.save(
            "overtake_abort.gif",
            writer=writer,
            dpi=120
        )
    
    plt.show()
    return anim


# ======================================================================
# Simple protocol demo wrapper
# ======================================================================

def DemoProtocols(msg_required=25, protocol="Random", abort_params: AbortParams | None = None):
    T = 160
    n = 1
    if protocol == "SR-ARQ":
        delays = sr_arq_overtake(T=T, RTT=8, p_num=msg_required, n=n, steps=10)[0]
            
    elif protocol == "AC-RLNC":
        delays = acrlnc_overtake( T=T, RTT=8, p_num=msg_required, print_flag=False, filename="OT3", n=n, steps=10)[0]
    else:
        rng = np.random.default_rng(1)
        delays = -np.ones(T, dtype=int)
        for t in range(0, T, 3):
            delays[t] = int(rng.integers(1, 5)) - 2
        protocol_name = 'Random'

    ArcOvertakeSim(
        arrival_times=delays,
        protocol_name=protocol,
        Tslots=T,
        dt=0.05,
        msg_required=msg_required,
        meet_slots_target=15,
        R=900.0,
        lane_sep=3.5,
        vA0=28.0,
        vT0=22.0,
        vB0=28.0,
        abort_params=abort_params,
        save_slot=None,
        save_anim=False,
        save_filename="ArcOvertakeSim_sim_overview.pdf",
        legend_text="Successful abort"
    )


if __name__ == "__main__":
    params = AbortParams(
        decel_stage1=10.0,
        early_merge_offset=1.5,
        max_steer_deg=10.0,
        steering_ramp_time=0.1,
        r_margin=0,
        lookahead=15.0,
        require_all_corners_inner=True,
        lane_boundary_margin=0.10, 
        extra_time=4.0,
    )
    DemoProtocols(protocol="SR-ARQ", msg_required=25, abort_params=params)