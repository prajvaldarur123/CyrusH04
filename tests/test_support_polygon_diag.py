"""
Diagnostic test for Step 1: Physical Foot Support Polygon Geometry & Contact Gating.

Validates exact 2D convex-hull support geometry from MuJoCo foot box corners and
actual 6D ground contact forces without modifying CyrusBalanceController yet.
Also audits what the unmodified CyrusBalanceController currently reports.
"""

import sys
import os
import mujoco
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from cyrus.controller.balance import CyrusBalanceController

MODEL_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "cyrus.xml"
)


def _convex_hull_2d(points: np.ndarray) -> np.ndarray:
    """Computes CCW 2D convex hull of Nx2 points using Andrew's monotone chain."""
    if len(points) == 0:
        return np.empty((0, 2), dtype=np.float64)
    pts = np.unique(np.round(points, 9), axis=0)
    if len(pts) <= 2:
        return pts

    # Sort lexicographically by (x, y)
    order = np.lexsort((pts[:, 1], pts[:, 0]))
    pts = pts[order]

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 1e-12:
            lower.pop()
        lower.append(p)

    upper = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 1e-12:
            upper.pop()
        upper.append(p)

    return np.asarray(lower[:-1] + upper[:-1], dtype=np.float64)


def _polygon_area(poly: np.ndarray) -> float:
    """Exact area of a 2D simple/convex polygon via Shoelace formula."""
    if len(poly) < 3:
        return 0.0
    x = poly[:, 0]
    y = poly[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _polygon_centroid(poly: np.ndarray) -> np.ndarray:
    """Area-weighted centroid of a 2D polygon."""
    if len(poly) == 0:
        return np.zeros(2, dtype=np.float64)
    if len(poly) < 3:
        return np.mean(poly, axis=0)
    x = poly[:, 0]
    y = poly[:, 1]
    x_next = np.roll(x, -1)
    y_next = np.roll(y, -1)
    cross = x * y_next - x_next * y
    a2 = float(np.sum(cross))
    if abs(a2) < 1e-12:
        return np.mean(poly, axis=0)
    cx = float(np.sum((x + x_next) * cross) / (3.0 * a2))
    cy = float(np.sum((y + y_next) * cross) / (3.0 * a2))
    return np.array([cx, cy], dtype=np.float64)


def _sole_corners_xy(model: mujoco.MjModel, data: mujoco.MjData, geom_id: int) -> np.ndarray:
    """Returns 4x2 world XY coordinates of the sole face (bottom face of foot box)."""
    pos = data.geom_xpos[geom_id]
    rot = data.geom_xmat[geom_id].reshape(3, 3)
    hx, hy, hz = model.geom_size[geom_id]
    local_corners = np.array([
        [-hx, -hy, -hz],
        [+hx, -hy, -hz],
        [+hx, +hy, -hz],
        [-hx, +hy, -hz],
    ], dtype=np.float64)
    world_corners = pos + local_corners @ rot.T
    return world_corners[:, :2]


def _measure_foot_fz(model: mujoco.MjModel, data: mujoco.MjData, floor_id: int, rf_body_id: int, lf_body_id: int):
    """Sums world vertical ground reaction force on floor contacts for right and left feet."""
    fz_r = 0.0
    fz_l = 0.0
    cf = np.zeros(6, dtype=np.float64)
    for i in range(data.ncon):
        con = data.contact[i]
        if con.geom1 == floor_id:
            sgn = 1.0
            other = con.geom2
        elif con.geom2 == floor_id:
            sgn = -1.0
            other = con.geom1
        else:
            continue
        mujoco.mj_contactForce(model, data, i, cf)
        f_w = sgn * (con.frame.reshape(3, 3).T @ cf[:3])
        if f_w[2] <= 0.0:
            continue
        bid = int(model.geom_bodyid[other])
        if bid == rf_body_id:
            fz_r += float(f_w[2])
        elif bid == lf_body_id:
            fz_l += float(f_w[2])
    return fz_r, fz_l


def compute_support_polygon(model: mujoco.MjModel, data: mujoco.MjData, min_fz: float = 5.0) -> dict:
    """
    Computes exact physical support polygon from supporting feet (Fz > min_fz)
    using actual foot box orientations and positions.
    """
    floor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    rf_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "right_foot_geom")
    lf_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "left_foot_geom")
    rf_body_id = int(model.geom_bodyid[rf_geom_id])
    lf_body_id = int(model.geom_bodyid[lf_geom_id])

    fz_r, fz_l = _measure_foot_fz(model, data, floor_id, rf_body_id, lf_body_id)
    r_corners = _sole_corners_xy(model, data, rf_geom_id)
    l_corners = _sole_corners_xy(model, data, lf_geom_id)

    active_pts = []
    supporting = []
    if fz_r > min_fz:
        active_pts.append(r_corners)
        supporting.append("right")
    if fz_l > min_fz:
        active_pts.append(l_corners)
        supporting.append("left")

    if not active_pts:
        return {
            "valid": False,
            "supporting_feet": [],
            "fz_right": fz_r,
            "fz_left": fz_l,
            "vertices": np.empty((0, 2), dtype=np.float64),
            "area": 0.0,
            "aabb_area": 0.0,
            "x_bounds": None,
            "y_bounds": None,
            "length_mm": 0.0,
            "width_mm": 0.0,
            "centroid": None,
            "right_corners": r_corners,
            "left_corners": l_corners,
        }

    pts = np.vstack(active_pts)
    hull = _convex_hull_2d(pts)
    area = _polygon_area(hull)
    x_min, x_max = float(np.min(hull[:, 0])), float(np.max(hull[:, 0]))
    y_min, y_max = float(np.min(hull[:, 1])), float(np.max(hull[:, 1]))
    aabb_area = (x_max - x_min) * (y_max - y_min)

    return {
        "valid": True,
        "supporting_feet": supporting,
        "fz_right": fz_r,
        "fz_left": fz_l,
        "vertices": hull,
        "area": area,
        "aabb_area": aabb_area,
        "x_bounds": (x_min, x_max),
        "y_bounds": (y_min, y_max),
        "length_mm": (x_max - x_min) * 1000.0,
        "width_mm": (y_max - y_min) * 1000.0,
        "centroid": _polygon_centroid(hull),
        "right_corners": r_corners,
        "left_corners": l_corners,
    }


def _solve_2link_sagittal_ik(x_target: float, z_drop: float, l1: float = 0.40, l2: float = 0.34):
    """
    Analytical sagittal leg IK for hip_pitch, knee (>=0), ankle_pitch keeping sole flat.
    Forward kinematics relative to hip:
      x = -l1 * sin(th) - l2 * sin(th + tk)
      z = -l1 * cos(th) - l2 * cos(th + tk)
    with z_drop < 0.
    """
    r2 = x_target**2 + z_drop**2
    cos_k = np.clip((r2 - l1**2 - l2**2) / (2.0 * l1 * l2), -1.0, 1.0)
    tk = float(np.arccos(cos_k))  # >= 0 flexion
    # Rotate frame so -Z is downward: x_rel = -sin, -z_rel = cos
    # Using atan2 for hip pitch:
    alpha = float(np.arctan2(-x_target, -z_drop))
    beta = float(np.arctan2(l2 * np.sin(tk), l1 + l2 * np.cos(tk)))
    th = alpha - beta
    ta = -(th + tk)  # keeps foot sum = 0 (horizontal)
    return float(th), float(tk), float(ta)


def _init_base_pose_c(model, data, ctrl, act_names, act_qpos_adrs):
    mujoco.mj_resetData(model, data)
    data.qpos[2] = 0.8275
    for side in ["right", "left"]:
        data.qpos[model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{side}_hip_pitch")]] = -0.175
        data.qpos[model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{side}_knee")]] = 0.350
        data.qpos[model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{side}_ankle_pitch")]] = -0.175
        data.qpos[model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{side}_shoulder_pitch")]] = 0.05
        data.qpos[model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{side}_elbow")]] = -0.25
    mujoco.mj_forward(model, data)
    for i, nm in enumerate(act_names):
        if nm in ctrl.nominal_pose:
            ctrl.nominal_pose[nm] = float(data.qpos[act_qpos_adrs[i]])
    ctrl.nominal_pose["right_shoulder_roll_act"] = 0.0
    ctrl.nominal_pose["left_shoulder_roll_act"] = 0.0
    ctrl.reset()


def _hold_joint_pose(model, data, act_names, act_qpos_adrs, steps=40):
    """Steps MuJoCo while holding initialized joint angles so contact forces settle cleanly."""
    targets = np.array([float(data.qpos[adr]) for adr in act_qpos_adrs], dtype=np.float32)
    for _ in range(steps):
        data.ctrl[:] = targets
        mujoco.mj_step(model, data)


def main():
    model = mujoco.MjModel.from_xml_path(MODEL_PATH)
    data = mujoco.MjData(model)
    ctrl = CyrusBalanceController(model)

    act_jnt_ids = [model.actuator_trnid[i, 0] for i in range(model.nu)]
    act_qpos_adrs = [model.jnt_qposadr[j] for j in act_jnt_ids]
    act_names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(model.nu)]
    act_map = {nm: i for i, nm in enumerate(act_names)}

    def jadr(name):
        return model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)]

    def print_case(title, res, ctrl_st):
        print(f"\n=== {title} ===")
        print(f"  Ground Fz (R, L): ({res['fz_right']:.2f} N, {res['fz_left']:.2f} N)")
        print(f"  Supporting feet (Fz > 5 N): {res['supporting_feet']} | valid={res['valid']}")
        if res["valid"]:
            verts_mm = np.round(res["vertices"] * 1000.0, 2)
            print(f"  Polygon vertices ({len(verts_mm)} CCW, mm): {[tuple(map(float, v)) for v in verts_mm]}")
            print(f"  Extents (mm): X=[{res['x_bounds'][0]*1000:+.2f}, {res['x_bounds'][1]*1000:+.2f}] "
                  f"(len={res['length_mm']:.2f} mm), "
                  f"Y=[{res['y_bounds'][0]*1000:+.2f}, {res['y_bounds'][1]*1000:+.2f}] "
                  f"(wid={res['width_mm']:.2f} mm)")
            print(f"  True Convex Hull Area: {res['area']:.5f} m^2 | AABB Area: {res['aabb_area']:.5f} m^2")
        else:
            print("  Polygon vertices: [] (No valid support polygon) | Area: 0.00000 m^2")
        sb = ctrl_st["support_bounds"]
        if ctrl_st["support_valid"] and sb is not None:
            print(f"  [Controller update_state] valid=True feet={ctrl_st['supporting_feet']} | "
                  f"hull_area={ctrl_st['support_area']:.5f} m^2 | "
                  f"X=[{sb[0]*1000:+.2f}, {sb[1]*1000:+.2f}] mm, "
                  f"Y=[{sb[2]*1000:+.2f}, {sb[3]*1000:+.2f}] mm")
        else:
            print(f"  [Controller update_state] valid={ctrl_st['support_valid']} feet={ctrl_st['supporting_feet']} | "
                  f"hull_area={ctrl_st['support_area']:.5f} m^2 | support_bounds=None")

    # -----------------------------------------------------------------
    # 1. Both feet touching (Aligned Pose C Flush)
    # -----------------------------------------------------------------
    _init_base_pose_c(model, data, ctrl, act_names, act_qpos_adrs)
    for _ in range(1000):
        data.ctrl[:] = ctrl.compute_control(data)
        mujoco.mj_step(model, data)
    res1 = compute_support_polygon(model, data)
    ctrl_st1 = ctrl.update_state(data)
    rc = res1["right_corners"]
    lc = res1["left_corners"]
    foot_len_mm = (np.max(rc[:, 0]) - np.min(rc[:, 0])) * 1000.0
    foot_wid_mm = (np.max(rc[:, 1]) - np.min(rc[:, 1])) * 1000.0
    center_dist_mm = (np.mean(lc[:, 1]) - np.mean(rc[:, 1])) * 1000.0
    gap_mm = (np.min(lc[:, 1]) - np.max(rc[:, 1])) * 1000.0
    print_case("1. DOUBLE SUPPORT (Aligned Pose C Flush)", res1, ctrl_st1)
    print(f"  Foot geometry check: len={foot_len_mm:.2f} mm, wid={foot_wid_mm:.2f} mm, "
          f"single_area={_polygon_area(_convex_hull_2d(rc)):.5f} m^2, "
          f"center_dist={center_dist_mm:.2f} mm, inner_gap={gap_mm:.2f} mm")
    print(f"  Right foot XY (mm): X=[{np.min(rc[:,0])*1000:+.2f}, {np.max(rc[:,0])*1000:+.2f}], "
          f"Y=[{np.min(rc[:,1])*1000:+.2f}, {np.max(rc[:,1])*1000:+.2f}]")
    print(f"  Left  foot XY (mm): X=[{np.min(lc[:,0])*1000:+.2f}, {np.max(lc[:,0])*1000:+.2f}], "
          f"Y=[{np.min(lc[:,1])*1000:+.2f}, {np.max(lc[:,1])*1000:+.2f}]")

    assert res1["supporting_feet"] == ["right", "left"]
    assert ctrl_st1["support_valid"] and ctrl_st1["supporting_feet"] == ["right", "left"]
    assert abs(ctrl_st1["support_area"] - res1["area"]) < 1e-6
    assert abs(foot_len_mm - 290.0) < 1.0
    assert abs(foot_wid_mm - 112.0) < 1.0
    assert abs(center_dist_mm - 220.0) < 1.0
    assert abs(gap_mm - 108.0) < 1.0
    assert abs(res1["area"] - 0.09628) < 1e-4

    # -----------------------------------------------------------------
    # 2. Only Left Foot Touching (Right foot lifted well clear)
    # -----------------------------------------------------------------
    _init_base_pose_c(model, data, ctrl, act_names, act_qpos_adrs)
    data.qpos[jadr("right_hip_pitch")] = -0.60
    data.qpos[jadr("right_knee")] = 1.15
    data.qpos[jadr("right_ankle_pitch")] = -0.55
    mujoco.mj_forward(model, data)
    _hold_joint_pose(model, data, act_names, act_qpos_adrs, steps=35)
    res2 = compute_support_polygon(model, data)
    ctrl_st2 = ctrl.update_state(data)
    print_case("2. LEFT-FOOT-ONLY SUPPORT (Right foot lifted, Fz_R=0)", res2, ctrl_st2)
    assert res2["fz_right"] == 0.0 and res2["fz_left"] > 100.0
    assert res2["supporting_feet"] == ["left"]
    assert ctrl_st2["support_valid"] and ctrl_st2["supporting_feet"] == ["left"]
    assert abs(ctrl_st2["support_area"] - 0.03248) < 2e-4
    assert abs(res2["area"] - 0.03248) < 2e-4

    # -----------------------------------------------------------------
    # 3. Only Right Foot Touching (Left foot lifted well clear)
    # -----------------------------------------------------------------
    _init_base_pose_c(model, data, ctrl, act_names, act_qpos_adrs)
    data.qpos[jadr("left_hip_pitch")] = -0.60
    data.qpos[jadr("left_knee")] = 1.15
    data.qpos[jadr("left_ankle_pitch")] = -0.55
    mujoco.mj_forward(model, data)
    _hold_joint_pose(model, data, act_names, act_qpos_adrs, steps=35)
    res3 = compute_support_polygon(model, data)
    ctrl_st3 = ctrl.update_state(data)
    print_case("3. RIGHT-FOOT-ONLY SUPPORT (Left foot lifted, Fz_L=0)", res3, ctrl_st3)
    assert res3["fz_left"] == 0.0 and res3["fz_right"] > 100.0
    assert res3["supporting_feet"] == ["right"]
    assert ctrl_st3["support_valid"] and ctrl_st3["supporting_feet"] == ["right"]
    assert abs(ctrl_st3["support_area"] - 0.03248) < 2e-4
    assert abs(res3["area"] - 0.03248) < 2e-4

    # -----------------------------------------------------------------
    # 4A. Staggered Feet (Left foot +220 mm forward of right, both flat)
    # -----------------------------------------------------------------
    _init_base_pose_c(model, data, ctrl, act_names, act_qpos_adrs)
    z_drop = -0.68
    th_l, tk_l, ta_l = _solve_2link_sagittal_ik(+0.16, z_drop)
    th_r, tk_r, ta_r = _solve_2link_sagittal_ik(-0.06, z_drop)
    data.qpos[2] = 0.06 - z_drop + 0.04  # 0.78 m -> soles at exact z = 0
    data.qpos[jadr("left_hip_pitch")] = th_l
    data.qpos[jadr("left_knee")] = tk_l
    data.qpos[jadr("left_ankle_pitch")] = ta_l
    data.qpos[jadr("right_hip_pitch")] = th_r
    data.qpos[jadr("right_knee")] = tk_r
    data.qpos[jadr("right_ankle_pitch")] = ta_r
    mujoco.mj_forward(model, data)
    _hold_joint_pose(model, data, act_names, act_qpos_adrs, steps=40)
    res4a = compute_support_polygon(model, data)
    ctrl_st4a = ctrl.update_state(data)
    print_case("4A. STAGGERED FEET (Left +220 mm forward, both flat)", res4a, ctrl_st4a)
    assert res4a["supporting_feet"] == ["right", "left"]
    assert ctrl_st4a["support_valid"] and abs(ctrl_st4a["support_area"] - res4a["area"]) < 1e-6
    assert res4a["area"] < res4a["aabb_area"] - 0.040  # proves empty corners excluded

    # -----------------------------------------------------------------
    # 4B. Staggered + Rotated Feet (Left +220 mm forward & yawed +15 deg)
    # -----------------------------------------------------------------
    _init_base_pose_c(model, data, ctrl, act_names, act_qpos_adrs)
    data.qpos[2] = 0.06 - z_drop + 0.04
    data.qpos[jadr("left_hip_yaw")] = np.radians(15.0)
    data.qpos[jadr("left_hip_pitch")] = th_l
    data.qpos[jadr("left_knee")] = tk_l
    data.qpos[jadr("left_ankle_pitch")] = ta_l
    data.qpos[jadr("right_hip_pitch")] = th_r
    data.qpos[jadr("right_knee")] = tk_r
    data.qpos[jadr("right_ankle_pitch")] = ta_r
    mujoco.mj_forward(model, data)
    _hold_joint_pose(model, data, act_names, act_qpos_adrs, steps=40)
    res4b = compute_support_polygon(model, data)
    ctrl_st4b = ctrl.update_state(data)
    print_case("4B. STAGGERED + ROTATED FEET (Left +220 mm fwd, +15 deg yaw)", res4b, ctrl_st4b)
    assert res4b["supporting_feet"] == ["right", "left"]
    assert ctrl_st4b["support_valid"] and abs(ctrl_st4b["support_area"] - res4b["area"]) < 1e-6
    assert res4b["area"] < res4b["aabb_area"] - 0.040

    # -----------------------------------------------------------------
    # 5. Edge case: Unloaded / near-zero force foot (Fz_R = 0.0 N, 2mm above floor)
    # -----------------------------------------------------------------
    _init_base_pose_c(model, data, ctrl, act_names, act_qpos_adrs)
    data.qpos[jadr("right_hip_pitch")] = -0.22
    data.qpos[jadr("right_knee")] = 0.44
    data.qpos[jadr("right_ankle_pitch")] = -0.22
    mujoco.mj_forward(model, data)
    _hold_joint_pose(model, data, act_names, act_qpos_adrs, steps=20)
    res5 = compute_support_polygon(model, data)
    ctrl_st5 = ctrl.update_state(data)
    print_case("5. ZERO-FORCE EDGE CASE (Right foot lifted ~1.5 cm, Fz_R=0)", res5, ctrl_st5)
    assert res5["fz_right"] == 0.0
    assert res5["supporting_feet"] == ["left"]
    assert ctrl_st5["support_valid"] and ctrl_st5["supporting_feet"] == ["left"]

    # -----------------------------------------------------------------
    # 6. Neither foot supporting (airborne)
    # -----------------------------------------------------------------
    _init_base_pose_c(model, data, ctrl, act_names, act_qpos_adrs)
    data.qpos[2] += 0.05
    mujoco.mj_forward(model, data)
    _hold_joint_pose(model, data, act_names, act_qpos_adrs, steps=5)
    res6 = compute_support_polygon(model, data)
    ctrl_st6 = ctrl.update_state(data)
    print_case("6. NEITHER FOOT SUPPORTING (Airborne, Fz_R=Fz_L=0)", res6, ctrl_st6)
    assert not res6["valid"] and res6["supporting_feet"] == [] and res6["area"] == 0.0
    assert not ctrl_st6["support_valid"] and ctrl_st6["supporting_feet"] == []
    assert ctrl_st6["support_bounds"] is None and ctrl_st6["support_area"] == 0.0

    # -----------------------------------------------------------------
    # 7. Hysteresis chatter resistance check (4.9 -> 5.1 -> 4.8 -> 5.2 N)
    # -----------------------------------------------------------------
    ctrl.reset()
    # Initialize in double support (300 N each)
    assert ctrl._update_foot_support_hysteresis(300.0, 300.0) == ["right", "left"]
    # Fluctuations around 5 N must NOT toggle single/double support
    for fz_r in [4.9, 5.1, 4.8, 5.2, 6.2, 3.5, 5.0]:
        assert ctrl._update_foot_support_hysteresis(fz_r, 595.0) == ["right", "left"]
    # Dropping below exit threshold (2.0 N) loses right support cleanly
    assert ctrl._update_foot_support_hysteresis(1.8, 598.0) == ["left"]
    # Grazing chatter around 5-15 N must NOT prematurely re-enable right support
    for fz_r in [4.9, 5.1, 4.8, 5.2, 10.0, 18.0]:
        assert ctrl._update_foot_support_hysteresis(fz_r, 585.0) == ["left"]
    # Reaching enter threshold (>= 20.0 N) confirms right contact
    assert ctrl._update_foot_support_hysteresis(22.0, 580.0) == ["right", "left"]
    print("\n=== 7. HYSTERESIS CHATTER TEST ===\n  0 spurious flips across [4.9, 5.1, 4.8, 5.2] N and [4.9..18.0] N grazing.")

    print("\nALL CONTROLLER-CONNECTED SUPPORT POLYGON & HYSTERESIS CHECKS PASSED.")


if __name__ == "__main__":
    main()
