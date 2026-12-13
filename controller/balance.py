from collections import deque
import numpy as np
import mujoco

try:
    from cyrus.controller.lateral_recovery import LateralPushRecovery, LateralRecoveryConfig
    from cyrus.controller.sagittal_recovery import SagittalPushRecovery, SagittalRecoveryConfig
except ModuleNotFoundError:
    from controller.lateral_recovery import LateralPushRecovery, LateralRecoveryConfig
    from controller.sagittal_recovery import SagittalPushRecovery, SagittalRecoveryConfig


class CyrusBalanceController:
    """
    Human-Inspired 10-Principle Dynamic Balance & Push Recovery Controller for Cyrus.
    Implements:
    1. Center of Mass (CoM) & ZMP Control (LIPM inverted pendulum dynamics)
    2. Ankle Strategy for small disturbances (corrective ankle torque shifting CoP)
    3. Hip Strategy for medium disturbances (coordinated hip/waist counter-rotation)
    4. Stepping Strategy for large disturbances (Capture Point foot placement)
    5. Arm Counterbalancing (angular momentum compensation against body rotation)
    6. Knee Flexion & Shock Absorption (compliant kinetic energy dissipation)
    7. Torso Stabilization (upright cervical/lumbar alignment)
    8. Foot Contact & Friction Management (flat sole contact, no slipping or tiptoeing)
    9. Recovery & Stabilization (smooth return to stationary standing)
    10. Adaptive Strategy Selector (Ankle -> Hip+Arms -> Stepping)
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        max_diag_history: int = 10000,
        enable_lateral_recovery: bool = True,
        lateral_recovery_cfg: LateralRecoveryConfig = None,
        enable_sagittal_recovery: bool = True,
        sagittal_recovery_cfg: SagittalRecoveryConfig = None,
    ):
        self.model = model
        self._max_diag_history = int(max_diag_history)
        self.enable_lateral_recovery = bool(enable_lateral_recovery)
        self._lateral_recovery_cfg = lateral_recovery_cfg
        self.enable_sagittal_recovery = bool(enable_sagittal_recovery)
        self._sagittal_recovery_cfg = sagittal_recovery_cfg

        # Cache body, geom, and site IDs
        self.pelvis_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self.torso_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso_upper")
        self.head_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "head")

        self.rf_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "right_foot_geom")
        self.lf_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "left_foot_geom")
        self.right_sole_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "right_sole")
        self.left_sole_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "left_sole")
        self.floor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")

        self.rf_body_id = int(model.geom_bodyid[self.rf_geom_id]) if self.rf_geom_id >= 0 else -1
        self.lf_body_id = int(model.geom_bodyid[self.lf_geom_id]) if self.lf_geom_id >= 0 else -1
        self.gravity = float(max(1e-3, -model.opt.gravity[2]))
        self.total_mass = float(mujoco.mj_getTotalmass(model))
        self.act_kp = model.actuator_gainprm[:, 0].copy()
        self._c_force = np.zeros(6, dtype=np.float64)

        # Build actuator index mapping
        self.act_map = {}
        for i in range(model.nu):
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
            self.act_map[name] = i

        # Default natural standing posture
        self.nominal_pose = {
            # Spine
            "waist_yaw_act": 0.0,
            "waist_roll_act": 0.0,
            "waist_pitch_act": 0.0,
            # Head
            "neck_yaw_act": 0.0,
            "neck_pitch_act": 0.0,
            # Arms (naturally relaxed at sides with athletic carriage)
            "right_shoulder_pitch_act": 0.05,
            "right_shoulder_roll_act": -0.08,
            "right_shoulder_yaw_act": 0.0,
            "right_elbow_act": -0.25,
            "right_wrist_act": 0.0,
            "left_shoulder_pitch_act": 0.05,
            "left_shoulder_roll_act": 0.08,
            "left_shoulder_yaw_act": 0.0,
            "left_elbow_act": -0.25,
            "left_wrist_act": 0.0,
            # Legs (erect, feet parallel and flat)
            "right_hip_yaw_act": 0.0,
            "right_hip_roll_act": 0.0,
            "right_hip_pitch_act": 0.0,
            "right_knee_act": 0.0,
            "right_ankle_pitch_act": 0.0,
            "right_ankle_roll_act": 0.0,
            "left_hip_yaw_act": 0.0,
            "left_hip_roll_act": 0.0,
            "left_hip_pitch_act": 0.0,
            "left_knee_act": 0.0,
            "left_ankle_pitch_act": 0.0,
            "left_ankle_roll_act": 0.0,
        }

        # Support-contact hysteresis & smooth transition state
        self.fz_support_enter = 20.0  # N: confirm foot contact (~3.3% BW)
        self.fz_support_exit = 2.0    # N: confirm foot loss (~0.33% BW, below brief 6N rebounds)
        self.fz_support_blend = 10.0  # N: gradual unloading blend band
        self._right_in_support = None
        self._left_in_support = None
        self._ctrl_support_center = None

        # Dynamic state for Center of Mass / CoP feedback
        self.prev_com = None
        self.com_vel = np.zeros(3)
        self._last_time = None
        self._com_err_int = np.zeros(2, dtype=np.float64)
        self._cop_filt = None
        self._cop_trim = np.zeros(2, dtype=np.float64)
        self._last_cop = np.zeros(2, dtype=np.float64)
        self._last_cop_des = np.zeros(2, dtype=np.float64)
        self._pitch_eq = None
        self._roll_eq = None

        # Stepping Strategy State Machine
        self.step_state = "IDLE"  # "IDLE", "SWING", "LAND"
        self.swing_leg = None
        self.step_timer = 0.0
        self.step_duration = 0.32
        self.step_target_pitch = 0.0
        self.step_target_roll = 0.0

        # Active strategy indicator
        self.active_strategy = "ANKLE"

        # Vestibular feedback gains
        self.kp_pitch = 2.0
        self.kd_pitch = 0.42
        self.kp_roll = 1.6
        self.kd_roll = 0.28

        # Continuous CoM / Capture Point -> Desired CoP gains
        self.cp_gain_x = 2.2
        self.com_gain_x = 1.0
        self.com_int_gain_x = 1.0
        self.cp_gain_y = 3.0
        self.com_gain_y = 1.6
        self.com_int_gain_y = 1.6
        self.cop_safe_margin_x = 0.006
        self.cop_safe_margin_y = 0.005

        # CoP tracking gains (split into rate-safe proportional + IIR trim for 50-500 Hz stability)
        self.kp_cop_x = 0.18
        self.kp_cop_y = 0.48
        self.kp_hip_cop_y = 0.72
        self.ki_cop_trim = 0.65

        # Controller-state & transition diagnostic logging
        self._diag_knee_bend = 0.0
        self._diag_impact = 0.0
        self._last_diag = None
        self.diag_history = deque(maxlen=self._max_diag_history)
        self.transition_history = deque(maxlen=max(100, self._max_diag_history // 5))
        self._prev_step_state = self.step_state
        self._prev_balance_mode = self.active_strategy

        # Direction-agnostic lateral push recovery & post-handoff settling subsystem
        # (strictly inactive during quiet stance, sagittal pushes, small lateral pushes, and standup)
        has_full_legs = (
            self.rf_geom_id >= 0
            and self.lf_geom_id >= 0
            and self.right_sole_id >= 0
            and self.left_sole_id >= 0
            and "right_hip_roll_act" in self.act_map
            and "left_hip_roll_act" in self.act_map
        )
        self.lateral_recovery = (
            LateralPushRecovery(model, self.act_map, cfg=self._lateral_recovery_cfg)
            if has_full_legs
            else None
        )
        self.sagittal_recovery = (
            SagittalPushRecovery(model, cfg=self._sagittal_recovery_cfg)
            if has_full_legs
            else None
        )

    def reset(self):
        """Resets dynamic filters and stepping state to initial standing equilibrium."""
        self.step_state = "IDLE"
        self.swing_leg = None
        self.step_timer = 0.0
        self._right_in_support = None
        self._left_in_support = None
        self._ctrl_support_center = None
        self.prev_com = None
        self.com_vel = np.zeros(3)
        self._last_time = None
        self._com_err_int = np.zeros(2, dtype=np.float64)
        self._cop_filt = None
        self._cop_trim = np.zeros(2, dtype=np.float64)
        self._last_cop = np.zeros(2, dtype=np.float64)
        self._last_cop_des = np.zeros(2, dtype=np.float64)
        self._pitch_eq = None
        self._roll_eq = None
        self.active_strategy = "ANKLE"
        self._diag_knee_bend = 0.0
        self._diag_impact = 0.0
        self._last_diag = None
        self.diag_history.clear()
        self.transition_history.clear()
        self._prev_step_state = self.step_state
        self._prev_balance_mode = self.active_strategy
        if self.lateral_recovery is not None:
            self.lateral_recovery.reset()
        if self.sagittal_recovery is not None:
            self.sagittal_recovery.reset()

    def clear_diagnostics(self):
        """Clears logged controller diagnostic and transition buffers."""
        self.diag_history.clear()
        self.transition_history.clear()

    def get_last_diagnostic(self):
        """Returns the most recent controller diagnostic snapshot recorded in compute_control."""
        return self._last_diag

    def get_diagnostics(self):
        """Returns the buffered per-step controller diagnostics list."""
        return list(self.diag_history)

    def get_transitions(self):
        """Returns only diagnostic snapshots where step_state or balance_mode transitioned."""
        return list(self.transition_history)

    def _geom_xy_bounds(self, data: mujoco.MjData, geom_id: int):
        """Returns world-frame sole XY AABB (x_min, x_max, y_min, y_max) of a foot box geom."""
        corners = self._sole_corners_xy(data, geom_id)
        return (
            float(np.min(corners[:, 0])),
            float(np.max(corners[:, 0])),
            float(np.min(corners[:, 1])),
            float(np.max(corners[:, 1])),
        )

    def _sole_corners_xy(self, data: mujoco.MjData, geom_id: int) -> np.ndarray:
        """Returns 4x2 world XY coordinates of the sole face (bottom face of foot box)."""
        pos = data.geom_xpos[geom_id]
        rot = data.geom_xmat[geom_id].reshape(3, 3)
        hx, hy, hz = self.model.geom_size[geom_id]
        local_corners = np.array([
            [-hx, -hy, -hz],
            [+hx, -hy, -hz],
            [+hx, +hy, -hz],
            [-hx, +hy, -hz],
        ], dtype=np.float64)
        return (pos + local_corners @ rot.T)[:, :2]

    @staticmethod
    def _convex_hull_2d(points: np.ndarray) -> np.ndarray:
        """Computes CCW 2D convex hull of Nx2 points using Andrew's monotone chain."""
        if len(points) == 0:
            return np.empty((0, 2), dtype=np.float64)
        pts = np.unique(np.round(points, 9), axis=0)
        if len(pts) <= 2:
            return pts
        pts = pts[np.lexsort((pts[:, 1], pts[:, 0]))]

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

    @staticmethod
    def _polygon_area(poly: np.ndarray) -> float:
        """Exact area of a 2D convex polygon via Shoelace formula."""
        if len(poly) < 3:
            return 0.0
        x, y = poly[:, 0], poly[:, 1]
        return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))

    @staticmethod
    def _polygon_centroid(poly: np.ndarray) -> np.ndarray:
        """Area-weighted centroid of a 2D polygon."""
        if len(poly) == 0:
            return np.zeros(2, dtype=np.float64)
        if len(poly) < 3:
            return np.mean(poly, axis=0)
        x, y = poly[:, 0], poly[:, 1]
        xn, yn = np.roll(x, -1), np.roll(y, -1)
        cross = x * yn - xn * y
        a2 = float(np.sum(cross))
        if abs(a2) < 1e-12:
            return np.mean(poly, axis=0)
        return np.array([
            float(np.sum((x + xn) * cross) / (3.0 * a2)),
            float(np.sum((y + yn) * cross) / (3.0 * a2)),
        ], dtype=np.float64)

    @staticmethod
    def _polygon_signed_margin(poly: np.ndarray, pt: np.ndarray) -> float:
        """Signed Euclidean margin from pt to CCW convex polygon (+ inside, - outside)."""
        n = len(poly)
        if n < 3:
            return 0.0
        v0 = poly
        v1 = np.roll(poly, -1, axis=0)
        edges = v1 - v0
        lens = np.linalg.norm(edges, axis=1)
        valid_e = lens > 1e-12
        if not np.any(valid_e):
            return 0.0
        v0 = v0[valid_e]
        v1 = v1[valid_e]
        edges = edges[valid_e]
        lens = lens[valid_e]
        normals = np.column_stack((-edges[:, 1], edges[:, 0])) / lens[:, None]
        dists = np.einsum("ij,ij->i", pt[None, :] - v0, normals)
        min_d = float(np.min(dists))
        if min_d >= 0.0:
            return min_d
        # Outside: exact negative Euclidean distance to nearest edge segment
        l2 = lens ** 2
        t = np.clip(np.einsum("ij,ij->i", pt[None, :] - v0, edges) / l2, 0.0, 1.0)
        proj = v0 + t[:, None] * edges
        return -float(np.min(np.linalg.norm(proj - pt[None, :], axis=1)))

    @staticmethod
    def _shrink_convex_polygon(poly: np.ndarray, margin_x: float, margin_y: float) -> np.ndarray:
        """Clips CCW convex polygon inward by directional safe margins via Sutherland-Hodgman."""
        if len(poly) < 3:
            return poly
        clipped = poly.copy()
        n = len(poly)
        for i in range(n):
            a = poly[i]
            b = poly[(i + 1) % n]
            edge = b - a
            elen = float(np.linalg.norm(edge))
            if elen < 1e-12:
                continue
            n_in = np.array([-edge[1] / elen, edge[0] / elen], dtype=np.float64)
            inset = float(np.hypot(margin_x * n_in[0], margin_y * n_in[1]))
            p_ref = a + n_in * inset
            if len(clipped) == 0:
                break
            out = []
            prev = clipped[-1]
            prev_d = float(np.dot(prev - p_ref, n_in))
            for cur in clipped:
                cur_d = float(np.dot(cur - p_ref, n_in))
                if cur_d >= 0.0:
                    if prev_d < 0.0:
                        denom = prev_d - cur_d
                        t = prev_d / denom if abs(denom) > 1e-12 else 0.0
                        out.append(prev + t * (cur - prev))
                    out.append(cur)
                elif prev_d >= 0.0:
                    denom = prev_d - cur_d
                    t = prev_d / denom if abs(denom) > 1e-12 else 0.0
                    out.append(prev + t * (cur - prev))
                prev, prev_d = cur, cur_d
            clipped = np.asarray(out, dtype=np.float64) if out else np.empty((0, 2), dtype=np.float64)
        return clipped

    @classmethod
    def _clamp_point_to_polygon(cls, poly: np.ndarray, pt: np.ndarray, fallback: np.ndarray) -> np.ndarray:
        """Exact Euclidean projection of 2D point pt onto CCW convex polygon poly."""
        if len(poly) == 0:
            return fallback.copy()
        if len(poly) == 1:
            return poly[0].copy()
        v0 = poly
        v1 = np.roll(poly, -1, axis=0)
        edges = v1 - v0
        # Inside test for CCW convex polygon: cross(edge, pt - v0) >= 0 for all edges
        diff = pt[None, :] - v0
        cross = edges[:, 0] * diff[:, 1] - edges[:, 1] * diff[:, 0]
        if len(poly) >= 3 and np.all(cross >= -1e-12):
            return pt.copy()
        l2 = np.sum(edges ** 2, axis=1)
        valid_e = l2 > 1e-16
        if not np.any(valid_e):
            return fallback.copy()
        v0 = v0[valid_e]
        edges = edges[valid_e]
        l2 = l2[valid_e]
        t = np.clip(np.sum((pt[None, :] - v0) * edges, axis=1) / l2, 0.0, 1.0)
        proj = v0 + t[:, None] * edges
        d2 = np.sum((proj - pt[None, :]) ** 2, axis=1)
        return proj[int(np.argmin(d2))].copy()

    def _update_foot_support_hysteresis(self, fz_right: float, fz_left: float):
        """Updates per-foot contact support flags using force hysteresis."""
        if self._right_in_support is None:
            mid = 0.5 * (self.fz_support_enter + self.fz_support_exit)
            self._right_in_support = fz_right > min(5.0, mid)
        elif self._right_in_support:
            if fz_right <= self.fz_support_exit:
                self._right_in_support = False
        elif fz_right >= self.fz_support_enter:
            self._right_in_support = True

        if self._left_in_support is None:
            mid = 0.5 * (self.fz_support_enter + self.fz_support_exit)
            self._left_in_support = fz_left > min(5.0, mid)
        elif self._left_in_support:
            if fz_left <= self.fz_support_exit:
                self._left_in_support = False
        elif fz_left >= self.fz_support_enter:
            self._left_in_support = True

        supporting = []
        if self._right_in_support:
            supporting.append("right")
        if self._left_in_support:
            supporting.append("left")
        return supporting

    def _measure_ground_wrench(self, data: mujoco.MjData, y_mid: float):
        """Computes exact 6D ground reaction CoP and left/right vertical loads on the floor."""
        fz_total = 0.0
        fz_right = 0.0
        fz_left = 0.0
        moment_origin = np.zeros(3, dtype=np.float64)
        cf = self._c_force

        for i in range(data.ncon):
            con = data.contact[i]
            if self.floor_id >= 0:
                if con.geom1 == self.floor_id:
                    sign = 1.0
                    other_geom = con.geom2
                elif con.geom2 == self.floor_id:
                    sign = -1.0
                    other_geom = con.geom1
                else:
                    continue
            else:
                sign = 1.0
                other_geom = con.geom2

            mujoco.mj_contactForce(self.model, data, i, cf)
            rot_c = con.frame.reshape(3, 3)
            f_w = sign * (rot_c.T @ cf[:3])
            tau_w = sign * (rot_c.T @ cf[3:6])
            if f_w[2] <= 1e-4:
                continue

            fz_total += float(f_w[2])
            moment_origin += np.cross(con.pos, f_w) + tau_w

            body_id = int(self.model.geom_bodyid[other_geom])
            if body_id == self.rf_body_id:
                fz_right += float(f_w[2])
            elif body_id == self.lf_body_id:
                fz_left += float(f_w[2])
            elif con.pos[1] < y_mid:
                fz_right += float(f_w[2])
            else:
                fz_left += float(f_w[2])

        if fz_total > 10.0:
            cop = np.array([-moment_origin[1] / fz_total, moment_origin[0] / fz_total], dtype=np.float64)
            cop_valid = True
        else:
            cop = data.subtree_com[self.pelvis_id][:2].copy()
            cop_valid = False
        return cop, cop_valid, fz_total, fz_right, fz_left

    def update_state(self, data: mujoco.MjData, dt: float = None) -> dict:
        """
        Calculates exact CoM, CoM velocity via mj_subtreeVel, Instantaneous Capture Point,
        hysteresis-gated 2D convex-hull foot support polygon, and 6D measured ground CoP.
        """
        mujoco.mj_subtreeVel(self.model, data)
        com = data.subtree_com[self.pelvis_id].copy()
        self.com_vel = data.subtree_linvel[self.pelvis_id].copy()
        self.prev_com = com.copy()

        # Inverted pendulum natural frequency using exact gravity
        z0 = max(0.35, float(com[2]))
        omega_0 = float(np.sqrt(self.gravity / z0))

        # Instantaneous Capture Point: xi = x + x_dot / omega_0
        icp_x = float(com[0] + self.com_vel[0] / omega_0)
        icp_y = float(com[1] + self.com_vel[1] / omega_0)
        capture_point = np.array([icp_x, icp_y], dtype=np.float64)

        # Sole corners from actual rotated foot geom poses
        r_corners = self._sole_corners_xy(data, self.rf_geom_id)
        l_corners = self._sole_corners_xy(data, self.lf_geom_id)
        kin_hull = self._convex_hull_2d(np.vstack([r_corners, l_corners]))
        kin_center = self._polygon_centroid(kin_hull)

        cop, cop_valid, fz_total, fz_right, fz_left = self._measure_ground_wrench(data, float(kin_center[1]))
        supporting_feet = self._update_foot_support_hysteresis(fz_right, fz_left)

        active_pts = []
        if "right" in supporting_feet:
            active_pts.append(r_corners)
        if "left" in supporting_feet:
            active_pts.append(l_corners)

        if not active_pts:
            # Neither foot supporting (airborne): mark support explicitly invalid
            support_valid = False
            support_polygon = np.empty((0, 2), dtype=np.float64)
            control_polygon = np.empty((0, 2), dtype=np.float64)
            support_area = 0.0
            support_center = kin_center
            support_bounds = None
            cp_offset = capture_point - support_center
            mos_sagittal = 0.0
            mos_coronal = 0.0
            cop_margin_sagittal = 0.0
            cop_margin_coronal = 0.0
            support_margin_icp = 0.0
            support_margin_cop = 0.0
        else:
            support_valid = True
            support_polygon = self._convex_hull_2d(np.vstack(active_pts))
            support_area = self._polygon_area(support_polygon)
            support_center = self._polygon_centroid(support_polygon)
            supp_x_min = float(np.min(support_polygon[:, 0]))
            supp_x_max = float(np.max(support_polygon[:, 0]))
            supp_y_min = float(np.min(support_polygon[:, 1]))
            supp_y_max = float(np.max(support_polygon[:, 1]))
            support_bounds = (supp_x_min, supp_x_max, supp_y_min, supp_y_max)

            # Smooth control polygon contraction when one supporting foot gradually unloads
            if len(supporting_feet) == 2:
                fz_min = min(fz_right, fz_left)
                fz_max = max(fz_right, fz_left)
                if fz_min < self.fz_support_blend and fz_max > self.fz_support_blend:
                    w = float(np.clip(
                        (fz_min - self.fz_support_exit) / max(1e-3, self.fz_support_blend - self.fz_support_exit),
                        0.0, 1.0,
                    ))
                    s = w * w * (3.0 - 2.0 * w)
                    dom_corners = r_corners if fz_right >= fz_left else l_corners
                    unload_corners = l_corners if fz_right >= fz_left else r_corners
                    dom_centroid = np.mean(dom_corners, axis=0)
                    blended_unload = (1.0 - s) * dom_centroid[None, :] + s * unload_corners
                    control_polygon = self._convex_hull_2d(np.vstack([dom_corners, blended_unload]))
                else:
                    control_polygon = support_polygon
            else:
                control_polygon = support_polygon

            cp_offset = capture_point - support_center
            support_margin_icp = self._polygon_signed_margin(support_polygon, capture_point)
            support_margin_cop = self._polygon_signed_margin(support_polygon, cop)
            mos_sag_box = float(min(supp_x_max - icp_x, icp_x - supp_x_min))
            mos_cor_box = float(min(supp_y_max - icp_y, icp_y - supp_y_min))
            # Respect convex-hull diagonal boundaries (e.g., staggered feet)
            mos_sagittal = float(min(mos_sag_box, support_margin_icp)) if support_margin_icp < 0.0 else mos_sag_box
            mos_coronal = float(min(mos_cor_box, support_margin_icp)) if support_margin_icp < 0.0 else mos_cor_box
            cop_sag_box = float(min(supp_x_max - cop[0], cop[0] - supp_x_min))
            cop_cor_box = float(min(supp_y_max - cop[1], cop[1] - supp_y_min))
            cop_margin_sagittal = float(min(cop_sag_box, support_margin_cop)) if support_margin_cop < 0.0 else cop_sag_box
            cop_margin_coronal = float(min(cop_cor_box, support_margin_cop)) if support_margin_cop < 0.0 else cop_cor_box

        return {
            "com": com,
            "com_vel": self.com_vel.copy(),
            "omega_0": omega_0,
            "capture_point": capture_point,
            "support_valid": support_valid,
            "supporting_feet": supporting_feet,
            "support_polygon": support_polygon,
            "control_polygon": control_polygon,
            "support_area": support_area,
            "support_center": support_center,
            "support_bounds": support_bounds,
            "cp_offset": cp_offset,
            "mos_sagittal": mos_sagittal,
            "mos_coronal": mos_coronal,
            "support_margin_icp": support_margin_icp,
            "support_margin_cop": support_margin_cop,
            "cop": cop,
            "cop_valid": cop_valid,
            "fz_total": fz_total,
            "fz_right": fz_right,
            "fz_left": fz_left,
            "cop_margin_sagittal": cop_margin_sagittal,
            "cop_margin_coronal": cop_margin_coronal,
        }

    def _arbitrate_lateral_recovery_ownership(self, lat_rec, data: mujoco.MjData, st: dict, dt: float) -> None:
        """
        Single-owner same-tick arbitration between CyrusBalanceController stepping
        and LateralPushRecovery (G3-P2-B Rev 2.1).
        Runs immediately after self.step_state updates and BEFORE targets / kp_hip_cop_y_eff
        are computed so ownership transfer incurs zero 1-tick lag.
        Strictly a no-op when INACTIVE(narrow) with no active yield relaxation.
        """
        if lat_rec is None:
            return
        if lat_rec.is_inactive and lat_rec.stance_state == "NARROW" and not lat_rec.yield_relax_active:
            return
        if self.step_state != "IDLE":
            if lat_rec.mode in ("POST_HO_SETTLE", "RELEASE_CLEANUP"):
                lat_rec.yield_to_balance(self, data, st)
            elif lat_rec.is_inactive and lat_rec.stance_state == "WIDE" and not lat_rec.yield_relax_active:
                lat_rec.start_wide_stance_yield_relaxation(self, st=st)
        if lat_rec.yield_relax_active:
            lat_rec.step_yield_nominal_relaxation(self, dt, data=data, st=st)

    def compute_control(self, data: mujoco.MjData, gesture_offsets: dict = None) -> np.ndarray:
        """
        Calculates whole-body joint targets using continuous CoM/Capture-Point/CoP
        feedback combined with pelvis attitude stabilization and multi-strategy recovery.
        """
        if self._last_time is not None:
            raw_dt = float(data.time - self._last_time)
            dt = raw_dt if 1e-5 < raw_dt < 0.2 else float(self.model.opt.timestep)
        else:
            dt = float(self.model.opt.timestep)
        self._last_time = float(data.time)

        st = self.update_state(data, dt=dt)
        lat_rec = self.lateral_recovery if (self.enable_lateral_recovery and self.lateral_recovery is not None) else None
        sag_rec = self.sagittal_recovery if (self.enable_sagittal_recovery and self.sagittal_recovery is not None) else None
        sag_override_pre = bool(sag_rec is not None and sag_rec.in_recovery_override)
        if lat_rec is not None and not sag_override_pre:
            lat_rec.observe_and_maybe_trigger(data, st, dt, self.step_state, ctrl=self)
            lat_rec.apply_swing_debounce(st, dt, self.step_state, self.fz_support_exit)
            lat_rec.pre_control_update(self, data, st, dt)
        if sag_rec is not None:
            sag_rec.observe_and_maybe_trigger(data, st, dt, self.step_state, ctrl=self, lat_rec=lat_rec)
        com = st["com"]
        com_vel = st["com_vel"]
        support_valid = st["support_valid"]

        if support_valid:
            ctrl_cen_target = st["support_center"]
            if self._ctrl_support_center is None:
                self._ctrl_support_center = ctrl_cen_target.copy()
            else:
                tau_cen = 0.25 if self.step_state == "IDLE" else 0.04
                alpha_cen = min(1.0, dt / (dt + tau_cen))
                self._ctrl_support_center = (1.0 - alpha_cen) * self._ctrl_support_center + alpha_cen * ctrl_cen_target
            support_center = self._ctrl_support_center
        else:
            if self._ctrl_support_center is None:
                self._ctrl_support_center = st["support_center"].copy()
            support_center = self._ctrl_support_center

        cp_offset = st["capture_point"] - support_center
        cp_dist = float(np.linalg.norm(cp_offset))

        pelvis_rot = data.xmat[self.pelvis_id].reshape(3, 3)
        # World-consistent Tait-Bryan projections matching world angular velocity:
        # +pitch: +Z leans +X; +roll: +Z leans -Y (right-hand rule about +X)
        pelvis_pitch_abs = float(np.arctan2(pelvis_rot[0, 2], pelvis_rot[2, 2]))
        pelvis_roll_abs = float(np.arctan2(-pelvis_rot[1, 2], pelvis_rot[2, 2]))
        if self._pitch_eq is None:
            # Capture gentle nominal stance pitch bias (e.g., Pose C squat) if upright
            self._pitch_eq = float(np.clip(pelvis_pitch_abs, -0.06, 0.06))
            self._roll_eq = float(np.clip(pelvis_roll_abs, -0.04, 0.04))
        pelvis_pitch = pelvis_pitch_abs - self._pitch_eq
        pelvis_roll = pelvis_roll_abs - self._roll_eq
        omega_world = pelvis_rot @ data.qvel[3:6]
        roll_vel = float(omega_world[0])
        pitch_vel = float(omega_world[1])

        # -------------------------------------------------------------
        # 1. ADAPTIVE STRATEGY SELECTOR & CONTINUOUS CoM / CoP REFERENCE
        # -------------------------------------------------------------
        com_err = com[:2] - support_center
        if self._cop_filt is None or not st["cop_valid"] or not support_valid:
            self._cop_filt = st["cop"].copy()
        else:
            alpha_cop = min(1.0, dt / (dt + 0.016))
            self._cop_filt = (1.0 - alpha_cop) * self._cop_filt + alpha_cop * st["cop"]

        safe_x_max_sag = 0.0
        cand_cop_x_sag = 0.0
        if support_valid:
            safe_poly = self._shrink_convex_polygon(st["control_polygon"], self.cop_safe_margin_x, self.cop_safe_margin_y)
            if len(safe_poly) < 3:
                safe_poly = np.array([self._polygon_centroid(st["control_polygon"])], dtype=np.float64)
            safe_x_max_sag = float(np.max(safe_poly[:, 0]))

            # Leaky anti-windup integrator (deadband avoids charging on nominal <3mm bias)
            if self.step_state == "IDLE" and st["cop_valid"]:
                delta_cop_raw_x = self.cp_gain_x * cp_offset[0] + self.com_gain_x * com_err[0] + self.com_int_gain_x * self._com_err_int[0]
                delta_cop_raw_y = self.cp_gain_y * cp_offset[1] + self.com_gain_y * com_err[1] + self.com_int_gain_y * self._com_err_int[1]
                cand_raw = np.array([support_center[0] + delta_cop_raw_x, support_center[1] + delta_cop_raw_y], dtype=np.float64)
                safe_x_min, safe_x_max = float(np.min(safe_poly[:, 0])), float(np.max(safe_poly[:, 0]))
                safe_y_min, safe_y_max = float(np.min(safe_poly[:, 1])), float(np.max(safe_poly[:, 1]))
                in_safe_poly = (
                    self._polygon_signed_margin(safe_poly, cand_raw) > 0.0
                    if len(safe_poly) >= 3
                    else False
                )

                ex_drive = com_err[0] - float(np.clip(com_err[0], -0.003, 0.003))
                ey_drive = com_err[1] - float(np.clip(com_err[1], -0.003, 0.003))
                self._com_err_int *= np.exp(-dt / 2.0)
                for ax in (0, 1):
                    if self._com_err_int[ax] * com_vel[ax] < -1e-4 or self._com_err_int[ax] * com_err[ax] < 0.0:
                        self._com_err_int[ax] *= np.exp(-dt / 0.04)
                if in_safe_poly or (safe_x_min < cand_raw[0] < safe_x_max) or (np.sign(ex_drive) != np.sign(self._com_err_int[0])):
                    self._com_err_int[0] = float(np.clip(self._com_err_int[0] + ex_drive * dt, -0.05, 0.05))
                if in_safe_poly or (safe_y_min < cand_raw[1] < safe_y_max) or (np.sign(ey_drive) != np.sign(self._com_err_int[1])):
                    self._com_err_int[1] = float(np.clip(self._com_err_int[1] + ey_drive * dt, -0.05, 0.05))
            else:
                self._com_err_int *= np.exp(-dt / 0.15)

            delta_cop_x = self.cp_gain_x * cp_offset[0] + self.com_gain_x * com_err[0] + self.com_int_gain_x * self._com_err_int[0]
            delta_cop_y = self.cp_gain_y * cp_offset[1] + self.com_gain_y * com_err[1] + self.com_int_gain_y * self._com_err_int[1]
            cand_cop = np.array([support_center[0] + delta_cop_x, support_center[1] + delta_cop_y], dtype=np.float64)
            cand_cop_x_sag = float(cand_cop[0])
            cop_des = self._clamp_point_to_polygon(safe_poly, cand_cop, fallback=support_center)
            cop_err = cop_des - self._cop_filt
            beta_trim = min(0.32, dt / (dt + 0.050))
            if self.step_state == "IDLE" and st["cop_valid"]:
                for ax in (0, 1):
                    if self._cop_trim[ax] * cop_err[ax] < 0.0:
                        self._cop_trim[ax] *= np.exp(-dt / 0.015)
                self._cop_trim = np.clip((1.0 - beta_trim) * self._cop_trim + beta_trim * cop_err, -0.10, 0.10)
            else:
                self._cop_trim *= np.exp(-dt / 0.10)
            cop_fb = cop_err + self.ki_cop_trim * self._cop_trim
        else:
            # Both feet airborne: disable ground CoP feedback/integrators cleanly
            self._com_err_int *= np.exp(-dt / 0.15)
            self._cop_trim *= np.exp(-dt / 0.10)
            cop_des = support_center.copy()
            cop_err = np.zeros(2, dtype=np.float64)
            cop_fb = np.zeros(2, dtype=np.float64)

        self._last_cop = self._cop_filt.copy()
        self._last_cop_des = cop_des.copy()

        lat_override = bool(lat_rec is not None and lat_rec.in_recovery_override)
        sag_override = bool(sag_rec is not None and sag_rec.in_recovery_override)
        if self.step_state == "IDLE":
            # Stepping triggers only when Capture Point materially exits real foot support
            # and at least one hysteresis-confirmed supporting foot is grounded.
            if (not lat_override) and (not sag_override) and support_valid and (st["mos_sagittal"] < -0.045 or st["mos_coronal"] < -0.045 or abs(pelvis_pitch_abs) > 0.35 or abs(pelvis_roll_abs) > 0.35):
                supporting = st["supporting_feet"]
                if len(supporting) == 1:
                    # Single support: protect grounded stance foot; only the unloaded foot may swing
                    self.swing_leg = "left" if supporting[0] == "right" else "right"
                else:
                    # Double support: choose swing leg from desired step direction
                    if cp_offset[1] > 0.02:
                        self.swing_leg = "left"
                    elif cp_offset[1] < -0.02:
                        self.swing_leg = "right"
                    else:
                        self.swing_leg = "left" if com_vel[1] >= 0.0 else "right"

                self.step_state = "SWING"
                self.step_timer = 0.0
                self.active_strategy = "STEPPING"
                self.step_target_pitch = float(np.clip(cp_offset[0] * 3.5, -0.55, 0.55))
                self.step_target_roll = float(np.clip(cp_offset[1] * 2.5, -0.25, 0.25))

            elif cp_dist > 0.035 or abs(pitch_vel) > 0.6 or abs(roll_vel) > 0.5 or abs(pelvis_pitch_abs) > 0.08 or abs(pelvis_roll_abs) > 0.08:
                self.active_strategy = "HIP_ARM"
            else:
                self.active_strategy = "ANKLE"

        # Same-tick single-owner arbitration (must run after step_state update and before targets/kp_hip_cop_y)
        self._arbitrate_lateral_recovery_ownership(lat_rec, data, st, dt)

        # Initialize targets from nominal standing posture
        targets = np.zeros(self.model.nu, dtype=np.float32)
        for act_name, val in self.nominal_pose.items():
            if act_name in self.act_map:
                targets[self.act_map[act_name]] = val

        # -------------------------------------------------------------
        # 2. ANKLE STRATEGY (Continuous CoP Feedforward/Feedback + Pelvis Tilt)
        # -------------------------------------------------------------
        fz_eff = max(250.0, st["fz_total"]) if st["cop_valid"] else (self.total_mass * self.gravity)
        kp_ank_p_sum = max(1.0, float(self.act_kp[self.act_map["right_ankle_pitch_act"]] + self.act_kp[self.act_map["left_ankle_pitch_act"]]))
        kp_ank_r_sum = max(1.0, float(self.act_kp[self.act_map["right_ankle_roll_act"]] + self.act_kp[self.act_map["left_ankle_roll_act"]]))

        u_ff_pitch = ((fz_eff / kp_ank_p_sum) * (cop_des[0] - support_center[0])) if support_valid else 0.0
        u_ff_roll = (-(fz_eff / kp_ank_r_sum) * (cop_des[1] - support_center[1]) * 0.60) if support_valid else 0.0

        # Verified MuJoCo signs:
        # +ankle_pitch -> +CoP_x, -CoM_x (stabilizes +pitch & +cop_fb_x)
        # -ankle_roll  -> +CoP_y, -CoM_y (stabilizes -roll & +cop_fb_y)
        cmd_pitch = float(np.clip(
            u_ff_pitch + self.kp_cop_x * cop_fb[0] + 0.10 * com_vel[0] + self.kp_pitch * pelvis_pitch + self.kd_pitch * pitch_vel,
            -0.75, 0.75,
        ))
        cmd_roll = float(np.clip(
            u_ff_roll - self.kp_cop_y * cop_fb[1] - 0.12 * com_vel[1] + self.kp_roll * pelvis_roll + self.kd_roll * roll_vel,
            -0.38, 0.38,
        ))

        targets[self.act_map["right_ankle_pitch_act"]] += cmd_pitch
        targets[self.act_map["left_ankle_pitch_act"]] += cmd_pitch
        targets[self.act_map["right_ankle_roll_act"]] += cmd_roll
        targets[self.act_map["left_ankle_roll_act"]] += cmd_roll

        # -------------------------------------------------------------
        # 3. COORDINATED HIP & WAIST STRATEGY (CoM Pull + Upright Torso)
        # -------------------------------------------------------------
        # Verified MuJoCo signs:
        # +hip_pitch -> -pelvis_pitch, +CoP_x; +hip_roll -> +CoP_y, -CoM_y (parallelogram with -ankle_roll)
        hip_p = float(np.clip(
            1.8 * pelvis_pitch + 0.22 * pitch_vel + 0.40 * (cop_des[0] - support_center[0]) + 0.22 * cop_fb[0],
            -0.55, 0.55,
        ))
        waist_p = float(np.clip(
            -1.4 * pelvis_pitch - 0.16 * pitch_vel - 0.20 * cop_fb[0],
            -0.40, 0.40,
        ))
        kp_hip_cop_y_eff = lat_rec.get_effective_kp_hip_cop_y(self.kp_hip_cop_y) if lat_rec is not None else self.kp_hip_cop_y
        hip_r = float(np.clip(
            -2.0 * pelvis_roll - 0.18 * roll_vel + 1.25 * (cop_des[1] - support_center[1]) + kp_hip_cop_y_eff * cop_fb[1],
            -0.45, 0.45,
        ))
        waist_r = float(np.clip(
            -1.6 * pelvis_roll - 0.18 * roll_vel + 0.85 * (cop_des[1] - support_center[1]) + 0.35 * cop_fb[1] + 1.2 * com_err[1] + 0.18 * com_vel[1],
            -0.38, 0.38,
        ))

        targets[self.act_map["right_hip_pitch_act"]] += hip_p
        targets[self.act_map["left_hip_pitch_act"]] += hip_p
        targets[self.act_map["waist_pitch_act"]] += waist_p
        targets[self.act_map["right_hip_roll_act"]] += hip_r
        targets[self.act_map["left_hip_roll_act"]] += hip_r
        targets[self.act_map["waist_roll_act"]] += waist_r

        # -------------------------------------------------------------
        # 4. ARM COUNTERBALANCING (Dynamic Angular Momentum Injection)
        # -------------------------------------------------------------
        arm_p = float(np.clip(-0.65 * pitch_vel - 1.8 * pelvis_pitch - 0.8 * cop_err[0], -1.0, 1.0))
        targets[self.act_map["right_shoulder_pitch_act"]] += arm_p
        targets[self.act_map["left_shoulder_pitch_act"]] += arm_p

        arm_r = float(np.clip(0.40 * roll_vel + 1.0 * pelvis_roll, -0.50, 0.50))
        targets[self.act_map["right_shoulder_roll_act"]] += arm_r
        targets[self.act_map["left_shoulder_roll_act"]] += arm_r

        # Athletic elbow shock compliance
        targets[self.act_map["right_elbow_act"]] -= 0.15 * min(1.0, abs(pitch_vel))
        targets[self.act_map["left_elbow_act"]] -= 0.15 * min(1.0, abs(pitch_vel))

        # -------------------------------------------------------------
        # 5. KNEE FLEXION & SHOCK ABSORPTION
        # -------------------------------------------------------------
        impact = float(abs(pitch_vel) + 2.0 * abs(pelvis_pitch))
        knee_bend = 0.0
        if impact > 1.00 and self.step_state == "IDLE":
            knee_bend = float(np.clip(0.08 * (impact - 1.00), 0.0, 0.20))
            targets[self.act_map["right_knee_act"]] += knee_bend
            targets[self.act_map["left_knee_act"]] += knee_bend
            targets[self.act_map["right_hip_pitch_act"]] -= knee_bend / 2.0
            targets[self.act_map["left_hip_pitch_act"]] -= knee_bend / 2.0
            targets[self.act_map["right_ankle_pitch_act"]] -= knee_bend / 2.0
            targets[self.act_map["left_ankle_pitch_act"]] -= knee_bend / 2.0
        self._diag_impact = impact
        self._diag_knee_bend = knee_bend

        # -------------------------------------------------------------
        # 6. STEPPING STRATEGY EXECUTION
        # -------------------------------------------------------------
        if self.step_state == "SWING":
            self.step_timer += dt
            s = min(1.0, max(0.0, self.step_timer / self.step_duration))
            lift = 0.05 * 4.0 * s * (1.0 - s)
            advance = 0.5 * (1.0 - np.cos(np.pi * s))

            sw = self.swing_leg
            stance_leg = "left" if sw == "right" else "right"

            sw_hp = self.step_target_pitch * advance
            sw_hr = self.step_target_roll * advance
            sw_k = lift / 0.12

            targets[self.act_map[f"{sw}_hip_pitch_act"]] = sw_hp
            targets[self.act_map[f"{sw}_hip_roll_act"]] = sw_hr
            targets[self.act_map[f"{sw}_knee_act"]] = sw_k
            targets[self.act_map[f"{sw}_ankle_pitch_act"]] = -sw_hp / 2.0 - sw_k / 2.0

            # Stance leg stabilizes weight and counters roll
            targets[self.act_map[f"{stance_leg}_knee_act"]] += 0.08
            targets[self.act_map[f"{stance_leg}_hip_roll_act"]] += (0.05 if stance_leg == "right" else -0.05)

            if s >= 1.0:
                self.step_state = "LAND"
                self.step_timer = 0.0

        elif self.step_state == "LAND":
            self.step_timer += dt
            if self.step_timer >= 0.25:
                self.step_state = "IDLE"
                self.swing_leg = None

        # -------------------------------------------------------------
        # 7. ADD HIGH-LEVEL GESTURE OFFSETS
        # -------------------------------------------------------------
        if gesture_offsets:
            for act_name, offset in gesture_offsets.items():
                if act_name in self.act_map:
                    targets[self.act_map[act_name]] += offset

        # Direction-agnostic lateral push recovery, post-handoff settling, and INACTIVE(WIDE) M48 brief-loss CoP continuity
        # (strictly skipped in INACTIVE(NARROW) for bit-identical non-regression).
        # Single-owner coordinator mutex: sagittal_recovery runs only when lateral_recovery is inactive in NARROW stance.
        if lat_rec is not None and (not lat_rec.is_inactive or lat_rec.stance_state == "WIDE"):
            targets = lat_rec.post_control_shape(
                self, data, st, targets, dt, pelvis_roll, roll_vel, gesture_offsets=gesture_offsets
            )
        elif sag_rec is not None and sag_rec.needs_post_shape:
            targets = sag_rec.post_control_shape(
                self, data, st, targets, dt,
                pelvis_pitch, pitch_vel, pelvis_roll, roll_vel,
                cop_des, support_center, cop_fb, support_valid, safe_x_max_sag, cand_cop_x_sag,
            )

        # Clamp all commands within physical actuator limits
        for i in range(self.model.nu):
            ctrl_min, ctrl_max = self.model.actuator_ctrlrange[i]
            targets[i] = np.clip(targets[i], ctrl_min, ctrl_max)

        if lat_rec is not None and not lat_rec.is_inactive:
            lat_rec.record_last_ctrl(targets)

        # Record controller-state & transition diagnostic snapshot at every update
        diag = {
            "time": float(data.time),
            "step_state": self.step_state,
            "balance_mode": self.active_strategy,
            "impact": impact,
            "knee_bend": knee_bend,
            "_com_err_int": (float(self._com_err_int[0]), float(self._com_err_int[1])),
            "_cop_trim": (float(self._cop_trim[0]), float(self._cop_trim[1])),
            "cop_des": (float(cop_des[0]), float(cop_des[1])),
            "cop_measured": (float(st["cop"][0]), float(st["cop"][1])),
            "fz_left": float(st["fz_left"]),
            "fz_right": float(st["fz_right"]),
            "pelvis_roll": pelvis_roll,
            "pelvis_pitch": pelvis_pitch,
            "roll_vel": roll_vel,
            "pitch_vel": pitch_vel,
            "lateral_recovery_mode": lat_rec.mode if lat_rec is not None else "DISABLED",
            "lateral_recovery_stance": lat_rec.stance_state if lat_rec is not None else "DISABLED",
            "sagittal_recovery_mode": sag_rec.mode if sag_rec is not None else "DISABLED",
        }
        self._last_diag = diag
        self.diag_history.append(diag)
        if self.step_state != self._prev_step_state or self.active_strategy != self._prev_balance_mode:
            trans = dict(diag)
            trans["prev_step_state"] = self._prev_step_state
            trans["prev_balance_mode"] = self._prev_balance_mode
            self.transition_history.append(trans)
            self._prev_step_state = self.step_state
            self._prev_balance_mode = self.active_strategy

        return targets

    def get_telemetry(self, data: mujoco.MjData) -> dict:
        """
        Returns real-time telemetry dictionary of CoM, Capture Point, Margin of Stability,
        ground CoP, and internal controller correction/transition states.
        """
        st = self.update_state(data)
        pelvis_rot = data.xmat[self.pelvis_id].reshape(3, 3)
        pelvis_pitch_abs = float(np.arctan2(pelvis_rot[0, 2], pelvis_rot[2, 2]))
        pelvis_roll_abs = float(np.arctan2(-pelvis_rot[1, 2], pelvis_rot[2, 2]))
        pelvis_pitch = pelvis_pitch_abs - (self._pitch_eq if self._pitch_eq is not None else 0.0)
        pelvis_roll = pelvis_roll_abs - (self._roll_eq if self._roll_eq is not None else 0.0)
        omega_world = pelvis_rot @ data.qvel[3:6]

        return {
            "strategy": self.active_strategy,
            "balance_mode": self.active_strategy,
            "step_state": self.step_state,
            "swing_leg": self.swing_leg,
            "impact": self._diag_impact,
            "knee_bend": self._diag_knee_bend,
            "_com_err_int": (float(self._com_err_int[0]), float(self._com_err_int[1])),
            "_cop_trim": (float(self._cop_trim[0]), float(self._cop_trim[1])),
            "com": st["com"],
            "com_vel": st["com_vel"],
            "capture_point": st["capture_point"],
            "mos_sagittal": st["mos_sagittal"],
            "mos_coronal": st["mos_coronal"],
            "support_valid": st["support_valid"],
            "supporting_feet": st["supporting_feet"],
            "support_polygon": st["support_polygon"],
            "support_area": st["support_area"],
            "support_margin_icp": st["support_margin_icp"],
            "support_margin_cop": st["support_margin_cop"],
            "cop": st["cop"],
            "cop_measured": st["cop"],
            "cop_des": self._last_cop_des.copy(),
            "cop_margin_sagittal": st["cop_margin_sagittal"],
            "cop_margin_coronal": st["cop_margin_coronal"],
            "fz_left": st["fz_left"],
            "fz_right": st["fz_right"],
            "pelvis_roll": pelvis_roll,
            "pelvis_pitch": pelvis_pitch,
            "roll_vel": float(omega_world[0]),
            "pitch_vel": float(omega_world[1]),
            "lateral_recovery_mode": (
                self.lateral_recovery.mode
                if (self.enable_lateral_recovery and self.lateral_recovery is not None)
                else "DISABLED"
            ),
            "lateral_recovery_stance": (
                self.lateral_recovery.stance_state
                if (self.enable_lateral_recovery and self.lateral_recovery is not None)
                else "DISABLED"
            ),
        }


# Alias for explicit naming
CyrusDynamicBalanceEngine = CyrusBalanceController
