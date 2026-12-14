"""
Modular Sagittal Balance Stabilization & Forward (+X) Push-Recovery Subsystem for Cyrus-H04.

Parallel modular sibling to `controller/lateral_recovery.py`, integrated into
`controller/balance.py` via a minimal three-point single-owner coordinator hook.

Architecture (G3-P3-B3):
  1. Embedded G3-P3-B1 sagittal-gated standing stabilization (active only during
     sagittal-dominant disturbances in INACTIVE(NARROW); strictly 0-tick bit-exact
     no-op during quiet standing and all G3-P2 lateral/oblique/wide-stance runs):
       - Constant gravity ankle-pitch feedforward (fz_eff_pitch = M*g), cancelling
         raw fz_total algebraic gain bounce.
       - 8 ms LPF on pitch_vel inside cmd_pitch only, eliminating the 62.5 Hz
         settling limit cycle without delaying hip/waist damping.
       - Velocity-gated impulsive forward Hip+Waist angular-momentum response
         (vx > 0.22 m/s & candidate CoP entering 25 mm toe pre-margin).
  2. Dedicated 20 ms LPF centroidal external-force observer (fx_lpf, fy_lpf) +
     sagittal capture-point margin monitor with explicit 0-step vs. stepping gate.
  3. Full 7-phase Forward (+X) Stepping Lifecycle:
       INACTIVE -> WEIGHT_SHIFT -> SWING_FWD -> LAND_SPLIT -> SHIFT_TO_FRONT
       -> CLOSE_SWING -> CLOSE_SETTLE -> HANDOFF_BLEND -> POST_HO_SETTLE -> INACTIVE
  4. Strict Single-Owner Recovery Coordinator:
       - Mutually exclusive with `LateralPushRecovery`; never activates when
         `lateral_recovery` is active or in WIDE stance.
       - Yields cleanly to `lateral_recovery` during POST_HO_SETTLE with 0 ms conflict.
"""

from dataclasses import dataclass
import math
import numpy as np
import mujoco


def _solve_leg_ik_2link(
    dx_des: float,
    z_drop: float,
    L1: float = 0.400,
    L2: float = 0.340,
    pelvis_pitch: float = 0.0,
    ankle_extra: float = 0.0,
):
    """
    Exact verified 2-link sagittal leg IK for cyrus.xml:
      x_ank - x_hip = -L1*sin(q_hp) - L2*sin(q_hp + q_kn)
      z_hip - z_ank =  L1*cos(q_hp) + L2*cos(q_hp + q_kn)
      foot_flat: q_ap = -(pelvis_pitch + q_hp + q_kn) + ankle_extra
    Clamps reach smoothly below L1+L2 to avoid knee singularity and respects joint limits.
    """
    r_max = (L1 + L2) - 0.008  # 732 mm max reach (keeps knee >= ~12 deg)
    r_min = abs(L1 - L2) + 0.08
    r = math.hypot(dx_des, z_drop)
    if r > r_max:
        scale = r_max / r
        dx_des *= scale
        z_drop *= scale
        r = r_max
    elif r < r_min:
        scale = r_min / max(r, 1e-6)
        dx_des *= scale
        z_drop *= scale
        r = r_min
    c_kn = max(-1.0, min(1.0, (r * r - L1 * L1 - L2 * L2) / (2.0 * L1 * L2)))
    q_kn = math.acos(c_kn)
    phi = math.atan2(dx_des, z_drop)
    beta = math.atan2(L2 * math.sin(q_kn), L1 + L2 * math.cos(q_kn))
    q_hp = -(phi + beta)
    q_ap = -(pelvis_pitch + q_hp + q_kn) + ankle_extra
    # Safe internal clamps strictly inside cyrus.xml limits: hp[-80,45], kn[0,126], ap[-45.8,45.8]
    q_hp = max(-1.25, min(0.72, q_hp))
    q_kn = max(0.05, min(2.00, q_kn))
    q_ap = max(-0.74, min(0.74, q_ap))
    return q_hp, q_kn, q_ap


@dataclass
class SagittalRecoveryConfig:
    """Configuration for modular G3-P3-B3 sagittal stabilization and forward (+X) stepping."""

    # G3-P3-B1 embedded standing stabilization parameters
    tau_pvel_s: float = 0.008
    imp_hw_vx_min: float = 0.22
    imp_hw_pre_margin: float = 0.025
    imp_hw_k_e: float = 2.8
    imp_hw_k_v: float = 1.8
    imp_hw_tau_atk: float = 0.025
    imp_hw_tau_ret: float = 0.55
    imp_hw_hip_max: float = 0.22
    imp_hw_waist_max: float = 0.52
    imp_hw_waist_scale: float = 1.40

    # Observer & escalation gate thresholds (B3 refinement: 86.0 -> 83.5 N resolves +84N seam)
    obs_lpf_tau_s: float = 0.020
    fx_sus_thresh: float = 83.5
    fx_sus_persist_s: float = 0.18
    mos_esc_thresh: float = 0.000
    vx_esc_thresh: float = 0.28

    # Forward stepping trajectory timing & clearance (B3 refinement: 54 -> 64 mm resolves +100N scuff)
    t_ws: float = 0.075
    t_sw: float = 0.255
    sw_clear: float = 0.105
    t_sh_front: float = 0.45
    t_close: float = 0.36
    close_clear: float = 0.064
    t_handoff: float = 0.30

    # Independent backward (-X) escalation & stepping parameters (G3-P3-C2)
    bwd_fx_sus_thresh: float = 89.2
    bwd_fx_sus_persist_s: float = 0.18
    bwd_mos_dyn_fast: float = 0.008
    bwd_mos_dyn_slow: float = -0.004
    bwd_t_ws: float = 0.075
    bwd_t_sw: float = 0.320
    bwd_sw_clear: float = 0.090
    bwd_sw_ank_ex: float = 0.00
    bwd_step_len_min: float = 0.33
    bwd_step_len_max: float = 0.44
    bwd_step_len_cp_pad: float = 0.27
    bwd_step_len_fx_gain: float = 0.0015
    bwd_dx_sw_min: float = -0.38
    bwd_z_crouch_sw: float = 0.055
    bwd_z_crouch_land: float = 0.052
    bwd_waist_fwd_sw: float = 0.15
    bwd_waist_fwd_land: float = 0.14
    bwd_brace_fwd_max: float = 0.052
    bwd_t_shift: float = 0.56
    bwd_t_close: float = 0.36
    bwd_close_clear: float = 0.064
    bwd_close_lead: float = 0.045        # C2 A/B locked symmetric optimum (resolves -100N 0.50s @ 1.0ms with 4.4mm margin & preserves -320/-340N)
    bwd_close_lead_fwd: float = 0.072
    bwd_t_handoff: float = 0.30


class SagittalPushRecovery:
    """Modular sagittal balance enhancement (B1) + independent forward (+X, B3) & backward (-X, C2) stepping recovery."""

    BWD_OVERRIDE_MODES = (
        "BWD_WEIGHT_SHIFT",
        "BWD_SWING",
        "BWD_LAND_SPLIT",
        "BWD_SHIFT_TO_REAR",
        "BWD_CLOSE_SWING",
        "BWD_CLOSE_SETTLE",
        "BWD_HANDOFF_BLEND",
    )
    ACTIVE_MODES = (
        "WEIGHT_SHIFT",
        "SWING_FWD",
        "LAND_SPLIT",
        "SHIFT_TO_FRONT",
        "CLOSE_SWING",
        "CLOSE_SETTLE",
        "HANDOFF_BLEND",
        "BWD_WEIGHT_SHIFT",
        "BWD_SWING",
        "BWD_LAND_SPLIT",
        "BWD_SHIFT_TO_REAR",
        "BWD_CLOSE_SWING",
        "BWD_CLOSE_SETTLE",
        "BWD_HANDOFF_BLEND",
        "POST_HO_SETTLE",
    )
    OVERRIDE_MODES = (
        "WEIGHT_SHIFT",
        "SWING_FWD",
        "LAND_SPLIT",
        "SHIFT_TO_FRONT",
        "CLOSE_SWING",
        "CLOSE_SETTLE",
        "HANDOFF_BLEND",
        "BWD_WEIGHT_SHIFT",
        "BWD_SWING",
        "BWD_LAND_SPLIT",
        "BWD_SHIFT_TO_REAR",
        "BWD_CLOSE_SWING",
        "BWD_CLOSE_SETTLE",
        "BWD_HANDOFF_BLEND",
    )

    def __init__(self, model: mujoco.MjModel, cfg: SagittalRecoveryConfig = None):
        self.model = model
        self.cfg = cfg if cfg is not None else SagittalRecoveryConfig()
        self.total_mass = float(mujoco.mj_getTotalmass(model))
        self.gravity = float(abs(model.opt.gravity[2])) if abs(model.opt.gravity[2]) > 1e-6 else 9.81
        self.mg = self.total_mass * self.gravity

        self.pelvis_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self.floor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        self.rf_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "right_foot_geom")
        self.lf_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "left_foot_geom")
        self.r_sole_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "right_sole")
        self.l_sole_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "left_sole")
        assert self.r_sole_id >= 0 and self.l_sole_id >= 0, "Missing right_sole / left_sole sites in cyrus.xml"
        self.rf_bid = int(model.geom_bodyid[self.rf_gid])
        self.lf_bid = int(model.geom_bodyid[self.lf_gid])
        self._cf_buf = np.zeros(6, dtype=np.float64)

        self.L1 = 0.400
        self.L2 = 0.340
        self.z_stand_drop = (self.L1 + self.L2) * math.cos(0.175)  # 0.7287 m

        self.reset()

    def reset(self):
        # Recovery lifecycle state
        self.mode = "INACTIVE"
        self.phase_t = 0.0
        self.total_t = 0.0
        self.swing_leg = "right"
        self.stance_leg = "left"

        # B1 sagittal-gated stabilization state
        self._sag_armed = False
        self._sag_active_ticks = 0
        self._pvel_lpf = 0.0
        self._hip_ang_cmd = 0.0
        self._waist_ang_cmd = 0.0
        self._calm_t = 0.0

        # External force observer state
        self._prev_com_vel = None
        self.fx_lpf = 0.0
        self.fy_lpf = 0.0
        self._sustained_push_t = 0.0
        self._push_ended_t = 0.0

        # Step kinematics & handoff latches
        self.step_count = 0
        self._step_len_des = 0.32
        self._x_stance_0 = 0.0
        self._x_swing_0 = 0.0
        self._x_front_land = 0.0
        self._x_back_land = 0.0
        self._q_start = {}
        self._u_last = None
        self._u_ho_start = None
        self._land_settle_t = 0.0
        self._shift_hold_t = 0.0
        self._close_x_back_0 = 0.0
        self._close_x_front_0 = 0.0
        self._shift_x_start = 0.0
        self._shift_y_start = 0.0
        self._close_touched = False
        self._fwd_touched = False

        # Independent backward (-X) stepping state (G3-P3-C2)
        self._bwd_sus_t = 0.0
        self._bwd_step_len_des = 0.34
        self._bwd_touched = False
        self._bwd_push_ended_t = 0.0
        self._bwd_land_calm_t = 0.0
        self.bwd_step_count = 0

    @property
    def is_inactive(self) -> bool:
        return self.mode == "INACTIVE"

    @property
    def is_armed(self) -> bool:
        return self._sag_armed

    @property
    def in_recovery_override(self) -> bool:
        return self.mode in self.OVERRIDE_MODES

    @property
    def needs_post_shape(self) -> bool:
        return (self.mode != "INACTIVE") or self._sag_armed

    def _measure_grf(self, data: mujoco.MjData):
        fx = fy = fzl = fzr = 0.0
        for ci in range(data.ncon):
            con = data.contact[ci]
            if con.geom1 == self.floor_id:
                sgn = 1.0
                og = con.geom2
            elif con.geom2 == self.floor_id:
                sgn = -1.0
                og = con.geom1
            else:
                continue
            mujoco.mj_contactForce(self.model, data, ci, self._cf_buf)
            fw = sgn * (con.frame.reshape(3, 3).T @ self._cf_buf[:3])
            if fw[2] <= 1e-4:
                continue
            fx += float(fw[0])
            fy += float(fw[1])
            bid = int(self.model.geom_bodyid[og])
            if bid == self.lf_bid:
                fzl += float(fw[2])
            elif bid == self.rf_bid:
                fzr += float(fw[2])
        return fx, fy, fzl, fzr

    def _update_observer(self, data: mujoco.MjData, st: dict, dt: float):
        v = st["com_vel"][:2]
        if self._prev_com_vel is None:
            self._prev_com_vel = v.copy()
            return
        acc = (v - self._prev_com_vel) / max(dt, 1e-5)
        self._prev_com_vel = v.copy()
        fx_g, fy_g, _, _ = self._measure_grf(data)
        fx_raw = self.total_mass * float(acc[0]) - fx_g
        fy_raw = self.total_mass * float(acc[1]) - fy_g
        a_f = min(1.0, dt / (dt + self.cfg.obs_lpf_tau_s))
        self.fx_lpf = (1.0 - a_f) * self.fx_lpf + a_f * fx_raw
        self.fy_lpf = (1.0 - a_f) * self.fy_lpf + a_f * fy_raw

    @staticmethod
    def _lat_allows_sagittal(lat_rec) -> bool:
        return (lat_rec is None) or (lat_rec.is_inactive and lat_rec.stance_state == "NARROW")

    def _capture_joint_snapshot(self, ctrl, data: mujoco.MjData):
        snap = {}
        for nm, ai in ctrl.act_map.items():
            jid = int(self.model.actuator_trnid[ai, 0])
            snap[nm] = float(data.qpos[self.model.jnt_qposadr[jid]])
        return snap

    def observe_and_maybe_trigger(
        self,
        data: mujoco.MjData,
        st: dict,
        dt: float,
        bal_step_state: str,
        ctrl=None,
        lat_rec=None,
    ):
        """
        Single-owner Recovery Coordinator entry point.
        Updates force observer, B1 sagittal-activity gate, and forward-stepping escalation gate.
        Strictly 0-tick NO-OP on balance.py targets when lateral_recovery is active or in WIDE stance.
        """
        self._update_observer(data, st, dt)

        # Strict Recovery Coordinator arbitration: lateral_recovery owns WIDE stance and active lateral/oblique recoveries
        if not self._lat_allows_sagittal(lat_rec):
            if self.mode == "INACTIVE":
                self._sag_armed = False
                self._hip_ang_cmd = 0.0
                self._waist_ang_cmd = 0.0
                self._sustained_push_t = 0.0
                self._bwd_sus_t = 0.0
                return
            # Yield immediately to lateral_recovery during POST_HO_SETTLE with 0 ms ownership conflict
            if self.mode == "POST_HO_SETTLE":
                self.mode = "INACTIVE"
                self._sag_armed = False
                self._bwd_sus_t = 0.0
                return

        if self.mode != "INACTIVE":
            self._bwd_sus_t = 0.0
            return

        # Physical narrow-stance guard: never arm sagittal stabilization or stepping from a wide lateral stance
        # (protects standalone operation even when lateral_recovery is disabled or externally driven).
        stance_width_y = abs(float(data.site_xpos[self.l_sole_id, 1]) - float(data.site_xpos[self.r_sole_id, 1]))
        if stance_width_y > 0.30:
            self._sag_armed = False
            self._hip_ang_cmd = 0.0
            self._waist_ang_cmd = 0.0
            self._sustained_push_t = 0.0
            self._bwd_sus_t = 0.0
            return

        # --- 1. B1 Sagittal-Activity Gate (bit-exact 0-tick isolation on quiet / lateral / oblique) ---
        vx = float(st["com_vel"][0])
        vy = float(st["com_vel"][1])
        dcx = (
            float(ctrl._last_cop_des[0] - ctrl._ctrl_support_center[0])
            if (ctrl is not None and ctrl._last_cop_des is not None and ctrl._ctrl_support_center is not None)
            else 0.0
        )
        dcy = (
            float(ctrl._last_cop_des[1] - ctrl._ctrl_support_center[1])
            if (ctrl is not None and ctrl._last_cop_des is not None and ctrl._ctrl_support_center is not None)
            else 0.0
        )
        sag_dom = (
            (abs(vx) > 0.045 and abs(vx) >= 1.5 * max(abs(vy), 1e-4) and abs(dcy) < 0.035)
            or (abs(dcx) > 0.065 and abs(dcx) >= 1.5 * max(abs(dcy), 1e-4) and abs(vy) < 0.04)
        )
        if (not self._sag_armed) and sag_dom and bal_step_state == "IDLE":
            self._sag_armed = True
            self._calm_t = 0.0
            rot = data.xmat[self.pelvis_id].reshape(3, 3)
            self._pvel_lpf = float((rot @ data.qvel[3:6])[1])

        if not self._sag_armed:
            self._sustained_push_t = 0.0
            self._bwd_sus_t = 0.0
            return

        # --- 2. Forward (+X) Stepping Escalation Gate ---
        if bal_step_state != "IDLE" or not st["support_valid"]:
            return

        sb = st["support_bounds"]
        x_toe = float(sb[1]) if sb is not None else (float(st["support_center"][0]) + 0.145)
        cp_x = float(st["capture_point"][0])
        mos_fwd = x_toe - cp_x

        fx_dom = self.fx_lpf >= 1.5 * max(abs(self.fy_lpf), 1.0)
        vx_dom = vx >= 1.5 * max(abs(vy), 0.01)

        # Branch A: Sustained forward overload (> 83.5 N sustained >= 0.18 s; preserves 0.15 s impulsive <= 250 N as 0-step)
        fx_sus_thresh = float(self.cfg.fx_sus_thresh)
        if self.fx_lpf > fx_sus_thresh and fx_dom and vx > 0.03:
            self._sustained_push_t += dt
        else:
            self._sustained_push_t = max(0.0, self._sustained_push_t - 2.0 * dt)

        trig_sus = (
            self._sustained_push_t >= self.cfg.fx_sus_persist_s
            and self.fx_lpf > fx_sus_thresh
            and fx_dom
            and mos_fwd < 0.120
        )

        # Branch B: Impulsive / dynamic CP escape (fires before balance.py's -45 mm trigger,
        # while remaining inactive for +240/+250 N x 0.15 s handled by B1 ImpHW)
        trig_imp = (
            (mos_fwd < self.cfg.mos_esc_thresh and vx > self.cfg.vx_esc_thresh and vx_dom)
            or (mos_fwd < -0.006 and vx > 0.10 and vx_dom)
        )

        if trig_sus or trig_imp:
            self._enter_forward_recovery(ctrl, data, st)
            return

        # --- 3. Independent Backward (-X) Stepping Escalation Gate (G3-P3-C2) ---
        # Strictly -X only; never executes if forward triggered, unarmed, or lateral owns.
        x_heel = float(sb[0]) if sb is not None else (float(st["support_center"][0]) - 0.145)
        mos_bwd = cp_x - x_heel
        fx_neg = -self.fx_lpf
        fx_bwd_dom = fx_neg >= 1.5 * max(abs(self.fy_lpf), 1.0)
        vx_bwd_dom = (-vx) >= 1.5 * max(abs(vy), 0.01)

        if fx_neg > float(self.cfg.bwd_fx_sus_thresh) and fx_bwd_dom and vx < -0.025:
            self._bwd_sus_t += dt
        else:
            self._bwd_sus_t = max(0.0, self._bwd_sus_t - 2.0 * dt)

        trig_bwd_sus = self._bwd_sus_t >= float(self.cfg.bwd_fx_sus_persist_s) and mos_bwd < 0.135
        trig_bwd_dyn = (
            (mos_bwd < float(self.cfg.bwd_mos_dyn_fast) and vx < -0.28 and vx_bwd_dom)
            or (mos_bwd < float(self.cfg.bwd_mos_dyn_slow) and vx < -0.08 and vx_bwd_dom)
        )
        if trig_bwd_sus or trig_bwd_dyn:
            self._enter_backward_recovery(ctrl, data, st)

    def _enter_backward_recovery(self, ctrl, data: mujoco.MjData, st: dict):
        _, _, _, fz_r, fz_l = ctrl._measure_ground_wrench(data, float(data.xpos[self.pelvis_id, 1]))
        if fz_l < fz_r - 60.0:
            self.swing_leg = "left"
            self.stance_leg = "right"
        else:
            self.swing_leg = "right"
            self.stance_leg = "left"

        self.mode = "BWD_WEIGHT_SHIFT"
        self.phase_t = 0.0
        self.total_t = 0.0
        self.bwd_step_count = 0
        self._bwd_touched = False
        self._bwd_push_ended_t = 0.0
        self._bwd_land_calm_t = 0.0
        self._bwd_sus_t = 0.0
        self._hip_ang_cmd = 0.0
        self._waist_ang_cmd = 0.0
        self._q_start = self._capture_joint_snapshot(ctrl, data)
        if ctrl is not None:
            ctrl._com_err_int[:] = 0.0
            ctrl._cop_trim[:] = 0.0

    def _enter_forward_recovery(self, ctrl, data: mujoco.MjData, st: dict):
        if st["fz_left"] < st["fz_right"] - 15.0:
            self.swing_leg = "left"
            self.stance_leg = "right"
        else:
            self.swing_leg = "right"
            self.stance_leg = "left"

        self.mode = "WEIGHT_SHIFT"
        self.phase_t = 0.0
        self.total_t = 0.0
        self.step_count = 0
        self._push_ended_t = 0.0
        self._land_settle_t = 0.0
        self._shift_hold_t = 0.0
        self._fwd_touched = False
        self._close_touched = False
        self._hip_ang_cmd = 0.0
        self._waist_ang_cmd = 0.0

        sw_sid = self.r_sole_id if self.swing_leg == "right" else self.l_sole_id
        st_sid = self.l_sole_id if self.swing_leg == "right" else self.r_sole_id
        self._x_swing_0 = float(data.site_xpos[sw_sid, 0])
        self._x_stance_0 = float(data.site_xpos[st_sid, 0])
        self._q_start = self._capture_joint_snapshot(ctrl, data)
        cp_ahead = float(st["capture_point"][0]) - self._x_stance_0
        self._step_len_des = float(np.clip(cp_ahead + 0.16 + 0.0008 * max(0.0, self.fx_lpf), 0.28, 0.40))

    @staticmethod
    def _smooth_step(s: float) -> float:
        s = max(0.0, min(1.0, s))
        return 0.5 * (1.0 - math.cos(math.pi * s))

    def _apply_b1_standing_shaping(
        self,
        ctrl,
        data: mujoco.MjData,
        st: dict,
        targets: np.ndarray,
        dt: float,
        pelvis_pitch: float,
        pitch_vel: float,
        cop_des: np.ndarray,
        support_center: np.ndarray,
        cop_fb: np.ndarray,
        support_valid: bool,
        safe_x_max: float,
        cand_cop_x: float,
    ) -> np.ndarray:
        """
        Applies exact validated G3-P3-B1 standing corrections as deltas on top of balance.py targets:
          1. fz_eff_pitch = M*g (cancels raw fz_total algebraic bounce in u_ff_pitch)
          2. 8 ms LPF on pitch_vel inside cmd_pitch only (kills 62.5 Hz settling limit cycle)
          3. Velocity-gated impulsive forward Hip+Waist (vx > 0.22 m/s & CoP saturation)
        """
        self._sag_active_ticks += 1
        a_pv = min(1.0, dt / (dt + self.cfg.tau_pvel_s))
        self._pvel_lpf = (1.0 - a_pv) * self._pvel_lpf + a_pv * pitch_vel

        kp_ank_p_sum = max(
            1.0,
            float(ctrl.act_kp[ctrl.act_map["right_ankle_pitch_act"]] + ctrl.act_kp[ctrl.act_map["left_ankle_pitch_act"]]),
        )
        fz_orig = max(250.0, st["fz_total"]) if st["cop_valid"] else self.mg
        du_ff_pitch = (
            (((self.mg - fz_orig) / kp_ank_p_sum) * (cop_des[0] - support_center[0]))
            if support_valid
            else 0.0
        )
        du_kd_pitch = ctrl.kd_pitch * (self._pvel_lpf - pitch_vel)

        e_sat_x = (
            max(0.0, float(cand_cop_x - (safe_x_max - self.cfg.imp_hw_pre_margin)))
            if (support_valid and ctrl.step_state == "IDLE")
            else 0.0
        )
        vx_exc = max(0.0, float(st["com_vel"][0]) - self.cfg.imp_hw_vx_min)
        drive = (
            (self.cfg.imp_hw_k_e * e_sat_x + self.cfg.imp_hw_k_v * vx_exc)
            if (support_valid and e_sat_x > 1e-4 and vx_exc > 0.0)
            else 0.0
        )
        tgt_h = min(self.cfg.imp_hw_hip_max, drive)
        a_h = min(1.0, dt / (dt + (self.cfg.imp_hw_tau_atk if tgt_h > self._hip_ang_cmd else self.cfg.imp_hw_tau_ret)))
        self._hip_ang_cmd = (1.0 - a_h) * self._hip_ang_cmd + a_h * tgt_h
        tgt_w = min(self.cfg.imp_hw_waist_max, drive * self.cfg.imp_hw_waist_scale)
        a_w = min(1.0, dt / (dt + (self.cfg.imp_hw_tau_atk if tgt_w > self._waist_ang_cmd else self.cfg.imp_hw_tau_ret)))
        self._waist_ang_cmd = (1.0 - a_w) * self._waist_ang_cmd + a_w * tgt_w

        du_ap = du_ff_pitch + du_kd_pitch - ctrl.kp_pitch * self._hip_ang_cmd
        targets[ctrl.act_map["right_ankle_pitch_act"]] += du_ap
        targets[ctrl.act_map["left_ankle_pitch_act"]] += du_ap

        if self._hip_ang_cmd > 1e-6 or self._waist_ang_cmd > 1e-6:
            du_hp = -1.8 * self._hip_ang_cmd - self._hip_ang_cmd
            du_wp = +1.4 * self._hip_ang_cmd + self._waist_ang_cmd
            targets[ctrl.act_map["right_hip_pitch_act"]] += du_hp
            targets[ctrl.act_map["left_hip_pitch_act"]] += du_hp
            targets[ctrl.act_map["waist_pitch_act"]] += du_wp

        if (
            abs(float(st["com_vel"][0])) < 0.002
            and abs(pelvis_pitch) < 0.015
            and abs(pitch_vel) < 0.02
            and self._hip_ang_cmd < 1e-4
            and self._waist_ang_cmd < 1e-4
            and abs(self.fx_lpf) < 5.0
        ):
            self._calm_t += dt
            if self._calm_t >= 1.0:
                self._sag_armed = False
                self._calm_t = 0.0
        else:
            self._calm_t = 0.0
        return targets

    def post_control_shape(
        self,
        ctrl,
        data: mujoco.MjData,
        st: dict,
        targets: np.ndarray,
        dt: float,
        pelvis_pitch: float,
        pitch_vel: float,
        pelvis_roll: float,
        roll_vel: float,
        cop_des: np.ndarray,
        support_center: np.ndarray,
        cop_fb: np.ndarray,
        support_valid: bool,
        safe_x_max: float,
        cand_cop_x: float,
    ) -> np.ndarray:
        if self.mode == "INACTIVE":
            if self._sag_armed:
                return self._apply_b1_standing_shaping(
                    ctrl, data, st, targets, dt, pelvis_pitch, pitch_vel,
                    cop_des, support_center, cop_fb, support_valid, safe_x_max, cand_cop_x,
                )
            return targets

        if self.mode in self.BWD_OVERRIDE_MODES:
            return self._post_control_shape_backward(
                ctrl, data, st, targets, dt,
                pelvis_pitch, pitch_vel, pelvis_roll, roll_vel,
                cop_des, support_center, cop_fb, support_valid, safe_x_max, cand_cop_x,
            )

        self.phase_t += dt
        self.total_t += dt

        sw = self.swing_leg
        st_leg = self.stance_leg
        s_st = +1.0 if st_leg == "left" else -1.0

        com = st["com"]
        vx = float(st["com_vel"][0])
        vy = float(st["com_vel"][1])
        cp_x = float(st["capture_point"][0])
        cp_y = float(st["capture_point"][1])
        fz_sw = float(st["fz_right"] if sw == "right" else st["fz_left"])
        fz_st = float(st["fz_left"] if sw == "right" else st["fz_right"])
        sw_sid = self.r_sole_id if sw == "right" else self.l_sole_id
        st_sid = self.l_sole_id if sw == "right" else self.r_sole_id
        x_sw = float(data.site_xpos[sw_sid, 0])
        x_st = float(data.site_xpos[st_sid, 0])
        y_sw = float(data.site_xpos[sw_sid, 1])
        y_st = float(data.site_xpos[st_sid, 1])

        u = np.zeros(self.model.nu, dtype=np.float64)
        for nm, val in ctrl.nominal_pose.items():
            if nm in ctrl.act_map:
                u[ctrl.act_map[nm]] = float(val)

        u[ctrl.act_map["waist_pitch_act"]] = float(np.clip(-1.2 * pelvis_pitch - 0.18 * pitch_vel, -0.35, 0.35))
        u[ctrl.act_map["waist_roll_act"]] = float(np.clip(-1.6 * pelvis_roll - 0.20 * roll_vel, -0.35, 0.35))
        arm_p = float(np.clip(-0.55 * pitch_vel - 1.5 * pelvis_pitch, -0.80, 0.80))
        u[ctrl.act_map["left_shoulder_pitch_act"]] += arm_p
        u[ctrl.act_map["right_shoulder_pitch_act"]] += arm_p
        u[ctrl.act_map["left_hip_yaw_act"]] = 0.0
        u[ctrl.act_map["right_hip_yaw_act"]] = 0.0

        # =====================================================================
        # PHASE 1: WEIGHT_SHIFT — Unload swing foot laterally onto stance leg
        # =====================================================================
        if self.mode == "WEIGHT_SHIFT":
            t_ws = float(self.cfg.t_ws)
            s = self._smooth_step(self.phase_t / t_ws)
            y_tgt = s_st * 0.060 * s
            cp_err_y = cp_y - y_tgt
            lat_sh = float(np.clip(1.8 * cp_err_y, -0.18, 0.18))
            ar_cmd = float(np.clip(-lat_sh + 1.0 * pelvis_roll + 0.18 * roll_vel, -0.28, 0.28))
            w_ss_ws = float(np.clip((140.0 - fz_sw) / 100.0, 0.0, 1.0))
            hr_ds_ws = float(np.clip(+lat_sh - 1.6 * pelvis_roll - 0.20 * roll_vel, -0.28, 0.28))
            hr_ss_ws = float(np.clip(s_st * 0.08 + 2.4 * pelvis_roll + 0.28 * roll_vel, -0.32, 0.32))
            hr_st_cmd = (1.0 - w_ss_ws) * hr_ds_ws + w_ss_ws * hr_ss_ws

            z_drop_st = self.z_stand_drop - 0.035 * s
            st_hp, st_kn, st_ap = _solve_leg_ik_2link(0.0, z_drop_st, pelvis_pitch=pelvis_pitch)
            ap_brake = float(np.clip(0.14 + 0.30 * vx + 1.4 * pelvis_pitch + 0.26 * pitch_vel, -0.20, 0.42))

            u[ctrl.act_map[f"{st_leg}_hip_pitch_act"]] = st_hp
            u[ctrl.act_map[f"{st_leg}_knee_act"]] = st_kn
            u[ctrl.act_map[f"{st_leg}_ankle_pitch_act"]] = st_ap + ap_brake
            u[ctrl.act_map[f"{st_leg}_hip_roll_act"]] = hr_st_cmd
            u[ctrl.act_map[f"{st_leg}_ankle_roll_act"]] = ar_cmd

            sw_hp, sw_kn, sw_ap = _solve_leg_ik_2link(0.02 * s, self.z_stand_drop - 0.042 * s, pelvis_pitch=pelvis_pitch)
            u[ctrl.act_map[f"{sw}_hip_pitch_act"]] = sw_hp
            u[ctrl.act_map[f"{sw}_knee_act"]] = sw_kn
            u[ctrl.act_map[f"{sw}_ankle_pitch_act"]] = sw_ap
            u[ctrl.act_map[f"{sw}_hip_roll_act"]] = (
                hr_ds_ws * (1.0 - w_ss_ws) + float(np.clip(pelvis_roll, -0.20, 0.20)) * w_ss_ws
            )
            u[ctrl.act_map[f"{sw}_ankle_roll_act"]] = ar_cmd

            if (self.phase_t >= 0.055 and fz_sw < 70.0) or self.phase_t >= t_ws:
                self.mode = "SWING_FWD"
                self.phase_t = 0.0
                self.step_count += 1
                self._fwd_touched = False
                self._x_swing_0 = x_sw
                self._x_stance_0 = x_st
                cp_ahead = cp_x - x_st
                self._step_len_des = float(np.clip(cp_ahead + 0.27 + 0.0014 * max(0.0, self.fx_lpf), 0.36, 0.48))

        # =====================================================================
        # PHASE 2: SWING_FWD — World-referenced full-stride forward catch step
        # =====================================================================
        elif self.mode == "SWING_FWD":
            t_sw = float(self.cfg.t_sw)
            s_raw = min(1.0, self.phase_t / t_sw)
            s_x = math.sin(0.5 * math.pi * s_raw)
            s = self._smooth_step(s_raw)
            clr = float(self.cfg.sw_clear) * math.sin(math.pi * s_raw)

            if s_raw < 0.65:
                cp_ahead = cp_x - x_st
                tgt_live = float(np.clip(cp_ahead + 0.27 + 0.0014 * max(0.0, self.fx_lpf), 0.36, 0.48))
                self._step_len_des = 0.80 * self._step_len_des + 0.20 * tgt_live

            x_hip = float(data.xpos[self.pelvis_id, 0])
            z_drop_st = self.z_stand_drop - 0.065 * (0.35 + 0.65 * s)

            dx_st_hip = float(np.clip((x_st - 0.020) - x_hip, -0.26, 0.06))
            st_hp, st_kn, st_ap = _solve_leg_ik_2link(dx_st_hip, z_drop_st, pelvis_pitch=pelvis_pitch)
            st_ap = float(np.clip(st_ap + 0.12 * vx + 1.0 * pelvis_pitch + 0.20 * pitch_vel, -0.58, 0.42))

            y_err_st = cp_y - (y_st - s_st * 0.015)
            st_ar = float(np.clip(-2.2 * y_err_st + 0.9 * pelvis_roll + 0.16 * roll_vel, -0.32, 0.32))
            st_hr = float(np.clip(s_st * 0.11 + 3.4 * pelvis_roll + 0.38 * roll_vel, -0.38, 0.38))

            u[ctrl.act_map[f"{st_leg}_hip_pitch_act"]] = st_hp
            u[ctrl.act_map[f"{st_leg}_knee_act"]] = st_kn
            u[ctrl.act_map[f"{st_leg}_ankle_pitch_act"]] = st_ap
            u[ctrl.act_map[f"{st_leg}_hip_roll_act"]] = st_hr
            u[ctrl.act_map[f"{st_leg}_ankle_roll_act"]] = st_ar

            x_sw_tgt = (1.0 - s_x) * self._x_swing_0 + s_x * (x_st + self._step_len_des)
            dx_sw_hip = float(np.clip((x_sw_tgt - 0.020) - x_hip, -0.06, 0.45))
            ank_ex = -0.05 * math.sin(math.pi * s_raw)
            if self.step_count >= 2:
                sw_hp, sw_kn, sw_ap = _solve_leg_ik_2link(dx_sw_hip, z_drop_st - clr, pelvis_pitch=0.0, ankle_extra=ank_ex)
                sw_hp = float(np.clip(sw_hp - 0.85 * pelvis_pitch, -1.25, 0.72))
                sw_ap = float(np.clip(sw_ap - 0.15 * pelvis_pitch, -0.74, 0.74))
            else:
                sw_hp, sw_kn, sw_ap = _solve_leg_ik_2link(
                    dx_sw_hip, z_drop_st - clr, pelvis_pitch=pelvis_pitch, ankle_extra=ank_ex
                )

            # Exact world-Y swing placement: maintain >= 220 mm stance width & catch lateral CP drift
            s_fr = -s_st
            y_pel = float(data.xpos[self.pelvis_id, 1])
            y_sw_nom = y_st + s_fr * 0.220
            y_catch_ext = s_fr * max(0.0, s_fr * (cp_y - y_sw_nom) + 0.045)
            y_sw_des = y_sw_nom + float(np.clip(y_catch_ext, -0.06, 0.06))
            y_sw_tgt = (1.0 - s_x) * y_sw + s_x * y_sw_des
            sw_hr = float(np.clip((y_sw_tgt - (y_pel + s_fr * 0.110)) / 0.70 - pelvis_roll, -0.26, 0.26))
            sw_ar = float(np.clip(-(sw_hr + pelvis_roll), -0.26, 0.26))

            u[ctrl.act_map[f"{sw}_hip_pitch_act"]] = sw_hp
            u[ctrl.act_map[f"{sw}_knee_act"]] = sw_kn
            u[ctrl.act_map[f"{sw}_ankle_pitch_act"]] = sw_ap
            u[ctrl.act_map[f"{sw}_hip_roll_act"]] = sw_hr
            u[ctrl.act_map[f"{sw}_ankle_roll_act"]] = sw_ar

            if s_raw >= 0.78 and fz_sw > 140.0:
                self._fwd_touched = True
            if (self._fwd_touched and s_raw >= 0.90) or s_raw >= 1.0:
                self.mode = "LAND_SPLIT"
                self.phase_t = 0.0
                self._land_settle_t = 0.0
                self._push_ended_t = 0.0
                self._x_front_land = x_sw
                self._x_back_land = x_st
                ctrl._com_err_int[:] = 0.0
                ctrl._cop_trim[:] = 0.0
                if st["support_valid"]:
                    ctrl._ctrl_support_center = st["support_center"].copy()

        # =====================================================================
        # PHASE 3: LAND_SPLIT — Hold wide sagittal split stance & brace push
        # =====================================================================
        elif self.mode == "LAND_SPLIT":
            ctrl._com_err_int[:] = 0.0
            ctrl._cop_trim[:] = 0.0
            if st["support_valid"] and fz_sw > 100.0 and fz_st > 100.0:
                ctrl._ctrl_support_center = st["support_center"].copy()

            x_mid = 0.5 * (x_sw + x_st)
            y_mid = 0.5 * (y_sw + y_st)
            x_hip = float(data.xpos[self.pelvis_id, 0])
            fx_pos = max(0.0, self.fx_lpf)
            brace_back = float(np.clip(0.00068 * fx_pos + 0.050 * max(0.0, vx), 0.0, 0.095))
            x_pel_des = x_mid + 0.015 - brace_back
            x_ref_fr = 0.40 * x_hip + 0.60 * x_pel_des
            x_ref_bk = 0.40 * x_hip + 0.60 * x_pel_des
            dx_front = float(np.clip((x_sw - 0.020) - x_ref_fr, 0.04, 0.40))
            dx_back = float(np.clip((x_st - 0.020) - x_ref_bk, -0.36, -0.02))
            z_drop_split = self.z_stand_drop - 0.062

            s_fr = -s_st
            dz_lvl = float(np.clip(0.08 * pelvis_roll + 0.012 * roll_vel, -0.020, 0.020))
            fr_hp, fr_kn, fr_ap = _solve_leg_ik_2link(dx_front, z_drop_split - s_fr * dz_lvl, pelvis_pitch=0.0)
            bk_hp, bk_kn, bk_ap = _solve_leg_ik_2link(dx_back, z_drop_split - s_st * dz_lvl, pelvis_pitch=0.0)

            cp_err_x = cp_x - x_pel_des
            com_err_x = float(com[0]) - x_pel_des
            ap_ff = float(np.clip(0.00110 * fx_pos, 0.0, 0.145))
            ap_corr_fr = float(np.clip(ap_ff + 2.1 * cp_err_x + 1.2 * com_err_x + 1.6 * pelvis_pitch + 0.28 * pitch_vel, -0.22, 0.42))
            ap_corr_bk = float(np.clip(0.5 * ap_ff + 1.4 * cp_err_x + 0.8 * com_err_x + 1.2 * pelvis_pitch + 0.22 * pitch_vel, -0.24, 0.16))
            hp_corr = float(np.clip(2.0 * pelvis_pitch + 0.28 * pitch_vel + 0.48 * cp_err_x, -0.28, 0.32))
            kn_brace = float(np.clip(-0.30 * max(0.0, vx) - 0.0009 * fx_pos, -0.20, 0.0))

            u[ctrl.act_map[f"{sw}_hip_pitch_act"]] = fr_hp + hp_corr
            u[ctrl.act_map[f"{sw}_knee_act"]] = max(0.08, fr_kn + kn_brace)
            u[ctrl.act_map[f"{sw}_ankle_pitch_act"]] = float(np.clip(fr_ap + ap_corr_fr, -0.68, 0.68))

            u[ctrl.act_map[f"{st_leg}_hip_pitch_act"]] = bk_hp + hp_corr
            u[ctrl.act_map[f"{st_leg}_knee_act"]] = bk_kn
            u[ctrl.act_map[f"{st_leg}_ankle_pitch_act"]] = float(np.clip(bk_ap + ap_corr_bk, -0.68, 0.68))

            # Inherit balance.py's validated double-support coronal/roll targets directly
            w_ds = float(np.clip(min(fz_sw, fz_st) / 100.0, 0.0, 1.0))
            bal_fr_hr = float(targets[ctrl.act_map[f"{sw}_hip_roll_act"]])
            bal_bk_hr = float(targets[ctrl.act_map[f"{st_leg}_hip_roll_act"]])
            bal_fr_ar = float(targets[ctrl.act_map[f"{sw}_ankle_roll_act"]])
            bal_bk_ar = float(targets[ctrl.act_map[f"{st_leg}_ankle_roll_act"]])
            hr_ss = float(np.clip(2.4 * pelvis_roll + 0.30 * roll_vel, -0.30, 0.30))
            ar_ss = float(np.clip(-2.0 * (cp_y - y_mid) + 1.0 * pelvis_roll + 0.18 * roll_vel, -0.30, 0.30))
            if fz_sw >= fz_st:
                u[ctrl.act_map[f"{sw}_hip_roll_act"]] = w_ds * bal_fr_hr + (1.0 - w_ds) * (s_fr * 0.07 + hr_ss)
                u[ctrl.act_map[f"{st_leg}_hip_roll_act"]] = w_ds * bal_bk_hr + (1.0 - w_ds) * float(np.clip(pelvis_roll, -0.18, 0.18))
            else:
                u[ctrl.act_map[f"{sw}_hip_roll_act"]] = w_ds * bal_fr_hr + (1.0 - w_ds) * float(np.clip(pelvis_roll, -0.18, 0.18))
                u[ctrl.act_map[f"{st_leg}_hip_roll_act"]] = w_ds * bal_bk_hr + (1.0 - w_ds) * (s_st * 0.07 + hr_ss)
            u[ctrl.act_map[f"{sw}_ankle_roll_act"]] = w_ds * bal_fr_ar + (1.0 - w_ds) * ar_ss
            u[ctrl.act_map[f"{st_leg}_ankle_roll_act"]] = w_ds * bal_bk_ar + (1.0 - w_ds) * ar_ss
            u[ctrl.act_map["waist_roll_act"]] = float(targets[ctrl.act_map["waist_roll_act"]])
            u[ctrl.act_map["right_shoulder_roll_act"]] = float(targets[ctrl.act_map["right_shoulder_roll_act"]])
            u[ctrl.act_map["left_shoulder_roll_act"]] = float(targets[ctrl.act_map["left_shoulder_roll_act"]])

            # Optional Step-2 escalation if CP genuinely escapes past front toe
            x_front_toe = x_sw + 0.130
            step2_thresh = (x_front_toe - 0.020) if self.fx_lpf > 25.0 else (x_front_toe + 0.020)
            if (
                self.phase_t >= 0.16
                and self.step_count < 4
                and fz_sw > 240.0
                and (cp_x > step2_thresh and vx > 0.28)
            ):
                self.swing_leg, self.stance_leg = st_leg, sw
                self.mode = "SWING_FWD"
                self.phase_t = 0.0
                self.step_count += 1
                self._fwd_touched = False
                self._x_swing_0 = x_st
                self._x_stance_0 = x_sw
                cp_ahead = cp_x - x_sw
                self._step_len_des = float(np.clip(cp_ahead + 0.22 + 0.0010 * max(0.0, self.fx_lpf), 0.34, 0.44))
                self._u_last = u.copy()
                return u.astype(np.float32)

            if abs(self.fx_lpf) < 22.0:
                self._push_ended_t += dt
            else:
                self._push_ended_t = 0.0

            both_grounded = (fz_sw > 140.0 and fz_st > 100.0)
            if (
                self.phase_t >= 0.25
                and self._push_ended_t >= 0.20
                and both_grounded
                and abs(vx) < 0.09
                and abs(vy) < 0.07
                and abs(pelvis_roll) < 0.06
            ):
                self._land_settle_t += dt
            else:
                self._land_settle_t = 0.0

            if self._land_settle_t >= 0.12 or (self.phase_t >= 2.2 and self._push_ended_t >= 0.25 and both_grounded):
                # Adaptive closure anchor: keep whichever foot is closer to CoM as anchor (sw)
                if abs(float(com[0]) - x_st) + 0.015 < abs(float(com[0]) - x_sw):
                    self.swing_leg, self.stance_leg = st_leg, sw
                    self._close_x_front_0 = x_st
                    self._close_x_back_0 = x_sw
                else:
                    self._close_x_front_0 = x_sw
                    self._close_x_back_0 = x_st
                self.mode = "SHIFT_TO_FRONT"
                self.phase_t = 0.0
                self._shift_hold_t = 0.0
                self._shift_x_start = float(com[0])
                self._shift_y_start = float(com[1])

        # =====================================================================
        # PHASE 4: SHIFT_TO_FRONT — Shift CoM strictly inside anchor foot sole
        # =====================================================================
        elif self.mode == "SHIFT_TO_FRONT":
            ctrl._com_err_int[:] = 0.0
            ctrl._cop_trim[:] = 0.0
            s_fr = -s_st
            t_sh = float(self.cfg.t_sh_front)
            s = self._smooth_step(self.phase_t / t_sh)

            x_tgt = (1.0 - s) * self._shift_x_start + s * (x_sw - 0.005)
            y_tgt = (1.0 - s) * self._shift_y_start + s * (y_sw + s_fr * 0.005)
            x_hip = float(data.xpos[self.pelvis_id, 0])
            x_ref = 0.35 * x_hip + 0.65 * x_tgt

            z_drop = self.z_stand_drop - 0.055 * (1.0 - 0.40 * s)
            dz_lvl = float(np.clip(0.06 * pelvis_roll + 0.010 * roll_vel, -0.016, 0.016))
            fr_hp, fr_kn, fr_ap = _solve_leg_ik_2link(
                float(np.clip((x_sw - 0.020) - x_ref, -0.25, 0.25)), z_drop - s_fr * dz_lvl, pelvis_pitch=0.0
            )
            bk_hp, bk_kn, bk_ap = _solve_leg_ik_2link(
                float(np.clip((x_st - 0.020) - x_ref, -0.34, 0.34)), z_drop - s_st * dz_lvl, pelvis_pitch=0.0
            )

            cp_err_x = cp_x - x_tgt
            com_err_x = float(com[0]) - x_tgt
            cp_err_y = cp_y - y_tgt
            com_err_y = float(com[1]) - y_tgt
            ap_corr = float(np.clip(2.0 * cp_err_x + 1.2 * com_err_x + 1.5 * pelvis_pitch + 0.28 * pitch_vel, -0.30, 0.30))
            hp_corr = float(np.clip(1.6 * pelvis_pitch + 0.24 * pitch_vel, -0.25, 0.25))

            lat_shift = float(np.clip(2.4 * cp_err_y + 1.8 * com_err_y + 0.25 * vy, -0.24, 0.24))
            ar_corr = float(np.clip(-lat_shift + 1.2 * pelvis_roll + 0.22 * roll_vel, -0.34, 0.34))
            w_ss = float(np.clip((120.0 - fz_st) / 90.0, 0.0, 1.0))
            hr_ds = float(np.clip(+lat_shift - 1.6 * pelvis_roll - 0.24 * roll_vel, -0.32, 0.32))
            hr_ss = float(np.clip(s_fr * 0.09 + 2.8 * pelvis_roll + 0.32 * roll_vel, -0.34, 0.34))
            y_pel = float(data.xpos[self.pelvis_id, 1])
            hr_bk_clear = float(np.clip(((y_sw + s_st * 0.235) - (y_pel + s_st * 0.110)) / 0.70 - pelvis_roll, -0.26, 0.26))
            fr_hr = (1.0 - w_ss) * hr_ds + w_ss * hr_ss
            bk_hr = (1.0 - w_ss) * hr_ds + w_ss * hr_bk_clear

            u[ctrl.act_map["waist_roll_act"]] = float(np.clip(-1.6 * pelvis_roll - 0.22 * roll_vel + 1.4 * com_err_y + 0.22 * vy, -0.36, 0.36))
            u[ctrl.act_map[f"{sw}_hip_pitch_act"]] = fr_hp + hp_corr
            u[ctrl.act_map[f"{sw}_knee_act"]] = fr_kn
            u[ctrl.act_map[f"{sw}_ankle_pitch_act"]] = float(np.clip(fr_ap + ap_corr, -0.68, 0.68))
            u[ctrl.act_map[f"{sw}_hip_roll_act"]] = float(np.clip(fr_hr, -0.40, 0.40))
            u[ctrl.act_map[f"{sw}_ankle_roll_act"]] = float(np.clip(ar_corr, -0.34, 0.34))

            unload_s = max(0.0, s - 0.65) / 0.35 if abs(float(com[1]) - y_sw) < 0.055 else 0.0
            u[ctrl.act_map[f"{st_leg}_hip_pitch_act"]] = bk_hp + hp_corr
            u[ctrl.act_map[f"{st_leg}_knee_act"]] = bk_kn + 0.04 * unload_s
            u[ctrl.act_map[f"{st_leg}_ankle_pitch_act"]] = float(np.clip(bk_ap + 0.5 * ap_corr, -0.68, 0.68))
            u[ctrl.act_map[f"{st_leg}_hip_roll_act"]] = float(np.clip(bk_hr, -0.40, 0.40))
            u[ctrl.act_map[f"{st_leg}_ankle_roll_act"]] = float(np.clip(ar_corr, -0.34, 0.34))

            com_in_sole = (
                abs(float(com[1]) - y_sw) < 0.042
                and abs(float(com[0]) - x_sw) < 0.070
                and abs(vy) < 0.14
            )
            if (
                (self.phase_t >= 0.30 and fz_st < 85.0 and com_in_sole)
                or (self.phase_t >= t_sh + 0.10 and com_in_sole)
                or self.phase_t >= 1.40
            ):
                self.mode = "CLOSE_SWING"
                self.phase_t = 0.0
                self._close_touched = False
                self._close_x_back_0 = x_st
                self._close_x_front_0 = x_sw

        # =====================================================================
        # PHASE 5: CLOSE_SWING — Bring closing foot beside anchor foot (220 mm Y)
        # =====================================================================
        elif self.mode == "CLOSE_SWING":
            s_fr = -s_st
            t_cl = float(self.cfg.t_close)
            s_raw = min(1.0, self.phase_t / t_cl)
            s = self._smooth_step(s_raw)
            extra_drop = 0.025 * min(1.0, max(0.0, (self.phase_t - t_cl) / 0.12))
            clr = float(self.cfg.close_clear) * math.sin(math.pi * s_raw) - extra_drop

            x_hip = float(data.xpos[self.pelvis_id, 0])
            z_drop_fr = self.z_stand_drop - 0.032 * (1.0 - s)
            x_tgt = x_sw - 0.005 * (1.0 - s)
            y_tgt = y_sw - s_fr * 0.008 * s
            dx_fr_hip = float(np.clip((x_sw - 0.020) - x_hip, -0.12, 0.12))
            fr_hp, fr_kn, fr_ap = _solve_leg_ik_2link(dx_fr_hip, z_drop_fr, pelvis_pitch=pelvis_pitch)
            cp_err_x = cp_x - x_tgt
            cp_err_y = cp_y - y_tgt
            fr_ap = float(np.clip(fr_ap + 1.8 * cp_err_x + 1.6 * pelvis_pitch + 0.30 * pitch_vel, -0.52, 0.52))
            fr_ar = float(np.clip(-2.6 * cp_err_y + 1.0 * pelvis_roll + 0.18 * roll_vel, -0.34, 0.34))
            fr_hr = float(np.clip(s_fr * 0.10 + 3.2 * pelvis_roll + 0.36 * roll_vel, -0.38, 0.38))

            u[ctrl.act_map[f"{sw}_hip_pitch_act"]] = fr_hp
            u[ctrl.act_map[f"{sw}_knee_act"]] = fr_kn
            u[ctrl.act_map[f"{sw}_ankle_pitch_act"]] = fr_ap
            u[ctrl.act_map[f"{sw}_hip_roll_act"]] = fr_hr
            u[ctrl.act_map[f"{sw}_ankle_roll_act"]] = fr_ar

            y_pel = float(data.xpos[self.pelvis_id, 1])
            s_cl_x = self._smooth_step(min(1.0, s_raw / 0.78))
            sgn_cl = 1.0 if (x_sw >= self._close_x_back_0) else -1.0
            # Compensate 64 mm knee-extension shin-kick on descent and arc +30 mm outward mid-swing to prevent foot-foot clipping
            x_cl_tgt = (1.0 - s_cl_x) * self._close_x_back_0 + s_cl_x * (x_sw - sgn_cl * 0.072)
            y_cl_des = y_sw + s_st * (0.220 + 0.030 * math.sin(math.pi * s_raw))
            x_cl_cmd = x_cl_tgt + 1.10 * (x_cl_tgt - x_st) * (0.25 + 0.75 * s_cl_x)
            dx_cl = float(np.clip((x_cl_cmd - 0.020) - x_hip, -0.36, 0.36))
            cl_hp, cl_kn, cl_ap = _solve_leg_ik_2link(dx_cl, z_drop_fr - clr, pelvis_pitch=0.0)
            cl_hp = float(np.clip(cl_hp - pelvis_pitch, -1.25, 0.72))
            cl_hr = float(np.clip((y_cl_des - (y_pel + s_st * 0.110)) / 0.70 - pelvis_roll, -0.30, 0.30))
            cl_ar = float(np.clip(-(cl_hr + pelvis_roll), -0.30, 0.30))
            u[ctrl.act_map[f"{st_leg}_hip_pitch_act"]] = cl_hp
            u[ctrl.act_map[f"{st_leg}_knee_act"]] = cl_kn
            u[ctrl.act_map[f"{st_leg}_ankle_pitch_act"]] = cl_ap
            u[ctrl.act_map[f"{st_leg}_hip_roll_act"]] = cl_hr
            u[ctrl.act_map[f"{st_leg}_ankle_roll_act"]] = cl_ar

            if s_raw >= 0.85 and fz_st > 80.0:
                self._close_touched = True
            if (self._close_touched and s_raw >= 0.94) or self.phase_t >= t_cl + 0.22:
                self.mode = "CLOSE_SETTLE"
                self.phase_t = 0.0
                self._calm_t = 0.0

        # =====================================================================
        # PHASE 5B: CLOSE_SETTLE — Center CoM smoothly between closed feet
        # =====================================================================
        elif self.mode == "CLOSE_SETTLE":
            ctrl._com_err_int[:] = 0.0
            ctrl._cop_trim[:] = 0.0
            if st["support_valid"] and fz_sw > 100.0 and fz_st > 100.0:
                ctrl._ctrl_support_center = st["support_center"].copy()

            s_fr = -s_st
            s = self._smooth_step(self.phase_t / 0.30)
            x_mid = 0.5 * (x_sw + x_st)
            y_mid = 0.5 * (y_sw + y_st)
            z_drop = self.z_stand_drop - 0.025 * (1.0 - s)

            dx_fr = float(np.clip((x_sw - 0.020) - x_mid, -0.10, 0.10))
            dx_bk = float(np.clip((x_st - 0.020) - x_mid, -0.10, 0.10))
            dz_lvl = float(np.clip(0.08 * pelvis_roll + 0.012 * roll_vel, -0.018, 0.018))
            fr_hp, fr_kn, fr_ap = _solve_leg_ik_2link(dx_fr, z_drop - s_fr * dz_lvl, pelvis_pitch=pelvis_pitch)
            bk_hp, bk_kn, bk_ap = _solve_leg_ik_2link(dx_bk, z_drop - s_st * dz_lvl, pelvis_pitch=pelvis_pitch)

            cp_err_x = cp_x - x_mid
            com_err_x = float(com[0]) - x_mid
            com_err_y = float(com[1]) - y_mid
            ap_corr = float(np.clip(1.6 * cp_err_x + 0.9 * com_err_x + 1.5 * pelvis_pitch + 0.28 * pitch_vel, -0.32, 0.32))
            hp_corr = float(np.clip(1.8 * pelvis_pitch + 0.26 * pitch_vel, -0.28, 0.28))

            u[ctrl.act_map[f"{sw}_hip_pitch_act"]] = fr_hp + hp_corr
            u[ctrl.act_map[f"{sw}_knee_act"]] = fr_kn
            u[ctrl.act_map[f"{sw}_ankle_pitch_act"]] = float(np.clip(fr_ap + ap_corr, -0.68, 0.68))

            u[ctrl.act_map[f"{st_leg}_hip_pitch_act"]] = bk_hp + hp_corr
            u[ctrl.act_map[f"{st_leg}_knee_act"]] = bk_kn
            u[ctrl.act_map[f"{st_leg}_ankle_pitch_act"]] = float(np.clip(bk_ap + ap_corr, -0.68, 0.68))

            w_ds = float(np.clip(min(fz_sw, fz_st) / 100.0, 0.0, 1.0))
            bal_fr_hr = float(targets[ctrl.act_map[f"{sw}_hip_roll_act"]])
            bal_bk_hr = float(targets[ctrl.act_map[f"{st_leg}_hip_roll_act"]])
            bal_fr_ar = float(targets[ctrl.act_map[f"{sw}_ankle_roll_act"]])
            bal_bk_ar = float(targets[ctrl.act_map[f"{st_leg}_ankle_roll_act"]])
            hr_ss = float(np.clip(2.4 * pelvis_roll + 0.30 * roll_vel, -0.30, 0.30))
            ar_ss = float(np.clip(-2.0 * (cp_y - y_mid) + 1.0 * pelvis_roll + 0.18 * roll_vel, -0.30, 0.30))
            if fz_sw >= fz_st:
                u[ctrl.act_map[f"{sw}_hip_roll_act"]] = w_ds * bal_fr_hr + (1.0 - w_ds) * (s_fr * 0.07 + hr_ss)
                u[ctrl.act_map[f"{st_leg}_hip_roll_act"]] = w_ds * bal_bk_hr + (1.0 - w_ds) * float(np.clip(pelvis_roll, -0.18, 0.18))
            else:
                u[ctrl.act_map[f"{sw}_hip_roll_act"]] = w_ds * bal_fr_hr + (1.0 - w_ds) * float(np.clip(pelvis_roll, -0.18, 0.18))
                u[ctrl.act_map[f"{st_leg}_hip_roll_act"]] = w_ds * bal_bk_hr + (1.0 - w_ds) * (s_st * 0.07 + hr_ss)
            u[ctrl.act_map[f"{sw}_ankle_roll_act"]] = w_ds * bal_fr_ar + (1.0 - w_ds) * ar_ss
            u[ctrl.act_map[f"{st_leg}_ankle_roll_act"]] = w_ds * bal_bk_ar + (1.0 - w_ds) * ar_ss
            u[ctrl.act_map["waist_roll_act"]] = float(targets[ctrl.act_map["waist_roll_act"]])
            u[ctrl.act_map["right_shoulder_roll_act"]] = float(targets[ctrl.act_map["right_shoulder_roll_act"]])
            u[ctrl.act_map["left_shoulder_roll_act"]] = float(targets[ctrl.act_map["left_shoulder_roll_act"]])

            if (
                self.phase_t >= 0.22
                and min(fz_sw, fz_st) > 160.0
                and abs(vx) < 0.08
                and abs(vy) < 0.06
                and abs(pelvis_roll) < 0.05
                and abs(com_err_y) < 0.04
            ):
                self._calm_t += dt
            else:
                self._calm_t = 0.0

            if self._calm_t >= 0.10 or (self.phase_t >= 0.85 and min(fz_sw, fz_st) > 120.0):
                self.mode = "HANDOFF_BLEND"
                self.phase_t = 0.0
                self._u_ho_start = u.copy()
                ctrl._com_err_int[:] = 0.0
                ctrl._cop_trim[:] = 0.0
                ctrl._ctrl_support_center = st["support_center"].copy()

        # =====================================================================
        # PHASE 6: HANDOFF_BLEND — Smooth 0.30 s cosine blend to balance.py
        # =====================================================================
        elif self.mode == "HANDOFF_BLEND":
            t_ho = float(self.cfg.t_handoff)
            s = self._smooth_step(self.phase_t / t_ho)
            ctrl._com_err_int[:] = 0.0
            ctrl._cop_trim[:] = 0.0
            if st["support_valid"]:
                ctrl._ctrl_support_center = st["support_center"].copy()
            bal_u = targets.astype(np.float64).copy()
            bal_u = self._apply_b1_standing_shaping(
                ctrl, data, st, bal_u, dt, pelvis_pitch, pitch_vel,
                cop_des, support_center, cop_fb, support_valid, safe_x_max, cand_cop_x,
            )
            u = (1.0 - s) * self._u_ho_start + s * bal_u
            if self.phase_t >= t_ho:
                self.mode = "POST_HO_SETTLE"
                self.phase_t = 0.0
                self._calm_t = 0.0

        # =====================================================================
        # PHASE 7: POST_HO_SETTLE — Calm monitoring with B1 damping -> INACTIVE
        # =====================================================================
        elif self.mode == "POST_HO_SETTLE":
            u = targets.astype(np.float64).copy()
            u = self._apply_b1_standing_shaping(
                ctrl, data, st, u, dt, pelvis_pitch, pitch_vel,
                cop_des, support_center, cop_fb, support_valid, safe_x_max, cand_cop_x,
            )
            if (
                abs(vx) < 0.004
                and abs(vy) < 0.004
                and abs(pelvis_pitch) < 0.02
                and abs(pelvis_roll) < 0.015
                and min(fz_sw, fz_st) >= 240.0
            ):
                self._calm_t += dt
                if self._calm_t >= 0.40:
                    self.mode = "INACTIVE"
                    self._sag_armed = False
                    self._calm_t = 0.0
            else:
                self._calm_t = 0.0
            return u.astype(np.float32)

        self._u_last = u.copy()
        return u.astype(np.float32)

    # =========================================================================
    # INDEPENDENT BACKWARD (-X) 7-PHASE STEPPING CONTROLLER (G3-P3-C2)
    # =========================================================================
    def _apply_bwd_ds_coronal(
        self, ctrl, data, targets, u, sw, st_leg, s_sw, s_st, fz_sw, fz_st, y_sw, y_st, cp_y, y_mid, pelvis_roll, roll_vel
    ):
        """Double-support coronal inheritance + single-support cantilever & world-Y foot clearance protection."""
        w_ds = float(np.clip(min(fz_sw, fz_st) / 100.0, 0.0, 1.0))
        bal_sw_hr = float(targets[ctrl.act_map[f"{sw}_hip_roll_act"]])
        bal_st_hr = float(targets[ctrl.act_map[f"{st_leg}_hip_roll_act"]])
        bal_sw_ar = float(targets[ctrl.act_map[f"{sw}_ankle_roll_act"]])
        bal_st_ar = float(targets[ctrl.act_map[f"{st_leg}_ankle_roll_act"]])
        hr_ss = float(np.clip(2.4 * pelvis_roll + 0.30 * roll_vel, -0.30, 0.30))
        ar_ss = float(np.clip(-2.0 * (cp_y - y_mid) + 1.0 * pelvis_roll + 0.18 * roll_vel, -0.30, 0.30))
        y_pel = float(data.xpos[self.pelvis_id, 1])
        if fz_sw >= fz_st:
            hr_unloaded = float(np.clip(((y_sw + s_st * 0.220) - (y_pel + s_st * 0.110)) / 0.70 - pelvis_roll, -0.24, 0.24))
            u[ctrl.act_map[f"{sw}_hip_roll_act"]] = w_ds * bal_sw_hr + (1.0 - w_ds) * (s_sw * 0.07 + hr_ss)
            u[ctrl.act_map[f"{st_leg}_hip_roll_act"]] = w_ds * bal_st_hr + (1.0 - w_ds) * hr_unloaded
        else:
            hr_unloaded = float(np.clip(((y_st + s_sw * 0.220) - (y_pel + s_sw * 0.110)) / 0.70 - pelvis_roll, -0.24, 0.24))
            u[ctrl.act_map[f"{sw}_hip_roll_act"]] = w_ds * bal_sw_hr + (1.0 - w_ds) * hr_unloaded
            u[ctrl.act_map[f"{st_leg}_hip_roll_act"]] = w_ds * bal_st_hr + (1.0 - w_ds) * (s_st * 0.07 + hr_ss)
        u[ctrl.act_map[f"{sw}_ankle_roll_act"]] = w_ds * bal_sw_ar + (1.0 - w_ds) * ar_ss
        u[ctrl.act_map[f"{st_leg}_ankle_roll_act"]] = w_ds * bal_st_ar + (1.0 - w_ds) * ar_ss
        u[ctrl.act_map["waist_roll_act"]] = float(targets[ctrl.act_map["waist_roll_act"]])
        u[ctrl.act_map["right_shoulder_roll_act"]] = float(targets[ctrl.act_map["right_shoulder_roll_act"]])
        u[ctrl.act_map["left_shoulder_roll_act"]] = float(targets[ctrl.act_map["left_shoulder_roll_act"]])

    def _post_control_shape_backward(
        self,
        ctrl,
        data: mujoco.MjData,
        st: dict,
        targets: np.ndarray,
        dt: float,
        pelvis_pitch: float,
        pitch_vel: float,
        pelvis_roll: float,
        roll_vel: float,
        cop_des: np.ndarray,
        support_center: np.ndarray,
        cop_fb: np.ndarray,
        support_valid: bool,
        safe_x_max: float,
        cand_cop_x: float,
    ) -> np.ndarray:
        self._sag_active_ticks += 1
        self.phase_t += dt
        self.total_t += dt
        cfg = self.cfg
        u = targets.copy()

        com = st["com"]
        vx = float(st["com_vel"][0])
        vy = float(st["com_vel"][1])
        cp_x = float(st["capture_point"][0])
        cp_y = float(st["capture_point"][1])
        _, _, _, fz_r, fz_l = ctrl._measure_ground_wrench(data, float(data.xpos[self.pelvis_id, 1]))

        sw = self.swing_leg
        st_leg = self.stance_leg
        fz_sw = fz_r if sw == "right" else fz_l
        fz_st = fz_l if sw == "right" else fz_r
        s_st = +1.0 if st_leg == "left" else -1.0
        s_sw = -s_st

        x_r = float(data.site_xpos[self.r_sole_id, 0])
        y_r = float(data.site_xpos[self.r_sole_id, 1])
        x_l = float(data.site_xpos[self.l_sole_id, 0])
        y_l = float(data.site_xpos[self.l_sole_id, 1])
        x_sw, y_sw = (x_r, y_r) if sw == "right" else (x_l, y_l)
        x_st, y_st = (x_l, y_l) if sw == "right" else (x_r, y_r)

        for nm, val in ctrl.nominal_pose.items():
            if any(k in nm for k in ("shoulder", "elbow", "wrist", "neck", "head", "hip_yaw", "waist_yaw")):
                if nm in ctrl.act_map:
                    u[ctrl.act_map[nm]] = float(val)
        u[ctrl.act_map["waist_roll_act"]] = float(np.clip(-1.6 * pelvis_roll - 0.22 * roll_vel, -0.35, 0.35))
        u[ctrl.act_map["waist_pitch_act"]] = float(np.clip(-1.3 * pelvis_pitch - 0.20 * pitch_vel, -0.35, 0.45))

        # PHASE 1: BWD_WEIGHT_SHIFT — Unload swing foot onto front stance leg
        if self.mode == "BWD_WEIGHT_SHIFT":
            t_ws = float(cfg.bwd_t_ws)
            s = self._smooth_step(self.phase_t / t_ws)
            y_tgt = s_st * 0.060 * s
            cp_err_y = cp_y - y_tgt
            ar_cmd = float(np.clip(-2.4 * cp_err_y + 1.0 * pelvis_roll + 0.16 * roll_vel, -0.28, 0.28))

            x_hip = float(data.xpos[self.pelvis_id, 0])
            z_drop_st = self.z_stand_drop - 0.025 * s
            dx_st = float(np.clip((x_st - 0.020) - x_hip, -0.10, 0.22))
            st_hp, st_kn, st_ap = _solve_leg_ik_2link(dx_st, z_drop_st, pelvis_pitch=pelvis_pitch)
            st_ap = float(np.clip(st_ap + 0.16 * vx + 1.2 * pelvis_pitch + 0.22 * pitch_vel, -0.60, 0.38))

            sw_hp, sw_kn, sw_ap = _solve_leg_ik_2link(
                float(np.clip((x_sw - 0.020) - x_hip, -0.18, 0.12)),
                z_drop_st - 0.032 * s,
                pelvis_pitch=pelvis_pitch,
                ankle_extra=0.0,
            )
            sw_ap = float(np.clip(sw_ap, -0.66, 0.64))

            u[ctrl.act_map["waist_pitch_act"]] = float(
                np.clip(float(cfg.bwd_waist_fwd_sw) * s - 1.2 * pelvis_pitch - 0.18 * pitch_vel, -0.32, 0.48)
            )
            u[ctrl.act_map[f"{st_leg}_hip_pitch_act"]] = st_hp
            u[ctrl.act_map[f"{st_leg}_knee_act"]] = st_kn
            u[ctrl.act_map[f"{st_leg}_ankle_pitch_act"]] = st_ap
            u[ctrl.act_map[f"{st_leg}_hip_roll_act"]] = float(
                np.clip(s_st * 0.10 * s + 2.4 * pelvis_roll + 0.30 * roll_vel, -0.34, 0.34)
            )
            u[ctrl.act_map[f"{st_leg}_ankle_roll_act"]] = ar_cmd

            w_ss_ws = float(np.clip((120.0 - fz_sw) / 80.0, 0.0, 1.0))
            hr_ds_ws = float(np.clip(s_st * 0.05 * s - 1.4 * pelvis_roll, -0.24, 0.24))
            y_pel = float(data.xpos[self.pelvis_id, 1])
            hr_sw_clr = float(np.clip(((y_st + s_sw * 0.225) - (y_pel + s_sw * 0.110)) / 0.70 - pelvis_roll, -0.26, 0.26))
            u[ctrl.act_map[f"{sw}_hip_pitch_act"]] = sw_hp
            u[ctrl.act_map[f"{sw}_knee_act"]] = sw_kn
            u[ctrl.act_map[f"{sw}_ankle_pitch_act"]] = sw_ap
            u[ctrl.act_map[f"{sw}_hip_roll_act"]] = hr_ds_ws * (1.0 - w_ss_ws) + hr_sw_clr * w_ss_ws
            u[ctrl.act_map[f"{sw}_ankle_roll_act"]] = (
                ar_cmd * (1.0 - w_ss_ws) + float(np.clip(-(hr_sw_clr + pelvis_roll), -0.26, 0.26)) * w_ss_ws
            )

            if (self.phase_t >= 0.055 and fz_sw < 40.0 and fz_st > 350.0) or self.phase_t >= t_ws:
                self.mode = "BWD_SWING"
                self.phase_t = 0.0
                self.bwd_step_count += 1
                self._bwd_touched = False
                self._x_swing_0 = x_sw
                self._x_stance_0 = x_st
                cp_behind = x_st - cp_x
                self._bwd_step_len_des = float(
                    np.clip(
                        cp_behind + float(cfg.bwd_step_len_cp_pad) + float(cfg.bwd_step_len_fx_gain) * max(0.0, -self.fx_lpf),
                        float(cfg.bwd_step_len_min),
                        float(cfg.bwd_step_len_max),
                    )
                )

        # PHASE 2: BWD_SWING — Flat-sole mid-swing knee-fold arch backward catch step
        elif self.mode == "BWD_SWING":
            t_sw = float(cfg.bwd_t_sw)
            s_raw = min(1.0, self.phase_t / t_sw)
            s_x = math.sin(0.5 * math.pi * s_raw)
            s = self._smooth_step(s_raw)
            clr = float(cfg.bwd_sw_clear) * math.sin(math.pi * s_raw)

            if s_raw < 0.60:
                cp_behind = x_st - cp_x
                tgt_live = float(
                    np.clip(
                        cp_behind + float(cfg.bwd_step_len_cp_pad) + float(cfg.bwd_step_len_fx_gain) * max(0.0, -self.fx_lpf),
                        float(cfg.bwd_step_len_min),
                        float(cfg.bwd_step_len_max),
                    )
                )
                self._bwd_step_len_des = 0.78 * self._bwd_step_len_des + 0.22 * tgt_live

            x_hip = float(data.xpos[self.pelvis_id, 0])
            z_drop_st = self.z_stand_drop - float(cfg.bwd_z_crouch_sw) * (0.35 + 0.65 * s)

            dx_st_hip = float(np.clip((x_st - 0.020) - x_hip, -0.06, 0.32))
            st_hp, st_kn, st_ap = _solve_leg_ik_2link(dx_st_hip, z_drop_st, pelvis_pitch=pelvis_pitch)
            st_ap = float(np.clip(st_ap + 0.14 * vx + 1.1 * pelvis_pitch + 0.20 * pitch_vel, -0.62, 0.44))

            y_err_st = cp_y - (y_st - s_st * 0.015)
            st_ar = float(np.clip(-2.2 * y_err_st + 0.9 * pelvis_roll + 0.16 * roll_vel, -0.32, 0.32))
            st_hr = float(np.clip(s_st * 0.11 + 3.4 * pelvis_roll + 0.38 * roll_vel, -0.38, 0.38))

            u[ctrl.act_map["waist_pitch_act"]] = float(
                np.clip(float(cfg.bwd_waist_fwd_sw) - 1.1 * pelvis_pitch - 0.18 * pitch_vel, -0.30, 0.48)
            )
            u[ctrl.act_map[f"{st_leg}_hip_pitch_act"]] = st_hp
            u[ctrl.act_map[f"{st_leg}_knee_act"]] = st_kn
            u[ctrl.act_map[f"{st_leg}_ankle_pitch_act"]] = st_ap
            u[ctrl.act_map[f"{st_leg}_hip_roll_act"]] = st_hr
            u[ctrl.act_map[f"{st_leg}_ankle_roll_act"]] = st_ar

            x_sw_tgt = (1.0 - s_x) * self._x_swing_0 + s_x * (x_st - self._bwd_step_len_des)
            dx_sw_hip = float(np.clip((x_sw_tgt - 0.020) - x_hip, float(cfg.bwd_dx_sw_min), 0.06))
            ank_ex = float(cfg.bwd_sw_ank_ex) * math.sin(math.pi * s_raw)
            sw_hp, sw_kn, sw_ap = _solve_leg_ik_2link(
                dx_sw_hip, z_drop_st - clr, pelvis_pitch=pelvis_pitch, ankle_extra=ank_ex
            )
            # Mid-swing knee-fold arch (tapers by s_raw=0.82) prevents premature knee straightening before hip extends back
            kn_min_arch = 0.20 + 0.56 * math.sin(math.pi * min(1.0, s_raw / 0.82))
            if sw_kn < kn_min_arch:
                sw_kn = kn_min_arch
                sw_ap = -(pelvis_pitch + sw_hp + sw_kn) + ank_ex
            if s_raw >= 0.12:
                sw_hp = max(sw_hp, -0.28)
                sw_ap = -(pelvis_pitch + sw_hp + sw_kn) + ank_ex
            sw_hp = float(np.clip(sw_hp, -1.25, 0.72))
            sw_ap = float(np.clip(sw_ap, -0.68, 0.64))

            y_pel = float(data.xpos[self.pelvis_id, 1])
            y_sw_nom = y_st + s_sw * 0.220
            y_catch_ext = s_sw * max(0.0, s_sw * (cp_y - y_sw_nom) + 0.045)
            y_sw_des = y_sw_nom + float(np.clip(y_catch_ext, -0.06, 0.06))
            y_sw_tgt = (1.0 - s_x) * y_sw + s_x * y_sw_des
            sw_hr = float(np.clip((y_sw_tgt - (y_pel + s_sw * 0.110)) / 0.70 - pelvis_roll, -0.26, 0.26))
            sw_ar = float(np.clip(-(sw_hr + pelvis_roll), -0.26, 0.26))

            u[ctrl.act_map[f"{sw}_hip_pitch_act"]] = sw_hp
            u[ctrl.act_map[f"{sw}_knee_act"]] = sw_kn
            u[ctrl.act_map[f"{sw}_ankle_pitch_act"]] = sw_ap
            u[ctrl.act_map[f"{sw}_hip_roll_act"]] = sw_hr
            u[ctrl.act_map[f"{sw}_ankle_roll_act"]] = sw_ar

            if s_raw >= 0.80 and fz_sw > 140.0:
                self._bwd_touched = True
            if (self._bwd_touched and s_raw >= 0.90) or s_raw >= 1.0:
                self.mode = "BWD_LAND_SPLIT"
                self.phase_t = 0.0
                self._bwd_push_ended_t = 0.0
                self._bwd_land_calm_t = 0.0
                ctrl._com_err_int[:] = 0.0
                ctrl._cop_trim[:] = 0.0

        # PHASE 3: BWD_LAND_SPLIT — Flat-sole rear bracing + forward waist/hip CoM recovery pull
        elif self.mode == "BWD_LAND_SPLIT":
            x_rear = min(x_sw, x_st)
            x_front = max(x_sw, x_st)
            x_mid = 0.50 * (x_rear + x_front)
            y_mid = 0.50 * (y_sw + y_st)
            fx_neg = max(0.0, -self.fx_lpf)

            if fx_neg < 22.0:
                self._bwd_push_ended_t += dt
            else:
                self._bwd_push_ended_t = 0.0

            w_push = float(np.clip((fx_neg - 18.0) / 55.0, 0.0, 1.0))
            brace_fwd = float(cfg.bwd_brace_fwd_max) * w_push
            x_tgt = x_mid + brace_fwd

            x_hip = float(data.xpos[self.pelvis_id, 0])
            x_ref = 0.45 * x_hip + 0.55 * x_tgt
            z_drop = self.z_stand_drop - float(cfg.bwd_z_crouch_land) * (0.45 + 0.55 * w_push)

            com_err_x = float(com[0]) - x_tgt
            dz_bwd_push = float(np.clip(-0.10 * min(0.0, com_err_x) + 0.008 * w_push, 0.0, 0.014))
            dz_lvl = float(np.clip(0.08 * pelvis_roll + 0.012 * roll_vel, -0.018, 0.018))
            bk_hp, bk_kn, bk_ap = _solve_leg_ik_2link(
                float(np.clip((x_sw - 0.020) - x_ref, -0.34, 0.25)),
                z_drop - s_sw * dz_lvl + dz_bwd_push,
                pelvis_pitch=0.0,
            )
            fr_hp, fr_kn, fr_ap = _solve_leg_ik_2link(
                float(np.clip((x_st - 0.020) - x_ref, -0.25, 0.34)),
                z_drop - s_st * dz_lvl - 0.50 * dz_bwd_push,
                pelvis_pitch=0.0,
            )

            cp_err_x = cp_x - x_tgt
            ap_ff = -0.045 * w_push
            ap_corr_bk = float(
                np.clip(2.0 * cp_err_x + 1.3 * com_err_x + 1.4 * pelvis_pitch + 0.26 * pitch_vel + ap_ff, -0.24, 0.32)
            )
            ap_corr_fr = float(
                np.clip(1.7 * cp_err_x + 1.1 * com_err_x + 1.4 * pelvis_pitch + 0.26 * pitch_vel + ap_ff, -0.22, 0.32)
            )
            hp_pull = float(np.clip(0.85 * min(0.0, com_err_x), -0.10, 0.0))
            hp_corr = float(np.clip(1.6 * pelvis_pitch + 0.25 * pitch_vel + hp_pull, -0.28, 0.25))
            kn_brace = float(np.clip(-0.28 * max(0.0, -vx) - 0.0009 * fx_neg, -0.18, 0.0))
            waist_pull = float(np.clip(-1.8 * min(0.0, com_err_x), 0.0, 0.30))

            u[ctrl.act_map["waist_pitch_act"]] = float(
                np.clip(float(cfg.bwd_waist_fwd_land) * w_push + waist_pull - 1.5 * pelvis_pitch - 0.24 * pitch_vel, -0.32, 0.52)
            )
            u[ctrl.act_map[f"{sw}_hip_pitch_act"]] = float(np.clip(bk_hp + hp_corr, -1.25, 0.68))
            u[ctrl.act_map[f"{sw}_knee_act"]] = max(0.10, bk_kn + kn_brace)
            u[ctrl.act_map[f"{sw}_ankle_pitch_act"]] = float(np.clip(bk_ap + ap_corr_bk, -0.68, 0.64))

            u[ctrl.act_map[f"{st_leg}_hip_pitch_act"]] = float(np.clip(fr_hp + hp_corr, -1.25, 0.68))
            u[ctrl.act_map[f"{st_leg}_knee_act"]] = fr_kn
            u[ctrl.act_map[f"{st_leg}_ankle_pitch_act"]] = float(np.clip(fr_ap + ap_corr_fr, -0.68, 0.64))

            self._apply_bwd_ds_coronal(
                ctrl, data, targets, u, sw, st_leg, s_sw, s_st, fz_sw, fz_st, y_sw, y_st, cp_y, y_mid, pelvis_roll, roll_vel
            )

            x_rear_heel = x_rear - 0.130
            step2_thresh = (x_rear_heel + 0.020) if fx_neg > 25.0 else (x_rear_heel - 0.020)
            if (
                self.bwd_step_count < 3
                and self.phase_t >= 0.16
                and fz_sw > 240.0
                and cp_x < step2_thresh
                and vx < -0.28
            ):
                self.swing_leg, self.stance_leg = st_leg, sw
                self.mode = "BWD_SWING"
                self.phase_t = 0.0
                self.bwd_step_count += 1
                self._bwd_touched = False
                self._x_swing_0 = x_st
                self._x_stance_0 = x_sw
                cp_behind = x_sw - cp_x
                self._bwd_step_len_des = float(
                    np.clip(cp_behind + 0.22 + 0.0010 * fx_neg, float(cfg.bwd_step_len_min), float(cfg.bwd_step_len_max))
                )
                return u

            both_grounded = fz_sw > 110.0 and fz_st > 110.0
            calm_split = (
                self._bwd_push_ended_t >= 0.20
                and both_grounded
                and abs(vx) < 0.09
                and abs(vy) < 0.07
                and abs(pelvis_roll) < 0.06
            )
            if calm_split:
                self._bwd_land_calm_t += dt
            else:
                self._bwd_land_calm_t = max(0.0, self._bwd_land_calm_t - dt)

            if self.phase_t >= 0.35 and (self._bwd_land_calm_t >= 0.12 or (self.phase_t >= 2.2 and both_grounded)):
                if abs(float(com[0]) - x_st) < abs(float(com[0]) - x_sw) - 0.045:
                    self.swing_leg, self.stance_leg = self.stance_leg, self.swing_leg
                self.mode = "BWD_SHIFT_TO_REAR"
                self.phase_t = 0.0
                self._shift_x_start = float(com[0])
                self._shift_y_start = float(com[1])

        # PHASE 4: BWD_SHIFT_TO_REAR — Smooth weight transfer inside anchor sole
        elif self.mode == "BWD_SHIFT_TO_REAR":
            t_sh = float(cfg.bwd_t_shift)
            s = self._smooth_step(self.phase_t / t_sh)
            x_tgt = (1.0 - s) * self._shift_x_start + s * x_sw
            y_tgt = (1.0 - s) * self._shift_y_start + s * (y_sw + s_sw * 0.005)
            x_hip = float(data.xpos[self.pelvis_id, 0])
            x_ref = 0.35 * x_hip + 0.65 * x_tgt

            z_drop = self.z_stand_drop - 0.052 * (1.0 - 0.40 * s)
            dz_lvl = float(np.clip(0.06 * pelvis_roll + 0.010 * roll_vel, -0.016, 0.016))
            anc_hp, anc_kn, anc_ap = _solve_leg_ik_2link(
                float(np.clip((x_sw - 0.020) - x_ref, -0.26, 0.25)), z_drop - s_sw * dz_lvl, pelvis_pitch=0.0
            )
            cl_hp, cl_kn, cl_ap = _solve_leg_ik_2link(
                float(np.clip((x_st - 0.020) - x_ref, -0.32, 0.34)), z_drop - s_st * dz_lvl, pelvis_pitch=0.0
            )

            cp_err_x = cp_x - x_tgt
            com_err_x = float(com[0]) - x_tgt
            cp_err_y = cp_y - y_tgt
            com_err_y = float(com[1]) - y_tgt
            ap_corr = float(np.clip(2.0 * cp_err_x + 1.2 * com_err_x + 1.5 * pelvis_pitch + 0.28 * pitch_vel, -0.30, 0.30))
            hp_corr = float(np.clip(1.6 * pelvis_pitch + 0.24 * pitch_vel, -0.25, 0.25))

            lat_shift = float(np.clip(2.4 * cp_err_y + 1.8 * com_err_y + 0.25 * vy, -0.24, 0.24))
            ar_corr = float(np.clip(-lat_shift + 1.2 * pelvis_roll + 0.22 * roll_vel, -0.34, 0.34))
            w_ss = float(np.clip((120.0 - fz_st) / 90.0, 0.0, 1.0))
            hr_ds = float(np.clip(+lat_shift - 1.6 * pelvis_roll - 0.24 * roll_vel, -0.32, 0.32))
            hr_ss = float(np.clip(s_sw * 0.09 + 2.8 * pelvis_roll + 0.32 * roll_vel, -0.34, 0.34))
            y_pel = float(data.xpos[self.pelvis_id, 1])
            hr_cl_clear = float(
                np.clip(((y_sw + s_st * 0.235) - (y_pel + s_st * 0.110)) / 0.70 - pelvis_roll, -0.26, 0.26)
            )
            anc_hr = (1.0 - w_ss) * hr_ds + w_ss * hr_ss
            cl_hr = (1.0 - w_ss) * hr_ds + w_ss * hr_cl_clear

            u[ctrl.act_map["waist_roll_act"]] = float(
                np.clip(-1.6 * pelvis_roll - 0.22 * roll_vel + 1.4 * com_err_y + 0.22 * vy, -0.36, 0.36)
            )
            u[ctrl.act_map[f"{sw}_hip_pitch_act"]] = float(np.clip(anc_hp + hp_corr, -1.25, 0.68))
            u[ctrl.act_map[f"{sw}_knee_act"]] = anc_kn
            u[ctrl.act_map[f"{sw}_ankle_pitch_act"]] = float(np.clip(anc_ap + ap_corr, -0.68, 0.66))
            u[ctrl.act_map[f"{sw}_hip_roll_act"]] = float(np.clip(anc_hr, -0.40, 0.40))
            u[ctrl.act_map[f"{sw}_ankle_roll_act"]] = float(np.clip(ar_corr, -0.34, 0.34))

            unload_s = max(0.0, s - 0.65) / 0.35 if abs(float(com[1]) - y_sw) < 0.055 else 0.0
            u[ctrl.act_map[f"{st_leg}_hip_pitch_act"]] = float(np.clip(cl_hp + hp_corr, -1.25, 0.68))
            u[ctrl.act_map[f"{st_leg}_knee_act"]] = cl_kn + 0.04 * unload_s
            u[ctrl.act_map[f"{st_leg}_ankle_pitch_act"]] = float(np.clip(cl_ap + 0.5 * ap_corr, -0.68, 0.66))
            u[ctrl.act_map[f"{st_leg}_hip_roll_act"]] = float(np.clip(cl_hr, -0.40, 0.40))
            u[ctrl.act_map[f"{st_leg}_ankle_roll_act"]] = float(np.clip(ar_corr, -0.34, 0.34))

            com_in_sole = (
                abs(float(com[1]) - y_sw) < 0.042
                and abs(float(com[0]) - x_sw) < 0.070
                and abs(vy) < 0.14
            )
            if (
                (self.phase_t >= 0.30 and fz_st < 85.0 and com_in_sole)
                or (self.phase_t >= t_sh + 0.10 and com_in_sole)
                or self.phase_t >= 1.40
            ):
                self.mode = "BWD_CLOSE_SWING"
                self.phase_t = 0.0
                self._close_touched = False
                self._close_x_back_0 = x_st
                self._close_x_front_0 = x_sw

        # PHASE 5: BWD_CLOSE_SWING — Bring closing foot beside anchor foot (220 mm Y + outward arc)
        elif self.mode == "BWD_CLOSE_SWING":
            t_cl = float(cfg.bwd_t_close)
            s_raw = min(1.0, self.phase_t / t_cl)
            s = self._smooth_step(s_raw)
            extra_drop = 0.025 * min(1.0, max(0.0, (self.phase_t - t_cl) / 0.12))
            clr = float(cfg.bwd_close_clear) * math.sin(math.pi * s_raw) - extra_drop

            x_hip = float(data.xpos[self.pelvis_id, 0])
            z_drop_anc = self.z_stand_drop - 0.032 * (1.0 - s)
            x_tgt = x_sw + 0.005 * (1.0 - s)
            y_tgt = y_sw - s_sw * 0.008 * s
            dx_anc_hip = float(np.clip((x_sw - 0.020) - x_hip, -0.12, 0.12))
            anc_hp, anc_kn, anc_ap = _solve_leg_ik_2link(dx_anc_hip, z_drop_anc, pelvis_pitch=pelvis_pitch)
            cp_err_x = cp_x - x_tgt
            cp_err_y = cp_y - y_tgt
            anc_ap = float(np.clip(anc_ap + 1.8 * cp_err_x + 1.6 * pelvis_pitch + 0.30 * pitch_vel, -0.56, 0.52))
            anc_ar = float(np.clip(-2.6 * cp_err_y + 1.0 * pelvis_roll + 0.18 * roll_vel, -0.34, 0.34))
            anc_hr = float(np.clip(s_sw * 0.10 + 3.2 * pelvis_roll + 0.36 * roll_vel, -0.38, 0.38))

            u[ctrl.act_map[f"{sw}_hip_pitch_act"]] = anc_hp
            u[ctrl.act_map[f"{sw}_knee_act"]] = anc_kn
            u[ctrl.act_map[f"{sw}_ankle_pitch_act"]] = anc_ap
            u[ctrl.act_map[f"{sw}_hip_roll_act"]] = anc_hr
            u[ctrl.act_map[f"{sw}_ankle_roll_act"]] = anc_ar

            y_pel = float(data.xpos[self.pelvis_id, 1])
            s_cl_x = self._smooth_step(min(1.0, s_raw / 0.78))
            moving_fwd = x_sw >= self._close_x_back_0
            cl_stride = min(0.35, abs(x_sw - self._close_x_back_0))
            lead = float(cfg.bwd_close_lead_fwd) if moving_fwd else (float(cfg.bwd_close_lead) + 0.12 * cl_stride)
            sgn_cl = 1.0 if moving_fwd else -1.0
            x_cl_tgt = (1.0 - s_cl_x) * self._close_x_back_0 + s_cl_x * (x_sw - sgn_cl * lead)
            y_cl_des = y_sw + s_st * (0.220 + 0.030 * math.sin(math.pi * s_raw))
            x_cl_cmd = x_cl_tgt + 1.10 * (x_cl_tgt - x_st) * (0.25 + 0.75 * s_cl_x)
            dx_cl = float(np.clip((x_cl_cmd - 0.020) - x_hip, -0.32, 0.36))
            cl_hp, cl_kn, cl_ap = _solve_leg_ik_2link(dx_cl, z_drop_anc - clr, pelvis_pitch=0.0, ankle_extra=0.0)
            cl_hp = float(np.clip(cl_hp - pelvis_pitch, -1.25, 0.68))
            cl_ap = float(np.clip(cl_ap, -0.68, 0.66))
            cl_hr = float(np.clip((y_cl_des - (y_pel + s_st * 0.110)) / 0.70 - pelvis_roll, -0.30, 0.30))
            cl_ar = float(np.clip(-(cl_hr + pelvis_roll), -0.30, 0.30))

            u[ctrl.act_map[f"{st_leg}_hip_pitch_act"]] = cl_hp
            u[ctrl.act_map[f"{st_leg}_knee_act"]] = cl_kn
            u[ctrl.act_map[f"{st_leg}_ankle_pitch_act"]] = cl_ap
            u[ctrl.act_map[f"{st_leg}_hip_roll_act"]] = cl_hr
            u[ctrl.act_map[f"{st_leg}_ankle_roll_act"]] = cl_ar

            if s_raw >= 0.85 and fz_st > 80.0:
                self._close_touched = True
            if (self._close_touched and s_raw >= 0.94) or self.phase_t >= t_cl + 0.22:
                self.mode = "BWD_CLOSE_SETTLE"
                self.phase_t = 0.0
                self._calm_t = 0.0

        # PHASE 5B: BWD_CLOSE_SETTLE — Center CoM smoothly between closed feet
        elif self.mode == "BWD_CLOSE_SETTLE":
            ctrl._com_err_int[:] = 0.0
            ctrl._cop_trim[:] = 0.0
            if st["support_valid"] and fz_sw > 100.0 and fz_st > 100.0:
                ctrl._ctrl_support_center = st["support_center"].copy()

            s_rise = self._smooth_step(self.phase_t / 0.30)
            x_mid = 0.50 * (x_sw + x_st)
            y_mid = 0.50 * (y_sw + y_st)
            z_drop = self.z_stand_drop - 0.025 * (1.0 - s_rise)
            dz_lvl = float(np.clip(0.08 * pelvis_roll + 0.012 * roll_vel, -0.018, 0.018))

            anc_hp, anc_kn, anc_ap = _solve_leg_ik_2link(
                float(np.clip((x_sw - 0.020) - x_mid, -0.10, 0.10)), z_drop - s_sw * dz_lvl, pelvis_pitch=pelvis_pitch
            )
            cl_hp, cl_kn, cl_ap = _solve_leg_ik_2link(
                float(np.clip((x_st - 0.020) - x_mid, -0.10, 0.10)), z_drop - s_st * dz_lvl, pelvis_pitch=pelvis_pitch
            )
            ap_corr = float(
                np.clip(1.6 * (cp_x - x_mid) + 0.9 * (float(com[0]) - x_mid) + 1.5 * pelvis_pitch + 0.28 * pitch_vel, -0.32, 0.32)
            )
            hp_corr = float(np.clip(1.8 * pelvis_pitch + 0.26 * pitch_vel, -0.28, 0.28))

            u[ctrl.act_map[f"{sw}_hip_pitch_act"]] = anc_hp + hp_corr
            u[ctrl.act_map[f"{sw}_knee_act"]] = anc_kn
            u[ctrl.act_map[f"{sw}_ankle_pitch_act"]] = float(np.clip(anc_ap + ap_corr, -0.68, 0.68))

            u[ctrl.act_map[f"{st_leg}_hip_pitch_act"]] = cl_hp + hp_corr
            u[ctrl.act_map[f"{st_leg}_knee_act"]] = cl_kn
            u[ctrl.act_map[f"{st_leg}_ankle_pitch_act"]] = float(np.clip(cl_ap + ap_corr, -0.68, 0.68))

            self._apply_bwd_ds_coronal(
                ctrl, data, targets, u, sw, st_leg, s_sw, s_st, fz_sw, fz_st, y_sw, y_st, cp_y, y_mid, pelvis_roll, roll_vel
            )

            centered = (
                self.phase_t >= 0.22
                and min(fz_sw, fz_st) > 160.0
                and abs(vx) < 0.08 and abs(vy) < 0.06
                and abs(pelvis_roll) < 0.05 and abs(float(com[1]) - y_mid) < 0.040
            )
            if centered:
                self._calm_t += dt
            else:
                self._calm_t = 0.0
            if self._calm_t >= 0.10 or (self.phase_t >= 0.85 and min(fz_sw, fz_st) > 120.0):
                self._u_ho_start = u.copy()
                self.mode = "BWD_HANDOFF_BLEND"
                self.phase_t = 0.0
                self._pvel_lpf = float(pitch_vel)
                ctrl._com_err_int[:] = 0.0
                ctrl._cop_trim[:] = 0.0
                if st["support_valid"]:
                    ctrl._ctrl_support_center = st["support_center"].copy()

        # PHASE 6: BWD_HANDOFF_BLEND — Smooth 300 ms cosine blend into B1 balance.py
        elif self.mode == "BWD_HANDOFF_BLEND":
            ctrl._com_err_int[:] = 0.0
            ctrl._cop_trim[:] = 0.0
            if st["support_valid"] and fz_l > 80.0 and fz_r > 80.0:
                ctrl._ctrl_support_center = st["support_center"].copy()
            u_bal = targets.astype(np.float64).copy()
            u_bal = self._apply_b1_standing_shaping(
                ctrl, data, st, u_bal, dt, pelvis_pitch, pitch_vel,
                cop_des, support_center, cop_fb, support_valid, safe_x_max, cand_cop_x,
            )
            s = self._smooth_step(self.phase_t / float(cfg.bwd_t_handoff))
            u = (1.0 - s) * self._u_ho_start + s * u_bal
            if self.phase_t >= float(cfg.bwd_t_handoff):
                self.mode = "POST_HO_SETTLE"
                self.phase_t = 0.0
                self._calm_t = 0.0

        self._u_last = u.copy()
        return u
