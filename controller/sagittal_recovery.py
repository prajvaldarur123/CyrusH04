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

from collections import deque
from dataclasses import dataclass, replace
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


def _hlm7_slew_lpf(
    u: np.ndarray,
    arm_ids: list,
    buf_attr: str,
    obj,
    dt: float,
    tau: float,
    max_dps: float,
) -> None:
    """First-order LPF + symmetric angular rate limiter in native float64 for HLM-7 arm coordination."""
    prev = getattr(obj, buf_attr, None)
    cur = np.array([u[i] for i in arm_ids], dtype=np.float64)
    if prev is None or len(prev) != len(arm_ids):
        setattr(obj, buf_attr, cur.copy())
        return
    a = 1.0 - math.exp(-dt / max(tau, 1e-4))
    mx = math.radians(max_dps) * dt
    for k, ai in enumerate(arm_ids):
        t = (1.0 - a) * prev[k] + a * cur[k]
        du = t - prev[k]
        if abs(du) > mx:
            t = prev[k] + math.copysign(mx, du)
        prev[k] = t
        u[ai] = t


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

    # Stage ZF-2: Multi-step walking weight transfer, yaw damping & LIPM lateral CP capture
    fx_slow_tau_s: float = 0.150
    t_mws: float = 0.085
    bwd_t_mws: float = 0.085
    bwd_t_sw_multi: float = 0.265
    bwd_sw_clear_multi: float = 0.098
    mws_fz_st_min: float = 280.0
    mws_fz_sw_max: float = 225.0
    mws_com_y_max: float = 0.105
    mws_cp_y_max: float = 0.085
    multi_lat_cp_margin: float = 0.075
    multi_sw_clear_arc: float = 0.032

    # Stage 5 HLM-8 (CF-H8-1 & CF-H8-3): Impulsive observer fusion & transition re-arming
    imp_obs_window_s: float = 0.038
    imp_obs_f_2nd_N: float = 820.0
    imp_obs_j_min_Ns: float = 13.5
    split_early_phase_s: float = 1.25
    split_early_push_end_s: float = 0.70
    split_early_calm_s: float = 0.16


class SagittalPushRecovery:
    """Modular sagittal balance enhancement (B1) + independent forward (+X, B3) & backward (-X, C2) stepping recovery."""

    BWD_OVERRIDE_MODES = (
        "BWD_WEIGHT_SHIFT",
        "BWD_MULTI_WEIGHT_SHIFT",
        "BWD_SWING",
        "BWD_LAND_SPLIT",
        "BWD_SHIFT_TO_REAR",
        "BWD_CLOSE_SWING",
        "BWD_CLOSE_SETTLE",
        "BWD_HANDOFF_BLEND",
    )
    ACTIVE_MODES = (
        "WEIGHT_SHIFT",
        "MULTI_WEIGHT_SHIFT",
        "SWING_FWD",
        "LAND_SPLIT",
        "SHIFT_TO_FRONT",
        "CLOSE_SWING",
        "CLOSE_SETTLE",
        "HANDOFF_BLEND",
        "BWD_WEIGHT_SHIFT",
        "BWD_MULTI_WEIGHT_SHIFT",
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
        "MULTI_WEIGHT_SHIFT",
        "SWING_FWD",
        "LAND_SPLIT",
        "SHIFT_TO_FRONT",
        "CLOSE_SWING",
        "CLOSE_SETTLE",
        "HANDOFF_BLEND",
        "BWD_WEIGHT_SHIFT",
        "BWD_MULTI_WEIGHT_SHIFT",
        "BWD_SWING",
        "BWD_LAND_SPLIT",
        "BWD_SHIFT_TO_REAR",
        "BWD_CLOSE_SWING",
        "BWD_CLOSE_SETTLE",
        "BWD_HANDOFF_BLEND",
    )
    # G3-P3-D2: Grounded modes eligible for atomic SAG -> LAT ownership yield (NEVER during airborne swing!)
    GROUNDED_YIELD_MODES = (
        "LAND_SPLIT",
        "MULTI_WEIGHT_SHIFT",
        "SHIFT_TO_FRONT",
        "CLOSE_SETTLE",
        "HANDOFF_BLEND",
        "BWD_LAND_SPLIT",
        "BWD_MULTI_WEIGHT_SHIFT",
        "BWD_SHIFT_TO_REAR",
        "BWD_CLOSE_SETTLE",
        "BWD_HANDOFF_BLEND",
    )
    # PRE-skip is strictly restricted to split/shift modes and DISABLED during CLOSE_SETTLE / HANDOFF_BLEND
    SPLIT_PRE_SKIP_MODES = (
        "LAND_SPLIT",
        "MULTI_WEIGHT_SHIFT",
        "SHIFT_TO_FRONT",
        "BWD_LAND_SPLIT",
        "BWD_MULTI_WEIGHT_SHIFT",
        "BWD_SHIFT_TO_REAR",
    )
    # Stage 3 HLM-5: Smooth upper-body & closure coordination modes (single-step non-diagonal post-push only)
    _HLM5_CALM_MODES = (
        "SHIFT_TO_FRONT",
        "CLOSE_SWING",
        "CLOSE_SETTLE",
        "HANDOFF_BLEND",
        "BWD_SHIFT_TO_REAR",
        "BWD_CLOSE_SWING",
        "BWD_CLOSE_SETTLE",
        "BWD_HANDOFF_BLEND",
    )
    _HLM5_ARM_ACT_NAMES = (
        "right_shoulder_pitch_act",
        "right_shoulder_roll_act",
        "right_elbow_act",
        "left_shoulder_pitch_act",
        "left_shoulder_roll_act",
        "left_elbow_act",
    )
    _HLM5_WAIST_ACT_NAMES = ("waist_pitch_act", "waist_roll_act")
    _HLM5_ROLL_ACT_NAMES = (
        "right_hip_roll_act",
        "left_hip_roll_act",
        "right_ankle_roll_act",
        "left_ankle_roll_act",
    )
    # Stage 3 HLM-6: Touchdown impact cushioning & compliant double-support transitions
    _HLM6_FWD_LEG_ACT_NAMES = (
        "right_hip_yaw_act",
        "right_hip_roll_act",
        "right_hip_pitch_act",
        "right_knee_act",
        "right_ankle_pitch_act",
        "right_ankle_roll_act",
        "left_hip_yaw_act",
        "left_hip_roll_act",
        "left_hip_pitch_act",
        "left_knee_act",
        "left_ankle_pitch_act",
        "left_ankle_roll_act",
    )

    _HLM8_RC1_CORONAL_MODES = (
        "HANDOFF_BLEND",
        "BWD_HANDOFF_BLEND",
        "POST_HO_SETTLE",
    )
    _HLM8_RC1_CORONAL_ACT_NAMES = (
        "left_ankle_roll_act",
        "right_ankle_roll_act",
        "left_hip_roll_act",
        "right_hip_roll_act",
        "waist_roll_act",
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
        self._h7s_buf = None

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

        # Stage ZF-2 multi-step walking state (yaw ref, slow force LPF, lateral swing latch)
        self._yaw_ref = 0.0
        self._fx_slow = 0.0
        self._y_swing_0 = 0.0
        self._mws_hold_t = 0.0

        # Diagonal & cross-axis coordination state (G3-P3-D2 / D1b)
        self._fy_diag = 0.0
        self._diag_active = False
        self._a2_diag_band = False
        self._dy_land_ref = 0.220
        self._lat_preempt_t = 0.0
        self._yielded_to_lat_dir = 0
        self._diag_active_ticks = 0
        self._d3_yield_count = 0
        self._sag_flicker_s = 0.0
        self._diag_lat_seen = False
        self._last_ds_poly = None
        self._last_ds_ctrl_poly = None
        self._last_ds_bounds = None
        self._last_ds_center = None
        self._last_ds_area = 0.0

        # Stage ZF-3 Phase 3: Diagonal multi-step, combined-norm escalation, wide LAT->SAG & P2/P3 latches
        self._cfz2_fy_slow = 0.0
        self._cfz3_diag_imp_f_t = 0.0
        self._cfz3_diag_imp_b_t = 0.0
        self._cfz3_diag_bwd_sus_t = 0.0
        self._wide_lat_entry = False
        self._p2_aborted_sh = False
        self._p3_fwd_hi_t = 0.0
        self._p3_bwd_hi_t = 0.0
        # Stage 5 HLM-8 runtime state (impulsive observer + CF-H8-3 re-arming/early split exit)
        self._h8_sring = deque()
        self._h8_v_prev = None
        self.jx_36 = 0.0
        self.jy_36 = 0.0
        self.j_norm_36 = 0.0
        self.f_2nd_36 = 0.0
        self.imp_confirmed = False
        self._h83_split_calm_t = 0.0
        self._h83_rearm_streak = 0.0
        self._h83_rearm_dir = 0
        self._h83_pending_dir = 0
        self._reset_hlm5_state()
        self._reset_hlm6_state()
        self._reset_hlm8_rc1_state()

    def _reset_hlm8_rc1_state(self) -> None:
        """Reset Step 5C RC-1 coronal stability state (M48 brief-loss hold + adaptive 25 ms LPF)."""
        self._h8_rc1_u_prev = None
        self._h8_rc1_cor_buf = None
        self._h8_rc1_held_cor = None
        self._h8_rc1_prev_sup_n = 2
        self._h8_rc1_loss_t = 0.0
        self._h8_rc1_resume_t = -1.0
        self._h8_rc1_hold_active = False

    def _reset_hlm5_state(self) -> None:
        """Reset Stage 3 HLM-5 calm-closure smoothing buffers."""
        self._h5_prev_mode = "INACTIVE"
        self._h5_u_prev = None
        self._h5_roll_u0 = None
        self._h5_roll_t = 0.0
        self._h5_arm_f = None
        self._h5_waist_prev = None

    def _reset_hlm6_state(self) -> None:
        """Reset Stage 3 HLM-6 touchdown compliance and bumpless transition buffers."""
        self._h6_prev_mode = "INACTIVE"
        self._h6_u_prev = None
        self._h6_blend_u0 = None
        self._h6_blend_t = 0.0
        self._h6_cush_active = False
        self._h6_cor_active = False
        self._h7s_buf = None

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
        prev_fx_slow = self._fx_slow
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
        a_sl = min(1.0, dt / (dt + self.cfg.fx_slow_tau_s))
        self._fx_slow = (1.0 - a_sl) * self._fx_slow + a_sl * self.fx_lpf
        # Stage ZF-3 (CF-Z2): Reject single-tick landing impact spikes on _fx_slow strictly when _diag_active
        if self._diag_active:
            fz_tot = float(st["fz_left"]) + float(st["fz_right"])
            if fz_tot > 1000.0 and abs(self.fx_lpf - prev_fx_slow) > 55.0:
                self._fx_slow = prev_fx_slow
            if fz_tot <= 1000.0:
                a_fy = 1.0 - math.exp(-dt / 0.18)
                self._cfz2_fy_slow = (1.0 - a_fy) * self._cfz2_fy_slow + a_fy * float(self.fy_lpf)

        # HLM-8 CF-H8-1: 38 ms impulsive impact boxcar (strictly gated <= 0.015 s to isolate 50 Hz evals)
        if 1e-5 < dt <= 0.015:
            sim_t = float(data.time)
            fn = math.hypot(fx_raw, fy_raw)
            self._h8_sring.append((sim_t, fx_raw * dt, fy_raw * dt, fn))
            while len(self._h8_sring) > 1 and (sim_t - self._h8_sring[0][0]) > self.cfg.imp_obs_window_s:
                self._h8_sring.popleft()
            self.jx_36 = sum(x[1] for x in self._h8_sring)
            self.jy_36 = sum(x[2] for x in self._h8_sring)
            self.j_norm_36 = math.hypot(self.jx_36, self.jy_36)
            fs_desc = sorted((x[3] for x in self._h8_sring), reverse=True)
            self.f_2nd_36 = fs_desc[1] if len(fs_desc) >= 2 else 0.0
            self.imp_confirmed = bool(
                self.f_2nd_36 >= self.cfg.imp_obs_f_2nd_N
                and self.j_norm_36 >= self.cfg.imp_obs_j_min_Ns
            )

    def _is_hi_imp_ended(self) -> bool:
        """True after a strong diagonal impulse (|_fy_diag| > 110 N) has physically ended."""
        return bool(
            self._diag_active
            and abs(float(self._fy_diag)) > 110.0
            and abs(float(self.fy_lpf)) < 15.0
            and self.total_t >= 0.25
        )

    @staticmethod
    def _lat_allows_sagittal(lat_rec) -> bool:
        return (lat_rec is None) or (lat_rec.is_inactive and lat_rec.stance_state == "NARROW")

    def _capture_joint_snapshot(self, ctrl, data: mujoco.MjData):
        snap = {}
        for nm, ai in ctrl.act_map.items():
            jid = int(self.model.actuator_trnid[ai, 0])
            snap[nm] = float(data.qpos[self.model.jnt_qposadr[jid]])
        return snap

    def apply_sag_swing_debounce(self, data: mujoco.MjData, st: dict, dt: float, step_state: str) -> None:
        """
        G3-P3-D2 diagonal rebound debounce in INACTIVE + IDLE when sagittal stabilization is armed
        and lateral force has been observed (|fy_lpf| >= 12 N). Strictly 0-tick NO-OP on pure 0-deg
        sagittal pushes (B3/C2) and quiet/lateral baselines.
        """
        if (self.mode != "INACTIVE") or (step_state != "IDLE"):
            self._sag_flicker_s = 0.0
            return
        # Guard 1-tick sagittal-dominant diagonal impact shock where both feet drop < 10 N (cop_valid == False)
        # while hysteresis holds 1 foot (strictly 0-tick NO-OP on pure 0-deg sagittal, pure lateral, and quiet standing)
        if (
            (not st.get("cop_valid", True))
            and st.get("support_valid", False)
            and len(st.get("supporting_feet", ())) == 1
            and abs(self.fx_lpf) >= 15.0
            and abs(self.fy_lpf) >= 3.0
            and abs(self.fx_lpf) >= 1.30 * abs(self.fy_lpf)
        ):
            st["support_valid"] = False
            return
        if not self._sag_armed:
            self._sag_flicker_s = 0.0
            self._diag_lat_seen = False
            return
        if abs(self.fy_lpf) >= 12.0:
            self._diag_lat_seen = True
        if not self._diag_lat_seen:
            self._sag_flicker_s = 0.0
            return
        sup = st.get("supporting_feet", ())
        if len(sup) == 2 and st.get("support_valid", False):
            self._sag_flicker_s = 0.0
            self._last_ds_poly = st["support_polygon"].copy()
            self._last_ds_ctrl_poly = st["control_polygon"].copy()
            self._last_ds_bounds = st["support_bounds"]
            self._last_ds_center = st["support_center"].copy()
            self._last_ds_area = float(st["support_area"])
            return
        if len(sup) == 1 and self._last_ds_bounds is not None and (st["fz_left"] + st["fz_right"]) > 20.0:
            self._sag_flicker_s += dt
            sb = self._last_ds_bounds
            icp = st["capture_point"]
            mos_s_ds = float(min(sb[1] - icp[0], icp[0] - sb[0]))
            mos_c_ds = float(min(sb[3] - icp[1], icp[1] - sb[2]))
            rot = data.xmat[self.pelvis_id].reshape(3, 3)
            rol_deg = abs(math.degrees(math.atan2(-float(rot[1, 2]), float(rot[2, 2]))))
            safe_rebound = (mos_s_ds > 0.015 and mos_c_ds > 0.085 and rol_deg < 6.0)
            max_win = 0.095 if safe_rebound else 0.010
            if self._sag_flicker_s < max_win - 1e-9:
                st["supporting_feet"] = ("right", "left")
                st["support_polygon"] = self._last_ds_poly
                st["control_polygon"] = self._last_ds_ctrl_poly
                st["support_bounds"] = sb
                st["support_center"] = self._last_ds_center
                st["support_area"] = self._last_ds_area
                st["mos_sagittal"] = mos_s_ds
                st["mos_coronal"] = mos_c_ds
        else:
            self._sag_flicker_s = 0.0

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
        Single-owner Recovery Coordinator entry point with Stage ZF-3 cross-axis arbitration:
          - Grounded LAT -> SAG atomic handoff (with wide-stance multi-step entry adapter)
          - Priority 2 counter-velocity SHIFT_TO_FRONT abort & deferral
          - CF-Z3 diagonal combined-norm escalation (90N 15d -X & 232-265 N impulsive band)
          - CF-Z5 SHIFT_TO_FRONT counter-velocity guard & high-vy CLOSE_SETTLE PRE-skip
          - Priority 3 symmetric extreme-impulse 300N 30d +/-X early trigger
        """
        self._observe_and_maybe_trigger_inner(data, st, dt, bal_step_state, ctrl=ctrl, lat_rec=lat_rec)

        # Priority 3: Symmetric extreme-impulse 300N 30d +/-X early trigger (f_norm >= 275 & |fx| >= 200 & |fy| >= 135, 16 ms)
        if self.mode == "INACTIVE" and self._lat_allows_sagittal(lat_rec) and bal_step_state == "IDLE" and st["support_valid"]:
            dy_now = abs(float(data.site_xpos[self.l_sole_id, 1]) - float(data.site_xpos[self.r_sole_id, 1]))
            f_norm = math.hypot(self.fx_lpf, self.fy_lpf)
            vx = float(st["com_vel"][0])
            if dy_now <= 0.30 and self.fx_lpf >= 200.0 and abs(self.fy_lpf) >= 135.0 and f_norm >= 275.0 and vx > 0.10:
                self._p3_fwd_hi_t += dt
            else:
                self._p3_fwd_hi_t = max(0.0, self._p3_fwd_hi_t - 2.0 * dt)
            if self._p3_fwd_hi_t >= 0.016 - 1e-9:
                self._sag_armed = True
                self._enter_forward_recovery(ctrl, data, st)
                self._p3_fwd_hi_t = 0.0
                return

            if dy_now <= 0.30 and (-self.fx_lpf) >= 200.0 and abs(self.fy_lpf) >= 135.0 and f_norm >= 275.0 and vx < -0.08:
                self._p3_bwd_hi_t += dt
            else:
                self._p3_bwd_hi_t = max(0.0, self._p3_bwd_hi_t - 2.0 * dt)
            if self._p3_bwd_hi_t >= 0.016 - 1e-9:
                self._sag_armed = True
                self._enter_backward_recovery(ctrl, data, st)
                self._p3_bwd_hi_t = 0.0
                return
        else:
            self._p3_fwd_hi_t = 0.0
            self._p3_bwd_hi_t = 0.0

    def _observe_and_maybe_trigger_inner(
        self,
        data: mujoco.MjData,
        st: dict,
        dt: float,
        bal_step_state: str,
        ctrl=None,
        lat_rec=None,
    ):
        # Priority 1 + CF-Z4: Grounded LAT -> SAG atomic ownership handoff (0 ms overlap)
        if (
            lat_rec is not None
            and (not lat_rec._parity_active)
            and getattr(lat_rec, "_cfz4_lat2sag_req", 0) != 0
            and lat_rec.mode == "RECOVERY"
            and self.mode == "INACTIVE"
        ):
            sdir_x = int(lat_rec._cfz4_lat2sag_req)
            fx_seed = float(lat_rec.observer.fx_lpf)
            fy_seed = float(lat_rec.observer.fy_lpf)
            fz_l = float(st["fz_left"])
            fz_r = float(st["fz_right"])
            vy_now = float(st["com_vel"][1])
            dy_now = abs(float(data.site_xpos[self.l_sole_id, 1]) - float(data.site_xpos[self.r_sole_id, 1]))

            if sdir_x > 0 and dy_now > 0.30:
                if (fz_r < 80.0 and vy_now < -0.15) or (fz_l < 80.0 and vy_now > +0.15):
                    return

            if ctrl is not None and lat_rec._base_nominal_pose is not None:
                for k, v in lat_rec._base_nominal_pose.items():
                    if k in ctrl.nominal_pose:
                        ctrl.nominal_pose[k] = float(v)
            lat_rec._clear_post_ho_runtime_state()
            lat_rec.mode = "INACTIVE"
            lat_rec.stance_state = "NARROW"
            lat_rec.step_dir = 0
            lat_rec._phase = "PRE"
            lat_rec._seq = "M30_BASE"
            lat_rec._t_ho = None
            lat_rec._cfz4_lat2sag_req = 0
            lat_rec._cfz4_lat2sag_t = 0.0

            self._prev_com_vel = np.array(st["com_vel"][:2], dtype=np.float64)
            self.fx_lpf = fx_seed
            self._fx_slow = fx_seed
            self.fy_lpf = fy_seed
            self._sag_armed = True
            if sdir_x > 0:
                self._enter_forward_recovery(ctrl, data, st)
            else:
                self._enter_backward_recovery(ctrl, data, st)

            if dy_now > 0.30:
                self._wide_lat_entry = True
                # Keep _diag_active = False so LAND_SPLIT & BWD_LAND_SPLIT retain Module A _apply_diag_strip_coronal
                self._diag_active = False
                self._fy_diag = 0.0
                self._a2_diag_band = False
                self._yaw_ref = 0.0
                if fz_l >= fz_r:
                    self.stance_leg = "left"
                    self.swing_leg = "right"
                else:
                    self.stance_leg = "right"
                    self.swing_leg = "left"
                sw_sid = self.r_sole_id if self.swing_leg == "right" else self.l_sole_id
                st_sid = self.l_sole_id if self.swing_leg == "right" else self.r_sole_id
                self._x_swing_0 = float(data.site_xpos[sw_sid, 0])
                self._y_swing_0 = float(data.site_xpos[sw_sid, 1])
                self._x_stance_0 = float(data.site_xpos[st_sid, 0])
                self._shift_x_start = float(st["com"][0])
                self._shift_y_start = float(st["com"][1])
                self._mws_hold_t = 0.0
                if sdir_x > 0:
                    self.step_count = 1
                    self.mode = "MULTI_WEIGHT_SHIFT"
                else:
                    self.bwd_step_count = 1
                    self.mode = "BWD_MULTI_WEIGHT_SHIFT"
                self.phase_t = 0.0
            elif abs(fy_seed) < 18.0:
                self._diag_active = False
                self._fy_diag = 0.0
                self._a2_diag_band = False
            return

        if self.mode == "INACTIVE":
            self._wide_lat_entry = False

        # Priority 2: Abort SHIFT_TO_FRONT back to LAND_SPLIT on opposing counter-velocity lateral push
        if self.mode == "SHIFT_TO_FRONT":
            vy_now = float(st["com_vel"][1])
            s_fy = 1 if self.fy_lpf > 0.0 else (-1 if self.fy_lpf < 0.0 else 0)
            if abs(self.fy_lpf) >= 60.0 and s_fy != 0 and (s_fy * vy_now < -0.05):
                self.mode = "LAND_SPLIT"
                self.phase_t = 0.0
                self._land_settle_t = 0.0
                self._lat_preempt_t = 0.0
                self._p2_aborted_sh = True
                self._update_observer(data, st, dt)
                return

        if self.mode == "LAND_SPLIT" and self._p2_aborted_sh:
            vy_now = float(st["com_vel"][1])
            s_fy = 1 if self.fy_lpf > 0.0 else (-1 if self.fy_lpf < 0.0 else 0)
            if abs(self.fy_lpf) >= 60.0 and s_fy != 0 and (s_fy * vy_now < -0.05):
                self._lat_preempt_t = 0.0
                self._update_observer(data, st, dt)
                return
            self._p2_aborted_sh = False

        pre_mode = self.mode
        pre_vy = float(st["com_vel"][1])
        prev_mode = self.mode
        self._observe_and_maybe_trigger_core(data, st, dt, bal_step_state, ctrl=ctrl, lat_rec=lat_rec)

        # CF-Z3: Diagonal combined-norm escalation (strictly INACTIVE, narrow stance, |fy_lpf| >= 18 N)
        if (
            self.mode == "INACTIVE"
            and prev_mode == "INACTIVE"
            and self._lat_allows_sagittal(lat_rec)
            and bal_step_state == "IDLE"
            and st["support_valid"]
        ):
            stance_width_y = abs(float(data.site_xpos[self.l_sole_id, 1]) - float(data.site_xpos[self.r_sole_id, 1]))
            if stance_width_y <= 0.30 and abs(self.fy_lpf) >= 18.0:
                vx = float(st["com_vel"][0])
                f_norm = math.hypot(self.fx_lpf, self.fy_lpf)
                fx_neg = -self.fx_lpf
                fx_dom = self.fx_lpf >= 1.38 * max(abs(self.fy_lpf), 1.0)
                fx_bwd_dom = fx_neg >= 1.38 * max(abs(self.fy_lpf), 1.0)
                sb = st["support_bounds"]
                cp_x = float(st["capture_point"][0])
                x_heel = float(sb[0]) if sb is not None else (float(st["support_center"][0]) - 0.145)
                mos_bwd = cp_x - x_heel

                if fx_neg > 74.0 and f_norm > 87.0 and fx_bwd_dom and vx < -0.025:
                    self._cfz3_diag_bwd_sus_t += dt
                else:
                    self._cfz3_diag_bwd_sus_t = max(0.0, self._cfz3_diag_bwd_sus_t - 2.0 * dt)
                if self._cfz3_diag_bwd_sus_t >= float(self.cfg.bwd_fx_sus_persist_s) and mos_bwd < 0.135:
                    self._sag_armed = True
                    self._enter_backward_recovery(ctrl, data, st)
                    return

                if self.fx_lpf >= 165.0 and 232.0 <= f_norm <= 265.0 and fx_dom and vx > 0.10:
                    self._cfz3_diag_imp_f_t += dt
                else:
                    self._cfz3_diag_imp_f_t = max(0.0, self._cfz3_diag_imp_f_t - 2.0 * dt)
                if self._cfz3_diag_imp_f_t >= 0.055 - 1e-9:
                    self._sag_armed = True
                    self._enter_forward_recovery(ctrl, data, st)
                    return

                if fx_neg >= 165.0 and 232.0 <= f_norm <= 265.0 and fx_bwd_dom and vx < -0.10:
                    self._cfz3_diag_imp_b_t += dt
                else:
                    self._cfz3_diag_imp_b_t = max(0.0, self._cfz3_diag_imp_b_t - 2.0 * dt)
                if self._cfz3_diag_imp_b_t >= 0.016 - 1e-9:
                    self._sag_armed = True
                    self._enter_backward_recovery(ctrl, data, st)
                    return
            else:
                self._cfz3_diag_imp_f_t = 0.0
                self._cfz3_diag_imp_b_t = 0.0
                self._cfz3_diag_bwd_sus_t = 0.0
        else:
            self._cfz3_diag_imp_f_t = 0.0
            self._cfz3_diag_imp_b_t = 0.0
            self._cfz3_diag_bwd_sus_t = 0.0

        # CF-Z5: Post-yield SHIFT_TO_FRONT counter-velocity guard & high-vy CLOSE_SETTLE PRE-skip
        s_dir = self._yielded_to_lat_dir
        if s_dir != 0 and lat_rec is not None and (not lat_rec._parity_active) and lat_rec.mode == "RECOVERY":
            sim_t = float(data.time)
            if pre_mode == "SHIFT_TO_FRONT" and (s_dir * pre_vy < -0.10):
                lat_rec._phase = "PRE"
                lat_rec._t_onset = sim_t - 0.12
                lat_rec._t_ph = 0.0
                lat_rec._a2_hf_active = False
                return
            if pre_mode not in self.SPLIT_PRE_SKIP_MODES and lat_rec._phase == "PRE" and (s_dir * pre_vy >= 0.25):
                lat_rec._a2_hf_active = True
                t_trig_eff = lat_rec.cfg.t_trig_s - lat_rec.cfg.a2_hf_t_shift_s
                lat_rec._t_onset = sim_t - t_trig_eff
                lat_rec._phase = "TRANSFER_1"
                lat_rec._t_ph = 0.0
                tr_q = lat_rec._qadrs[lat_rec.trail_side]
                out_q = lat_rec._qadrs[lat_rec.out_side]
                lat_rec._trail_k_t0 = float(data.qpos[tr_q[3]])
                lat_rec._out_k_t0 = float(data.qpos[out_q[3]])
                lat_rec._sag_yield_launch = True

    def _observe_and_maybe_trigger_core(
        self,
        data: mujoco.MjData,
        st: dict,
        dt: float,
        bal_step_state: str,
        ctrl=None,
        lat_rec=None,
    ):
        """
        Core single-owner Recovery Coordinator entry point.
        Updates force observer, B1 sagittal-activity gate, forward/backward stepping escalation gates,
        diagonal rebound debounce, and grounded SAG -> LAT atomic cross-axis ownership transfer.
        Strictly 0-tick NO-OP on balance.py targets when lateral_recovery is active or in WIDE stance.
        """
        self._yielded_to_lat_dir = 0

        # G3-P3-D2 / B2_LOCK: Grounded SAG -> LAT cross-axis yield (NEVER during airborne swing!)
        if self.mode in self.GROUNDED_YIELD_MODES:
            self._update_observer(data, st, dt)
            fz_l = float(st["fz_left"])
            fz_r = float(st["fz_right"])
            grounded = (fz_l > 30.0 and fz_r > 30.0) or ((fz_l + fz_r) > 250.0 and self.phase_t >= 0.020)
            lat_strong = (
                abs(self.fy_lpf) >= 75.0
                and abs(self.fy_lpf) >= 1.35 * max(abs(self.fx_lpf), 1.0)
            )
            if grounded and lat_strong:
                self._lat_preempt_t += dt
            else:
                self._lat_preempt_t = max(0.0, self._lat_preempt_t - 2.0 * dt)

            if self._lat_preempt_t >= 0.024 - 1e-9:
                s_dir = 1 if self.fy_lpf > 0.0 else -1
                prev_mode = self.mode
                skip_pre = prev_mode in self.SPLIT_PRE_SKIP_MODES
                self.mode = "INACTIVE"
                self._sag_armed = False
                self._diag_active = False
                self._a2_diag_band = False
                self._fy_diag = 0.0
                self._hip_ang_cmd = 0.0
                self._waist_ang_cmd = 0.0
                self._sustained_push_t = 0.0
                self._bwd_sus_t = 0.0
                self._lat_preempt_t = 0.0
                self._yielded_to_lat_dir = s_dir
                self._d3_yield_count += 1
                self._reset_hlm5_state()
                self._reset_hlm6_state()
                if lat_rec is not None and lat_rec.is_inactive:
                    obs = lat_rec.observer
                    obs.prev_com_vel = None
                    obs.fx_raw = float(self.fx_lpf)
                    obs.fy_raw = float(self.fy_lpf)
                    obs.fx_lpf = float(self.fx_lpf)
                    obs.fy_lpf = float(self.fy_lpf)
                    obs._end_streak_s = 0.0
                    obs._detect_streak_s = 0.0
                    obs._detect_dir = 0
                    obs._history.clear()
                    sim_t = float(data.time)
                    if skip_pre:
                        # Split/shift staggered yield: skip dead PRE straight into TRANSFER_1
                        lat_rec._activate(s_dir, sim_t - 0.150, sim_t, ctrl=ctrl, data=data)
                        lat_rec._a2_hf_active = True
                        lat_rec._sag_yield_launch = True
                    else:
                        # CLOSE_SETTLE / HANDOFF_BLEND: keep PRE-skip disabled (preserves SEQ +95X -> +105Y @4s)
                        lat_rec._activate(s_dir, sim_t - 0.024, sim_t, ctrl=ctrl, data=data)
                        lat_rec._a2_hf_active = False
                        lat_rec._sag_yield_launch = False
                    lat_rec._a1_pre_abort = False
                    lat_rec._a1_obs_end_before_sw2 = False
                    lat_rec._fx_pre_latched = True
                    lat_rec._fx_pre_N = 0.0
                return
            self._bwd_sus_t = 0.0
            self._maybe_rearm_h83(data, st, dt, ctrl, lat_rec)
            return

        self._update_observer(data, st, dt)

        # Strict Recovery Coordinator arbitration: lateral_recovery owns WIDE stance and active lateral/oblique recoveries
        if not self._lat_allows_sagittal(lat_rec):
            if self.mode == "INACTIVE":
                self._sag_armed = False
                self._hip_ang_cmd = 0.0
                self._waist_ang_cmd = 0.0
                self._sustained_push_t = 0.0
                self._bwd_sus_t = 0.0
                self._maybe_imp_trigger_h81(data, st, dt, bal_step_state, ctrl, lat_rec)
                return
            # Yield immediately to lateral_recovery during POST_HO_SETTLE with 0 ms ownership conflict
            if self.mode == "POST_HO_SETTLE":
                self.mode = "INACTIVE"
                self._sag_armed = False
                self._diag_active = False
                self._a2_diag_band = False
                self._bwd_sus_t = 0.0
                self._h83_rearm_streak = 0.0
                self._h83_pending_dir = 0
                self._reset_hlm5_state()
                self._reset_hlm6_state()
                return

        if self.mode != "INACTIVE":
            self._bwd_sus_t = 0.0
            self._maybe_rearm_h83(data, st, dt, ctrl, lat_rec)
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
            self._maybe_imp_trigger_h81(data, st, dt, bal_step_state, ctrl, lat_rec)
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
        # Diagonal arming clause strictly gated on |fy_lpf| >= 15 N so pure 0-deg sagittal (B3/C2) is 100% bit-exact
        sag_dom = (
            (abs(vx) > 0.045 and abs(vx) >= 1.5 * max(abs(vy), 1e-4) and abs(dcy) < 0.035)
            or (abs(dcx) > 0.065 and abs(dcx) >= 1.5 * max(abs(dcy), 1e-4) and abs(vy) < 0.04)
            or (abs(self.fy_lpf) >= 15.0 and abs(self.fx_lpf) >= 65.0 and abs(self.fx_lpf) >= 1.30 * max(abs(self.fy_lpf), 1.0))
        )
        if (not self._sag_armed) and sag_dom and bal_step_state == "IDLE":
            self._sag_armed = True
            self._calm_t = 0.0
            rot = data.xmat[self.pelvis_id].reshape(3, 3)
            self._pvel_lpf = float((rot @ data.qvel[3:6])[1])

        if ctrl is not None:
            self.apply_sag_swing_debounce(data, st, dt, bal_step_state)

        if not self._sag_armed:
            self._sustained_push_t = 0.0
            self._bwd_sus_t = 0.0
            self._maybe_imp_trigger_h81(data, st, dt, bal_step_state, ctrl, lat_rec)
            return

        # --- 2. Forward (+X) Stepping Escalation Gate ---
        if bal_step_state != "IDLE" or not st["support_valid"]:
            self._maybe_imp_trigger_h81(data, st, dt, bal_step_state, ctrl, lat_rec)
            return

        sb = st["support_bounds"]
        x_toe = float(sb[1]) if sb is not None else (float(st["support_center"][0]) + 0.145)
        cp_x = float(st["capture_point"][0])
        mos_fwd = x_toe - cp_x

        f_norm = math.hypot(self.fx_lpf, self.fy_lpf)
        fx_dom = self.fx_lpf >= 1.38 * max(abs(self.fy_lpf), 1.0)
        vx_dom = vx >= 1.15 * max(abs(vy), 0.01)

        # Branch A: Sustained forward overload (> 83.5 N sustained >= 0.18 s; preserves 0.15 s impulsive <= 250 N as 0-step)
        fx_sus_thresh = float(self.cfg.fx_sus_thresh)
        diag_fwd_sus = (abs(self.fy_lpf) >= 18.0 and self.fx_lpf > 72.0 and f_norm > 88.0 and fx_dom)
        if (self.fx_lpf > fx_sus_thresh and fx_dom and vx > 0.03) or (diag_fwd_sus and vx > 0.03):
            self._sustained_push_t += dt
        else:
            self._sustained_push_t = max(0.0, self._sustained_push_t - 2.0 * dt)

        trig_sus = (
            self._sustained_push_t >= self.cfg.fx_sus_persist_s
            and ((self.fx_lpf > fx_sus_thresh) or diag_fwd_sus)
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

        # --- 3. Independent Backward (-X) Stepping Escalation Gate (G3-P3-C2 + D2 diagonal) ---
        # Strictly -X only; never executes if forward triggered, unarmed, or lateral owns.
        x_heel = float(sb[0]) if sb is not None else (float(st["support_center"][0]) - 0.145)
        mos_bwd = cp_x - x_heel
        fx_neg = -self.fx_lpf
        fx_bwd_dom = fx_neg >= 1.38 * max(abs(self.fy_lpf), 1.0)
        vx_bwd_dom = (-vx) >= 1.15 * max(abs(vy), 0.01)

        diag_bwd_sus = (abs(self.fy_lpf) >= 18.0 and fx_neg > 74.0 and f_norm > 90.0 and fx_bwd_dom)
        if (fx_neg > float(self.cfg.bwd_fx_sus_thresh) and fx_bwd_dom and vx < -0.025) or (diag_bwd_sus and vx < -0.025):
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
            return

        self._maybe_imp_trigger_h81(data, st, dt, bal_step_state, ctrl, lat_rec)

    _H83_REARM_SETTLE_MODES = (
        "CLOSE_SETTLE",
        "BWD_CLOSE_SETTLE",
        "HANDOFF_BLEND",
        "BWD_HANDOFF_BLEND",
        "POST_HO_SETTLE",
    )
    _H83_REARM_SHIFT_MODES = ("SHIFT_TO_FRONT", "BWD_SHIFT_TO_REAR")
    _H83_AIRBORNE_SW_MODES = ("CLOSE_SWING", "BWD_CLOSE_SWING")

    def _maybe_rearm_h83(self, data: mujoco.MjData, st: dict, dt: float, ctrl, lat_rec) -> None:
        """
        Stage 5 CF-H8-3: Active observer re-arming during closing/settling/shift modes, with
        mid-air CLOSE_SWING/BWD_CLOSE_SWING hit latching (0 ms airborne interruption).
        """
        if dt <= 0.0 or dt > 0.015 or self.mode == "INACTIVE":
            self._h83_rearm_streak = 0.0
            self._h83_pending_dir = 0
            return
        if not self._lat_allows_sagittal(lat_rec):
            self._h83_rearm_streak = 0.0
            self._h83_pending_dir = 0
            return
        if (
            self.mode not in self._H83_REARM_SETTLE_MODES
            and self.mode not in self._H83_REARM_SHIFT_MODES
            and self.mode not in self._H83_AIRBORNE_SW_MODES
        ):
            self._h83_rearm_streak = 0.0
            return
        if not st["support_valid"]:
            return

        rot = data.xmat[self.pelvis_id].reshape(3, 3)
        yaw = math.atan2(float(rot[1, 0]), float(rot[0, 0]))
        cy, sy = math.cos(yaw), math.sin(yaw)
        fx_b = cy * float(self.fx_lpf) + sy * float(self.fy_lpf)
        fy_b = -sy * float(self.fx_lpf) + cy * float(self.fy_lpf)
        vx_b = cy * float(st["com_vel"][0]) + sy * float(st["com_vel"][1])
        jx_b = cy * self.jx_36 + sy * self.jy_36
        jy_b = -sy * self.jx_36 + cy * self.jy_36

        # Decouple early shift-phase weight transfer recoil from CF-H8-1 impulse flag
        imp_ok = self.imp_confirmed
        if self.mode in self._H83_REARM_SHIFT_MODES and (self.phase_t < 0.14 or abs(float(st["com_vel"][0])) < 0.20):
            imp_ok = False

        sag_sig = (
            (abs(fx_b) >= 165.0 and abs(fx_b) >= 1.25 * max(abs(fy_b), 1.0) and abs(vx_b) >= 0.12 and (fx_b * vx_b > 0.0))
            or (imp_ok and abs(jx_b) >= 1.15 * max(abs(jy_b), 0.1) and abs(vx_b) >= 0.12 and (jx_b * vx_b > 0.0))
        )
        med_sig = (
            (self.mode in self._H83_REARM_SETTLE_MODES)
            and abs(fx_b) >= 115.0
            and abs(fx_b) >= 1.35 * max(abs(fy_b), 1.0)
            and abs(vx_b) >= 0.08
            and (fx_b * vx_b > 0.0)
        )

        if sag_sig or med_sig:
            sgn = 1 if ((fx_b if abs(fx_b) > 50.0 else jx_b) > 0.0) else -1
            if sgn == self._h83_rearm_dir:
                self._h83_rearm_streak += dt * (2.0 if sag_sig else 1.0)
            else:
                self._h83_rearm_dir = sgn
                self._h83_rearm_streak = dt * (2.0 if sag_sig else 1.0)
        else:
            self._h83_rearm_streak = max(0.0, self._h83_rearm_streak - 2.0 * dt)

        fz_l = float(st.get("fz_left", 0.0))
        fz_r = float(st.get("fz_right", 0.0))
        grounded_both = (fz_l >= 35.0 and fz_r >= 35.0)

        if self.mode in self._H83_AIRBORNE_SW_MODES:
            if self._h83_rearm_streak >= 0.024 - 1e-9:
                self._h83_pending_dir = self._h83_rearm_dir
            return

        trig_dir = 0
        if self._h83_pending_dir != 0 and grounded_both:
            trig_dir = self._h83_pending_dir
            self._h83_pending_dir = 0
        elif self._h83_rearm_streak >= 0.024 - 1e-9 and (grounded_both or (fz_l + fz_r) > 280.0):
            trig_dir = self._h83_rearm_dir

        if trig_dir == 0:
            return

        sb = st["support_bounds"]
        cp_x = float(st["capture_point"][0])
        mos_f = (float(sb[1]) - cp_x) if sb is not None else 0.10
        mos_b = (cp_x - float(sb[0])) if sb is not None else 0.10
        need_act = (
            (trig_dir > 0 and (vx_b >= 0.15 or mos_f < 0.055))
            or (trig_dir < 0 and (vx_b <= -0.14 or mos_b < 0.060))
        )
        if not need_act:
            return

        self._h83_rearm_streak = 0.0
        self._h83_rearm_dir = 0
        if self.mode == "SHIFT_TO_FRONT":
            if trig_dir > 0:
                self.mode = "LAND_SPLIT"
                self.phase_t = 0.18
                self._land_settle_t = 0.0
                self._push_ended_t = 0.0
            else:
                self._sag_armed = True
                self._enter_backward_recovery(ctrl, data, st)
        elif self.mode == "BWD_SHIFT_TO_REAR":
            if trig_dir < 0:
                self.mode = "BWD_LAND_SPLIT"
                self.phase_t = 0.18
                self._bwd_land_calm_t = 0.0
                self._bwd_push_ended_t = 0.0
            else:
                self._sag_armed = True
                self._enter_forward_recovery(ctrl, data, st)
        else:
            self._calm_t = 0.0
            self._sag_armed = True
            self._reset_hlm5_state()
            self._reset_hlm6_state()
            if trig_dir > 0:
                self._enter_forward_recovery(ctrl, data, st)
            else:
                self._enter_backward_recovery(ctrl, data, st)

    def _maybe_imp_trigger_h81(self, data: mujoco.MjData, st: dict, dt: float, bal_step_state: str, ctrl, lat_rec) -> None:
        """
        Stage 5 CF-H8-1: Short-duration impulsive sagittal entry when observer detects
        high-rate ball impact, including grounded BAL/SWING-LAND and wide-stance preemption.
        """
        if dt <= 0.0 or dt > 0.015 or (not self.imp_confirmed) or self.mode != "INACTIVE" or (not st["support_valid"]):
            return
        rot = data.xmat[self.pelvis_id].reshape(3, 3)
        yaw = math.atan2(float(rot[1, 0]), float(rot[0, 0]))
        cy, sy = math.cos(yaw), math.sin(yaw)
        jx_b = cy * self.jx_36 + sy * self.jy_36
        jy_b = -sy * self.jx_36 + cy * self.jy_36
        vx_b = cy * float(st["com_vel"][0]) + sy * float(st["com_vel"][1])
        sag_dom_imp = (jx_b > 0.0 and jx_b >= 0.85 * abs(jy_b)) or (jx_b < 0.0 and abs(jx_b) >= 1.25 * max(abs(jy_b), 0.1))
        if not sag_dom_imp:
            return

        fz_l = float(st.get("fz_left", 0.0))
        fz_r = float(st.get("fz_right", 0.0))
        both_on_floor = (min(fz_l, fz_r) >= 25.0)
        if bal_step_state != "IDLE":
            if ctrl is not None and (bal_step_state == "LAND" or both_on_floor):
                ctrl.step_state = "IDLE"
                ctrl.swing_leg = None
                ctrl.step_timer = 0.0
            else:
                return

        stance_y = abs(float(data.site_xpos[self.l_sole_id, 1]) - float(data.site_xpos[self.r_sole_id, 1]))
        if (not self._lat_allows_sagittal(lat_rec)) or stance_y > 0.30:
            if lat_rec is not None and lat_rec.mode in ("INACTIVE", "HANDOFF_BLEND", "POST_HO_SETTLE", "RELEASE_CLEANUP"):
                if ctrl is not None and lat_rec._base_nominal_pose is not None:
                    for k_n, v_n in lat_rec._base_nominal_pose.items():
                        if k_n in ctrl.nominal_pose:
                            ctrl.nominal_pose[k_n] = float(v_n)
                lat_rec._clear_post_ho_runtime_state()
                lat_rec.mode = "INACTIVE"
                lat_rec.stance_state = "NARROW"
                lat_rec.step_dir = 0
                lat_rec._phase = "PRE"
                lat_rec._seq = "M30_BASE"
                lat_rec._t_ho = None
                lat_rec._cfz4_lat2sag_req = 0
                lat_rec._cfz4_lat2sag_t = 0.0
                self._sag_armed = True
                if jx_b > 0.0 and vx_b > 0.10:
                    self._enter_forward_recovery(ctrl, data, st)
                elif jx_b < 0.0 and vx_b < -0.10:
                    self._enter_backward_recovery(ctrl, data, st)
                else:
                    return
                if stance_y > 0.30:
                    self._wide_lat_entry = True
                    self._diag_active = False
                    self._fy_diag = 0.0
                    self._a2_diag_band = False
                    self._yaw_ref = 0.0
                    if fz_l >= fz_r:
                        self.stance_leg, self.swing_leg = "left", "right"
                    else:
                        self.stance_leg, self.swing_leg = "right", "left"
                    sw_sid = self.r_sole_id if self.swing_leg == "right" else self.l_sole_id
                    st_sid = self.l_sole_id if self.swing_leg == "right" else self.r_sole_id
                    self._x_swing_0 = float(data.site_xpos[sw_sid, 0])
                    self._y_swing_0 = float(data.site_xpos[sw_sid, 1])
                    self._x_stance_0 = float(data.site_xpos[st_sid, 0])
                return
            return

        if jx_b > 0.0 and vx_b > 0.16:
            self._sag_armed = True
            if abs(self.jy_36) >= 4.0 and abs(self.fy_lpf) < 18.0:
                self.fy_lpf = math.copysign(max(24.0, abs(self.jy_36) / 0.12), self.jy_36)
            self._enter_forward_recovery(ctrl, data, st)
        elif jx_b < 0.0 and vx_b < -0.14:
            self._sag_armed = True
            if abs(self.jy_36) >= 4.0 and abs(self.fy_lpf) < 18.0:
                self.fy_lpf = math.copysign(max(24.0, abs(self.jy_36) / 0.12), self.jy_36)
            self._enter_backward_recovery(ctrl, data, st)

    def _select_diag_leg_and_latch(self):
        """G3-P3-D2: Latch diagonal mode & select downwind leg when |fy_lpf| >= 18 N (0-tick no-op on 0 deg)."""
        if abs(self.fy_lpf) >= 18.0:
            self._diag_active = True
            self._fy_diag = float(self.fy_lpf)
            self._cfz2_fy_slow = float(self._fy_diag)
            self._dy_land_ref = 0.240
            if self.fy_lpf > 0.0:
                self.swing_leg = "left"
                self.stance_leg = "right"
            else:
                self.swing_leg = "right"
                self.stance_leg = "left"
        else:
            self._diag_active = False
            self._fy_diag = 0.0
            self._a2_diag_band = False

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
        rot = data.xmat[self.pelvis_id].reshape(3, 3)
        self._yaw_ref = math.atan2(float(rot[1, 0]), float(rot[0, 0]))
        self._fx_slow = float(self.fx_lpf)
        self._mws_hold_t = 0.0
        self._select_diag_leg_and_latch()
        sw_sid = self.r_sole_id if self.swing_leg == "right" else self.l_sole_id
        self._y_swing_0 = float(data.site_xpos[sw_sid, 1])
        fx_neg = max(0.0, -float(self.fx_lpf))
        fy_mag = abs(float(self.fy_lpf))
        # G3-P3-D2 / A2_S35: Latch once at backward trigger for >= 23.7 deg diagonal band (0 ticks on 0/15/20 deg)
        self._a2_diag_band = bool(self._diag_active and fy_mag >= 40.0 and fy_mag >= 0.44 * max(fx_neg, 1.0))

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
        self._mws_hold_t = 0.0

        sw_sid = self.r_sole_id if self.swing_leg == "right" else self.l_sole_id
        st_sid = self.l_sole_id if self.swing_leg == "right" else self.r_sole_id
        self._x_swing_0 = float(data.site_xpos[sw_sid, 0])
        self._x_stance_0 = float(data.site_xpos[st_sid, 0])
        self._y_swing_0 = float(data.site_xpos[sw_sid, 1])
        self._q_start = self._capture_joint_snapshot(ctrl, data)
        rot = data.xmat[self.pelvis_id].reshape(3, 3)
        self._yaw_ref = math.atan2(float(rot[1, 0]), float(rot[0, 0]))
        self._fx_slow = float(self.fx_lpf)
        cp_ahead = float(st["capture_point"][0]) - self._x_stance_0
        self._step_len_des = float(np.clip(cp_ahead + 0.16 + 0.0008 * max(0.0, self.fx_lpf), 0.28, 0.40))
        self._select_diag_leg_and_latch()
        self._y_swing_0 = float(data.site_xpos[self.r_sole_id if self.swing_leg == "right" else self.l_sole_id, 1])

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

    def _apply_diag_coronal_split(
        self, ctrl, data, st, u, sw, st_leg, s_sw, s_st, fz_sw, fz_st, y_sw, y_st, cp_y, pelvis_roll, roll_vel, vy
    ):
        """G3-P3-D2: Diagonal split-stance coronal bracing & unloaded-leg stance-width hold."""
        self._diag_active_ticks += 1
        y_mid = 0.5 * (y_sw + y_st)
        dy_feet = abs(y_sw - y_st)
        y_pel = float(data.xpos[self.pelvis_id, 1])
        fy = float(self.fy_lpf)
        s_fy = 1.0 if fy >= 0.0 else -1.0
        fy_mag = abs(fy)

        w_fy = float(np.clip((fy_mag - 12.0) / 40.0, 0.0, 1.0))
        brace_y = float(np.clip(0.00080 * fy_mag * w_fy + 0.035 * max(0.0, s_fy * vy) * w_fy, 0.0, 0.065))
        y_pel_des = y_mid - s_fy * brace_y

        cp_err_y = cp_y - y_pel_des
        com_err_y = float(st["com"][1]) - y_pel_des

        dy_keep = max(0.240, min(0.360, self._dy_land_ref))
        hr_widen = float(np.clip(max(0.0, dy_feet - 0.220) / 1.50, 0.0, 0.16))
        hr_sw_base = s_sw * hr_widen
        hr_st_base = s_st * hr_widen

        hr_ff = float(np.clip(+0.0014 * fy, -0.12, 0.12))
        hr_fb = float(np.clip(hr_ff + 2.0 * cp_err_y + 1.0 * com_err_y - 1.8 * pelvis_roll - 0.28 * roll_vel, -0.28, 0.28))

        ar_ff = float(np.clip(-0.0013 * fy, -0.12, 0.12))
        ar_fb = float(np.clip(ar_ff - 2.0 * cp_err_y - 1.0 * com_err_y + 1.2 * pelvis_roll + 0.22 * roll_vel, -0.32, 0.32))

        w_sw = float(np.clip((fz_sw - 25.0) / 85.0, 0.0, 1.0))
        w_st = float(np.clip((fz_st - 25.0) / 85.0, 0.0, 1.0))

        hr_sw_air = float(np.clip(((y_st + s_sw * dy_keep) - (y_pel + s_sw * 0.110)) / 0.70 - pelvis_roll, -0.34, 0.34))
        hr_st_air = float(np.clip(((y_sw + s_st * dy_keep) - (y_pel + s_st * 0.110)) / 0.70 - pelvis_roll, -0.34, 0.34))
        if s_sw > 0.0:
            hr_sw_air = max(0.02, hr_sw_air)
        else:
            hr_sw_air = min(-0.02, hr_sw_air)
        if s_st > 0.0:
            hr_st_air = max(0.02, hr_st_air)
        else:
            hr_st_air = min(-0.02, hr_st_air)

        hr_sw_gnd = float(np.clip(hr_sw_base + hr_fb, -0.44, 0.44))
        hr_st_gnd = float(np.clip(hr_st_base + hr_fb, -0.44, 0.44))

        hr_sw = w_sw * hr_sw_gnd + (1.0 - w_sw) * hr_sw_air
        hr_st = w_st * hr_st_gnd + (1.0 - w_st) * hr_st_air

        ar_sw_gnd = float(np.clip(-hr_sw_base + ar_fb, -0.34, 0.34))
        ar_st_gnd = float(np.clip(-hr_st_base + ar_fb, -0.34, 0.34))
        ar_sw_air = float(np.clip(-(hr_sw_air + pelvis_roll), -0.30, 0.30))
        ar_st_air = float(np.clip(-(hr_st_air + pelvis_roll), -0.30, 0.30))

        u[ctrl.act_map[f"{sw}_hip_roll_act"]] = hr_sw
        u[ctrl.act_map[f"{st_leg}_hip_roll_act"]] = hr_st
        u[ctrl.act_map[f"{sw}_ankle_roll_act"]] = w_sw * ar_sw_gnd + (1.0 - w_sw) * ar_sw_air
        u[ctrl.act_map[f"{st_leg}_ankle_roll_act"]] = w_st * ar_st_gnd + (1.0 - w_st) * ar_st_air
        u[ctrl.act_map["waist_roll_act"]] = float(np.clip(-1.6 * pelvis_roll - 0.22 * roll_vel - 0.0007 * fy + 0.6 * cp_err_y, -0.26, 0.26))

    def _apply_continuous_ds_coronal(
        self,
        ctrl,
        targets: np.ndarray,
        u: np.ndarray,
        sw: str,
        st_leg: str,
        s_sw: float,
        s_st: float,
        fz_sw: float,
        fz_st: float,
        y_mid: float,
        cp_y: float,
        pelvis_roll: float,
        roll_vel: float,
        hr_sw_unl: float,
        hr_st_unl: float,
        settle_flat: bool,
    ) -> None:
        """
        Stage 3 HLM-5 continuous load-ratio coronal control replacing binary fz_sw >= fz_st switches,
        with unloaded-foot sole leveling and anti-tipping ankle-roll cap during single-step close settle.
        """
        w_ds = float(np.clip(min(fz_sw, fz_st) / 100.0, 0.0, 1.0))
        a_sw = float(np.clip((fz_sw - fz_st + 80.0) / 160.0, 0.0, 1.0))
        bal_sw_hr = float(targets[ctrl.act_map[f"{sw}_hip_roll_act"]])
        bal_st_hr = float(targets[ctrl.act_map[f"{st_leg}_hip_roll_act"]])
        bal_sw_ar = float(targets[ctrl.act_map[f"{sw}_ankle_roll_act"]])
        bal_st_ar = float(targets[ctrl.act_map[f"{st_leg}_ankle_roll_act"]])
        hr_ss = float(np.clip(2.4 * pelvis_roll + 0.30 * roll_vel, -0.30, 0.30))
        ar_lim = 0.12 if settle_flat else 0.30
        ar_ss = float(np.clip(-2.0 * (cp_y - y_mid) + 1.0 * pelvis_roll + 0.18 * roll_vel, -ar_lim, ar_lim))
        hr_sw_ss = a_sw * (s_sw * 0.07 + hr_ss) + (1.0 - a_sw) * hr_sw_unl
        hr_st_ss = a_sw * hr_st_unl + (1.0 - a_sw) * (s_st * 0.07 + hr_ss)
        if settle_flat:
            ar_sw_flat = float(np.clip(-(hr_sw_unl + pelvis_roll), -0.22, 0.22))
            ar_st_flat = float(np.clip(-(hr_st_unl + pelvis_roll), -0.22, 0.22))
            ar_sw_ss = a_sw * ar_ss + (1.0 - a_sw) * ar_sw_flat
            ar_st_ss = a_sw * ar_st_flat + (1.0 - a_sw) * ar_ss
            bal_sw_ar = float(np.clip(bal_sw_ar, -0.12, 0.12))
            bal_st_ar = float(np.clip(bal_st_ar, -0.12, 0.12))
        else:
            ar_sw_ss = ar_ss
            ar_st_ss = ar_ss
        u[ctrl.act_map[f"{sw}_hip_roll_act"]] = w_ds * bal_sw_hr + (1.0 - w_ds) * hr_sw_ss
        u[ctrl.act_map[f"{st_leg}_hip_roll_act"]] = w_ds * bal_st_hr + (1.0 - w_ds) * hr_st_ss
        u[ctrl.act_map[f"{sw}_ankle_roll_act"]] = w_ds * bal_sw_ar + (1.0 - w_ds) * ar_sw_ss
        u[ctrl.act_map[f"{st_leg}_ankle_roll_act"]] = w_ds * bal_st_ar + (1.0 - w_ds) * ar_st_ss

    def _apply_hlm5_calm_coordination(
        self,
        ctrl,
        st: dict,
        out: np.ndarray,
        dt: float,
        m_pre: str,
        saved_sc,
    ) -> np.ndarray:
        """
        Stage 3 HLM-5 phase-gated upper-body & roll-entry smoothing strictly during single-step,
        non-diagonal post-push closure & settling (preserves peak-disturbance survival reflexes).
        """
        u = out.astype(np.float64)
        arm_ids = [ctrl.act_map[nm] for nm in self._HLM5_ARM_ACT_NAMES if nm in ctrl.act_map]
        wst_ids = [ctrl.act_map[nm] for nm in self._HLM5_WAIST_ACT_NAMES if nm in ctrl.act_map]

        if self.mode == "INACTIVE":
            self._h5_prev_mode = "INACTIVE"
            self._h5_u_prev = u.copy()
            self._h5_roll_u0 = None
            self._h5_arm_f = np.array([u[i] for i in arm_ids], dtype=np.float64)
            self._h5_waist_prev = np.array([u[i] for i in wst_ids], dtype=np.float64)
            return out

        eligible = (
            self.step_count <= 1
            and self.bwd_step_count <= 1
            and (not self._diag_active)
            and (not self._wide_lat_entry)
        )
        in_settle = m_pre in ("CLOSE_SETTLE", "BWD_CLOSE_SETTLE")

        if eligible and in_settle:
            if saved_sc is not None and st["support_valid"]:
                a_sc = min(1.0, dt / (dt + 0.060))
                ctrl._ctrl_support_center = (1.0 - a_sc) * saved_sc + a_sc * st["support_center"]
            if m_pre != self._h5_prev_mode and self._h5_u_prev is not None:
                self._h5_roll_u0 = self._h5_u_prev.copy()
                self._h5_roll_t = 0.0
        self._h5_prev_mode = m_pre

        if eligible and self._h5_roll_u0 is not None and in_settle:
            self._h5_roll_t += dt
            s = min(1.0, self._h5_roll_t / 0.080)
            w = 0.5 * (1.0 - math.cos(math.pi * s))
            for nm in self._HLM5_ROLL_ACT_NAMES:
                ai = ctrl.act_map[nm]
                u[ai] = (1.0 - w) * self._h5_roll_u0[ai] + w * u[ai]
            if s >= 1.0 - 1e-9:
                self._h5_roll_u0 = None
        else:
            self._h5_roll_u0 = None

        if eligible and m_pre in self._HLM5_CALM_MODES:
            if self._h5_arm_f is not None and self._h5_waist_prev is not None:
                a_arm = 1.0 - math.exp(-dt / 0.028)
                mx_arm = math.radians(280.0) * dt
                for k, ai in enumerate(arm_ids):
                    t = (1.0 - a_arm) * self._h5_arm_f[k] + a_arm * u[ai]
                    du = t - self._h5_arm_f[k]
                    if abs(du) > mx_arm:
                        t = self._h5_arm_f[k] + math.copysign(mx_arm, du)
                    self._h5_arm_f[k] = t
                    u[ai] = t
                mx_w = math.radians(900.0) * dt
                for k, ai in enumerate(wst_ids):
                    du = u[ai] - self._h5_waist_prev[k]
                    if abs(du) > mx_w:
                        u[ai] = self._h5_waist_prev[k] + math.copysign(mx_w, du)
                    self._h5_waist_prev[k] = u[ai]
            else:
                self._h5_arm_f = np.array([u[i] for i in arm_ids], dtype=np.float64)
                self._h5_waist_prev = np.array([u[i] for i in wst_ids], dtype=np.float64)
            if self._h5_u_prev is not None and in_settle:
                mx_r = math.radians(900.0) * dt
                for nm in self._HLM5_ROLL_ACT_NAMES:
                    ai = ctrl.act_map[nm]
                    du = u[ai] - self._h5_u_prev[ai]
                    if abs(du) > mx_r:
                        u[ai] = self._h5_u_prev[ai] + math.copysign(mx_r, du)
        else:
            self._h5_arm_f = np.array([u[i] for i in arm_ids], dtype=np.float64)
            self._h5_waist_prev = np.array([u[i] for i in wst_ids], dtype=np.float64)

        self._h5_u_prev = u.copy()
        return u.astype(np.float32)

    def _apply_hlm6_touchdown_compliance(
        self,
        ctrl,
        data: mujoco.MjData,
        st: dict,
        targets: np.ndarray,
        dt: float,
        pelvis_roll: float,
        roll_vel: float,
        m_pre: str,
        pt_pre: float,
        out: np.ndarray,
    ) -> np.ndarray:
        """
        Stage 3 HLM-6 compliant touchdown attenuation strictly during single-step,
        non-diagonal, post-push forward LAND_SPLIT landings (backward BWD_LAND_SPLIT
        is intentionally untouched to preserve staggered backward-to-lateral yields).
        """
        u = out.astype(np.float64)
        if self.mode == "INACTIVE":
            self._h6_prev_mode = "INACTIVE"
            self._h6_u_prev = u.copy()
            self._h6_blend_u0 = None
            self._h6_cush_active = False
            self._h6_cor_active = False
            return out

        eligible = (
            self.step_count <= 1
            and self.bwd_step_count <= 1
            and (not self._diag_active)
            and (not self._wide_lat_entry)
        )

        if eligible and m_pre == "LAND_SPLIT":
            if m_pre != self._h6_prev_mode:
                push_ended = abs(float(self.fx_lpf)) < 48.0
                self._h6_cush_active = push_ended
                self._h6_cor_active = push_ended
                if push_ended and self._h6_u_prev is not None:
                    self._h6_blend_u0 = self._h6_u_prev.copy()
                    self._h6_blend_t = 0.0

            if self._h6_cor_active:
                sw = self.swing_leg
                st_leg = self.stance_leg
                s_st = +1.0 if st_leg == "left" else -1.0
                s_fr = -s_st
                sw_sid = self.r_sole_id if sw == "right" else self.l_sole_id
                st_sid = self.l_sole_id if sw == "right" else self.r_sole_id
                x_sw = float(data.site_xpos[sw_sid, 0])
                x_st = float(data.site_xpos[st_sid, 0])
                frac_front = (float(st["com"][0]) - x_st) / max(x_sw - x_st, 0.05) if (x_sw - x_st) > 0.05 else 0.5
                if not ((dt <= 0.008) and ((self.step_count >= 2) or (frac_front > 0.66))):
                    y_mid = 0.5 * (float(data.site_xpos[sw_sid, 1]) + float(data.site_xpos[st_sid, 1]))
                    hr_sub = float(np.clip(pelvis_roll, -0.18, 0.18))
                    self._apply_continuous_ds_coronal(
                        ctrl,
                        targets,
                        u,
                        sw,
                        st_leg,
                        s_fr,
                        s_st,
                        float(st["fz_right"] if sw == "right" else st["fz_left"]),
                        float(st["fz_left"] if sw == "right" else st["fz_right"]),
                        y_mid,
                        float(st["capture_point"][1]),
                        pelvis_roll,
                        roll_vel,
                        hr_sub,
                        hr_sub,
                        settle_flat=False,
                    )

            if self._h6_cush_active:
                if abs(float(self.fx_lpf)) > 85.0 and pt_pre > 0.045:
                    self._h6_cush_active = False
                elif pt_pre < 0.090:
                    sw = self.swing_leg
                    fz_sw = float(st["fz_right"] if sw == "right" else st["fz_left"])
                    kn_ai = ctrl.act_map[f"{sw}_knee_act"]
                    jid_kn = int(self.model.actuator_trnid[kn_ai, 0])
                    q_kn = float(data.qpos[self.model.jnt_qposadr[jid_kn]])
                    qd_kn = float(data.qvel[self.model.jnt_dofadr[jid_kn]])
                    w_td = 1.0 - self._smooth_step(pt_pre / 0.090)
                    kn_yield = 0.10 * float(np.clip((fz_sw - 500.0) / 1400.0, 0.0, 1.0)) + 0.04 * max(0.0, qd_kn)
                    kn_soft = max(u[kn_ai], min(1.05, 0.72 * q_kn + 0.28 * u[kn_ai] + kn_yield))
                    u[kn_ai] = (1.0 - w_td) * u[kn_ai] + w_td * kn_soft

                if self._h6_blend_u0 is not None:
                    self._h6_blend_t += dt
                    s_b = min(1.0, self._h6_blend_t / 0.042)
                    w_b = 0.5 * (1.0 - math.cos(math.pi * s_b))
                    for nm in self._HLM6_FWD_LEG_ACT_NAMES:
                        ai = ctrl.act_map[nm]
                        u[ai] = (1.0 - w_b) * self._h6_blend_u0[ai] + w_b * u[ai]
                    if s_b >= 1.0 - 1e-9:
                        self._h6_blend_u0 = None
        else:
            self._h6_blend_u0 = None
            self._h6_cush_active = False
            self._h6_cor_active = False

        self._h6_prev_mode = m_pre
        self._h6_u_prev = u.copy()
        return u.astype(np.float32)

    def _apply_hlm7_arm_coordination(
        self,
        ctrl,
        st: dict,
        out: np.ndarray,
        dt: float,
        pelvis_pitch: float,
        pitch_vel: float,
        m_pre: str,
        pt_pre: float,
    ) -> np.ndarray:
        """
        Stage 4 HLM-7b (CF-H7-LOCK Components 1 & 2) coordinated sagittal arm counter-swing
        & settling reach in native float64.
        """
        u = out.astype(np.float64)
        arm_ids = [ctrl.act_map[nm] for nm in self._HLM5_ARM_ACT_NAMES if nm in ctrl.act_map]
        if self.mode == "INACTIVE":
            self._h7s_buf = np.array([u[i] for i in arm_ids], dtype=np.float64)
            return out

        elig = (
            self.step_count <= 1
            and self.bwd_step_count <= 1
            and (not self._diag_active)
            and (not self._wide_lat_entry)
        )
        if not elig:
            self._h7s_buf = np.array([u[i] for i in arm_ids], dtype=np.float64)
            return out

        vx = float(st["com_vel"][0])
        sw = self.swing_leg
        r_sp_nom = float(ctrl.nominal_pose.get("right_shoulder_pitch_act", 0.05))
        l_sp_nom = float(ctrl.nominal_pose.get("left_shoulder_pitch_act", 0.05))
        r_sr_nom = float(ctrl.nominal_pose.get("right_shoulder_roll_act", -0.08))
        l_sr_nom = float(ctrl.nominal_pose.get("left_shoulder_roll_act", +0.08))
        r_el_nom = float(ctrl.nominal_pose.get("right_elbow_act", -0.25))
        l_el_nom = float(ctrl.nominal_pose.get("left_elbow_act", -0.25))

        if (m_pre == "LAND_SPLIT" and pt_pre >= 0.10 and abs(float(self.fx_lpf)) < 48.0) or m_pre in (
            "SHIFT_TO_FRONT",
            "CLOSE_SWING",
            "CLOSE_SETTLE",
            "HANDOFF_BLEND",
        ):
            sw_sig = 0.0
            if m_pre == "LAND_SPLIT":
                sw_sig = max(0.0, 1.0 - (pt_pre - 0.10) / 0.25) * 0.40
            elif m_pre == "CLOSE_SWING":
                sw_sig = -0.45 * math.sin(math.pi * min(1.0, self.phase_t / max(float(self.cfg.t_close), 1e-4)))
            sgn_sw = +1.0 if sw == "right" else -1.0
            sp_c = 0.12 * sw_sig
            u[ctrl.act_map["right_shoulder_pitch_act"]] = float(
                np.clip(u[ctrl.act_map["right_shoulder_pitch_act"]] + sgn_sw * sp_c, -1.50, 0.80)
            )
            u[ctrl.act_map["left_shoulder_pitch_act"]] = float(
                np.clip(u[ctrl.act_map["left_shoulder_pitch_act"]] - sgn_sw * sp_c, -1.50, 0.80)
            )
            u[ctrl.act_map["right_shoulder_roll_act"]] = float(
                np.clip(u[ctrl.act_map["right_shoulder_roll_act"]], -0.45, min(-0.04, r_sr_nom))
            )
            u[ctrl.act_map["left_shoulder_roll_act"]] = float(
                np.clip(u[ctrl.act_map["left_shoulder_roll_act"]], max(+0.04, l_sr_nom), +0.45)
            )
            el_dyn = 0.12 * min(1.0, abs(vx) + 0.35 * abs(pitch_vel))
            u[ctrl.act_map["right_elbow_act"]] = float(
                np.clip(r_el_nom - el_dyn - 0.18 * max(0.0, -sgn_sw * sw_sig), -1.30, -0.10)
            )
            u[ctrl.act_map["left_elbow_act"]] = float(
                np.clip(l_el_nom - el_dyn - 0.18 * max(0.0, +sgn_sw * sw_sig), -1.30, -0.10)
            )
            _hlm7_slew_lpf(u, arm_ids, "_h7s_buf", self, dt, tau=0.022, max_dps=320.0)

        elif m_pre in ("BWD_CLOSE_SETTLE", "BWD_HANDOFF_BLEND"):
            bilat = float(np.clip(0.28 * min(0.0, pelvis_pitch) - 0.16 * pitch_vel, -0.22, 0.18))
            u[ctrl.act_map["right_shoulder_pitch_act"]] = float(np.clip(r_sp_nom + bilat, -1.35, 0.65))
            u[ctrl.act_map["left_shoulder_pitch_act"]] = float(np.clip(l_sp_nom + bilat, -1.35, 0.65))
            u[ctrl.act_map["right_shoulder_roll_act"]] = float(
                np.clip(u[ctrl.act_map["right_shoulder_roll_act"]], -0.35, min(-0.04, r_sr_nom))
            )
            u[ctrl.act_map["left_shoulder_roll_act"]] = float(
                np.clip(u[ctrl.act_map["left_shoulder_roll_act"]], max(+0.04, l_sr_nom), +0.35)
            )
            el_dyn = 0.14 * min(1.0, abs(vx) + 0.35 * abs(pitch_vel))
            u[ctrl.act_map["right_elbow_act"]] = float(np.clip(r_el_nom - el_dyn, -1.30, -0.10))
            u[ctrl.act_map["left_elbow_act"]] = float(np.clip(l_el_nom - el_dyn, -1.30, -0.10))
            _hlm7_slew_lpf(u, arm_ids, "_h7s_buf", self, dt, tau=0.022, max_dps=320.0)
        elif m_pre == "BWD_SHIFT_TO_REAR" and dt <= 0.015:
            # Stage 5 CF-H8-2: Restricted ribcage safety & arm slew ONLY in non-diagonal BWD_SHIFT_TO_REAR
            # (leaves BWD_LAND_SPLIT untouched so staggered -110X->+105Y and C2 -115 preserve 463/463)
            u[ctrl.act_map["right_shoulder_roll_act"]] = min(float(u[ctrl.act_map["right_shoulder_roll_act"]]), -0.02)
            u[ctrl.act_map["left_shoulder_roll_act"]] = max(float(u[ctrl.act_map["left_shoulder_roll_act"]]), +0.02)
            _hlm7_slew_lpf(u, arm_ids, "_h7s_buf", self, dt, tau=0.016, max_dps=320.0)
        else:
            self._h7s_buf = np.array([u[i] for i in arm_ids], dtype=np.float64)

        return u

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
        """
        Outer sagittal recovery shaping with Stage ZF-3 & Stage 3 HLM-5/HLM-6 extensions:
          - Priority 3: tighter bwd_close_lead_fwd (0.022 m) on diagonal bwd_step_count >= 2
          - Priority 1: wide-stance LAT -> SAG SWING_FWD(s=2) dx_sw_hip <= 0.38 m cap
          - CF-Z2: diagonal multi-step s>=2 yaw-rotated swing preservation, already-closed
            LAND_SPLIT skip to CLOSE_SETTLE, and yaw-frame stride-scaled CLOSE_SWING
          - HLM-5: smooth upper-body, roll-entry, and flat-foot coordination in single-step closure/settle
          - HLM-6: compliant touchdown cushioning & bumpless entry on post-push split landings
        """
        m_pre = self.mode
        pt_pre = self.phase_t
        saved_sc = ctrl._ctrl_support_center.copy() if ctrl._ctrl_support_center is not None else None
        if self._diag_active and self.mode == "BWD_CLOSE_SWING" and self.bwd_step_count >= 2:
            orig_cfg = self.cfg
            self.cfg = replace(orig_cfg, bwd_close_lead_fwd=0.022)
            try:
                out = self._post_control_shape_p12(
                    ctrl, data, st, targets, dt,
                    pelvis_pitch, pitch_vel, pelvis_roll, roll_vel,
                    cop_des, support_center, cop_fb, support_valid, safe_x_max, cand_cop_x,
                )
            finally:
                self.cfg = orig_cfg
        else:
            out = self._post_control_shape_p12(
                ctrl, data, st, targets, dt,
                pelvis_pitch, pitch_vel, pelvis_roll, roll_vel,
                cop_des, support_center, cop_fb, support_valid, safe_x_max, cand_cop_x,
            )
        out = self._apply_hlm5_calm_coordination(ctrl, st, out, dt, m_pre, saved_sc)
        out = self._apply_hlm6_touchdown_compliance(
            ctrl, data, st, targets, dt, pelvis_roll, roll_vel, m_pre, pt_pre, out
        )
        out = self._apply_hlm7_arm_coordination(
            ctrl, st, out, dt, pelvis_pitch, pitch_vel, m_pre, pt_pre
        )
        return self._apply_hlm8_rc1_coronal_stability(ctrl, st, targets, out, dt, m_pre)

    def _apply_hlm8_rc1_coronal_stability(
        self,
        ctrl,
        st: dict,
        targets_in: np.ndarray,
        out: np.ndarray,
        dt: float,
        m_pre: str,
    ) -> np.ndarray:
        """
        Step 5C RC-1 (CF_RC1_25_AD): NARROW-stance coronal brief-loss (< 12 ms) hold
        and adaptive 25 ms coronal LPF (8 ms fast-bypass under external lateral load/impulse)
        on hip_roll, ankle_roll, and waist_roll strictly during HANDOFF_BLEND,
        BWD_HANDOFF_BLEND, and POST_HO_SETTLE when ctrl.step_state == "IDLE" and dt <= 0.015 s.
        """
        if dt > 0.015 or dt <= 0.0:
            return out

        u = np.asarray(out, dtype=np.float64).copy()
        if self._h8_rc1_u_prev is None:
            self._h8_rc1_u_prev = np.asarray(targets_in, dtype=np.float64).copy()

        cor_ids = [ctrl.act_map[nm] for nm in self._HLM8_RC1_CORONAL_ACT_NAMES if nm in ctrl.act_map]
        if not cor_ids:
            self._h8_rc1_u_prev = u.copy()
            return u.astype(np.float32)

        if m_pre in self._HLM8_RC1_CORONAL_MODES and ctrl.step_state == "IDLE":
            sup_n = len(st["supporting_feet"]) if st["support_valid"] else 0
            cur_cor = np.array([u[ai] for ai in cor_ids], dtype=np.float64)
            if sup_n == 2:
                if self._h8_rc1_hold_active:
                    self._h8_rc1_hold_active = False
                    self._h8_rc1_resume_t = 0.0
                if 0.0 <= self._h8_rc1_resume_t < 0.016 - 1e-9 and self._h8_rc1_held_cor is not None:
                    self._h8_rc1_resume_t += dt
                    s_r = min(1.0, self._h8_rc1_resume_t / 0.016)
                    w_r = 0.5 * (1.0 - math.cos(math.pi * s_r))
                    cur_cor = (1.0 - w_r) * self._h8_rc1_held_cor + w_r * cur_cor
                    if self._h8_rc1_resume_t >= 0.016 - 1e-9:
                        self._h8_rc1_resume_t = -1.0
                else:
                    self._h8_rc1_held_cor = cur_cor.copy()
                self._h8_rc1_loss_t = 0.0
            elif sup_n == 1 and self._h8_rc1_held_cor is not None:
                if self._h8_rc1_prev_sup_n == 2 or self._h8_rc1_hold_active:
                    self._h8_rc1_loss_t += dt
                    if self._h8_rc1_loss_t < 0.012 - 1e-9:
                        self._h8_rc1_hold_active = True
                        self._h8_rc1_resume_t = -1.0
                        cur_cor = self._h8_rc1_held_cor.copy()
                    else:
                        self._h8_rc1_hold_active = False
            else:
                self._h8_rc1_hold_active = False
                self._h8_rc1_loss_t = 0.0
                self._h8_rc1_resume_t = -1.0
            self._h8_rc1_prev_sup_n = sup_n
            for k_i, ai in enumerate(cor_ids):
                u[ai] = cur_cor[k_i]

            ext_lat = abs(float(self.fy_lpf)) > 40.0 or float(self.j_norm_36) > 5.0
            tau_eff = 0.008 if ext_lat else 0.025
            if self._h8_rc1_cor_buf is None:
                self._h8_rc1_cor_buf = np.array([self._h8_rc1_u_prev[ai] for ai in cor_ids], dtype=np.float64)
            a_c = 1.0 - math.exp(-dt / tau_eff)
            self._h8_rc1_cor_buf = (1.0 - a_c) * self._h8_rc1_cor_buf + a_c * np.array([u[ai] for ai in cor_ids], dtype=np.float64)
            for k_i, ai in enumerate(cor_ids):
                u[ai] = float(self._h8_rc1_cor_buf[k_i])
        else:
            self._h8_rc1_cor_buf = np.array([u[ai] for ai in cor_ids], dtype=np.float64)
            self._h8_rc1_held_cor = self._h8_rc1_cor_buf.copy()
            self._h8_rc1_hold_active = False
            self._h8_rc1_loss_t = 0.0
            self._h8_rc1_resume_t = -1.0
            self._h8_rc1_prev_sup_n = len(st["supporting_feet"]) if st["support_valid"] else 0

        self._h8_rc1_u_prev = u.copy()
        return u.astype(np.float32)

    def _post_control_shape_p12(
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
        mode_pre = self.mode
        phase_t_pre = self.phase_t
        u = self._post_control_shape_cfz2(
            ctrl, data, st, targets, dt,
            pelvis_pitch, pitch_vel, pelvis_roll, roll_vel,
            cop_des, support_center, cop_fb, support_valid, safe_x_max, cand_cop_x,
        ).astype(np.float64)

        # Priority 1: Wide-stance LAT -> SAG forward entry SWING_FWD(s=2) dx_sw_hip <= 0.38 m cap
        if self._wide_lat_entry and mode_pre == "SWING_FWD" and self.step_count == 2:
            sw = self.swing_leg
            st_leg = self.stance_leg
            s_st = +1.0 if st_leg == "left" else -1.0
            s_fr = -s_st
            st_sid = self.l_sole_id if sw == "right" else self.r_sole_id
            x_st = float(data.site_xpos[st_sid, 0])
            y_st = float(data.site_xpos[st_sid, 1])
            x_hip = float(data.xpos[self.pelvis_id, 0])
            y_pel = float(data.xpos[self.pelvis_id, 1])
            s_raw = min(1.0, (phase_t_pre + dt) / 0.220)
            s_x = math.sin(0.5 * math.pi * s_raw)
            clr = (float(self.cfg.sw_clear) + 0.025) * (math.sin(math.pi * s_raw) ** 0.70)
            z_drop_st = self.z_stand_drop - 0.058
            x_sw_end = min(x_st + 0.38, float(st["capture_point"][0]) + 0.14)
            x_sw_tgt = (1.0 - s_x) * self._x_swing_0 + s_x * x_sw_end
            yaw_err, _ = self._pelvis_yaw_state(data)
            cy, sy = math.cos(yaw_err), math.sin(yaw_err)
            dx_w = (x_sw_tgt - 0.020) - x_hip
            dy_w = (y_st + s_fr * 0.28) - y_pel
            dx_sw_hip = float(np.clip(cy * dx_w + sy * dy_w, -0.10, 0.38))
            ank_ex = -0.05 * math.sin(math.pi * s_raw)
            hip_drop_comp = max(0.0, -s_fr * 0.12 * math.sin(pelvis_roll)) * math.sin(math.pi * s_raw)
            sw_hp, sw_kn, sw_ap = _solve_leg_ik_2link(
                dx_sw_hip, z_drop_st - clr - hip_drop_comp, pelvis_pitch=0.0, ankle_extra=ank_ex
            )
            kn_min_arch = 0.22 + 0.55 * math.sin(math.pi * min(1.0, s_raw / 0.84))
            if sw_kn < kn_min_arch:
                sw_kn = kn_min_arch
                sw_ap = -(sw_hp + sw_kn) + ank_ex
            u[ctrl.act_map[f"{sw}_hip_pitch_act"]] = float(np.clip(sw_hp - 0.85 * pelvis_pitch, -1.25, 0.72))
            u[ctrl.act_map[f"{sw}_knee_act"]] = sw_kn
            u[ctrl.act_map[f"{sw}_ankle_pitch_act"]] = float(np.clip(sw_ap - 0.15 * pelvis_pitch, -0.74, 0.74))
        return u.astype(np.float32)

    def _post_control_shape_cfz2(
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
        if (not self._diag_active) or (self.mode in ("INACTIVE", "POST_HO_SETTLE")):
            return self._post_control_shape_diag_base(
                ctrl, data, st, targets, dt,
                pelvis_pitch, pitch_vel, pelvis_roll, roll_vel,
                cop_des, support_center, cop_fb, support_valid, safe_x_max, cand_cop_x,
            )

        mode_pre = self.mode
        phase_t_pre = self.phase_t
        is_multi_sw = (
            (mode_pre == "SWING_FWD" and self.step_count >= 2)
            or (mode_pre == "BWD_SWING" and self.bwd_step_count >= 2)
        )

        if mode_pre in ("MULTI_WEIGHT_SHIFT", "BWD_MULTI_WEIGHT_SHIFT") and self.phase_t >= 0.045:
            fz_sw_0 = float(st["fz_right"] if self.swing_leg == "right" else st["fz_left"])
            fz_st_0 = float(st["fz_left"] if self.swing_leg == "right" else st["fz_right"])
            if fz_st_0 < 90.0 and fz_sw_0 > 240.0:
                self.swing_leg, self.stance_leg = self.stance_leg, self.swing_leg

        # For s >= 2 SWING_FWD / BWD_SWING: run core directly (preserves yaw-rotated _lipm_multi_swing_y
        # and fz-weighted _apply_grounded_yaw_damping) + diagonal stance bracing
        if is_multi_sw:
            if abs(self.fy_lpf) > 15.0:
                self._fy_diag = 0.85 * self._fy_diag + 0.15 * float(self.fy_lpf)
            u = self._post_control_shape_core(
                ctrl, data, st, targets, dt,
                pelvis_pitch, pitch_vel, pelvis_roll, roll_vel,
                cop_des, support_center, cop_fb, support_valid, safe_x_max, cand_cop_x,
            ).astype(np.float64)
            st_leg = self.stance_leg
            self._diag_active_ticks += 1
            u[ctrl.act_map[f"{st_leg}_ankle_roll_act"]] = float(
                np.clip(u[ctrl.act_map[f"{st_leg}_ankle_roll_act"]] - 0.0011 * self._fy_diag, -0.36, 0.36)
            )
            u[ctrl.act_map["waist_roll_act"]] = float(
                np.clip(-1.6 * pelvis_roll - 0.22 * roll_vel - 0.0007 * self._fy_diag, -0.26, 0.26)
            )
            return u.astype(np.float32)

        u = self._post_control_shape_diag_base(
            ctrl, data, st, targets, dt,
            pelvis_pitch, pitch_vel, pelvis_roll, roll_vel,
            cop_des, support_center, cop_fb, support_valid, safe_x_max, cand_cop_x,
        ).astype(np.float64)

        # Already-closed LAND_SPLIT -> skip redundant SHIFT_TO_FRONT / CLOSE_SWING directly to CLOSE_SETTLE
        if mode_pre == "LAND_SPLIT" and self.mode == "SHIFT_TO_FRONT":
            sw_sid = self.r_sole_id if self.swing_leg == "right" else self.l_sole_id
            st_sid = self.l_sole_id if self.swing_leg == "right" else self.r_sole_id
            dx_now = abs(float(data.site_xpos[sw_sid, 0]) - float(data.site_xpos[st_sid, 0]))
            dy_now = abs(float(data.site_xpos[sw_sid, 1]) - float(data.site_xpos[st_sid, 1]))
            if dx_now < 0.032 and 0.175 <= dy_now <= 0.295:
                self.mode = "CLOSE_SETTLE"
                self.phase_t = 0.0
                self._calm_t = 0.0

        # Yaw-frame stride-scaled CLOSE_SWING for diagonal forward closure
        if mode_pre == "CLOSE_SWING" and self.mode in ("CLOSE_SWING", "CLOSE_SETTLE"):
            sw = self.swing_leg
            st_leg = self.stance_leg
            s_st = +1.0 if st_leg == "left" else -1.0
            sw_sid = self.r_sole_id if sw == "right" else self.l_sole_id
            st_sid = self.l_sole_id if sw == "right" else self.r_sole_id
            x_sw = float(data.site_xpos[sw_sid, 0])
            y_sw = float(data.site_xpos[sw_sid, 1])
            x_st = float(data.site_xpos[st_sid, 0])
            y_st = float(data.site_xpos[st_sid, 1])
            x_hip = float(data.xpos[self.pelvis_id, 0])
            y_pel = float(data.xpos[self.pelvis_id, 1])
            cl_stride = abs(x_sw - self._close_x_back_0)
            rot_p = data.xmat[self.pelvis_id].reshape(3, 3)
            yaw_p = math.atan2(float(rot_p[1, 0]), float(rot_p[0, 0]))

            if (self.step_count >= 2) or (cl_stride < 0.16) or (abs(yaw_p) > math.radians(11.0)):
                t_cl = float(self.cfg.t_close)
                s_raw = min(1.0, (phase_t_pre + dt) / t_cl)
                s = self._smooth_step(s_raw)
                s_cl_x = self._smooth_step(min(1.0, s_raw / 0.78))
                extra_drop = 0.025 * min(1.0, max(0.0, (phase_t_pre + dt - t_cl) / 0.12))
                clr = float(self.cfg.close_clear) * math.sin(math.pi * s_raw) - extra_drop
                z_drop_fr = self.z_stand_drop - 0.032 * (1.0 - s)
                sgn_cl = 1.0 if (x_sw >= self._close_x_back_0) else -1.0
                cy, sy = math.cos(yaw_p), math.sin(yaw_p)

                if self.step_count == 1:
                    cl_lead = min(0.072, 0.36 * cl_stride)
                    y_sep_nom = 0.220 + 0.030 * math.sin(math.pi * s_raw)
                else:
                    cl_lead = 0.056 if cl_stride <= 0.30 else (0.064 + min(0.075, 0.55 * (cl_stride - 0.30)))
                    y_sep_nom = 0.214 + 0.026 * math.sin(math.pi * s_raw)

                x_cl_tgt = (1.0 - s_cl_x) * self._close_x_back_0 + s_cl_x * (x_sw - sgn_cl * cl_lead)
                gain_x = 1.10 if cl_stride <= 0.30 else 0.75
                x_cl_cmd = x_cl_tgt + gain_x * (x_cl_tgt - x_st) * (0.25 + 0.75 * s_cl_x)

                y_sw_b = -sy * (x_sw - x_hip) + cy * (y_sw - y_pel)
                y_cl_b = -sy * (x_st - x_hip) + cy * (y_st - y_pel)
                y_cl_b_tgt = y_sw_b + s_st * y_sep_nom
                y_cl_b_cmd = y_cl_b_tgt + 0.25 * (y_cl_b_tgt - y_cl_b)

                dx_w = (x_cl_cmd - 0.020) - x_hip
                dy_w = (y_sw + s_st * 0.220) - y_pel
                dx_cl = float(np.clip(cy * dx_w + sy * dy_w, -0.36, 0.36))
                dy_cl = y_cl_b_cmd - s_st * 0.110
                cl_hr = float(np.clip(dy_cl / 0.70 - pelvis_roll, -0.34, 0.34))

                cl_hp, cl_kn, cl_ap = _solve_leg_ik_2link(dx_cl, z_drop_fr - clr, pelvis_pitch=0.0)
                cl_hp = float(np.clip(cl_hp - pelvis_pitch, -1.25, 0.72))
                cl_ar = float(np.clip(-(cl_hr + pelvis_roll), -0.32, 0.32))
                u[ctrl.act_map[f"{st_leg}_hip_pitch_act"]] = cl_hp
                u[ctrl.act_map[f"{st_leg}_knee_act"]] = cl_kn
                u[ctrl.act_map[f"{st_leg}_ankle_pitch_act"]] = cl_ap
                u[ctrl.act_map[f"{st_leg}_hip_roll_act"]] = cl_hr
                u[ctrl.act_map[f"{st_leg}_ankle_roll_act"]] = cl_ar

        return u.astype(np.float32)

    def _post_control_shape_diag_base(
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
        # Pure 0-deg sagittal / INACTIVE / POST_HO_SETTLE fast path: 100% bit-exact with G3-P3-B3/C2
        if (not self._diag_active) or (self.mode in ("INACTIVE", "POST_HO_SETTLE")):
            return self._post_control_shape_core(
                ctrl, data, st, targets, dt,
                pelvis_pitch, pitch_vel, pelvis_roll, roll_vel,
                cop_des, support_center, cop_fb, support_valid, safe_x_max, cand_cop_x,
            )

        if self.mode in ("WEIGHT_SHIFT", "BWD_WEIGHT_SHIFT", "SWING_FWD", "BWD_SWING") and abs(self.fy_lpf) > 15.0:
            self._fy_diag = 0.85 * self._fy_diag + 0.15 * float(self.fy_lpf)

        mode_pre = self.mode
        phase_t_pre = self.phase_t

        # A2_S35: Step-1 backward diagonal length cap (strictly gated on latched _a2_diag_band >= 23.7 deg)
        if self._a2_diag_band and mode_pre == "BWD_SWING" and self.bwd_step_count == 1:
            fy_out_pre = max(0.0, (-1.0 if self.stance_leg == "left" else 1.0) * self._fy_diag)
            if fy_out_pre > 22.0:
                self._bwd_step_len_des = min(self._bwd_step_len_des, 0.30)

        # Signed backward diagonal closure lead when closing foot slid behind anchor foot
        saved_bwd_lead_fwd = self.cfg.bwd_close_lead_fwd
        if mode_pre == "BWD_CLOSE_SWING":
            sw_sid_0 = self.r_sole_id if self.swing_leg == "right" else self.l_sole_id
            x_sw_now = float(data.site_xpos[sw_sid_0, 0])
            if x_sw_now >= self._close_x_back_0 and abs(x_sw_now - self._close_x_back_0) < 0.14:
                self.cfg.bwd_close_lead_fwd = 0.016
        try:
            u = self._post_control_shape_core(
                ctrl, data, st, targets, dt,
                pelvis_pitch, pitch_vel, pelvis_roll, roll_vel,
                cop_des, support_center, cop_fb, support_valid, safe_x_max, cand_cop_x,
            )
        finally:
            self.cfg.bwd_close_lead_fwd = saved_bwd_lead_fwd
        u = u.astype(np.float64)

        sw = self.swing_leg
        st_leg = self.stance_leg
        s_st = +1.0 if st_leg == "left" else -1.0
        s_sw = -s_st
        vy = float(st["com_vel"][1])
        cp_y = float(st["capture_point"][1])
        fz_sw = float(st["fz_right"] if sw == "right" else st["fz_left"])
        fz_st = float(st["fz_left"] if sw == "right" else st["fz_right"])
        sw_sid = self.r_sole_id if sw == "right" else self.l_sole_id
        st_sid = self.l_sole_id if sw == "right" else self.r_sole_id
        y_sw = float(data.site_xpos[sw_sid, 1])
        y_st = float(data.site_xpos[st_sid, 1])
        y_pel = float(data.xpos[self.pelvis_id, 1])

        if mode_pre in ("WEIGHT_SHIFT", "BWD_WEIGHT_SHIFT"):
            self._diag_active_ticks += 1
            t_ws = float(self.cfg.t_ws if mode_pre == "WEIGHT_SHIFT" else self.cfg.bwd_t_ws)
            s = self._smooth_step((phase_t_pre + dt) / t_ws)
            u[ctrl.act_map[f"{sw}_knee_act"]] = float(np.clip(u[ctrl.act_map[f"{sw}_knee_act"]] + 0.16 * s, 0.08, 1.90))
            u[ctrl.act_map[f"{sw}_hip_pitch_act"]] = float(np.clip(u[ctrl.act_map[f"{sw}_hip_pitch_act"]] - 0.08 * s, -1.25, 0.70))
            u[ctrl.act_map[f"{st_leg}_ankle_roll_act"]] = float(np.clip(u[ctrl.act_map[f"{st_leg}_ankle_roll_act"]] - 0.0010 * self._fy_diag, -0.34, 0.34))

        elif mode_pre in ("SWING_FWD", "BWD_SWING"):
            self._diag_active_ticks += 1
            is_bwd = (mode_pre == "BWD_SWING")
            t_sw = float(self.cfg.bwd_t_sw if is_bwd else self.cfg.t_sw)
            s_raw = min(1.0, (phase_t_pre + dt) / t_sw)
            s_x = math.sin(0.5 * math.pi * s_raw)
            fy_out = max(0.0, s_sw * self._fy_diag)
            dy_extra = float(np.clip(0.0032 * max(0.0, fy_out - 10.0) + 0.35 * max(0.0, s_sw * vy), 0.0, 0.20))
            y_sw_nom = y_st + s_sw * (0.220 + dy_extra)
            y_catch_ext = s_sw * max(0.0, s_sw * (cp_y - y_sw_nom) + 0.065)
            y_sw_des = y_sw_nom + float(np.clip(y_catch_ext, -0.04, 0.08))
            y_sw_tgt = (1.0 - s_x) * (y_st + s_sw * 0.220) + s_x * y_sw_des
            sw_hr = float(np.clip((y_sw_tgt - (y_pel + s_sw * 0.110)) / 0.68 - pelvis_roll, -0.46, 0.46))
            sw_ar = float(np.clip(-(sw_hr + pelvis_roll), -0.36, 0.36))
            u[ctrl.act_map[f"{sw}_hip_roll_act"]] = sw_hr
            u[ctrl.act_map[f"{sw}_ankle_roll_act"]] = sw_ar
            u[ctrl.act_map[f"{st_leg}_ankle_roll_act"]] = float(
                np.clip(u[ctrl.act_map[f"{st_leg}_ankle_roll_act"]] - 0.0011 * self._fy_diag, -0.34, 0.34)
            )
            u[ctrl.act_map["waist_roll_act"]] = float(np.clip(-1.6 * pelvis_roll - 0.22 * roll_vel - 0.0007 * self._fy_diag, -0.26, 0.26))
            if self.mode in ("LAND_SPLIT", "BWD_LAND_SPLIT"):
                self._dy_land_ref = float(np.clip(abs(y_sw - y_st), 0.240, 0.380))

            # A2_S35: Roll-compensated diagonal BWD_SWING clearance & wider downwind catch (>= 23.7 deg band)
            if is_bwd and self._a2_diag_band:
                fy = float(self._fy_diag)
                w_lat = float(np.clip((fy_out - 20.0) / 25.0, 0.0, 1.0))
                end_s = 0.68
                arch = math.sin(math.pi * min(1.0, s_raw / end_s)) if s_raw < end_s else 0.0
                roll_drop = max(0.0, -s_sw * pelvis_roll)
                if self.bwd_step_count == 1 and w_lat > 0.0:
                    extra_kn = (0.18 * w_lat + 0.9 * roll_drop) * arch
                    sw_hp = float(u[ctrl.act_map[f"{sw}_hip_pitch_act"]])
                    sw_kn = float(u[ctrl.act_map[f"{sw}_knee_act"]])
                    kn_new = float(np.clip(sw_kn + extra_kn, 0.10, 2.05))
                    ank_ex = float(self.cfg.bwd_sw_ank_ex) * math.sin(math.pi * s_raw)
                    u[ctrl.act_map[f"{sw}_knee_act"]] = kn_new
                    u[ctrl.act_map[f"{sw}_ankle_pitch_act"]] = float(np.clip(-(pelvis_pitch + sw_hp + kn_new) + ank_ex, -0.68, 0.64))
                    u[ctrl.act_map[f"{st_leg}_ankle_roll_act"]] = float(
                        np.clip(u[ctrl.act_map[f"{st_leg}_ankle_roll_act"]], -0.28, 0.28)
                    )
                    u[ctrl.act_map[f"{st_leg}_hip_roll_act"]] = float(
                        np.clip(u[ctrl.act_map[f"{st_leg}_hip_roll_act"]] - 0.0014 * fy, -0.42, 0.42)
                    )
                    s_x2 = math.sin(0.5 * math.pi * min(1.0, s_raw / 0.85))
                    dy_extra2 = float(np.clip(0.0046 * max(0.0, fy_out - 10.0) + 0.45 * max(0.0, s_sw * vy), 0.0, 0.30))
                    y_sw_nom2 = y_st + s_sw * (0.220 + dy_extra2)
                    y_catch_ext2 = s_sw * max(0.0, s_sw * (cp_y - y_sw_nom2) + 0.095)
                    y_sw_des2 = y_sw_nom2 + float(np.clip(y_catch_ext2, -0.04, 0.14))
                    y_sw_tgt2 = (1.0 - s_x2) * (y_st + s_sw * 0.220) + s_x2 * y_sw_des2
                    sw_hr2 = float(np.clip((y_sw_tgt2 - (y_pel + s_sw * 0.110)) / 0.66 - pelvis_roll, -0.58, 0.58))
                    u[ctrl.act_map[f"{sw}_hip_roll_act"]] = sw_hr2
                    u[ctrl.act_map[f"{sw}_ankle_roll_act"]] = float(np.clip(-(sw_hr2 + pelvis_roll), -0.38, 0.38))
                elif self.bwd_step_count >= 2 and roll_drop > 0.03:
                    extra_kn = 1.1 * roll_drop * arch
                    sw_hp = float(u[ctrl.act_map[f"{sw}_hip_pitch_act"]])
                    sw_kn = float(u[ctrl.act_map[f"{sw}_knee_act"]])
                    kn_new = float(np.clip(sw_kn + extra_kn, 0.10, 2.05))
                    ank_ex = float(self.cfg.bwd_sw_ank_ex) * math.sin(math.pi * s_raw)
                    u[ctrl.act_map[f"{sw}_knee_act"]] = kn_new
                    u[ctrl.act_map[f"{sw}_ankle_pitch_act"]] = float(np.clip(-(pelvis_pitch + sw_hp + kn_new) + ank_ex, -0.68, 0.64))

        elif mode_pre in ("LAND_SPLIT", "BWD_LAND_SPLIT"):
            self._apply_diag_coronal_split(
                ctrl, data, st, u, sw, st_leg, s_sw, s_st, fz_sw, fz_st,
                y_sw, y_st, cp_y, pelvis_roll, roll_vel, vy,
            )
            if abs(self.fy_lpf) >= 22.0:
                self._push_ended_t = 0.0
                self._bwd_push_ended_t = 0.0
                if self.mode in ("SHIFT_TO_FRONT", "BWD_SHIFT_TO_REAR"):
                    self.mode = mode_pre

        elif mode_pre == "CLOSE_SWING":
            t_cl = float(self.cfg.t_close)
            s_raw = min(1.0, (phase_t_pre + dt) / t_cl)
            s_x = math.sin(0.5 * math.pi * s_raw)
            u[ctrl.act_map[f"{st_leg}_hip_pitch_act"]] = float(
                np.clip(u[ctrl.act_map[f"{st_leg}_hip_pitch_act"]] - 0.032 * s_x, -1.25, 0.72)
            )

        u[ctrl.act_map["waist_roll_act"]] = float(np.clip(u[ctrl.act_map["waist_roll_act"]], -0.26, 0.26))
        if self.mode == "INACTIVE":
            self._diag_active = False
            self._a2_diag_band = False
            self._fy_diag = 0.0

        return u.astype(np.float32)

    def _pelvis_yaw_state(self, data: mujoco.MjData):
        """Returns (yaw_err_rad, yaw_vel_rad_s) relative to the latched recovery trigger heading."""
        rot = data.xmat[self.pelvis_id].reshape(3, 3)
        yaw = math.atan2(float(rot[1, 0]), float(rot[0, 0]))
        yaw_err = math.atan2(math.sin(yaw - self._yaw_ref), math.cos(yaw - self._yaw_ref))
        yaw_vel = float((rot @ data.qvel[3:6])[2])
        return yaw_err, yaw_vel

    def _apply_grounded_yaw_damping(
        self, ctrl, data: mujoco.MjData, u: np.ndarray,
        sw: str, st_leg: str, fz_sw: float, fz_st: float,
        multi_step: bool, swing_only_stance: bool = False,
    ) -> None:
        """
        Module B: Grounded-only hip_yaw negative feedback during split-stance & stance-in-swing.
        Strictly zero override on airborne swing leg, ZERO waist_yaw kick, and disabled during closure/handoff.
        """
        yaw_err, yaw_vel = self._pelvis_yaw_state(data)
        w_yaw = float(np.clip((abs(yaw_err) - 0.14) / 0.18, 0.0, 1.0))
        if multi_step:
            w_yaw = max(w_yaw, 0.65)
        if w_yaw <= 0.0:
            return
        # MuJoCo sign verified: +hip_yaw torque reacts -pelvis_yaw, so +yaw_err restores yaw -> _yaw_ref
        hy_gnd = float(np.clip((+0.95 * yaw_err + 0.18 * yaw_vel) * w_yaw, -0.26, 0.26))
        w_st = float(np.clip((fz_st - 50.0) / 110.0, 0.0, 1.0))
        u[ctrl.act_map[f"{st_leg}_hip_yaw_act"]] = w_st * hy_gnd
        if not swing_only_stance:
            w_sw = float(np.clip((fz_sw - 50.0) / 110.0, 0.0, 1.0))
            u[ctrl.act_map[f"{sw}_hip_yaw_act"]] = w_sw * hy_gnd

    def _apply_diag_strip_coronal(
        self, ctrl, data: mujoco.MjData, u: np.ndarray,
        sw: str, st_leg: str, s_sw: float, s_st: float, fz_sw: float, fz_st: float,
        x_sw: float, x_st: float, y_sw: float, y_st: float,
        com_x: float, com_y: float, cp_y: float, vy: float, pelvis_roll: float, roll_vel: float,
        max_alpha: float = 0.72,
    ) -> None:
        """
        Module A: Diagonal support-polygon coronal controller shared across forward & backward split stances.
        Shifts lateral CoP/CoM target along the diagonal support segment toward the leading foot y_sw
        only as com_x advances onto the leading half of the split, preventing medial-edge roll collapse.
        """
        x_mid = 0.50 * (x_sw + x_st)
        y_mid = 0.50 * (y_sw + y_st)
        half_span = x_sw - x_mid
        frac_diag = float(np.clip((com_x - x_mid) / half_span, -1.0, 1.0)) * max_alpha if abs(half_span) > 0.03 else 0.0
        y_tgt = y_mid + frac_diag * (y_sw - y_mid)

        cp_err_y = cp_y - y_tgt
        com_err_y = com_y - y_tgt
        w_ds = float(np.clip(min(fz_sw, fz_st) / 110.0, 0.0, 1.0))

        lat_cmd = float(np.clip(2.2 * cp_err_y + 1.5 * com_err_y + 0.22 * vy, -0.24, 0.24))
        hr_ds = float(np.clip(+lat_cmd + 1.5 * pelvis_roll + 0.24 * roll_vel, -0.34, 0.34))
        ar_ds = float(np.clip(-lat_cmd + 1.1 * pelvis_roll + 0.20 * roll_vel, -0.32, 0.32))

        y_pel = float(data.xpos[self.pelvis_id, 1])
        hr_ss = float(np.clip(2.6 * pelvis_roll + 0.34 * roll_vel, -0.34, 0.34))
        ar_ss_sw = float(np.clip(-2.2 * (cp_y - y_sw) + 1.0 * pelvis_roll + 0.18 * roll_vel, -0.32, 0.32))
        ar_ss_st = float(np.clip(-2.2 * (cp_y - y_st) + 1.0 * pelvis_roll + 0.18 * roll_vel, -0.32, 0.32))

        if fz_sw >= fz_st:
            hr_sw_ss = float(np.clip(s_sw * 0.08 + hr_ss, -0.36, 0.36))
            hr_st_ss = float(np.clip(((y_sw + s_st * 0.225) - (y_pel + s_st * 0.110)) / 0.70 - pelvis_roll, -0.28, 0.28))
            ar_sw_ss = ar_ss_sw
            ar_st_ss = float(np.clip(-(hr_st_ss + pelvis_roll), -0.28, 0.28))
        else:
            hr_st_ss = float(np.clip(s_st * 0.08 + hr_ss, -0.36, 0.36))
            hr_sw_ss = float(np.clip(((y_st + s_sw * 0.225) - (y_pel + s_sw * 0.110)) / 0.70 - pelvis_roll, -0.28, 0.28))
            ar_st_ss = ar_ss_st
            ar_sw_ss = float(np.clip(-(hr_sw_ss + pelvis_roll), -0.28, 0.28))

        u[ctrl.act_map[f"{sw}_hip_roll_act"]] = w_ds * hr_ds + (1.0 - w_ds) * hr_sw_ss
        u[ctrl.act_map[f"{st_leg}_hip_roll_act"]] = w_ds * hr_ds + (1.0 - w_ds) * hr_st_ss
        u[ctrl.act_map[f"{sw}_ankle_roll_act"]] = w_ds * ar_ds + (1.0 - w_ds) * ar_sw_ss
        u[ctrl.act_map[f"{st_leg}_ankle_roll_act"]] = w_ds * ar_ds + (1.0 - w_ds) * ar_st_ss
        u[ctrl.act_map["waist_roll_act"]] = float(
            np.clip(-1.6 * pelvis_roll - 0.22 * roll_vel + 1.0 * com_err_y + 0.16 * vy, -0.22, 0.22)
        )

    def _lipm_multi_swing_y(self, y_st: float, s_sw: float, cp_y: float, s_raw: float, s_x: float) -> float:
        """
        LIPM lateral capture-point swing placement (s >= 2): targets cp_y + margin while enforcing
        foot-to-foot clearance + anti-collision outward arc from latched _y_swing_0.
        Includes Stage ZF-3 post-impulse decay (P3), wide-stance LAT->SAG entry (P1),
        and diagonal-aware feedforward placement (CF-Z2).
        """
        if self._is_hi_imp_ended():
            y_raw = cp_y + s_sw * (float(self.cfg.multi_lat_cp_margin) + 0.025)
            sep = float(np.clip(s_sw * (y_raw - y_st), 0.22, 0.48))
            y_sw_des = y_st + s_sw * sep
            y_arc = s_sw * float(self.cfg.multi_sw_clear_arc) * math.sin(math.pi * s_raw)
            return (1.0 - s_x) * self._y_swing_0 + s_x * y_sw_des + y_arc
        if self._wide_lat_entry:
            y_raw = cp_y + s_sw * 0.12
            sep = float(np.clip(s_sw * (y_raw - y_st), 0.24, 0.44))
            y_sw_des = y_st + s_sw * sep
            y_arc = s_sw * float(self.cfg.multi_sw_clear_arc) * math.sin(math.pi * s_raw)
            return (1.0 - s_x) * self._y_swing_0 + s_x * y_sw_des + y_arc
        if self._diag_active:
            fy = float(self._fy_diag)
            if self.bwd_step_count >= 2 and abs(fy) > 85.0 and abs(self.fy_lpf) < 15.0:
                fy = 0.0
            y_raw = cp_y + 0.0022 * fy + s_sw * (float(self.cfg.multi_lat_cp_margin) + 0.025)
            sep = float(np.clip(s_sw * (y_raw - y_st), 0.205, 0.56))
            y_sw_des = y_st + s_sw * sep
            y_arc = s_sw * float(self.cfg.multi_sw_clear_arc) * math.sin(math.pi * s_raw)
            return (1.0 - s_x) * self._y_swing_0 + s_x * y_sw_des + y_arc
        y_raw = cp_y + s_sw * (float(self.cfg.multi_lat_cp_margin) + 0.015)
        sep = float(np.clip(s_sw * (y_raw - y_st), 0.165, 0.55))
        y_sw_des = y_st + s_sw * sep
        y_arc = s_sw * float(self.cfg.multi_sw_clear_arc) * math.sin(math.pi * s_raw)
        return (1.0 - s_x) * self._y_swing_0 + s_x * y_sw_des + y_arc

    def _apply_multi_weight_shift_coronal(
        self, ctrl, data: mujoco.MjData, u: np.ndarray,
        sw: str, st_leg: str, s_sw: float, s_st: float,
        fz_sw: float, fz_st: float, y_sw: float, y_st: float,
        com_y: float, cp_y: float, vy: float, pelvis_roll: float, roll_vel: float, s_ramp: float,
    ) -> None:
        """
        Physical double-support weight transfer onto the upcoming stance foot (st_leg) before swing liftoff.
        Actively shifts CoP & CoM toward y_st using verified MuJoCo roll signs (-s_st moves CoM onto st_leg).
        """
        y_tgt = (1.0 - s_ramp) * self._shift_y_start + s_ramp * (y_st - s_st * 0.010)
        cp_err_y = cp_y - y_tgt
        com_err_y = com_y - y_tgt
        lat_shift = float(np.clip(3.0 * cp_err_y + 2.2 * com_err_y + 0.28 * vy, -0.32, 0.32))
        ar_cmd = float(np.clip(-lat_shift + 1.1 * pelvis_roll + 0.20 * roll_vel, -0.34, 0.34))
        hr_ds = float(np.clip(+lat_shift + 0.55 * pelvis_roll + 0.16 * roll_vel, -0.36, 0.36))

        # Blend smoothly to single-support stance hold as trailing foot unloads (continuous with LAND_SPLIT & SWING)
        w_ss = float(np.clip((90.0 - fz_sw) / 80.0, 0.0, 1.0))
        hr_st_ss = float(np.clip(s_st * 0.10 + 3.0 * pelvis_roll + 0.34 * roll_vel, -0.36, 0.36))
        y_pel = float(data.xpos[self.pelvis_id, 1])
        hr_sw_clr = float(np.clip(((y_st + s_sw * 0.225) - (y_pel + s_sw * 0.110)) / 0.70 - pelvis_roll, -0.30, 0.30))

        u[ctrl.act_map[f"{st_leg}_hip_roll_act"]] = (1.0 - w_ss) * hr_ds + w_ss * hr_st_ss
        u[ctrl.act_map[f"{st_leg}_ankle_roll_act"]] = ar_cmd
        u[ctrl.act_map[f"{sw}_hip_roll_act"]] = (1.0 - w_ss) * hr_ds + w_ss * hr_sw_clr
        u[ctrl.act_map[f"{sw}_ankle_roll_act"]] = (1.0 - w_ss) * ar_cmd + w_ss * float(np.clip(-(hr_sw_clr + pelvis_roll), -0.30, 0.30))
        u[ctrl.act_map["waist_roll_act"]] = float(
            np.clip(-1.6 * pelvis_roll - 0.22 * roll_vel + 1.4 * com_err_y + 0.22 * vy, -0.22, 0.22)
        )

        # Stage ZF-3 (CF-Z2 + P3): Diagonal lateral feedforward during MWS (zero stale _fy_diag after impulse ends)
        if self._diag_active:
            fy_diag_eff = 0.0 if self._is_hi_imp_ended() else float(self._fy_diag)
            fy = float(self.fy_lpf) if abs(self.fy_lpf) > 10.0 else fy_diag_eff
            hr_ff = float(np.clip(+0.0014 * fy, -0.14, 0.14))
            ar_ff = float(np.clip(-0.0013 * fy, -0.14, 0.14))
            for leg in (st_leg, sw):
                u[ctrl.act_map[f"{leg}_hip_roll_act"]] = float(np.clip(u[ctrl.act_map[f"{leg}_hip_roll_act"]] + hr_ff, -0.44, 0.44))
                u[ctrl.act_map[f"{leg}_ankle_roll_act"]] = float(np.clip(u[ctrl.act_map[f"{leg}_ankle_roll_act"]] + ar_ff, -0.36, 0.36))
            u[ctrl.act_map["waist_roll_act"]] = float(
                np.clip(u[ctrl.act_map["waist_roll_act"]] - 0.0007 * fy, -0.26, 0.26)
            )

    def _mws_transfer_complete(
        self, fz_st: float, fz_sw: float, com_y: float, cp_y: float,
        y_st: float, s_sw: float, pelvis_roll: float, dt: float, min_t: float,
    ) -> bool:
        """
        Verifies all physical transfer gates before launching Step s >= 2:
          1. Upcoming stance foot securely grounded (fz_st >= mws_fz_st_min).
          2. Trailing foot unloaded (fz_sw <= mws_fz_sw_max or stance carries >= 1.45x swing load).
          3. Lateral CoM & CP shifted onto stance foot (tighter while push-off available in DS;
             prevents single-support hovering stall once fz_sw <= 60 N).
          4. Roll attitude safe and minimum physical transfer time elapsed.
        Includes Stage ZF-3 wide-entry (P1) & diagonal (CF-Z2) MWS anti-deadlock gates.
        """
        if self._diag_active or self._wide_lat_entry:
            roll_ok = abs(pelvis_roll) < 0.42
            if fz_sw <= 70.0 and fz_st >= 240.0 and roll_ok:
                self._mws_hold_t += dt
                return (self.phase_t >= min(min_t, 0.020) - 1e-9) and (self._mws_hold_t >= 2.0 * dt - 1e-9)
            if self.phase_t >= 0.065 and fz_st >= 200.0 and (fz_sw <= 140.0 or fz_st >= 1.25 * max(fz_sw, 1.0)) and roll_ok:
                return True
        cfg = self.cfg
        roll_ok = abs(pelvis_roll) < 0.28
        if fz_sw <= 50.0:
            # Upcoming swing foot is already unloaded and upcoming stance foot carries full body weight;
            # launch promptly after debounce so LIPM lateral swing placement catches medial roll instead of stalling.
            ready = (fz_st >= 280.0) and (abs(com_y - y_st) <= 0.185) and roll_ok
            req_t = min(min_t, 0.020)
        else:
            # Double-support transfer: require genuine load shift + CoM/CP convergence onto upcoming stance foot
            st_grounded = (fz_st >= float(cfg.mws_fz_st_min))
            sw_unloaded = (fz_sw <= float(cfg.mws_fz_sw_max)) or (fz_st >= 1.35 * max(fz_sw, 1.0))
            com_y_ok = abs(com_y - y_st) <= 0.140
            cp_y_ok = (s_sw * (cp_y - y_st)) <= 0.145
            ready = st_grounded and sw_unloaded and com_y_ok and cp_y_ok and roll_ok
            req_t = min_t
        if ready:
            self._mws_hold_t += dt
        else:
            self._mws_hold_t = 0.0
        return (self.phase_t >= req_t - 1e-9) and (self._mws_hold_t >= 2.0 * dt - 1e-9)

    def _post_control_shape_core(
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
        mode_pre = self.mode
        u = self._post_control_shape_dispatch(
            ctrl, data, st, targets, dt,
            pelvis_pitch, pitch_vel, pelvis_roll, roll_vel,
            cop_des, support_center, cop_fb, support_valid, safe_x_max, cand_cop_x,
        ).astype(np.float64)

        # Stage ZF-3 (CF-Z5): Airborne BWD_CLOSE_SWING / CLOSE_SWING downwind lateral catch (>= 55 N)
        if mode_pre in ("BWD_CLOSE_SWING", "CLOSE_SWING") and abs(self.fy_lpf) >= 55.0:
            st_leg = self.stance_leg
            s_st = +1.0 if st_leg == "left" else -1.0
            s_fy = 1.0 if self.fy_lpf > 0.0 else -1.0
            if s_st * s_fy > 0.0:
                w_lat = float(np.clip((abs(self.fy_lpf) - 55.0) / 45.0, 0.0, 1.0))
                hr_ai = ctrl.act_map[f"{st_leg}_hip_roll_act"]
                ar_ai = ctrl.act_map[f"{st_leg}_ankle_roll_act"]
                hr_new = float(np.clip(u[hr_ai] + s_fy * 0.24 * w_lat, -0.52, 0.52))
                u[hr_ai] = hr_new
                u[ar_ai] = float(np.clip(-(hr_new + pelvis_roll), -0.34, 0.34))
            sw_leg = self.swing_leg
            u[ctrl.act_map[f"{sw_leg}_ankle_roll_act"]] = float(
                np.clip(u[ctrl.act_map[f"{sw_leg}_ankle_roll_act"]] - 0.0016 * self.fy_lpf, -0.36, 0.36)
            )
            u[ctrl.act_map[f"{sw_leg}_hip_roll_act"]] = float(
                np.clip(u[ctrl.act_map[f"{sw_leg}_hip_roll_act"]] + 0.0012 * self.fy_lpf, -0.45, 0.45)
            )
        return u.astype(np.float32)

    def _post_control_shape_dispatch(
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
                self._y_swing_0 = y_sw
                self._x_stance_0 = x_st
                cp_ahead = cp_x - x_st
                self._step_len_des = float(np.clip(cp_ahead + 0.27 + 0.0014 * max(0.0, self.fx_lpf), 0.36, 0.48))

        # =====================================================================
        # PHASE 1B: MULTI_WEIGHT_SHIFT — Physical weight transfer onto leading stance leg before s >= 2
        # =====================================================================
        elif self.mode == "MULTI_WEIGHT_SHIFT":
            ctrl._com_err_int[:] = 0.0
            ctrl._cop_trim[:] = 0.0
            s_sw = -s_st
            t_mws = 0.065
            s_ramp = self._smooth_step(self.phase_t / t_mws)

            x_tgt = (1.0 - s_ramp) * self._shift_x_start + s_ramp * min(x_st - 0.025, float(com[0]) + 0.010)
            x_hip = float(data.xpos[self.pelvis_id, 0])
            x_ref_st = (1.0 - s_ramp) * (0.55 * x_hip + 0.45 * self._shift_x_start) + s_ramp * (0.55 * x_hip + 0.45 * float(com[0]))
            x_ref_sw = (1.0 - s_ramp) * (0.40 * x_hip + 0.60 * self._shift_x_start) + s_ramp * (0.40 * x_hip + 0.60 * float(com[0]))
            z_drop_st = self.z_stand_drop - 0.062

            dx_st = float(np.clip((x_st - 0.020) - x_ref_st, -0.26, 0.40))
            dx_sw = float(np.clip((x_sw - 0.020) - x_ref_sw, -0.36, 0.16))
            st_hp, st_kn, st_ap = _solve_leg_ik_2link(dx_st, z_drop_st, pelvis_pitch=0.0)
            unload_k = float(np.clip((fz_st - 200.0) / 140.0, 0.0, 1.0)) * s_ramp
            sw_hp, sw_kn, sw_ap = _solve_leg_ik_2link(dx_sw, z_drop_st - 0.032 * unload_k, pelvis_pitch=0.0)

            cp_err_x = cp_x - x_tgt
            com_err_x = float(com[0]) - x_tgt
            fx_pos = max(0.0, self.fx_lpf)
            ap_ff = float(np.clip(0.00110 * fx_pos, 0.0, 0.145))
            ap_corr = float(np.clip(ap_ff + 2.1 * cp_err_x + 1.2 * com_err_x + 1.6 * pelvis_pitch + 0.28 * pitch_vel, -0.18, 0.42))
            hp_corr = float(np.clip(2.0 * pelvis_pitch + 0.28 * pitch_vel + 0.48 * cp_err_x, -0.28, 0.32))
            kn_brace = float(np.clip(-0.30 * max(0.0, vx) - 0.0009 * fx_pos, -0.20, 0.0)) * (1.0 - 0.35 * s_ramp)

            u[ctrl.act_map[f"{st_leg}_hip_pitch_act"]] = st_hp + hp_corr
            u[ctrl.act_map[f"{st_leg}_knee_act"]] = max(0.08, st_kn + kn_brace)
            u[ctrl.act_map[f"{st_leg}_ankle_pitch_act"]] = float(np.clip(st_ap + ap_corr, -0.68, 0.68))

            u[ctrl.act_map[f"{sw}_hip_pitch_act"]] = sw_hp + hp_corr
            u[ctrl.act_map[f"{sw}_knee_act"]] = max(0.08, sw_kn)
            u[ctrl.act_map[f"{sw}_ankle_pitch_act"]] = float(np.clip(sw_ap + 0.5 * ap_corr, -0.68, 0.68))

            self._apply_multi_weight_shift_coronal(
                ctrl, data, u, sw, st_leg, s_sw, s_st, fz_sw, fz_st,
                y_sw, y_st, float(com[1]), cp_y, vy, pelvis_roll, roll_vel, s_ramp,
            )
            u[ctrl.act_map["right_shoulder_roll_act"]] = float(targets[ctrl.act_map["right_shoulder_roll_act"]])
            u[ctrl.act_map["left_shoulder_roll_act"]] = float(targets[ctrl.act_map["left_shoulder_roll_act"]])
            self._apply_grounded_yaw_damping(ctrl, data, u, sw, st_leg, fz_sw, fz_st, multi_step=True)

            # Cancel step cleanly if push stopped & CoM settled inside split support while double-grounded
            if (
                abs(self._fx_slow) < 25.0
                and abs(vx) < 0.14
                and (x_sw - 0.04 < cp_x < x_st + 0.06)
                and fz_sw > 140.0 and fz_st > 140.0
            ):
                self.swing_leg, self.stance_leg = st_leg, sw
                self.mode = "LAND_SPLIT"
                self.phase_t = 0.0
                self._land_settle_t = 0.0
                self._mws_hold_t = 0.0
            elif self._mws_transfer_complete(fz_st, fz_sw, float(com[1]), cp_y, y_st, s_sw, pelvis_roll, dt, min_t=0.040):
                self.mode = "SWING_FWD"
                self.phase_t = 0.0
                self.step_count += 1
                self._fwd_touched = False
                self._x_swing_0 = x_sw
                self._y_swing_0 = y_sw
                self._x_stance_0 = x_st
                self._mws_hold_t = 0.0
                cp_ahead = cp_x - x_st
                self._step_len_des = float(np.clip(cp_ahead + 0.24 + 0.0012 * max(0.0, self._fx_slow), 0.34, 0.48))

        # =====================================================================
        # PHASE 2: SWING_FWD — World-referenced full-stride forward catch step
        # =====================================================================
        elif self.mode == "SWING_FWD":
            t_sw = 0.220 if self.step_count >= 2 else float(self.cfg.t_sw)
            s_raw = min(1.0, self.phase_t / t_sw)
            s_x = math.sin(0.5 * math.pi * s_raw)
            s = self._smooth_step(s_raw)
            if self.step_count >= 2:
                clr = (float(self.cfg.sw_clear) + 0.025) * (math.sin(math.pi * s_raw) ** 0.70)
            else:
                clr = float(self.cfg.sw_clear) * math.sin(math.pi * s_raw)

            if s_raw < 0.65:
                cp_ahead = cp_x - x_st
                tgt_live = float(np.clip(cp_ahead + 0.27 + 0.0014 * max(0.0, self.fx_lpf), 0.36, 0.48))
                self._step_len_des = 0.80 * self._step_len_des + 0.20 * tgt_live

            x_hip = float(data.xpos[self.pelvis_id, 0])
            z_drop_st = (self.z_stand_drop - 0.058) if self.step_count >= 2 else (self.z_stand_drop - 0.065 * (0.35 + 0.65 * s))

            dx_st_hip = float(np.clip((x_st - 0.020) - x_hip, -0.26, 0.24 if self.step_count >= 2 else 0.06))
            if self.step_count >= 2:
                st_hp, st_kn, st_ap = _solve_leg_ik_2link(dx_st_hip, z_drop_st, pelvis_pitch=0.0)
                st_hp = float(np.clip(st_hp + 1.5 * pelvis_pitch + 0.22 * pitch_vel, -1.25, 0.72))
                kn_brace_sw = float(np.clip(-0.18 * max(0.0, vx) - 0.0006 * max(0.0, self.fx_lpf), -0.14, 0.0)) * (1.0 - s)
                st_kn = max(0.08, st_kn + kn_brace_sw)
                st_ap_ff = float(np.clip(0.0010 * max(0.0, self.fx_lpf) + 0.35 * max(0.0, vx), 0.0, 0.28)) * (1.0 - 0.5 * s)
                st_ap = float(np.clip(st_ap + st_ap_ff + 1.2 * pelvis_pitch + 0.22 * pitch_vel, -0.58, 0.45))
            else:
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

            x_sw_end = max(x_st + self._step_len_des, cp_x + 0.16 + 0.0010 * max(0.0, self._fx_slow)) if self.step_count >= 2 else (x_st + self._step_len_des)
            x_sw_tgt = (1.0 - s_x) * self._x_swing_0 + s_x * x_sw_end
            s_fr = -s_st
            y_pel = float(data.xpos[self.pelvis_id, 1])
            ank_ex = -0.05 * math.sin(math.pi * s_raw)
            if self.step_count >= 2:
                s_y = math.sin(0.5 * math.pi * min(1.0, s_raw / 0.72))
                y_sw_tgt = self._lipm_multi_swing_y(y_st, s_fr, cp_y + s_fr * 0.030, s_raw, s_y)
                y_sw_cmd = y_sw_tgt + 1.05 * (y_sw_tgt - y_sw) * (0.40 + 0.60 * s_y)
                yaw_err, _ = self._pelvis_yaw_state(data)
                cy, sy = math.cos(yaw_err), math.sin(yaw_err)
                dx_w = (x_sw_tgt - 0.020) - x_hip
                dy_w = y_sw_cmd - y_pel
                dx_sw_hip = float(np.clip(cy * dx_w + sy * dy_w, -0.10, 0.46))
                dy_sw_hip = (-sy * dx_w + cy * dy_w) - s_fr * 0.110
                hip_drop_comp = max(0.0, -s_fr * 0.12 * math.sin(pelvis_roll)) * math.sin(math.pi * s_raw)
                sw_hp, sw_kn, sw_ap = _solve_leg_ik_2link(
                    dx_sw_hip, z_drop_st - clr - hip_drop_comp, pelvis_pitch=0.0, ankle_extra=ank_ex
                )
                kn_min_arch = 0.22 + 0.55 * math.sin(math.pi * min(1.0, s_raw / 0.84))
                if sw_kn < kn_min_arch:
                    sw_kn = kn_min_arch
                    sw_ap = -(sw_hp + sw_kn) + ank_ex
                sw_hp = float(np.clip(sw_hp - 0.85 * pelvis_pitch, -1.25, 0.72))
                sw_ap = float(np.clip(sw_ap - 0.15 * pelvis_pitch, -0.74, 0.74))
                sw_hr = float(np.clip(dy_sw_hip / 0.60 - pelvis_roll, -0.52, 0.52))
                sw_ar = float(np.clip(-(sw_hr + pelvis_roll), -0.34, 0.34))
                self._apply_grounded_yaw_damping(ctrl, data, u, sw, st_leg, fz_sw, fz_st, multi_step=True, swing_only_stance=True)
            else:
                dx_sw_hip = float(np.clip((x_sw_tgt - 0.020) - x_hip, -0.06, 0.45))
                sw_hp, sw_kn, sw_ap = _solve_leg_ik_2link(
                    dx_sw_hip, z_drop_st - clr, pelvis_pitch=pelvis_pitch, ankle_extra=ank_ex
                )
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

            # Inherit balance.py's validated double-support coronal/roll targets when CoM is centered,
            # transitioning smoothly to diagonal-strip coronal control (Module A) when pushed toward front foot.
            span_x_fwd = x_sw - x_st
            frac_front = (float(com[0]) - x_st) / max(span_x_fwd, 0.05) if span_x_fwd > 0.05 else 0.5
            if (dt <= 0.008) and (not self._diag_active) and ((self.step_count >= 2) or (frac_front > 0.66)):
                self._apply_diag_strip_coronal(
                    ctrl, data, u, sw, st_leg, s_fr, s_st, fz_sw, fz_st,
                    x_sw, x_st, y_sw, y_st, float(com[0]), float(com[1]), cp_y, vy, pelvis_roll, roll_vel,
                    max_alpha=(0.76 if self.step_count >= 2 or self._fx_slow > 110.0 else 0.72),
                )
            else:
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
            if dt <= 0.008:
                self._apply_grounded_yaw_damping(ctrl, data, u, sw, st_leg, fz_sw, fz_st, multi_step=(self.step_count >= 2))

            # Module C: Unlimited multi-step escalation via physical MULTI_WEIGHT_SHIFT onto leading foot
            x_front_toe = x_sw + 0.130
            step2_thresh = (x_front_toe - 0.025) if self.fx_lpf > 25.0 else (x_front_toe + 0.020)
            fast_fwd_step = (self.step_count >= 2 and self.phase_t >= 0.045 and fz_sw > 200.0 and cp_x > (x_front_toe - 0.025) and vx > 0.40)
            sustained_hi_fwd = (
                self.step_count >= 1
                and self.phase_t >= 0.20
                and fz_sw > 230.0
                and self._fx_slow > 112.0
                and (cp_x > x_sw - 0.10 or vx > 0.14)
            )
            std_fwd_step = (self.phase_t >= 0.16 and fz_sw > 240.0 and cp_x > step2_thresh and vx > 0.28)
            unloaded_medial_fwd = (
                self.phase_t >= 0.14
                and fz_sw > 300.0
                and fz_st < 30.0
                and (
                    (vx > 0.32 and cp_x > x_sw + 0.085)
                    or (s_st * (cp_y - y_mid) > 0.095 and (cp_x > x_sw - 0.02 or vx > 0.22))
                )
            )
            if fast_fwd_step or sustained_hi_fwd or std_fwd_step or unloaded_medial_fwd:
                self.swing_leg, self.stance_leg = st_leg, sw
                self.mode = "MULTI_WEIGHT_SHIFT"
                self.phase_t = 0.0
                self._mws_hold_t = 0.0
                self._shift_x_start = x_pel_des
                self._shift_y_start = float(com[1])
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

            x_lo, x_hi = min(x_sw, x_st) - 0.02, max(x_sw, x_st) + 0.02
            cp_inside = (x_lo <= cp_x <= x_hi) and (x_lo <= float(com[0]) <= x_hi)
            early_calm_fwd = (
                (0.0 < dt <= 0.015)
                and (not self._diag_active)
                and (not self._wide_lat_entry)
                and self.phase_t >= self.cfg.split_early_phase_s
                and self._push_ended_t >= self.cfg.split_early_push_end_s
                and fz_sw > 100.0 and fz_st > 100.0
                and cp_inside
                and abs(vx) < 0.11 and abs(vy) < 0.12
                and abs(pelvis_roll) < 0.085
                and abs(roll_vel) < 0.35 and abs(pitch_vel) < 0.35
            )
            self._h83_split_calm_t = (
                (self._h83_split_calm_t + dt) if early_calm_fwd else max(0.0, self._h83_split_calm_t - 2.0 * dt)
            )
            if (
                self._land_settle_t >= 0.12
                or (self.phase_t >= 2.2 and self._push_ended_t >= 0.25 and both_grounded)
                or self._h83_split_calm_t >= self.cfg.split_early_calm_s - 1e-9
            ):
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
                self._h83_split_calm_t = 0.0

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
            y_sw_aim = (y_sw - s_fr * 0.012) if self.step_count >= 2 else (y_sw + s_fr * 0.005)
            y_tgt = (1.0 - s) * self._shift_y_start + s * y_sw_aim
            x_hip = float(data.xpos[self.pelvis_id, 0])
            y_pel = float(data.xpos[self.pelvis_id, 1])
            x_ref = 0.35 * x_hip + 0.65 * x_tgt

            z_drop = self.z_stand_drop - 0.055 * (1.0 - 0.40 * s)
            dz_lvl = float(np.clip(0.06 * pelvis_roll + 0.010 * roll_vel, -0.016, 0.016))
            if self.step_count >= 2:
                yaw_err, _ = self._pelvis_yaw_state(data)
                cy, sy = math.cos(yaw_err), math.sin(yaw_err)
                dx_fr_sh = float(np.clip(cy * ((x_sw - 0.020) - x_ref) + sy * (y_sw - y_pel), -0.25, 0.25))
                dx_bk_sh = float(np.clip(cy * ((x_st - 0.020) - x_ref) + sy * (y_st - y_pel), -0.34, 0.34))
            else:
                dx_fr_sh = float(np.clip((x_sw - 0.020) - x_ref, -0.25, 0.25))
                dx_bk_sh = float(np.clip((x_st - 0.020) - x_ref, -0.34, 0.34))
            fr_hp, fr_kn, fr_ap = _solve_leg_ik_2link(dx_fr_sh, z_drop - s_fr * dz_lvl, pelvis_pitch=0.0)
            bk_hp, bk_kn, bk_ap = _solve_leg_ik_2link(dx_bk_sh, z_drop - s_st * dz_lvl, pelvis_pitch=0.0)

            cp_err_x = cp_x - x_tgt
            com_err_x = float(com[0]) - x_tgt
            cp_err_y = cp_y - y_tgt
            com_err_y = float(com[1]) - y_tgt
            ap_corr = float(np.clip(2.0 * cp_err_x + 1.2 * com_err_x + 1.5 * pelvis_pitch + 0.28 * pitch_vel, -0.30, 0.30))
            hp_corr = float(np.clip(1.6 * pelvis_pitch + 0.24 * pitch_vel, -0.25, 0.25))

            lat_shift = float(np.clip(2.4 * cp_err_y + 1.8 * com_err_y + 0.25 * vy, -0.24, 0.24))
            ar_corr = float(np.clip(-lat_shift + 1.2 * pelvis_roll + 0.22 * roll_vel, -0.34, 0.34))
            w_ss = float(np.clip((120.0 - fz_st) / 90.0, 0.0, 1.0))
            if self.step_count >= 2:
                hr_ds = float(np.clip(+lat_shift + 0.9 * pelvis_roll + 0.18 * roll_vel, -0.32, 0.32))
            else:
                hr_ds = float(np.clip(+lat_shift - 1.6 * pelvis_roll - 0.24 * roll_vel, -0.32, 0.32))
            hr_ss = float(np.clip(s_fr * 0.09 + 2.8 * pelvis_roll + 0.32 * roll_vel, -0.34, 0.34))
            hr_bk_clear = float(np.clip(((y_sw + s_st * 0.235) - (y_pel + s_st * 0.110)) / 0.70 - pelvis_roll, -0.26, 0.26))
            fr_hr = (1.0 - w_ss) * hr_ds + w_ss * hr_ss
            bk_hr = (1.0 - w_ss) * hr_ds + w_ss * hr_bk_clear

            wr_lim = 0.22 if self.step_count >= 2 else 0.36
            u[ctrl.act_map["waist_roll_act"]] = float(np.clip(-1.6 * pelvis_roll - 0.22 * roll_vel + 1.4 * com_err_y + 0.22 * vy, -wr_lim, wr_lim))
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
            if self.step_count >= 2:
                cl_stride = abs(x_sw - self._close_x_back_0)
                if cl_stride > 0.30:
                    cl_lead = 0.072 + min(0.075, 0.55 * (cl_stride - 0.30))
                else:
                    cl_lead = 0.072
                x_cl_tgt = (1.0 - s_cl_x) * self._close_x_back_0 + s_cl_x * (x_sw - sgn_cl * cl_lead)
                x_cl_cmd = x_cl_tgt + (1.10 if cl_stride <= 0.30 else 0.75) * (x_cl_tgt - x_st) * (0.25 + 0.75 * s_cl_x)
                rot_p = data.xmat[self.pelvis_id].reshape(3, 3)
                yaw_p = math.atan2(float(rot_p[1, 0]), float(rot_p[0, 0]))
                cy, sy = math.cos(yaw_p), math.sin(yaw_p)
                y_sw_b = -sy * (x_sw - x_hip) + cy * (y_sw - y_pel)
                y_cl_b = -sy * (x_st - x_hip) + cy * (y_st - y_pel)
                y_cl_b_tgt = y_sw_b + s_st * (0.214 + 0.026 * math.sin(math.pi * s_raw))
                y_cl_b_cmd = y_cl_b_tgt + 0.20 * (y_cl_b_tgt - y_cl_b)
                dx_w = (x_cl_cmd - 0.020) - x_hip
                dy_w = (y_sw + s_st * 0.214) - y_pel
                dx_cl = float(np.clip(cy * dx_w + sy * dy_w, -0.36, 0.36))
                dy_cl = y_cl_b_cmd - s_st * 0.110
                cl_hr = float(np.clip(dy_cl / 0.70 - pelvis_roll, -0.32, 0.32))
            else:
                # Compensate 64 mm knee-extension shin-kick on descent and arc +30 mm outward mid-swing to prevent foot-foot clipping
                x_cl_tgt = (1.0 - s_cl_x) * self._close_x_back_0 + s_cl_x * (x_sw - sgn_cl * 0.072)
                y_cl_des = y_sw + s_st * (0.220 + 0.030 * math.sin(math.pi * s_raw))
                x_cl_cmd = x_cl_tgt + 1.10 * (x_cl_tgt - x_st) * (0.25 + 0.75 * s_cl_x)
                dx_cl = float(np.clip((x_cl_cmd - 0.020) - x_hip, -0.36, 0.36))
                cl_hr = float(np.clip((y_cl_des - (y_pel + s_st * 0.110)) / 0.70 - pelvis_roll, -0.30, 0.30))
            cl_hp, cl_kn, cl_ap = _solve_leg_ik_2link(dx_cl, z_drop_fr - clr, pelvis_pitch=0.0)
            cl_hp = float(np.clip(cl_hp - pelvis_pitch, -1.25, 0.72))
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

            if self.step_count <= 1 and self.bwd_step_count <= 1 and (not self._diag_active) and (not self._wide_lat_entry):
                hr_sub = float(np.clip(pelvis_roll, -0.18, 0.18))
                self._apply_continuous_ds_coronal(
                    ctrl, targets, u, sw, st_leg, s_fr, s_st, fz_sw, fz_st,
                    y_mid, cp_y, pelvis_roll, roll_vel, hr_sub, hr_sub, settle_flat=True,
                )
            else:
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
        y_pel = float(data.xpos[self.pelvis_id, 1])
        if self.bwd_step_count < 2 and (not self._diag_active) and (not self._wide_lat_entry):
            hr_st_unl = float(np.clip(((y_sw + s_st * 0.220) - (y_pel + s_st * 0.110)) / 0.70 - pelvis_roll, -0.24, 0.24))
            hr_sw_unl = float(np.clip(((y_st + s_sw * 0.220) - (y_pel + s_sw * 0.110)) / 0.70 - pelvis_roll, -0.24, 0.24))
            self._apply_continuous_ds_coronal(
                ctrl, targets, u, sw, st_leg, s_sw, s_st, fz_sw, fz_st,
                y_mid, cp_y, pelvis_roll, roll_vel, hr_sw_unl, hr_st_unl,
                settle_flat=(self.mode == "BWD_CLOSE_SETTLE"),
            )
        else:
            w_ds = float(np.clip(min(fz_sw, fz_st) / 100.0, 0.0, 1.0))
            bal_sw_hr = float(targets[ctrl.act_map[f"{sw}_hip_roll_act"]])
            bal_st_hr = float(targets[ctrl.act_map[f"{st_leg}_hip_roll_act"]])
            bal_sw_ar = float(targets[ctrl.act_map[f"{sw}_ankle_roll_act"]])
            bal_st_ar = float(targets[ctrl.act_map[f"{st_leg}_ankle_roll_act"]])
            hr_ss = float(np.clip(2.4 * pelvis_roll + 0.30 * roll_vel, -0.30, 0.30))
            ar_ss = float(np.clip(-2.0 * (cp_y - y_mid) + 1.0 * pelvis_roll + 0.18 * roll_vel, -0.30, 0.30))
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
                self._y_swing_0 = y_sw
                self._x_stance_0 = x_st
                cp_behind = x_st - cp_x
                self._bwd_step_len_des = float(
                    np.clip(
                        cp_behind + float(cfg.bwd_step_len_cp_pad) + float(cfg.bwd_step_len_fx_gain) * max(0.0, -self.fx_lpf),
                        float(cfg.bwd_step_len_min),
                        float(cfg.bwd_step_len_max),
                    )
                )

        # PHASE 1B: BWD_MULTI_WEIGHT_SHIFT — Physical weight transfer onto rear stance leg before s >= 2
        elif self.mode == "BWD_MULTI_WEIGHT_SHIFT":
            ctrl._com_err_int[:] = 0.0
            ctrl._cop_trim[:] = 0.0
            t_mws = 0.045
            s_ramp = self._smooth_step(self.phase_t / t_mws)

            x_tgt = (1.0 - s_ramp) * self._shift_x_start + s_ramp * (x_st - 0.020)
            x_hip = float(data.xpos[self.pelvis_id, 0])
            x_ref = 0.40 * x_hip + 0.60 * float(com[0])
            z_drop_st = self.z_stand_drop - float(cfg.bwd_z_crouch_land)

            dx_st = float(np.clip((x_st - 0.020) - x_ref, -0.25, 0.28))
            dx_sw = float(np.clip((x_sw - 0.020) - x_ref, -0.18, 0.36))
            st_hp, st_kn, st_ap = _solve_leg_ik_2link(dx_st, z_drop_st, pelvis_pitch=0.0)
            unload_k = float(np.clip((fz_st - 180.0) / 140.0, 0.0, 1.0)) * s_ramp
            sw_hp, sw_kn, sw_ap = _solve_leg_ik_2link(dx_sw, z_drop_st - 0.032 * unload_k, pelvis_pitch=0.0)

            cp_err_x = cp_x - x_tgt
            com_err_x = float(com[0]) - x_tgt
            fx_neg = max(0.0, -self.fx_lpf)
            w_push = float(np.clip((fx_neg - 18.0) / 55.0, 0.0, 1.0))
            ap_ff = -0.040 * w_push
            ap_corr = float(np.clip(ap_ff + 1.6 * cp_err_x + 1.0 * com_err_x + 1.4 * pelvis_pitch + 0.24 * pitch_vel, -0.26, 0.32))
            hp_corr = float(np.clip(1.6 * pelvis_pitch + 0.25 * pitch_vel, -0.28, 0.26))

            u[ctrl.act_map["waist_pitch_act"]] = float(
                np.clip(float(cfg.bwd_waist_fwd_sw) - 1.2 * pelvis_pitch - 0.20 * pitch_vel, -0.32, 0.50)
            )
            u[ctrl.act_map[f"{st_leg}_hip_pitch_act"]] = float(np.clip(st_hp + hp_corr, -1.25, 0.68))
            u[ctrl.act_map[f"{st_leg}_knee_act"]] = max(0.08, st_kn)
            u[ctrl.act_map[f"{st_leg}_ankle_pitch_act"]] = float(np.clip(st_ap + ap_corr, -0.68, 0.64))

            u[ctrl.act_map[f"{sw}_hip_pitch_act"]] = float(np.clip(sw_hp + hp_corr, -1.25, 0.68))
            u[ctrl.act_map[f"{sw}_knee_act"]] = max(0.08, sw_kn)
            u[ctrl.act_map[f"{sw}_ankle_pitch_act"]] = float(np.clip(sw_ap + 0.5 * ap_corr, -0.68, 0.64))

            self._apply_multi_weight_shift_coronal(
                ctrl, data, u, sw, st_leg, s_sw, s_st, fz_sw, fz_st,
                y_sw, y_st, float(com[1]), cp_y, vy, pelvis_roll, roll_vel, s_ramp,
            )
            self._apply_grounded_yaw_damping(ctrl, data, u, sw, st_leg, fz_sw, fz_st, multi_step=True)

            # Cancel step cleanly if push stopped & CoM settled inside split support while double-grounded
            if (
                abs(self._fx_slow) < 25.0
                and abs(vx) < 0.14
                and (x_st - 0.06 < cp_x < x_sw + 0.04)
                and fz_sw > 140.0 and fz_st > 140.0
            ):
                self.swing_leg, self.stance_leg = st_leg, sw
                self.mode = "BWD_LAND_SPLIT"
                self.phase_t = 0.0
                self._bwd_land_calm_t = 0.0
                self._mws_hold_t = 0.0
            elif self._mws_transfer_complete(fz_st, fz_sw, float(com[1]), cp_y, y_st, s_sw, pelvis_roll, dt, min_t=0.040):
                self.mode = "BWD_SWING"
                self.phase_t = 0.0
                self.bwd_step_count += 1
                self._bwd_touched = False
                self._x_swing_0 = x_sw
                self._y_swing_0 = y_sw
                self._x_stance_0 = x_st
                self._mws_hold_t = 0.0
                cp_behind = x_st - cp_x
                fx_n = max(0.0, -self._fx_slow)
                self._bwd_step_len_des = float(
                    np.clip(cp_behind + 0.24 + 0.0012 * fx_n, float(cfg.bwd_step_len_min), 0.46)
                )

        # PHASE 2: BWD_SWING — Flat-sole mid-swing knee-fold arch backward catch step
        elif self.mode == "BWD_SWING":
            t_sw = float(cfg.bwd_t_sw_multi) if self.bwd_step_count >= 2 else float(cfg.bwd_t_sw)
            s_raw = min(1.0, self.phase_t / t_sw)
            s_x = math.sin(0.5 * math.pi * s_raw)
            s = self._smooth_step(s_raw)
            clr_max = float(cfg.bwd_sw_clear_multi) if self.bwd_step_count >= 2 else float(cfg.bwd_sw_clear)
            clr = clr_max * math.sin(math.pi * s_raw)

            if s_raw < 0.60:
                cp_behind = x_st - cp_x
                len_max = 0.46 if self.bwd_step_count >= 2 else float(cfg.bwd_step_len_max)
                tgt_live = float(
                    np.clip(
                        cp_behind + float(cfg.bwd_step_len_cp_pad) + float(cfg.bwd_step_len_fx_gain) * max(0.0, -self.fx_lpf),
                        float(cfg.bwd_step_len_min),
                        len_max,
                    )
                )
                self._bwd_step_len_des = 0.78 * self._bwd_step_len_des + 0.22 * tgt_live

            x_hip = float(data.xpos[self.pelvis_id, 0])
            if self.bwd_step_count >= 2:
                clr = (float(cfg.bwd_sw_clear) + 0.020) * (math.sin(math.pi * s_raw) ** 0.70)
                z_drop_st = self.z_stand_drop - float(cfg.bwd_z_crouch_land)
            else:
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

            y_pel = float(data.xpos[self.pelvis_id, 1])
            if self.bwd_step_count >= 2:
                fx_n = max(0.0, -self._fx_slow)
                x_sw_end = min(x_st - self._bwd_step_len_des, cp_x - 0.15 - 0.0008 * fx_n)
                x_sw_tgt = (1.0 - s_x) * self._x_swing_0 + s_x * x_sw_end
                y_sw_tgt = self._lipm_multi_swing_y(y_st, s_sw, cp_y, s_raw, s_x)
                y_sw_cmd = y_sw_tgt + 0.90 * (y_sw_tgt - y_sw) * (0.35 + 0.65 * s_x)
                yaw_err, _ = self._pelvis_yaw_state(data)
                cy, sy = math.cos(yaw_err), math.sin(yaw_err)
                dx_w = (x_sw_tgt - 0.020) - x_hip
                dy_w = y_sw_cmd - y_pel
                dx_sw_hip = float(np.clip(cy * dx_w + sy * dy_w, -0.45, 0.10))
                dy_sw_hip = (-sy * dx_w + cy * dy_w) - s_sw * 0.110
            else:
                x_sw_end = x_st - self._bwd_step_len_des
                x_sw_tgt = (1.0 - s_x) * self._x_swing_0 + s_x * x_sw_end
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

            if self.bwd_step_count >= 2:
                sw_hr = float(np.clip(dy_sw_hip / 0.62 - pelvis_roll, -0.54, 0.54))
                sw_ar = float(np.clip(-(sw_hr + pelvis_roll), -0.34, 0.34))
                self._apply_grounded_yaw_damping(ctrl, data, u, sw, st_leg, fz_sw, fz_st, multi_step=True, swing_only_stance=True)
            else:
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

            span_x_bwd = x_st - x_sw
            frac_rear = (x_st - float(com[0])) / max(span_x_bwd, 0.05) if span_x_bwd > 0.05 else 0.5
            if (dt <= 0.008) and (not self._diag_active) and ((self.bwd_step_count >= 2) or (frac_rear > 0.78)):
                self._apply_diag_strip_coronal(
                    ctrl, data, u, sw, st_leg, s_sw, s_st, fz_sw, fz_st,
                    x_sw, x_st, y_sw, y_st, float(com[0]), float(com[1]), cp_y, vy, pelvis_roll, roll_vel,
                    max_alpha=(0.76 if self.bwd_step_count >= 2 or (-self._fx_slow) > 103.0 else 0.72),
                )
            else:
                self._apply_bwd_ds_coronal(
                    ctrl, data, targets, u, sw, st_leg, s_sw, s_st, fz_sw, fz_st, y_sw, y_st, cp_y, y_mid, pelvis_roll, roll_vel
                )
            if dt <= 0.008:
                self._apply_grounded_yaw_damping(ctrl, data, u, sw, st_leg, fz_sw, fz_st, multi_step=(self.bwd_step_count >= 2))

            x_rear_heel = x_rear - 0.130
            fx_sneg = max(0.0, -self._fx_slow)
            step2_thresh = (x_rear_heel + 0.020) if max(0.0, -self.fx_lpf) > 25.0 else (x_rear_heel - 0.020)
            fast_bwd_step = (self.bwd_step_count >= 2 and self.phase_t >= 0.045 and fz_sw > 200.0 and cp_x < (x_rear_heel + 0.025) and vx < -0.45)
            sustained_hi_bwd = (
                self.bwd_step_count >= 1
                and self.phase_t >= 0.18
                and fz_sw > 230.0
                and fx_sneg > 104.0
                and (cp_x < x_rear + 0.08 or vx < -0.14)
            )
            std_bwd_step = (self.phase_t >= 0.16 and fz_sw > 240.0 and cp_x < step2_thresh and vx < -0.28)
            if fast_bwd_step or sustained_hi_bwd or std_bwd_step:
                self.swing_leg, self.stance_leg = st_leg, sw
                self.mode = "BWD_MULTI_WEIGHT_SHIFT"
                self.phase_t = 0.0
                self._mws_hold_t = 0.0
                self._shift_x_start = float(com[0])
                self._shift_y_start = float(com[1])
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

            x_lo, x_hi = min(x_sw, x_st) - 0.02, max(x_sw, x_st) + 0.02
            cp_inside = (x_lo <= cp_x <= x_hi) and (x_lo <= float(com[0]) <= x_hi)
            early_calm_bwd = (
                (0.0 < dt <= 0.015)
                and (not self._diag_active)
                and (not self._wide_lat_entry)
                and self.phase_t >= (self.cfg.split_early_phase_s + 0.05)
                and self._bwd_push_ended_t >= self.cfg.split_early_push_end_s
                and fz_sw > 100.0 and fz_st > 100.0
                and cp_inside
                and abs(vx) < 0.11 and abs(vy) < 0.12
                and abs(pelvis_roll) < 0.085
                and abs(roll_vel) < 0.35 and abs(pitch_vel) < 0.35
            )
            self._h83_split_calm_t = (
                (self._h83_split_calm_t + dt) if early_calm_bwd else max(0.0, self._h83_split_calm_t - 2.0 * dt)
            )
            if (
                (self.phase_t >= 0.35 and (self._bwd_land_calm_t >= 0.12 or (self.phase_t >= 2.2 and both_grounded)))
                or self._h83_split_calm_t >= self.cfg.split_early_calm_s - 1e-9
            ):
                if abs(float(com[0]) - x_st) < abs(float(com[0]) - x_sw) - 0.045:
                    self.swing_leg, self.stance_leg = self.stance_leg, self.swing_leg
                self.mode = "BWD_SHIFT_TO_REAR"
                self.phase_t = 0.0
                self._shift_x_start = float(com[0])
                self._shift_y_start = float(com[1])
                self._h83_split_calm_t = 0.0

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
            if moving_fwd:
                lead = float(cfg.bwd_close_lead_fwd)
            else:
                bwd_lead = float(cfg.bwd_close_lead)
                if cl_stride < 0.10:
                    # Small/slid split (e.g. B8 @ 1.0ms): scale lead down linearly so closing never pushes feet apart!
                    bwd_lead = bwd_lead * (cl_stride / 0.10)
                elif cl_stride > 0.24:
                    # Deep split (e.g. -360N, -160N): cap excess stop-short offset so finDX <= 25 mm
                    bwd_lead = max(0.015, bwd_lead - min(0.030, 0.28 * (cl_stride - 0.24)))
                lead = bwd_lead + 0.12 * min(cl_stride, 0.24)
            sgn_cl = 1.0 if moving_fwd else -1.0
            x_cl_tgt = (1.0 - s_cl_x) * self._close_x_back_0 + s_cl_x * (x_sw - sgn_cl * lead)
            y_cl_des = y_sw + s_st * (0.220 + 0.030 * math.sin(math.pi * s_raw))
            x_cl_cmd = x_cl_tgt + 1.10 * (x_cl_tgt - x_st) * (0.25 + 0.75 * s_cl_x)
            if self.bwd_step_count >= 2:
                yaw_err, _ = self._pelvis_yaw_state(data)
                cy, sy = math.cos(yaw_err), math.sin(yaw_err)
                dx_w = (x_cl_cmd - 0.020) - x_hip
                dy_w = y_cl_des - y_pel
                dx_cl = float(np.clip(cy * dx_w + sy * dy_w, -0.32, 0.36))
                dy_cl = (-sy * dx_w + cy * dy_w) - s_st * 0.110
                cl_hr = float(np.clip(dy_cl / 0.70 - pelvis_roll, -0.34, 0.34))
            else:
                dx_cl = float(np.clip((x_cl_cmd - 0.020) - x_hip, -0.32, 0.36))
                cl_hr = float(np.clip((y_cl_des - (y_pel + s_st * 0.110)) / 0.70 - pelvis_roll, -0.30, 0.30))
            cl_hp, cl_kn, cl_ap = _solve_leg_ik_2link(dx_cl, z_drop_anc - clr, pelvis_pitch=0.0, ankle_extra=0.0)
            cl_hp = float(np.clip(cl_hp - pelvis_pitch, -1.25, 0.68))
            cl_ap = float(np.clip(cl_ap, -0.68, 0.66))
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
