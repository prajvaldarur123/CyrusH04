"""
Direction-Agnostic Lateral Push Recovery & Bilateral Post-Handoff Settling Module.

Separates pure-physics lateral disturbance observation (LateralForceObserver) from
the validated multi-stage lateral push recovery and post-handoff settling controller
(LateralPushRecovery). All experimental recovery constants are isolated inside
LateralRecoveryConfig so CyrusBalanceController remains clean and unmodified on
quiet standing, sagittal pushes, small lateral pushes, and standup paths.
"""

from collections import deque
from dataclasses import dataclass, replace
import math
from typing import Callable, Optional, Tuple

import mujoco
import numpy as np

try:
    from controller.sagittal_recovery import _hlm7_slew_lpf
except ModuleNotFoundError:
    from cyrus.controller.sagittal_recovery import _hlm7_slew_lpf


@dataclass(frozen=True)
class LateralRecoveryConfig:
    """Frozen parameters for autonomous observation, lateral stepping, and post-HO settling."""

    # --- Pure-Physics Lateral Force Observer (zero oracle access in production) ---
    obs_lpf_tau_s: float = 0.012            # 1st-order LPF on Newton-2nd-law fy_ext_est
    start_force_thresh_N: float = 75.0      # Autonomous start threshold (above <=60 N ankle/hip regime)
    detect_persist_s: float = 0.012         # Continuous persistence above start threshold (6 ticks @ 500 Hz)
    detect_vy_confirm_mps: float = 0.020    # CoM lateral velocity confirmation in push direction
    lat_dominance_ratio: float = 1.50       # Require |fy_ext| >= ratio * |fx_ext| (protects sagittal)
    onset_backtrack_force_N: float = 25.0   # Raw force threshold for onset backtracking
    onset_ring_horizon_s: float = 0.120     # Ring buffer length for onset-time estimation
    max_onset_comp_s: float = 0.080         # Maximum detection-delay compensation clamp
    end_force_thresh_N: float = 15.0        # Push-termination observer magnitude threshold
    end_persist_s: float = 0.024            # Push-termination persistence (12 ticks @ 500 Hz)
    max_ctrl_dt_s: float = 0.005            # Gate autonomous lateral multi-step to >=200 Hz control loops

    # --- Step 1 & Step 2 Sequence Timing (frozen M30 + M37 BASE_SEQ_PARAMS) ---
    t_trig_s: float = 0.400                 # PRE_BRACE -> TRANSFER_1 relative to estimated push onset
    T_trans_s: float = 0.020                # TRANSFER_1 duration
    T_sw1_s: float = 0.190                  # SWING_1 duration
    t_trail_start_s: float = 0.740          # M30_BASE -> TRAIL_PLACE relative to estimated push onset
    T_trail_sw_s: float = 0.090             # TRAIL_PLACE swing duration
    trail_hr_place_mag: float = 0.02        # Trailing hip-roll target at TRAIL_PLACE (signed -s*0.02)
    trail_k_td: float = 0.42                # Trailing knee target at TRAIL_PLACE touchdown
    t_xfer_min_s: float = 0.040             # Minimum TRANSFER_2 duration
    fz_trail_req_N: float = 240.0           # Required trailing-foot load to lift Step-2 leg
    T_step2_sw_s: float = 0.140             # SWING_2 duration
    out_k_step2_pk: float = 1.60            # Step-2 swing peak knee flexion
    out_k_step2_td: float = 0.22            # Step-2 swing touchdown knee flexion
    out_hr_step2_sw_mag: float = 0.59       # Max Step-2 outward hip-roll abduction magnitude
    trail_hr_sup_mag: float = 0.10          # Trailing support hip-roll magnitude (signed -s*0.10)
    trail_k_sup: float = 0.38               # Trailing support knee target

    # --- Adaptive Step-2 Reach (frozen R2Reach Approach 2) ---
    adapt_vy_lo: float = -0.015
    adapt_vy_hi: float = 0.105
    adapt_u_lo_mag: float = 0.490
    adapt_u_hi_mag: float = 0.590
    adapt_ramp_frac: float = 0.0

    # --- Post-Step-2 Contact Latch (frozen R2Reach-E) ---
    latch_delay_s: float = 0.050
    fz_contact_N: float = 40.0
    stance_latch_loss_timeout_s: float = 0.020

    # --- Trailing-Leg pkDrop Protection (frozen M56-B4d) ---
    pkdrop_param: float = 0.05
    pkdrop_air_delay_s: float = 0.080
    pkdrop_air_fz_N: float = 10.0
    pkdrop_air_persist_s: float = 0.020     # 10 ticks @ 500 Hz
    pkdrop_land_fz_N: float = 40.0
    pkdrop_ramp_in_s: float = 0.030
    pkdrop_rel_T_s: float = 0.150

    # --- Adaptive Braking & Handoff Readiness Gate (frozen M37 / M48 / M56-B4e) ---
    vy_full_mps: float = 0.09
    vy_zero_mps: float = 0.00
    kv_in_hr: float = 0.70
    kr_neut: float = 0.0
    krd_neut: float = 0.0
    u_neut_val: float = 0.0
    y_tgt_lpf_tau_s: float = 0.10
    vy_abs_thresh_mps: float = 0.05
    roll_vel_abs_thresh_dps: float = 2.0
    ds_hold_s: float = 0.050
    blend_T_s: float = 0.60

    # --- Post-Handoff Standing Protections (frozen M46 / M47 / M48 / M50 / M54) ---
    eq_knees_ds_s: float = 0.050
    eq_knees_T_s: float = 0.75
    ap_eq_comp_gain: float = 0.50
    kp_cop_y_scale: float = 1.00
    kp_hip_cop_y_scale: float = 0.75
    swing_debounce_s: float = 0.010         # 5 ticks @ 500 Hz
    cop_resume_s: float = 0.016             # 8 ticks @ 500 Hz
    cop_filt_tau_s: float = 0.016

    # --- Stage 2a: G1 SYM100_POST + G3 Stepping-Ankle 3D FK Ramp ---
    g1_g3_ramp_T_s: float = 1.50

    # --- Stage 2b: G2_R1_PARA Pelvis-Roll Integral Trim ---
    g2_ki: float = 1.6
    g2_tau_leak_s: float = 20.0
    g2_u_max_rad: float = 0.08
    g2_settle_s: float = 0.150
    g2_fz_min_N: float = 100.0
    g2_rvel_max_rps: float = 0.12
    g2_vy_max_mps: float = 0.04
    g2_roll_max_rad: float = 0.09

    # --- Stage 3 & 4: G3-L4 Roll-Gated Trailing-Ankle Flattening + LPF ---
    g3l_enter_hold_s: float = 0.100
    g3l_enter_roll_deg: float = 1.0
    g3l_enter_rvel_rps: float = 0.08
    g3l_enter_vy_mps: float = 0.020
    g3l_enter_fz_N: float = 100.0
    g3l_pre_roll_deg: float = 1.5
    g3l_pre_rvel_rps: float = 0.16
    g3l_pre_vy_mps: float = 0.040
    g3l_seat_outz_mm: float = 1.5
    g3l_seat_trq_Nm: float = 5.0
    g3l_base_rate_dps: float = 8.0
    g3l_seat_rate_dps: float = 10.0
    g3l_emg_fz_N: float = 60.0
    g3l_emg_roll_deg: float = 2.5
    g3l_emg_persist_s: float = 0.020
    g3l_emg_backoff_deg: float = 2.0
    g3l_lpf_tau_s: float = 0.050
    g3l_lpf_activate_outz_mm: float = 2.0
    g3l_lpf_blend_out_s: float = 0.300

    # --- G3-P2-B Lifecycle, Calm Retirement, Yield & Preemption (Rev 2.1) ---
    retire_hold_s: float = 0.500            # Settled DS hold after Stage-4+LPF DONE before RELEASE_CLEANUP
    retire_roll_deg: float = 0.50
    retire_rvel_rps: float = 0.05
    retire_vy_mps: float = 0.010
    retire_fz_min_N: float = 150.0
    retire_fy_max_N: float = 15.0
    release_ramp_T_s: float = 0.300         # Cosine ramp for kp_hip_cop_y_scale: 0.75 -> 1.00
    yield_slew_rate_dps: float = 30.0       # Grounded-leg nominal relaxation rate limit on emergency yield
    same_side_mos_min_m: float = 0.060      # Directional MoS_dir >= +60 mm for passive wide-stance absorption
    same_side_dmos_min_mps: float = -0.300  # Directional d(MoS_dir)/dt >= -300 mm/s (LPF)
    same_side_mos_lpf_tau_s: float = 0.020
    same_side_roll_max_deg: float = 4.0
    same_side_fz_out_min_N: float = 100.0
    same_side_fz_trail_min_N: float = 40.0
    preempt_blend_refrac_s: float = 0.150   # Post-HO refractory before same-side preemption in HANDOFF_BLEND
    preempt_opp_rec_persist_s: float = 0.024  # Reversal confirmation persistence during RECOVERY
    preempt_slew_T_s: float = 0.020         # Smooth command slew when aborting HANDOFF_BLEND -> RECOVERY
    stage2_defer_quiet_s: float = 0.100     # Sustained |fy_lpf| < 15 N required for deferred Stage-2a snapshot
    stage2_defer_timeout_s: float = 1.500   # Max wait before forced Stage-2a snapshot / stability check

    # --- G3-P2-D4/D5b Priority-2: Opposite-Side Wide-Stance Initialization & Post-Push Settling ---
    wide_launch_dy_thresh_m: float = 0.34   # Physical stance width threshold classifying wide-stance launch
    wide_sw1_hp_offset_deg: float = -7.5    # Fix A (D5b): smooth SWING_1 forward hip-pitch placement (wide launch only)
    wide_sw1_hp_ramp_s: float = 0.47        # Fix A: normalized SWING_1 phase (s_p) for cosine ramp-in
    wide_g3l_enter_roll_deg: float = 1.75   # D5b: G3-L4 entry roll threshold on wide-stance launch only (narrow=1.0 deg)
    wide_g3l_pre_roll_deg: float = 2.20     # D5b: G3-L4 pre-seating pause ceiling on wide launch only (< emg 2.5 deg)
    land2_post_push_dy_guard_m: float = 0.54  # Fix B2: post-push LAND_2 stance-width splits guard threshold
    land2_post_push_dy_span_m: float = 0.06   # Fix B2: smooth abduction clamp span above dy_guard
    land2_post_push_out_hr_cap: float = 0.14  # Fix B2: max outward hip-roll magnitude at full guard engagement
    land2_post_push_tr_hr_cap: float = 0.18   # Fix B2: max trailing hip-roll magnitude at full guard engagement

    # --- G3-P2-E2: 30-deg Oblique Diagonal Foot Placement (P5_mild, PRE-latched, >32 N deadband) ---
    oblique_fx_pre_t_lo_s: float = 0.06       # Grounded PRE averaging window start (s)
    oblique_fx_pre_t_hi_s: float = 0.35       # Grounded PRE averaging window end (s, before SWING_1 liftoff)
    oblique_fx_deadband_N: float = 32.0       # Deadband (0 ticks on 0 deg <=0.11 N & 15 deg ~27.3 N; active on 30 deg ~52.6 N)
    oblique_sw1_k_fwd: float = 0.0055         # SWING_1 forward (+X) hip-pitch placement gain (rad/N)
    oblique_sw1_k_bwd: float = 0.0040         # SWING_1 backward (-X) hip-pitch placement gain (rad/N)
    oblique_tr_k_fwd: float = 0.0030          # TRAIL_PLACE forward (+X) hip-pitch placement gain (rad/N)
    oblique_tr_k_bwd: float = 0.0050          # TRAIL_PLACE backward (-X) hip-pitch placement gain (rad/N)
    oblique_tr_kvx_bwd: float = 0.30          # TRAIL_PLACE backward (-X) sagittal velocity gain (rad/(m/s))
    oblique_sw2_k_fwd: float = 0.0045         # SWING_2 forward (+X) hip-pitch placement gain (rad/N)
    oblique_sw2_k_bwd: float = 0.0075         # SWING_2 backward (-X) hip-pitch placement gain (rad/N)
    oblique_sw2_kvx_fwd: float = 0.45         # SWING_2 forward (+X) sagittal velocity gain (rad/(m/s))
    oblique_sw2_kvx_bwd: float = 0.70         # SWING_2 backward (-X) sagittal velocity gain (rad/(m/s))

    # --- G3-P2-E3 (E3D_LOCK) + G3-P3-D2 (35-deg Seam): Heavy-Oblique Dual-Gate Observer, Forward Braking, Step-3 & Step-4 ---
    ob_trig_fy_min_N: float = 60.0            # Dual-gate branch 2 minimum lateral force (N, G3-P3-D2 35-deg seam)
    ob_trig_fxy_min_N: float = 95.0           # Dual-gate branch 2 minimum horizontal force norm (N)
    ob_trig_dom_ratio: float = 0.70           # Dual-gate branch 2 lateral dominance ratio (|Fy| >= 0.70|Fx|, 35-deg seam)
    heavy_oblique_fx_gate_N: float = 55.0     # Heavy-oblique activation deadband (>55 N; 0 ticks on 0/15/30 deg)
    heavy_fwd_ramp_N: float = 16.0            # Forward LAND_2 bilateral braking blend span (55 -> 71 N)
    heavy_bwd_trail_k_sup: float = 0.55       # Problem-A TRANSFER_2/SWING_2 trailing support knee target (rad)
    heavy_bwd_k_sup_ramp_s: float = 0.25      # Problem-A LAND_2 cosine ramp duration back to trail_k_sup (s)
    heavy_g2_u_max_rad: float = 0.12          # Heavy-oblique POST_HO_SETTLE G2 limit (forward & non-Step-3)
    heavy_s3_g2_u_max_rad: float = 0.16       # Heavy-oblique POST_HO_SETTLE G2 limit strictly when _e3_s3_done
    heavy_g3l_enter_roll_deg: float = 1.75    # Heavy-oblique POST_HO_SETTLE G3-L4 entry roll threshold (deg)
    heavy_g3l_pre_roll_deg: float = 2.20      # Heavy-oblique POST_HO_SETTLE G3-L4 pre-seating ceiling (deg)
    e3_s3_t_seq_min_s: float = 0.35           # Backward Step-3 minimum LAND_2 elapsed time (s)
    e3_s3_fz_out_min_N: float = 150.0         # Backward Step-3 minimum outward support foot load (N)
    e3_s3_cp_rear_th_m: float = 0.055         # Backward Step-3 minimum CP deficit behind rear foot (m)
    e3_s3_vx_max_mps: float = -0.10           # Backward Step-3 maximum CoM sagittal velocity (m/s)
    e3_s3_vy_max_mps: float = 0.25            # Backward Step-3 maximum |CoM lateral velocity| (m/s)
    e3_s3_T_sw_s: float = 0.26                # Backward Step-3 swing duration (s)
    e3_s3_k_pk_med: float = 1.45              # Backward Step-3 peak knee flexion (medium step, w_long=0)
    e3_s3_k_pk_long: float = 1.48             # Backward Step-3 peak knee flexion (long step, w_long=1)
    e3_s3_k_td: float = 0.38                  # Backward Step-3 touchdown knee flexion (rad)
    e3_s3_kz_clr: float = 25.0                # Backward Step-3 closed-loop foot-clearance knee gain (rad/m)
    e3_s3_kz_max: float = 0.45                # Backward Step-3 closed-loop foot-clearance knee cap (rad)
    e3_s3_kz_ref_m: float = 0.054             # Backward Step-3 closed-loop foot-clearance target Z (m)
    e3_s3_blend_s: float = 0.18               # Post-Step-3 cosine exit blend into LAND_2 (s)
    e3_post_s3_sust_cap_rad: float = 0.50     # Post-Step-3 _out_sustained_loss outward hip-roll cap (medium step)
    e3_s4_s3_short_min_m: float = 0.04        # Physics gate: arm Step-4 only if tx3 - cp3 > 0.04 m
    e3_s4_post_min_s: float = 0.18            # Minimum elapsed time after Step-3 exit before Step-4 (s)
    e3_s4_fz_tr_min_N: float = 150.0          # Step-4 minimum trailing support foot load (N)
    e3_s4_cp_th_m: float = 0.10               # Step-4 minimum CP deficit behind rear foot (m)
    e3_s4_vx_max_mps: float = -0.32           # Step-4 maximum CoM sagittal velocity (m/s)
    e3_s4_T_sw_s: float = 0.22                # Step-4 swing duration (s)
    e3_s4_k_pk: float = 1.15                  # Step-4 peak knee flexion (rad)
    e3_s4_k_td: float = 0.35                  # Step-4 touchdown knee flexion (rad)
    e3_s4_margin_m: float = 0.04              # Step-4 capture-point placement margin (m)
    e3_s4_dx_cap_m: float = 0.26              # Step-4 longitudinal stagger cap behind trailing foot (m)
    e3_s4_ohr_fixed_rad: float = 0.52         # Sagittal-only Step-4 outward hip-roll hold magnitude (rad)
    e3_s4_blend_s: float = 0.18               # Post-Step-4 cosine exit blend into LAND_2 (s)
    e3_s4_ho_post_min_s: float = 0.16         # Post-Step-4 minimum post-exit settle before handoff (s)
    e3_s4_ho_vx_max_mps: float = 0.10         # Post-Step-4 maximum |com_vx| permitted for handoff (m/s)
    # G3-P2-A1b: Short-duration narrow-launch early calm exit, Step-2 skip & G2 headroom
    a1_pre_abort_fz_min_N: float = 30.0       # Minimum per-foot vertical load for PRE early calm exit (N)
    a1_pre_abort_vy_max_mps: float = 0.15     # Maximum |com_vy| for PRE early calm exit (m/s)
    a1_pre_abort_mos_min_m: float = 0.030     # Minimum 2D MoS inside support hull for PRE early calm exit (m)
    a1_pre_abort_blend_s: float = 0.300       # Cosine blend duration back to balance on PRE early calm exit (s)
    a1_skip_sw2_inward_vy_min_mps: float = -0.05  # Minimum inward (-s*com_vy) velocity to skip Step-2 after TRAIL_PLACE (m/s)
    a1_short_g2_u_max_rad: float = 0.12       # G2 roll-trim cap for qualifying narrow-launch short-push recovery (rad)
    # G3-P2-A2c: High-force (>122.5 N) narrow-launch early shifted two-step cadence
    a2_hf_fy_t_lo_s: float = 0.06             # Grounded PRE lateral force averaging window start (s)
    a2_hf_fy_t_hi_s: float = 0.15             # Grounded PRE lateral force averaging window end (s)
    a2_hf_fy_thresh_N: float = 122.5          # High-force threshold on avg(s*fy_lpf) (inactive on <=122 N)
    a2_hf_t_shift_s: float = 0.250            # Advance t_trig (0.40->0.15s) & t_trail_start (0.74->0.49s) when active
    # Stage 5 HLM-8 (CF-H8-1): Short-duration impulsive impact observer fusion
    imp_obs_window_s: float = 0.038           # 38 ms sliding impulse boxcar horizon (s)
    imp_obs_f_2nd_N: float = 820.0            # 2nd-highest sample force threshold rejecting 1-tick & <=380N slow pushes (N)
    imp_obs_j_min_Ns: float = 13.5            # Minimum 38 ms linear impulse norm for fast trigger (N*s)
    imp_obs_t_trig_s: float = 0.120           # Earlier impulsive PRE escalation trigger relative to onset (s)


def _rhp_smooth_td(s: float) -> float:
    """Frozen M11-SmoothTD reference hip pitch trajectory for Step-1 swing."""
    if s < 0.30:
        return -0.30 - 0.45 * (0.5 * (1.0 - math.cos(math.pi * (s / 0.30))))
    if s < 0.45:
        return -0.75
    a = 0.5 * (1.0 - math.cos(math.pi * ((s - 0.45) / 0.55)))
    return -0.75 + 0.69 * (a ** 3)


def _edge_distances(poly: np.ndarray, pt: np.ndarray):
    """Signed inward distances from 2D point pt to each edge of CCW polygon poly."""
    n = len(poly)
    dists = []
    for i in range(n):
        a = poly[i]
        b = poly[(i + 1) % n]
        e = b - a
        elen = float(np.linalg.norm(e))
        if elen < 1e-12:
            continue
        inward = np.array([-e[1], e[0]], dtype=np.float64) / elen
        dists.append(float(np.dot(pt - a, inward)))
    return dists


class LateralForceObserver:
    """
    Pure-physics external horizontal force observer using Newton's 2nd law:
      F_ext_xy = m * a_com_xy - F_ground_xy
    Zero oracle access to MuJoCo xfrc_applied or external push timestamps.
    """

    def __init__(self, total_mass: float, cfg: LateralRecoveryConfig):
        self.total_mass = float(total_mass)
        self.cfg = cfg
        self.reset()

    def reset(self):
        self.prev_com_vel: Optional[np.ndarray] = None
        self.fx_raw: float = 0.0
        self.fy_raw: float = 0.0
        self.fx_lpf: float = 0.0
        self.fy_lpf: float = 0.0
        self._detect_dir: int = 0
        self._detect_streak_s: float = 0.0
        self._end_streak_s: float = 0.0
        self._history: deque = deque()
        self._h8_ring: deque = deque()
        self.jx_36: float = 0.0
        self.jy_36: float = 0.0
        self.j_norm_36: float = 0.0
        self.f_2nd_36: float = 0.0
        self.imp_confirmed: bool = False
        self._h8_yaw: float = 0.0

    def update(
        self,
        sim_t: float,
        dt: float,
        com_vel: np.ndarray,
        fx_ground: float,
        fy_ground: float,
    ) -> Tuple[float, float]:
        """Updates raw and filtered external horizontal force estimates."""
        if self.prev_com_vel is not None and dt > 1e-5:
            ax = float(com_vel[0] - self.prev_com_vel[0]) / dt
            ay = float(com_vel[1] - self.prev_com_vel[1]) / dt
            self.fx_raw = self.total_mass * ax - float(fx_ground)
            self.fy_raw = self.total_mass * ay - float(fy_ground)
            alpha = 1.0 - math.exp(-dt / max(1e-4, self.cfg.obs_lpf_tau_s))
            self.fx_lpf = (1.0 - alpha) * self.fx_lpf + alpha * self.fx_raw
            self.fy_lpf = (1.0 - alpha) * self.fy_lpf + alpha * self.fy_raw
        else:
            self.fx_raw = 0.0
            self.fy_raw = 0.0
        self.prev_com_vel = np.array(com_vel[:2], dtype=np.float64)

        self._history.append((float(sim_t), self.fy_raw, self.fy_lpf))
        horizon = self.cfg.onset_ring_horizon_s
        while len(self._history) > 2 and (sim_t - self._history[0][0]) > horizon:
            self._history.popleft()

        if abs(self.fy_lpf) <= self.cfg.end_force_thresh_N:
            self._end_streak_s += max(0.0, dt)
        else:
            self._end_streak_s = 0.0

        if 0.0 < dt <= self.cfg.max_ctrl_dt_s:
            fn = math.hypot(self.fx_raw, self.fy_raw)
            self._h8_ring.append((float(sim_t), self.fx_raw * dt, self.fy_raw * dt, fn))
            while len(self._h8_ring) > 1 and (sim_t - self._h8_ring[0][0]) > self.cfg.imp_obs_window_s:
                self._h8_ring.popleft()
            self.jx_36 = sum(x[1] for x in self._h8_ring)
            self.jy_36 = sum(x[2] for x in self._h8_ring)
            self.j_norm_36 = math.hypot(self.jx_36, self.jy_36)
            fs_desc = sorted((x[3] for x in self._h8_ring), reverse=True)
            self.f_2nd_36 = fs_desc[1] if len(fs_desc) >= 2 else 0.0
            self.imp_confirmed = bool(
                self.f_2nd_36 >= self.cfg.imp_obs_f_2nd_N
                and self.j_norm_36 >= self.cfg.imp_obs_j_min_Ns
            )

        return self.fx_lpf, self.fy_lpf

    def check_start_trigger(
        self,
        sim_t: float,
        dt: float,
        com_vel_y: float,
        support_valid: bool,
    ) -> Tuple[bool, int, float]:
        """
        Returns (triggered, step_dir, estimated_onset_t).
        step_dir = -1 for -Y push (right steps out), +1 for +Y push (left steps out).
        """
        if not support_valid or dt <= 0.0 or dt > self.cfg.max_ctrl_dt_s:
            self._detect_dir = 0
            self._detect_streak_s = 0.0
            return False, 0, sim_t

        fy_mag = abs(self.fy_lpf)
        fx_mag = abs(self.fx_lpf)
        fxy_mag = math.hypot(fx_mag, fy_mag)
        cand_dir = 1 if self.fy_lpf > 0.0 else (-1 if self.fy_lpf < 0.0 else 0)

        base_ok = (fy_mag >= self.cfg.start_force_thresh_N) and (fy_mag >= self.cfg.lat_dominance_ratio * fx_mag)
        ob_ok = (
            (fy_mag >= self.cfg.ob_trig_fy_min_N)
            and (fxy_mag >= self.cfg.ob_trig_fxy_min_N)
            and (fy_mag >= self.cfg.ob_trig_dom_ratio * fx_mag)
        )
        vel_confirmed = (cand_dir * com_vel_y) >= self.cfg.detect_vy_confirm_mps

        if cand_dir != 0 and (base_ok or ob_ok) and vel_confirmed:
            if cand_dir == self._detect_dir:
                self._detect_streak_s += dt
            else:
                self._detect_dir = cand_dir
                self._detect_streak_s = dt
        else:
            self._detect_dir = 0
            self._detect_streak_s = 0.0

        if self._detect_streak_s >= self.cfg.detect_persist_s - 1e-9:
            # When twisted > 8 deg after prior step, protect body-frame +X dominant hits from world LAT steal
            if abs(self._h8_yaw) > 0.14:
                cy, sy = math.cos(self._h8_yaw), math.sin(self._h8_yaw)
                fx_b = cy * self.fx_lpf + sy * self.fy_lpf
                fy_b = -sy * self.fx_lpf + cy * self.fy_lpf
                if fx_b > 0.0 and fx_b >= 0.85 * abs(fy_b):
                    return False, 0, sim_t
            t_onset_est = self._estimate_onset_time(sim_t, cand_dir)
            self._detect_streak_s = 0.0
            return True, cand_dir, t_onset_est

        if self.imp_confirmed:
            cy, sy = math.cos(self._h8_yaw), math.sin(self._h8_yaw)
            jx_b = cy * self.jx_36 + sy * self.jy_36
            jy_b = -sy * self.jx_36 + cy * self.jy_36
            if abs(jy_b) >= 1.25 * max(abs(jx_b), 0.1):
                cand_imp = 1 if self.jy_36 > 0.0 else -1
                if (cand_imp * com_vel_y) >= 0.05:
                    return True, cand_imp, max(0.0, sim_t - 0.025)

        return False, 0, sim_t

    def _estimate_onset_time(self, sim_t: float, step_dir: int) -> float:
        """Backtracks through the force ring buffer to estimate actual physical push onset."""
        hist = list(self._history)
        if not hist:
            return sim_t

        # Walk backward from detection tick to find the earliest continuous tick
        # where raw/filtered force in the push direction crossed the onset threshold.
        t_est = sim_t
        raw_th = self.cfg.onset_backtrack_force_N
        lpf_th = 0.5 * raw_th
        for idx in range(len(hist) - 1, -1, -1):
            t_i, fy_raw_i, fy_lpf_i = hist[idx]
            if (step_dir * fy_raw_i) >= raw_th or (step_dir * fy_lpf_i) >= lpf_th:
                t_est = t_i
            else:
                break

        # Clamp detection-delay compensation within physically valid bounds
        delay = float(np.clip(sim_t - t_est, 0.0, self.cfg.max_onset_comp_s))
        return float(sim_t - delay)

    @property
    def push_ended(self) -> bool:
        return self._end_streak_s >= self.cfg.end_persist_s - 1e-9


class LateralPushRecovery:
    """
    Direction-agnostic lateral push recovery & bilateral post-handoff settling engine.

    States:
      - INACTIVE       : No-op; CyrusBalanceController runs completely unmodified.
      - RECOVERY       : PRE_BRACE -> TRANSFER_1 -> SWING_1 -> LAND_DS
                         (M30_BASE -> TRAIL_PLACE -> TRANSFER_2 -> SWING_2 -> LAND_2).
      - HANDOFF_BLEND  : 0.60 s cosine blend from recovery commands into standing balance.
      - POST_HO_SETTLE : M46 knee equalization + M47/M48/M50/M54 protections +
                         Stage 2a (G1+G3) + Stage 2b (G2_R1_PARA) +
                         Stage 3/4 (G3-L4 trailing-ankle flattening & LPF).
    """

    _LEG_SUFFIXES = ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle_pitch", "ankle_roll")
    _LEG_ACT_NAMES = (
        "right_hip_yaw_act", "right_hip_roll_act", "right_hip_pitch_act",
        "right_knee_act", "right_ankle_pitch_act", "right_ankle_roll_act",
        "left_hip_yaw_act", "left_hip_roll_act", "left_hip_pitch_act",
        "left_knee_act", "left_ankle_pitch_act", "left_ankle_roll_act",
    )
    _HLM7_ARM_ACT_NAMES = (
        "right_shoulder_pitch_act",
        "right_shoulder_roll_act",
        "right_elbow_act",
        "left_shoulder_pitch_act",
        "left_shoulder_roll_act",
        "left_elbow_act",
    )

    def __init__(self, model: mujoco.MjModel, act_map: dict, cfg: Optional[LateralRecoveryConfig] = None):
        self.model = model
        self.act_map = dict(act_map)
        self.cfg = cfg or LateralRecoveryConfig()

        self.gravity = float(max(1e-3, -model.opt.gravity[2]))
        self.total_mass = float(mujoco.mj_getTotalmass(model))
        self.pelvis_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self.r_shin_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_shin")
        self.l_shin_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_shin")
        self.r_sole_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "right_sole")
        self.l_sole_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "left_sole")
        self.rf_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "right_foot_geom")
        self.lf_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "left_foot_geom")
        self.floor_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        self.rf_bid = int(model.geom_bodyid[self.rf_gid]) if self.rf_gid >= 0 else -1
        self.lf_bid = int(model.geom_bodyid[self.lf_gid]) if self.lf_gid >= 0 else -1
        self._foot_half_sizes = tuple(float(v) for v in model.geom_size[self.rf_gid]) if self.rf_gid >= 0 else (0.145, 0.056, 0.015)

        # Joint & actuator indices for both sides
        self._jids = {
            side: [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{side}_{s}") for s in self._LEG_SUFFIXES]
            for side in ("right", "left")
        }
        self._qadrs = {side: [int(model.jnt_qposadr[j]) for j in self._jids[side]] for side in ("right", "left")}
        self._dofadrs = {side: [int(model.jnt_dofadr[j]) for j in self._jids[side]] for side in ("right", "left")}
        self._act_ids = {
            side: [int(self.act_map[f"{side}_{s}_act"]) for s in self._LEG_SUFFIXES]
            for side in ("right", "left")
        }
        self._leg_act_ids = [int(self.act_map[nm]) for nm in self._LEG_ACT_NAMES]
        self._leg_q_adrs = [int(model.jnt_qposadr[model.actuator_trnid[ai, 0]]) for ai in self._leg_act_ids]

        self._lhr_jid = self._jids["left"][1]
        self._rhr_jid = self._jids["right"][1]
        self._lar_jid = self._jids["left"][5]
        self._rar_jid = self._jids["right"][5]
        self._wr_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "waist_roll")
        self._wr_qadr = int(model.jnt_qposadr[self._wr_jid]) if self._wr_jid >= 0 else -1
        self._wr_dofadr = int(model.jnt_dofadr[self._wr_jid]) if self._wr_jid >= 0 else -1
        self._w_hip = abs(
            float(model.body_pos[model.jnt_bodyid[self._lhr_jid]][1] - model.body_pos[model.jnt_bodyid[self._rhr_jid]][1])
        )

        # Private scratch MjData for pure 3D FK flat-foot ankle calculation (never mutates live data)
        self._d_fk = mujoco.MjData(model)
        self._cf_buf = np.zeros(6, dtype=np.float64)

        self.observer = LateralForceObserver(self.total_mass, self.cfg)
        self._h7l_buf: Optional[np.ndarray] = None
        self._h7l_active: list = []
        self.reset()

    def reset(self):
        """Resets recovery state machine, observer, and all post-handoff settling states."""
        self.observer.reset()
        self.mode: str = "INACTIVE"         # "INACTIVE", "RECOVERY", "HANDOFF_BLEND", "POST_HO_SETTLE", "RELEASE_CLEANUP"
        self.stance_state: str = "NARROW"   # Explicit operating condition: "NARROW" (~0.22 m) or "WIDE" (~0.49 m)
        self.step_dir: int = 0              # -1 (-Y push, right steps) or +1 (+Y push, left steps)
        self.out_side: str = "right"
        self.trail_side: str = "left"

        # Immutable pre-recovery baseline nominal pose (captured once on first exit from INACTIVE(narrow))
        self._base_nominal_pose: Optional[dict] = None
        self._last_u_cmd: Optional[np.ndarray] = None

        # Calm retirement, yield relaxation, preemption & deferred Stage-2a state (G3-P2-B Rev 2.1)
        self._retire_streak_s: float = 0.0
        self._release_elapsed_s: float = 0.0
        self._release_kp_scale: float = 1.0
        self._yield_relax_active: bool = False
        self._mos_dir_prev: Optional[float] = None
        self._mos_dir_prev_dir: int = 0
        self._dmos_dir_filt: float = 0.0
        self._preempt_opp_streak_s: float = 0.0
        self._preempt_same_streak_s: float = 0.0
        self._pending_preempt: Optional[Tuple[int, float]] = None
        self._preempt_slew_u0: Optional[np.ndarray] = None
        self._preempt_slew_elapsed: float = 0.0
        self._stage2_defer_active: bool = False
        self._stage2_defer_s: float = 0.0
        self._stage2_quiet_s: float = 0.0
        self._retire_count: int = 0
        self._yield_count: int = 0
        self._preempt_count: int = 0

        # Test-harness-only parity overrides (always None in production autonomous mode)
        self._parity_active: bool = False
        self._parity_t_push_end: Optional[float] = None
        self._parity_fy_fn: Optional[Callable[[float], float]] = None

        # Recovery sequence state
        self._launched_from_wide: bool = False
        self._fx_pre_sum: float = 0.0
        self._fx_pre_cnt: int = 0
        self._fx_pre_N: float = 0.0
        self._fx_pre_latched: bool = False
        self._oblique_active_ticks: int = 0
        self._reset_e3_state()
        self._t_onset: float = 0.0
        self._t_detect: float = 0.0
        self._phase: str = "PRE"
        self._t_ph: float = 0.0
        self._seq: str = "M30_BASE"
        self._t_seq: float = 0.0
        self._trail_k_t0: float = 0.35
        self._out_k_t0: float = 0.35
        self._out_k_land_ref: float = 1.23
        self._int_y: float = 0.0
        self._y_tgt_filt: Optional[float] = None
        self._q_trail_t0 = np.zeros(6, dtype=np.float64)
        self._q_out_t0 = np.zeros(6, dtype=np.float64)
        self._trail_k_x0: float = 0.45
        self._trail_hr_x0: float = 0.0

        # Step-2 adaptive reach & contact latch
        self._t_step2_lift: Optional[float] = None
        self._t_step2_contact: Optional[float] = None
        self._step2_q_hr0: float = 0.0
        self._step2_vy_lift: float = 0.0
        self._step2_alpha: float = 0.0
        self._step2_u_tgt: float = 0.0
        self._out_low_fz_s: float = 0.0
        self._out_sustained_loss: bool = False

        # Trailing-leg pkDrop protection
        self._pk_air_s: float = 0.0
        self._pk_trail_air: bool = False
        self._pk_t_air0: float = 0.0
        self._pk_trail_landed: bool = False
        self._pk_t_land: float = 0.0
        self._pk_peak_mag: float = -1e9

        # Handoff gate & blend
        self._ready_streak_s: float = 0.0
        self._ready_qleg_win: list = []
        self._t_ho: Optional[float] = None
        self._u_out_hr_ho: Optional[float] = None
        self._post_blend_ds_s: float = 0.0

        # Post-HO M46/M47/M48/M54 state
        self._contact_loss_s = {"right": 0.0, "left": 0.0}
        self._unload_confirm_s = {"right": 0.0, "left": 0.0}
        self._single_sup_s: float = 0.0
        self._held_lat_cop: Optional[np.ndarray] = None
        self._cop_hold_active: bool = False
        self._cop_resume_s_elapsed: float = -1.0
        self._cop_cont_mode: str = "NORMAL"
        self._knee_eq_t0: Optional[float] = None
        self._knee_eq_rk0: float = 0.0
        self._knee_eq_lk0: float = 0.0
        self._knee_eq_tgt: float = 0.0
        self._knee_eq_done: bool = False
        self._ap_eq_k0: Optional[Tuple[float, float]] = None

        # Post-HO G1/G3 + G2_R1_PARA + G3-L4 state
        self._stage2_init: bool = False
        self._g3_ramp_t0: float = 0.0
        self._g3_lhr0: float = 0.0
        self._g3_rhr0: float = 0.0
        self._g3_lar0: float = 0.0
        self._g3_rar0: float = 0.0
        self._g3_lhr_tgt: float = 0.0
        self._g3_rhr_tgt: float = 0.0
        self._g3_lar_tgt: float = 0.0
        self._g3_rar_tgt: float = 0.0
        self._g2_u: float = 0.0
        self._g2_settle_s: float = 0.0

        self._g3l_cur_ar: float = 0.0
        self._g3l_gate_s: float = 0.0
        self._g3l_engaged: bool = False
        self._g3l_seating: bool = False
        self._g3l_done: bool = False
        self._g3l_emg_l_s: float = 0.0
        self._g3l_emg_r_s: float = 0.0
        self._g3l_emg_roll_s: float = 0.0
        self._g3l_pre_pauses: int = 0
        self._g3l_emg_aborts: int = 0
        self._g3l_start_t: Optional[float] = None
        self._g3l_done_t: Optional[float] = None

        self._lpf_state: str = "OFF"
        self._lpf_delta_filt: float = 0.0
        self._lpf_blend_s: float = 0.0
        self._lpf_init_jump_deg: float = 0.0
        self._lpf_max_blendout_du_deg: float = 0.0
        self._lpf_prev_applied: Optional[float] = None

        # G3-P2-D2c: Wide-stance ankle-roll feedback LPF (strictly INACTIVE(WIDE) + IDLE)
        self._wide_ar_lpf_state: str = "OFF"
        self._wide_ar_lpf_filt = {"left": None, "right": None}
        self._wide_ar_lpf_raw = {"left": 0.0, "right": 0.0}
        self._wide_ar_lpf_prev_applied = {"left": None, "right": None}
        self._wide_ar_lpf_prev_raw = {"left": None, "right": None}
        self._wide_ar_lpf_init_jump_deg: float = 0.0
        self._wide_ar_lpf_max_du_raw_deg: float = 0.0
        self._wide_ar_lpf_max_du_filt_deg: float = 0.0

        # Per-tick scratch values shared between pre_control and post_control
        self._tick_u_trim: float = 0.0
        self._tick_in_stage4: bool = False
        self._tick_trail_out_z_mm: float = float("nan")
        self._tick_dt: float = 0.0
        self._h7l_buf: Optional[np.ndarray] = None
        self._h7l_active: list = []

    # ------------------------------------------------------------------
    # Status properties
    # ------------------------------------------------------------------
    @property
    def is_inactive(self) -> bool:
        return self.mode == "INACTIVE"

    @property
    def post_ho_armed(self) -> bool:
        return self.mode in ("HANDOFF_BLEND", "POST_HO_SETTLE")

    @property
    def in_recovery_override(self) -> bool:
        return self.mode in ("RECOVERY", "HANDOFF_BLEND")

    @property
    def yield_relax_active(self) -> bool:
        return self._yield_relax_active

    def record_last_ctrl(self, targets: np.ndarray):
        """Records the latest clipped actuator command vector (model.nu) for smooth preemption slews."""
        self._last_u_cmd = np.array(targets, dtype=np.float64, copy=True)

    # ------------------------------------------------------------------
    # Test-harness-only explicit parity entry (NOT used in production)
    # ------------------------------------------------------------------
    def arm_parity_mode(
        self,
        step_dir: int,
        t_onset: float,
        t_push_end: float,
        fy_oracle_fn: Optional[Callable[[float], float]] = None,
    ):
        """
        TEST-HARNESS ONLY: Arms lateral recovery with explicit onset/push-end timing
        for exact trajectory parity comparisons against G3-L5 (-Y) and G3-L6 (+Y).
        Production autonomous operation never calls this method.
        """
        if step_dir not in (-1, 1):
            raise ValueError(f"step_dir must be -1 or +1, got {step_dir}")
        self._activate(step_dir=step_dir, t_onset=float(t_onset), t_detect=float(t_onset))
        self._parity_active = True
        self._parity_t_push_end = float(t_push_end)
        self._parity_fy_fn = fy_oracle_fn

    # ------------------------------------------------------------------
    # Pure MuJoCo contact & geometry helpers (self-contained)
    # ------------------------------------------------------------------
    def _measure_foot_forces_xy_z(self, data: mujoco.MjData):
        """Returns (fx_l, fy_l, fz_l, fx_r, fy_r, fz_r, l_mask, r_mask) in world frame."""
        fx_l = fy_l = fz_l = 0.0
        fx_r = fy_r = fz_r = 0.0
        l_cfz = {"TI": 0.0, "TO": 0.0, "HI": 0.0, "HO": 0.0}
        r_cfz = {"TI": 0.0, "TO": 0.0, "HI": 0.0, "HO": 0.0}
        cf = self._cf_buf

        r_pos = data.geom_xpos[self.rf_gid]
        r_R = data.geom_xmat[self.rf_gid].reshape(3, 3)
        l_pos = data.geom_xpos[self.lf_gid]
        l_R = data.geom_xmat[self.lf_gid].reshape(3, 3)

        for ci in range(data.ncon):
            con = data.contact[ci]
            if con.geom1 == self.floor_gid:
                sgn = 1.0
                other = con.geom2
            elif con.geom2 == self.floor_gid:
                sgn = -1.0
                other = con.geom1
            else:
                continue

            mujoco.mj_contactForce(self.model, data, ci, cf)
            rot_c = con.frame.reshape(3, 3)
            f_w = sgn * (rot_c.T @ cf[:3])
            if f_w[2] <= 1e-4:
                continue

            if other == self.lf_gid:
                fx_l += float(f_w[0])
                fy_l += float(f_w[1])
                fz_l += float(f_w[2])
                loc = l_R.T @ (con.pos - l_pos)
                lbl = ("T" if loc[0] >= 0.0 else "H") + ("O" if loc[1] >= 0.0 else "I")
                l_cfz[lbl] += float(f_w[2])
            elif other == self.rf_gid:
                fx_r += float(f_w[0])
                fy_r += float(f_w[1])
                fz_r += float(f_w[2])
                loc = r_R.T @ (con.pos - r_pos)
                lbl = ("T" if loc[0] >= 0.0 else "H") + ("I" if loc[1] >= 0.0 else "O")
                r_cfz[lbl] += float(f_w[2])

        l_mask = "+".join(k for k in ("TI", "TO", "HI", "HO") if l_cfz[k] > 1e-4) or "NONE"
        r_mask = "+".join(k for k in ("TI", "TO", "HI", "HO") if r_cfz[k] > 1e-4) or "NONE"
        return fx_l, fy_l, fz_l, fx_r, fy_r, fz_r, l_mask, r_mask

    def _sole_outer_edge_z_mm(self, data: mujoco.MjData, side: str) -> float:
        """Mean world Z height (mm) of the outer-edge corners (TO and HO) of the given foot."""
        gid = self.lf_gid if side == "left" else self.rf_gid
        pos = data.geom_xpos[gid]
        R = data.geom_xmat[gid].reshape(3, 3)
        hx, hy, hz = self._foot_half_sizes
        sgn_y = +1.0 if side == "left" else -1.0  # left outer is +Y; right outer is -Y
        z_to = float((pos + R @ np.array([+hx, sgn_y * hy, -hz], dtype=np.float64))[2]) * 1e3
        z_ho = float((pos + R @ np.array([-hx, sgn_y * hy, -hz], dtype=np.float64))[2]) * 1e3
        return 0.5 * (z_to + z_ho)

    def _compute_theta_sym_from_stance(self, data: mujoco.MjData) -> float:
        """Symmetric hip abduction half-angle from live left/right ankle stance & hip width."""
        la = data.xanchor[self._lar_jid]
        ra = data.xanchor[self._rar_jid]
        lh = data.xanchor[self._lhr_jid]
        rh = data.xanchor[self._rhr_jid]
        dy_ank = float(la[1] - ra[1])
        l_leg_l = float(np.linalg.norm((lh - la)[1:]))
        l_leg_r = float(np.linalg.norm((rh - ra)[1:]))
        l_leg = max(0.30, 0.5 * (l_leg_l + l_leg_r))
        arg = float(np.clip((dy_ank - self._w_hip) / (2.0 * l_leg), 0.0, 0.90))
        return float(np.arcsin(arg))

    def _solve_flat_ankle_roll_3d(self, data: mujoco.MjData, lhr_tgt: float, rhr_tgt: float) -> Tuple[float, float]:
        """Solves exact 3D flat-foot left/right ankle_roll angles for level pelvis (roll=0) via MuJoCo FK."""
        def _solve_side(qadrs, gid, hr_val):
            mujoco.mj_resetData(self.model, self._d_fk)
            self._d_fk.qpos[2] = 0.85
            for qa in qadrs:
                self._d_fk.qpos[qa] = float(data.qpos[qa])
            self._d_fk.qpos[qadrs[1]] = float(hr_val)
            self._d_fk.qpos[qadrs[5]] = float(-hr_val)
            for _ in range(2):
                mujoco.mj_kinematics(self.model, self._d_fk)
                R = self._d_fk.geom_xmat[gid].reshape(3, 3)
                foot_roll_rad = float(np.arctan2(-R[1, 2], R[2, 2]))
                self._d_fk.qpos[qadrs[5]] -= foot_roll_rad
            return float(self._d_fk.qpos[qadrs[5]])

        q_lar_flat = _solve_side(self._qadrs["left"], self.lf_gid, lhr_tgt)
        q_rar_flat = _solve_side(self._qadrs["right"], self.rf_gid, rhr_tgt)
        return q_lar_flat, q_rar_flat

    # ------------------------------------------------------------------
    # Activation, Cleanup, Preemption, Calm Retirement & Yield Helpers
    # ------------------------------------------------------------------
    def _capture_base_nominal_if_needed(self, ctrl):
        """Captures the immutable pre-recovery narrow-stance nominal pose once."""
        if ctrl is not None and self._base_nominal_pose is None:
            self._base_nominal_pose = {k: float(v) for k, v in ctrl.nominal_pose.items()}

    def _fold_post_ho_offsets_into_nominal(self, ctrl):
        """
        Atomically folds steady G2_R1_PARA trim and M54 ankle-pitch equalization
        offset into ctrl.nominal_pose, then zeroes the runtime trim states.
        Preserves identical pre-clip & post-clip actuator commands (zero jump).
        """
        if ctrl is not None:
            if self._g2_u != 0.0:
                u_t = float(self._g2_u)
                ctrl.nominal_pose["left_hip_roll_act"] = float(ctrl.nominal_pose["left_hip_roll_act"] + u_t)
                ctrl.nominal_pose["right_hip_roll_act"] = float(ctrl.nominal_pose["right_hip_roll_act"] + u_t)
                ctrl.nominal_pose["left_ankle_roll_act"] = float(ctrl.nominal_pose["left_ankle_roll_act"] - u_t)
                ctrl.nominal_pose["right_ankle_roll_act"] = float(ctrl.nominal_pose["right_ankle_roll_act"] - u_t)
            if self._ap_eq_k0 is not None and self.cfg.ap_eq_comp_gain != 0.0:
                d_rk = float(ctrl.nominal_pose["right_knee_act"]) - self._ap_eq_k0[0]
                d_lk = float(ctrl.nominal_pose["left_knee_act"]) - self._ap_eq_k0[1]
                ctrl.nominal_pose["right_ankle_pitch_act"] = float(
                    ctrl.nominal_pose["right_ankle_pitch_act"] - self.cfg.ap_eq_comp_gain * d_rk
                )
                ctrl.nominal_pose["left_ankle_pitch_act"] = float(
                    ctrl.nominal_pose["left_ankle_pitch_act"] - self.cfg.ap_eq_comp_gain * d_lk
                )
        self._g2_u = 0.0
        self._g2_settle_s = 0.0
        self._tick_u_trim = 0.0
        self._ap_eq_k0 = None

    def _clear_post_ho_runtime_state(self):
        """Clears all M46/M47/M48/M54/G2/G3-L4/LPF/Stage-2a/retirement runtime fields."""
        self._contact_loss_s = {"right": 0.0, "left": 0.0}
        self._unload_confirm_s = {"right": 0.0, "left": 0.0}
        self._single_sup_s = 0.0
        self._held_lat_cop = None
        self._cop_hold_active = False
        self._cop_resume_s_elapsed = -1.0
        self._cop_cont_mode = "NORMAL"
        self._knee_eq_t0 = None
        self._knee_eq_done = False
        self._ap_eq_k0 = None
        self._post_blend_ds_s = 0.0
        self._stage2_init = False
        self._stage2_defer_active = False
        self._stage2_defer_s = 0.0
        self._stage2_quiet_s = 0.0
        self._g2_u = 0.0
        self._g2_settle_s = 0.0
        self._g3l_gate_s = 0.0
        self._g3l_engaged = False
        self._g3l_seating = False
        self._g3l_done = False
        self._g3l_emg_l_s = 0.0
        self._g3l_emg_r_s = 0.0
        self._g3l_emg_roll_s = 0.0
        self._lpf_state = "OFF"
        self._lpf_delta_filt = 0.0
        self._lpf_blend_s = 0.0
        self._lpf_prev_applied = None
        self._reset_wide_stance_ankle_lpf()
        self._tick_u_trim = 0.0
        self._h7l_buf = None
        self._h7l_active = []
        self._tick_in_stage4 = False
        self._tick_trail_out_z_mm = float("nan")
        self._retire_streak_s = 0.0
        # Ensure heavy-oblique Step-3 G2 headroom flag does not persist past cleanup/retirement
        self._e3_s3_done = False
        # Ensure short-push narrow-launch latches do not persist past cleanup/retirement
        self._a1_pre_abort = False
        self._a1_pre_abort_t = 0.0
        self._a1_short_skip = False
        self._a1_obs_end_before_sw2 = False
        # Ensure high-force early-cadence latch does not persist past cleanup/retirement
        self._a2_fy_pre_sum = 0.0
        self._a2_fy_pre_cnt = 0
        self._a2_fy_pre_N = 0.0
        self._a2_hf_active = False
        # Ensure G3-P3-D2 / D1b diagonal stall-breaker & staggered-yield latches clear on cleanup/retirement
        self._d4_post_push_land2_s = 0.0
        self._d4_mid_latched = False
        self._sag_yield_launch = False
        # Stage ZF-3 Phase 3: clear high-force oblique & chatter-breaker runtime latches
        self._cfz4_pre_fx_sum = 0.0
        self._cfz4_pre_fxy_sum = 0.0
        self._cfz4_pre_cnt = 0
        self._cfz4_hf_ob = False
        self._cfz4_postpre_fx_t = 0.0
        self._cfz4_postpre_fx_sum = 0.0
        self._cfz4_postpre_fx_cnt = 0
        self._cfz4_lat2sag_t = 0.0
        self._cfz4_lat2sag_req = 0
        self._cfz6_u_lpf = None
        self._h8_imp_latched = False
        self._h8_imp_jy = 0.0
        self._h8_land_sag_esc_t = 0.0

    def _reset_e3_state(self):
        """Resets G3-P2-E3 heavy-oblique Step-3/Step-4 runtime and telemetry state."""
        self._e3_s3_active: bool = False
        self._e3_s3_t: float = 0.0
        self._e3_s3_done: bool = False
        self._e3_q0: Optional[np.ndarray] = None
        self._e3_out_hr0: float = 0.0
        self._e3_req_travel: float = 0.0
        self._e3_u_exit: Optional[Tuple[float, float, float, float, float]] = None
        self._e3_post_t: float = 0.0
        self._e3_s3_t_start: Optional[float] = None
        self._e3_s3_t_end: Optional[float] = None
        self._e3_s3_td_tx: Optional[float] = None
        self._e3_s3_td_cpx: Optional[float] = None
        self._e3_s3_s3_exit: Optional[float] = None
        self._e3_s4_active: bool = False
        self._e3_s4_t: float = 0.0
        self._e3_s4_done: bool = False
        self._e3_s4_q0: Optional[np.ndarray] = None
        self._e3_s4_tr_hr0: float = 0.0
        self._e3_s4_u_exit: Optional[Tuple[float, float, float, float, float]] = None
        self._e3_s4_post_t: float = 0.0
        self._e3_s4_t_start: Optional[float] = None
        self._e3_s4_t_end: Optional[float] = None
        self._e3_s4_td_ox: Optional[float] = None
        self._e3_s4_td_cpx: Optional[float] = None
        self._e3_act_ticks: int = 0
        self._e3_s3_ticks: int = 0
        self._e3_s4_ticks: int = 0
        # G3-P2-A1b: Short-duration narrow-launch recovery state
        self._a1_pre_abort: bool = False
        self._a1_pre_abort_t: float = 0.0
        self._a1_short_skip: bool = False
        self._a1_obs_end_before_sw2: bool = False
        # G3-P2-A2c: High-force narrow-launch early-cadence state
        self._a2_fy_pre_sum: float = 0.0
        self._a2_fy_pre_cnt: int = 0
        self._a2_fy_pre_N: float = 0.0
        self._a2_hf_active: bool = False
        # G3-P3-D2 / D1b: Post-push LAND_2 stall-breaker & staggered SAG->LAT yield state
        self._d4_post_push_land2_s: float = 0.0
        self._d4_mid_latched: bool = False
        self._sag_yield_launch: bool = False
        # Stage ZF-3 Phase 3: Diagonal bracing, high-force oblique cadence, grounded LAT->SAG yield & chatter LPF
        self._cfz3_ws_sag_active: bool = False
        self._cfz3_ws_sag_trig_t: float = 0.0
        self._cfz3_ws_sag_calm_t: float = 0.0
        self._cfz4_pre_fx_sum: float = 0.0
        self._cfz4_pre_fxy_sum: float = 0.0
        self._cfz4_pre_cnt: int = 0
        self._cfz4_hf_ob: bool = False
        self._cfz4_postpre_fx_t: float = 0.0
        self._cfz4_postpre_fx_sum: float = 0.0
        self._cfz4_postpre_fx_cnt: int = 0
        self._cfz4_lat2sag_t: float = 0.0
        self._cfz4_lat2sag_req: int = 0
        self._cfz6_u_lpf: Optional[np.ndarray] = None

    def _reset_wide_stance_ankle_lpf(self):
        """Clears the INACTIVE(WIDE) ankle-roll feedback LPF so re-entry initializes bumplessly."""
        self._wide_ar_lpf_state = "OFF"
        self._wide_ar_lpf_filt["left"] = None
        self._wide_ar_lpf_filt["right"] = None
        self._wide_ar_lpf_raw["left"] = 0.0
        self._wide_ar_lpf_raw["right"] = 0.0
        self._wide_ar_lpf_prev_applied["left"] = None
        self._wide_ar_lpf_prev_applied["right"] = None
        self._wide_ar_lpf_prev_raw["left"] = None
        self._wide_ar_lpf_prev_raw["right"] = None

    def _apply_wide_stance_ankle_lpf(self, ctrl, targets: np.ndarray, dt: float):
        """
        G3-P2-D2c: Applies the 50 ms first-order LPF (tau = cfg.g3l_lpf_tau_s) to the ankle-roll
        feedback correction delta_u = u_ar - u_ar_nominal for both ankles, strictly when
        mode == "INACTIVE" and stance_state == "WIDE" and ctrl.step_state == "IDLE".
        Initializes bumplessly on entry, preserves nominal_pose, and clears on stepping/mode exit.
        """
        tau_s = max(float(self.cfg.g3l_lpf_tau_s), 1e-6)
        alpha = 1.0 - math.exp(-dt / tau_s) if dt > 0.0 else 0.0
        init_tick = False
        for side, nm in (("left", "left_ankle_roll_act"), ("right", "right_ankle_roll_act")):
            ai = self.act_map[nm]
            nom_ar = float(ctrl.nominal_pose[nm])
            delta_raw = float(targets[ai]) - nom_ar
            self._wide_ar_lpf_raw[side] = delta_raw

            prev_raw = self._wide_ar_lpf_prev_raw[side]
            if prev_raw is not None:
                du_raw_deg = abs(math.degrees(delta_raw - prev_raw))
                if du_raw_deg > self._wide_ar_lpf_max_du_raw_deg:
                    self._wide_ar_lpf_max_du_raw_deg = du_raw_deg
            self._wide_ar_lpf_prev_raw[side] = delta_raw

            if self._wide_ar_lpf_filt[side] is None:
                self._wide_ar_lpf_filt[side] = delta_raw
                init_tick = True
                delta_applied = delta_raw
                jump_deg = abs(math.degrees(delta_applied - delta_raw))
                if jump_deg > self._wide_ar_lpf_init_jump_deg:
                    self._wide_ar_lpf_init_jump_deg = jump_deg
            else:
                self._wide_ar_lpf_filt[side] = (1.0 - alpha) * self._wide_ar_lpf_filt[side] + alpha * delta_raw
                delta_applied = float(self._wide_ar_lpf_filt[side])
                targets[ai] = np.float32(nom_ar + delta_applied)

            prev_app = self._wide_ar_lpf_prev_applied[side]
            if prev_app is not None:
                du_filt_deg = abs(math.degrees(delta_applied - prev_app))
                if du_filt_deg > self._wide_ar_lpf_max_du_filt_deg:
                    self._wide_ar_lpf_max_du_filt_deg = du_filt_deg
            self._wide_ar_lpf_prev_applied[side] = delta_applied

        self._wide_ar_lpf_state = "INIT" if init_tick else "ACTIVE"

    def _compute_directional_mos_y(self, data: mujoco.MjData, st: dict, push_dir: int, dt: float) -> Tuple[float, float]:
        """
        Computes signed directional lateral stability margin along push_dir in {-1, +1}:
          MoS_dir(+1) = y_max - cp_y  (+Y push)
          MoS_dir(-1) = cp_y - y_min  (-Y push)
        Positive when CP is inside the push-side BoS edge; d(MoS_dir)/dt < 0 when shrinking.
        """
        ys = []
        for ci in range(data.ncon):
            con = data.contact[ci]
            if (con.geom1 == self.floor_gid and con.geom2 in (self.rf_gid, self.lf_gid)) or (
                con.geom2 == self.floor_gid and con.geom1 in (self.rf_gid, self.lf_gid)
            ):
                ys.append(float(con.pos[1]))
        com = st["com"]
        vel = st["com_vel"]
        omega0 = math.sqrt(self.gravity / max(float(com[2]), 0.20))
        cp_y = float(com[1]) + float(vel[1]) / omega0
        if not ys:
            return -1.0, -10.0
        mos_dir = (max(ys) - cp_y) if push_dir > 0 else (cp_y - min(ys))
        if dt > 0.0 and self._mos_dir_prev is not None and self._mos_dir_prev_dir == push_dir:
            raw_d = (mos_dir - self._mos_dir_prev) / dt
            alpha = 1.0 - math.exp(-dt / max(self.cfg.same_side_mos_lpf_tau_s, 1e-4))
            self._dmos_dir_filt = (1.0 - alpha) * self._dmos_dir_filt + alpha * raw_d
        else:
            self._dmos_dir_filt = 0.0
        self._mos_dir_prev = mos_dir
        self._mos_dir_prev_dir = push_dir
        return mos_dir, self._dmos_dir_filt

    def _same_side_stability_ok(self, data: mujoco.MjData, st: dict, push_dir: int, dt: float) -> bool:
        """
        All 4 mandatory Rev 2.1 passive-absorption stability gates for a same-side push
        from a wide stance (signed directional MoS_dir, shrinkage rate, roll, support loads).
        """
        mos_dir, dmos_dir = self._compute_directional_mos_y(data, st, push_dir, dt)
        pelvis_rot = data.xmat[self.pelvis_id].reshape(3, 3)
        roll_deg = abs(math.degrees(float(np.arctan2(-pelvis_rot[1, 2], pelvis_rot[2, 2]))))
        fz_out = float(st["fz_right"] if push_dir < 0 else st["fz_left"])
        fz_trail = float(st["fz_left"] if push_dir < 0 else st["fz_right"])
        return (
            mos_dir >= self.cfg.same_side_mos_min_m
            and dmos_dir >= self.cfg.same_side_dmos_min_mps
            and roll_deg <= self.cfg.same_side_roll_max_deg
            and fz_out >= self.cfg.same_side_fz_out_min_N
            and fz_trail >= self.cfg.same_side_fz_trail_min_N
        )

    def _is_in_airborne_recovery_subphase(self) -> bool:
        """True during active swing / transfer subphases where mid-air interruption is forbidden."""
        if self.mode != "RECOVERY":
            return False
        if self._phase in ("TRANSFER_1", "SWING_1"):
            return True
        if self._phase == "LAND_DS" and self._seq in ("TRAIL_PLACE", "TRANSFER_2", "SWING_2"):
            return True
        return False

    def _can_safely_launch_recovery(self, data: mujoco.MjData, st: dict, new_dir: int) -> bool:
        """
        4-part physical feasibility gate before launching RECOVERY(new_dir):
          1. Support identification (fz_left, fz_right)
          2. No airborne foot (fz_left >= 20 N and fz_right >= 20 N)
          3. Interruptible subphase (never mid-air / mid-transfer)
          4. Physical feasibility of new_dir (new stance load >= 80 N or DS support_valid,
             upright torso |roll|<30d, |pitch|<25d, hip-roll abduction margin >= 0.05 rad)
        """
        if self._is_in_airborne_recovery_subphase():
            return False
        fz_l = float(st["fz_left"])
        fz_r = float(st["fz_right"])
        if fz_l < 20.0 or fz_r < 20.0:
            return False
        new_stance_fz = fz_l if new_dir < 0 else fz_r
        if new_stance_fz < 80.0 and not bool(st["support_valid"]):
            return False
        rot = data.xmat[self.pelvis_id].reshape(3, 3)
        roll_deg = abs(math.degrees(float(np.arctan2(-rot[1, 2], rot[2, 2]))))
        pitch_deg = abs(math.degrees(float(np.arcsin(np.clip(-rot[2, 0], -0.99, 0.99)))))
        if roll_deg >= 30.0 or pitch_deg >= 25.0:
            return False
        new_out = "right" if new_dir < 0 else "left"
        hr_qa = self._qadrs[new_out][1]
        hr_ai = self._act_ids[new_out][1]
        q_hr = float(data.qpos[hr_qa])
        lo, hi = float(self.model.actuator_ctrlrange[hr_ai, 0]), float(self.model.actuator_ctrlrange[hr_ai, 1])
        avail = (q_hr - lo) if new_dir < 0 else (hi - q_hr)
        if avail < 0.05:
            return False
        return True

    def _retire_active_recovery_for_preempt(self, ctrl, from_blend: bool = False):
        """
        Clean Path-B retirement of any active recovery / blend / post-HO state prior to
        launching a fresh RECOVERY(s_new). Never restarts an aborted cosine blend.
        """
        if self.mode in ("POST_HO_SETTLE", "RELEASE_CLEANUP"):
            self._fold_post_ho_offsets_into_nominal(ctrl)
        self._clear_post_ho_runtime_state()
        self._release_elapsed_s = 0.0
        self._release_kp_scale = 1.0
        self._yield_relax_active = False
        self._pending_preempt = None
        self._preempt_opp_streak_s = 0.0
        self._preempt_same_streak_s = 0.0
        if from_blend and self._last_u_cmd is not None:
            self._preempt_slew_u0 = self._last_u_cmd.copy()
            self._preempt_slew_elapsed = 0.0
        else:
            self._preempt_slew_u0 = None
            self._preempt_slew_elapsed = 0.0

    def _is_swing_foot_confirmed_unloaded(self, side: Optional[str], st: Optional[dict]) -> bool:
        """
        Multi-sample unload confirmation: requires fz_swing < 20 N held continuously for
        at least swing_debounce_s (10 ms) so an isolated low-force flicker never triggers
        an instantaneous nominal snap on a physically grounded foot.
        """
        if side not in ("left", "right") or st is None:
            return False
        fz_sw = float(st["fz_left"] if side == "left" else st["fz_right"])
        return (fz_sw < 20.0) and (self._unload_confirm_s.get(side, 0.0) >= self.cfg.swing_debounce_s - 1e-9)

    def _physical_stance_width_m(self, data: Optional[mujoco.MjData]) -> Optional[float]:
        if data is None:
            return None
        return abs(float(data.geom_xpos[self.lf_gid][1] - data.geom_xpos[self.rf_gid][1]))

    def yield_to_balance(self, ctrl, data: mujoco.MjData, st: dict):
        """
        Path C Emergency Yield: invoked synchronously by balance.py's arbitration helper
        on the EXACT tick ctrl.step_state leaves IDLE during POST_HO_SETTLE or RELEASE_CLEANUP.
        Immediately surrenders ownership (0 ms conflict) while preserving smooth commands.
        """
        unload_snap = dict(self._unload_confirm_s)
        self._fold_post_ho_offsets_into_nominal(ctrl)
        self._clear_post_ho_runtime_state()
        self._unload_confirm_s = unload_snap
        self.mode = "INACTIVE"
        self.stance_state = "WIDE"
        self._release_elapsed_s = 0.0
        self._release_kp_scale = 1.0
        self._pending_preempt = None
        self._preempt_opp_streak_s = 0.0
        self._preempt_same_streak_s = 0.0
        self._yield_count += 1
        self.start_wide_stance_yield_relaxation(ctrl, st=st)

    def start_wide_stance_yield_relaxation(self, ctrl, st: Optional[dict] = None):
        """
        Releases swing leg immediately to _base_nominal_pose ONLY if confirmed unloaded
        (fz_swing < 20 N for >= 10 ms); otherwise arms smooth rate-limited (<= 30 deg/s)
        relaxation for both legs so a loaded foot never suffers an instantaneous snap.
        """
        if ctrl is None or self._base_nominal_pose is None:
            return
        self._yield_relax_active = True
        sw = getattr(ctrl, "swing_leg", None)
        if self._is_swing_foot_confirmed_unloaded(sw, st):
            for suf in self._LEG_SUFFIXES:
                nm = f"{sw}_{suf}_act"
                if nm in self._base_nominal_pose and nm in ctrl.nominal_pose:
                    ctrl.nominal_pose[nm] = float(self._base_nominal_pose[nm])

    def step_yield_nominal_relaxation(
        self,
        ctrl,
        dt: float,
        data: Optional[mujoco.MjData] = None,
        st: Optional[dict] = None,
    ):
        """
        Rate-limited (<= 30 deg/s) relaxation of nominal_pose back toward _base_nominal_pose.
        Only confirmed-unloaded swing legs release immediately; stance_state transitions to
        NARROW only when physical foot separation has actually narrowed (< 0.34 m).
        """
        if not self._yield_relax_active or ctrl is None or self._base_nominal_pose is None:
            self._yield_relax_active = False
            return
        max_step = math.radians(self.cfg.yield_slew_rate_dps) * max(dt, 0.0)
        sw = getattr(ctrl, "swing_leg", None) if ctrl.step_state != "IDLE" else None
        sw_unloaded = self._is_swing_foot_confirmed_unloaded(sw, st)
        max_rem = 0.0
        for side in ("right", "left"):
            for suf in self._LEG_SUFFIXES:
                nm = f"{side}_{suf}_act"
                if nm not in self._base_nominal_pose or nm not in ctrl.nominal_pose:
                    continue
                tgt = float(self._base_nominal_pose[nm])
                cur = float(ctrl.nominal_pose[nm])
                if side == sw and sw_unloaded:
                    ctrl.nominal_pose[nm] = tgt
                else:
                    diff = tgt - cur
                    if abs(diff) <= max_step:
                        ctrl.nominal_pose[nm] = tgt
                    else:
                        ctrl.nominal_pose[nm] = cur + math.copysign(max_step, diff)
                        max_rem = max(max_rem, abs(tgt - ctrl.nominal_pose[nm]))
        if max_rem <= 1e-6:
            self._yield_relax_active = False
            # Only transition WIDE -> NARROW once stepping has settled in double support AND physical feet narrowed (< 0.34 m)
            if (
                ctrl.step_state == "IDLE"
                and st is not None
                and st.get("support_valid", False)
                and len(st.get("supporting_feet", ())) == 2
            ):
                sw_m = self._physical_stance_width_m(data)
                if sw_m is not None and sw_m < 0.34:
                    self.stance_state = "NARROW"
                    self._reset_wide_stance_ankle_lpf()

    def _activate(self, step_dir: int, t_onset: float, t_detect: float, ctrl=None, data: Optional[mujoco.MjData] = None):
        self._capture_base_nominal_if_needed(ctrl)
        dy_launch = self._physical_stance_width_m(data)
        self._launched_from_wide = bool(dy_launch is not None and dy_launch > self.cfg.wide_launch_dy_thresh_m)
        self._fx_pre_sum = 0.0
        self._fx_pre_cnt = 0
        self._fx_pre_N = 0.0
        self._fx_pre_latched = False
        self._oblique_active_ticks = 0
        self._reset_e3_state()
        self.mode = "RECOVERY"
        self.step_dir = int(step_dir)
        self.out_side = "right" if self.step_dir < 0 else "left"
        self.trail_side = "left" if self.step_dir < 0 else "right"
        self._t_onset = float(t_onset)
        self._t_detect = float(t_detect)
        self._phase = "PRE"
        # G3-P3-D2 Block D5: If narrow launch already carries substantial lateral velocity/roll, arm early cadence
        if (not self._parity_active) and (not self._launched_from_wide) and data is not None:
            s_act = float(self.step_dir)
            mujoco.mj_subtreeVel(self.model, data)
            vy_act = float(data.subtree_linvel[self.pelvis_id][1])
            rot_act = data.xmat[self.pelvis_id].reshape(3, 3)
            rol_deg_act = math.degrees(math.atan2(-float(rot_act[1, 2]), float(rot_act[2, 2])))
            if (s_act * vy_act >= 0.08) or (-s_act * rol_deg_act >= 2.5):
                self._a2_hf_active = True
        self._t_ph = 0.0
        self._seq = "M30_BASE"
        self._t_seq = 0.0
        self._int_y = 0.0
        self._y_tgt_filt = None
        self._t_step2_lift = None
        self._t_step2_contact = None
        self._out_low_fz_s = 0.0
        self._out_sustained_loss = False
        self._pk_air_s = 0.0
        self._pk_trail_air = False
        self._pk_trail_landed = False
        self._pk_peak_mag = -1e9
        self._ready_streak_s = 0.0
        self._ready_qleg_win = []
        self._t_ho = None
        self._u_out_hr_ho = None
        self._post_blend_ds_s = 0.0
        self._stage2_init = False
        self._stage2_defer_active = False
        self._stage2_defer_s = 0.0
        self._stage2_quiet_s = 0.0
        self._retire_streak_s = 0.0
        self._yield_relax_active = False
        self._h8_imp_latched = bool(getattr(self.observer, "imp_confirmed", False))
        self._h8_imp_jy = float(getattr(self.observer, "jy_36", 0.0))
        self._h8_land_sag_esc_t = 0.0
        if self._h8_imp_latched and abs(float(getattr(self.observer, "jx_36", 0.0))) > 2.0:
            jx = float(self.observer.jx_36)
            fx_equiv = math.copysign(min(140.0, abs(jx) / 0.12), jx)
            if abs(fx_equiv) > abs(self._fx_pre_N):
                self._fx_pre_N = fx_equiv
                self._fx_pre_latched = True

    def observe_and_maybe_trigger(self, data: mujoco.MjData, st: dict, dt: float, step_state: str, ctrl=None):
        """
        Updates the pure-physics lateral force observer at every control tick,
        executes the G3-P2-B Rev 2.1 start / safe-preemption state machine, and
        updates Stage ZF-3 high-force oblique cadence, post-PRE sagittal promotion,
        and grounded LAT->SAG atomic yield signals.
        """
        self._observe_and_maybe_trigger_core(data, st, dt, step_state, ctrl=ctrl)
        if self._parity_active:
            return
        if self.mode != "RECOVERY":
            self._cfz4_pre_fx_sum = 0.0
            self._cfz4_pre_fxy_sum = 0.0
            self._cfz4_pre_cnt = 0
            self._cfz4_hf_ob = False
            self._cfz4_postpre_fx_t = 0.0
            self._cfz4_postpre_fx_sum = 0.0
            self._cfz4_postpre_fx_cnt = 0
            self._cfz4_lat2sag_t = 0.0
            self._cfz4_lat2sag_req = 0
            return

        t_el = float(data.time) - self._t_onset
        fx_l = float(self.observer.fx_lpf)
        fy_l = float(self.observer.fy_lpf)

        # A) Averaged PRE window [0.06, 0.15] s for high-force oblique cadence (e.g. 140N 37d)
        if self._phase == "PRE" and (not self._launched_from_wide):
            if 0.06 - 1e-9 <= t_el <= 0.15 + 1e-9:
                self._cfz4_pre_fx_sum += abs(fx_l)
                self._cfz4_pre_fxy_sum += math.hypot(fx_l, fy_l)
                self._cfz4_pre_cnt += 1
            if t_el >= 0.15 - 1e-9 and self._cfz4_pre_cnt >= 10 and (not self._cfz4_hf_ob):
                avg_fx = self._cfz4_pre_fx_sum / self._cfz4_pre_cnt
                avg_fxy = self._cfz4_pre_fxy_sum / self._cfz4_pre_cnt
                avg_fy = math.sqrt(max(0.0, avg_fxy * avg_fxy - avg_fx * avg_fx))
                if 130.0 <= avg_fxy <= 185.0 and avg_fx >= 103.0 and avg_fy < 92.0:
                    self._cfz4_hf_ob = True
                    self._a2_hf_active = True

        # B) Live post-PRE sagittal force promotion during LAND_DS
        if self._phase == "LAND_DS" and self._t_ho is None:
            if abs(self._fx_pre_N) < 40.0 and abs(fx_l) >= 58.0:
                self._cfz4_postpre_fx_t += dt
                self._cfz4_postpre_fx_sum += fx_l
                self._cfz4_postpre_fx_cnt += 1
                if self._cfz4_postpre_fx_t >= 0.040 - 1e-9:
                    self._fx_pre_N = self._cfz4_postpre_fx_sum / max(self._cfz4_postpre_fx_cnt, 1)
                    self._fx_pre_latched = True
            elif abs(fx_l) < 35.0:
                self._cfz4_postpre_fx_t = 0.0
                self._cfz4_postpre_fx_sum = 0.0
                self._cfz4_postpre_fx_cnt = 0

            # C) Grounded LAT -> SAG atomic yield request when lateral push ends while strong sagittal persists
            fz_l = float(st["fz_left"])
            fz_r = float(st["fz_right"])
            grounded = (fz_l > 25.0 and fz_r > 25.0) or (
                (fz_l + fz_r) > 250.0 and self._seq in ("M30_BASE", "TRAIL_PLACE", "TRANSFER_2", "LAND_2")
            )
            not_air = (self._seq != "SWING_2") and (not self._e3_s3_active) and (not self._e3_s4_active)
            if grounded and not_air and abs(fy_l) <= 32.0 and abs(fx_l) >= 72.0 and abs(fx_l) >= 2.2 * max(abs(fy_l), 1.0):
                self._cfz4_lat2sag_t += dt
            else:
                self._cfz4_lat2sag_t = max(0.0, self._cfz4_lat2sag_t - 2.0 * dt)
            if self._cfz4_lat2sag_t >= 0.036 - 1e-9:
                self._cfz4_lat2sag_req = 1 if fx_l > 0.0 else -1
            else:
                self._cfz4_lat2sag_req = 0

    def _observe_and_maybe_trigger_core(self, data: mujoco.MjData, st: dict, dt: float, step_state: str, ctrl=None):
        """
        Core pure-physics lateral force observer update and G3-P2-B Rev 2.1 start / preemption machine.
        """
        sim_t = float(data.time)
        rot_obs = data.xmat[self.pelvis_id].reshape(3, 3)
        self.observer._h8_yaw = math.atan2(float(rot_obs[1, 0]), float(rot_obs[0, 0]))
        fx_l, fy_l, _, fx_r, fy_r, _, _, _ = self._measure_foot_forces_xy_z(data)
        self.observer.update(sim_t, dt, st["com_vel"], fx_l + fx_r, fy_l + fy_r)

        if self._parity_active:
            return

        # 1. INACTIVE (narrow or wide) with balance controller in IDLE
        if self.mode == "INACTIVE" and step_state == "IDLE":
            triggered, s_dir, t_onset_est = self.observer.check_start_trigger(
                sim_t=sim_t,
                dt=dt,
                com_vel_y=float(st["com_vel"][1]),
                support_valid=bool(st["support_valid"]),
            )
            if not triggered:
                if self.stance_state == "WIDE" and self.step_dir != 0:
                    self._compute_directional_mos_y(data, st, self.step_dir, dt)
                return
            if self.stance_state == "NARROW":
                self._activate(step_dir=s_dir, t_onset=t_onset_est, t_detect=sim_t, ctrl=ctrl, data=data)
                return
            # INACTIVE(wide): opposite-side immediate (w/ feasibility); same-side stability-gated
            if s_dir == -self.step_dir:
                if self._can_safely_launch_recovery(data, st, s_dir):
                    self._preempt_count += 1
                    self._retire_active_recovery_for_preempt(ctrl, from_blend=False)
                    self._activate(step_dir=s_dir, t_onset=t_onset_est, t_detect=sim_t, ctrl=ctrl, data=data)
            else:
                if (not self._same_side_stability_ok(data, st, s_dir, dt)) and self._can_safely_launch_recovery(data, st, s_dir):
                    self._preempt_count += 1
                    self._retire_active_recovery_for_preempt(ctrl, from_blend=False)
                    self._activate(step_dir=s_dir, t_onset=t_onset_est, t_detect=sim_t, ctrl=ctrl, data=data)
            return

        # 2. Active RECOVERY: safe subphase interruption & airborne pending-preempt protection
        if self.mode == "RECOVERY":
            opp_dir = -self.step_dir
            fy_opp = opp_dir * float(self.observer.fy_lpf)
            vy_opp = opp_dir * float(st["com_vel"][1])
            lat_dom = abs(float(self.observer.fy_lpf)) >= self.cfg.lat_dominance_ratio * abs(float(self.observer.fx_lpf))
            vy_req = 0.05 if self._phase == "PRE" else 0.08
            if fy_opp >= self.cfg.start_force_thresh_N and lat_dom and vy_opp >= vy_req:
                self._preempt_opp_streak_s += max(0.0, dt)
            else:
                self._preempt_opp_streak_s = 0.0

            opp_confirmed = self._preempt_opp_streak_s >= self.cfg.preempt_opp_rec_persist_s - 1e-9
            if opp_confirmed:
                t_ons = self.observer._estimate_onset_time(sim_t, opp_dir)
                if self._is_in_airborne_recovery_subphase():
                    # NEVER interrupt mid-air: latch pending preemption for grounded touchdown
                    self._pending_preempt = (opp_dir, t_ons)
                elif self._can_safely_launch_recovery(data, st, opp_dir):
                    self._preempt_count += 1
                    self._retire_active_recovery_for_preempt(ctrl, from_blend=False)
                    self._activate(step_dir=opp_dir, t_onset=t_ons, t_detect=sim_t, ctrl=ctrl, data=data)
                    return

            # Execute latched pending preemption as soon as grounded touchdown is reached
            if self._pending_preempt is not None and not self._is_in_airborne_recovery_subphase():
                p_dir, p_ons = self._pending_preempt
                if (p_dir * float(self.observer.fy_lpf)) >= 0.5 * self.cfg.start_force_thresh_N and self._can_safely_launch_recovery(data, st, p_dir):
                    self._preempt_count += 1
                    self._retire_active_recovery_for_preempt(ctrl, from_blend=False)
                    self._activate(step_dir=p_dir, t_onset=p_ons, t_detect=sim_t, ctrl=ctrl, data=data)
                    return
                elif (p_dir * float(self.observer.fy_lpf)) < self.cfg.retire_fy_max_N:
                    self._pending_preempt = None
            return

        # 3. HANDOFF_BLEND, POST_HO_SETTLE, RELEASE_CLEANUP: safe preemption
        if self.mode in ("HANDOFF_BLEND", "POST_HO_SETTLE", "RELEASE_CLEANUP") and step_state == "IDLE":
            # Continuously update signed directional MoS_dir for same-side monitoring
            self._compute_directional_mos_y(data, st, self.step_dir, dt)
            fy_lpf = float(self.observer.fy_lpf)
            fx_lpf = float(self.observer.fx_lpf)
            lat_dom = abs(fy_lpf) >= self.cfg.lat_dominance_ratio * abs(fx_lpf)
            com_vy = float(st["com_vel"][1])

            # 3a. Opposite-side immediate preemption (subject to observer persist + feasibility gate)
            opp_dir = -self.step_dir
            vy_opp_min = 0.05 if self.mode == "HANDOFF_BLEND" else 0.04
            if (opp_dir * fy_lpf) >= self.cfg.start_force_thresh_N and lat_dom and (opp_dir * com_vy) >= vy_opp_min:
                self._preempt_opp_streak_s += max(0.0, dt)
            else:
                self._preempt_opp_streak_s = 0.0

            if self._preempt_opp_streak_s >= self.cfg.detect_persist_s - 1e-9:
                if self._can_safely_launch_recovery(data, st, opp_dir):
                    t_ons = self.observer._estimate_onset_time(sim_t, opp_dir)
                    from_blend = (self.mode == "HANDOFF_BLEND")
                    self._preempt_count += 1
                    self._retire_active_recovery_for_preempt(ctrl, from_blend=from_blend)
                    self._activate(step_dir=opp_dir, t_onset=t_ons, t_detect=sim_t, ctrl=ctrl, data=data)
                    return

            # 3b. Same-side stability-gated preemption (all 4 gates must hold to absorb passively)
            same_dir = self.step_dir
            in_refrac = (
                self.mode == "HANDOFF_BLEND"
                and self._t_ho is not None
                and (sim_t - self._t_ho) < self.cfg.preempt_blend_refrac_s - 1e-9
            )
            if (not in_refrac) and (same_dir * fy_lpf) >= self.cfg.start_force_thresh_N and lat_dom and (same_dir * com_vy) >= 0.08:
                self._preempt_same_streak_s += max(0.0, dt)
            else:
                self._preempt_same_streak_s = 0.0

            if self._preempt_same_streak_s >= self.cfg.detect_persist_s - 1e-9:
                if (not self._same_side_stability_ok(data, st, same_dir, dt)) and self._can_safely_launch_recovery(data, st, same_dir):
                    t_ons = self.observer._estimate_onset_time(sim_t, same_dir)
                    from_blend = (self.mode == "HANDOFF_BLEND")
                    self._preempt_count += 1
                    self._retire_active_recovery_for_preempt(ctrl, from_blend=from_blend)
                    self._activate(step_dir=same_dir, t_onset=t_ons, t_detect=sim_t, ctrl=ctrl, data=data)
                    return

        # HLM-8 CF-H8-1: Impulsive runaway catch, LAND_DS->SAG escape, wide -45d trigger & BAL/SWING-LAND preemption
        if dt <= 0.0 or dt > self.cfg.max_ctrl_dt_s:
            return
        cy, sy = math.cos(self.observer._h8_yaw), math.sin(self.observer._h8_yaw)
        jx_w = float(self.observer.jx_36)
        jy_w = float(self.observer.jy_36)
        jx_b = cy * jx_w + sy * jy_w
        jy_b = -sy * jx_w + cy * jy_w
        vx_w = float(st["com_vel"][0])
        vy_w = float(st["com_vel"][1])
        vx_b = cy * vx_w + sy * vy_w
        vy_b = -sy * vx_w + cy * vy_w
        mos_c = float(st.get("mos_coronal", 1.0))
        mos_s = float(st.get("mos_sagittal", 1.0))

        # 1. Runaway BAL/IDLE velocity/MoS lateral catch (stops post-lat BAL/SWING hop loops)
        if self.mode == "INACTIVE" and step_state == "IDLE" and st["support_valid"]:
            if abs(vy_w) >= 0.28 and mos_c < -0.025:
                s_run = 1 if vy_w > 0.0 else -1
                if self.stance_state == "NARROW":
                    self._activate(step_dir=s_run, t_onset=sim_t - 0.05, t_detect=sim_t, ctrl=ctrl, data=data)
                    self._h8_imp_latched = True
                    return
                elif self._can_safely_launch_recovery(data, st, s_run):
                    self._preempt_count += 1
                    self._retire_active_recovery_for_preempt(ctrl, from_blend=False)
                    self._activate(step_dir=s_run, t_onset=sim_t - 0.05, t_detect=sim_t, ctrl=ctrl, data=data)
                    self._h8_imp_latched = True
                    return

        # 2. Grounded LAT/LAND_DS post-push sagittal-escape yield
        if (
            self.mode == "RECOVERY"
            and self._phase == "LAND_DS"
            and self.observer.push_ended
            and self._t_ho is None
            and min(float(st.get("fz_left", 0.0)), float(st.get("fz_right", 0.0))) > 80.0
        ):
            if abs(vx_b) >= 0.34 and abs(vx_b) >= 1.25 * max(abs(vy_b), 0.05) and mos_s < 0.0:
                self._h8_land_sag_esc_t += dt
                if self._h8_land_sag_esc_t >= 0.024 - 1e-9:
                    self._cfz4_lat2sag_req = 1 if vx_w > 0.0 else -1
                    return
            else:
                self._h8_land_sag_esc_t = 0.0

        # 3. Wide-stance & POST_HO_SETTLE impulse trigger (lateral or -45d diagonal hits)
        imp_ok = bool(self.observer.imp_confirmed)
        if imp_ok and step_state == "IDLE":
            if (self.mode == "INACTIVE" and self.stance_state == "WIDE") or (
                self.mode in ("HANDOFF_BLEND", "POST_HO_SETTLE", "RELEASE_CLEANUP")
            ):
                ratio_yx_b = abs(jy_b) / max(abs(jx_b), 0.1)
                if ratio_yx_b >= 1.10 or (jx_b < 0.0 and ratio_yx_b >= 0.45):
                    s_dir = 1 if jy_w > 0.0 else -1
                    if (s_dir * vy_w >= 0.03 or abs(jy_w) >= 4.0) and self._can_safely_launch_recovery(data, st, s_dir):
                        from_blend = (self.mode == "HANDOFF_BLEND")
                        self._preempt_count += 1
                        self._retire_active_recovery_for_preempt(ctrl, from_blend=from_blend)
                        self._activate(step_dir=s_dir, t_onset=sim_t - 0.025, t_detect=sim_t, ctrl=ctrl, data=data)
                        return

        # 4. Grounded BAL/SWING & BAL/LAND preemption on lateral impulse or runaway hop loop
        if ctrl is not None and step_state in ("SWING", "LAND") and self.mode in ("INACTIVE", "POST_HO_SETTLE", "RELEASE_CLEANUP"):
            both_on_floor = min(float(st.get("fz_left", 0.0)), float(st.get("fz_right", 0.0))) >= 25.0
            imp_lat_dom = imp_ok and (abs(jy_b) >= 1.15 * max(abs(jx_b), 0.1)) and (abs(vy_w) >= 0.08)
            runaway_lat = (abs(vy_w) >= 0.34 and mos_c < -0.045 and both_on_floor)
            if (imp_lat_dom and (step_state == "LAND" or both_on_floor)) or runaway_lat:
                s_dir = 1 if (jy_w if imp_lat_dom else vy_w) > 0.0 else -1
                if (self.stance_state == "NARROW" and self.mode == "INACTIVE") or self._can_safely_launch_recovery(data, st, s_dir):
                    ctrl.step_state = "IDLE"
                    ctrl.swing_leg = None
                    ctrl.step_timer = 0.0
                    if self.mode != "INACTIVE" or self.stance_state == "WIDE":
                        self._preempt_count += 1
                        self._retire_active_recovery_for_preempt(ctrl, from_blend=False)
                    self._activate(step_dir=s_dir, t_onset=sim_t - (0.04 if runaway_lat else 0.025), t_detect=sim_t, ctrl=ctrl, data=data)
                    self._h8_imp_latched = True
                    return

    def apply_swing_debounce(self, st: dict, dt: float, step_state: str, fz_exit: float):
        """
        Frozen M47 10 ms contact-loss debounce on SWING trigger, extended to INACTIVE(WIDE)
        so single-tick (< 10 ms) wide-stance contact flickers never collapse MoS and false-trigger
        SWING, while genuine >= 10 ms foot liftoffs still trigger stepping normally.
        Strictly a no-op in INACTIVE(NARROW) (zero narrow-stance regression).
        """
        if not (self.post_ho_armed or self.stance_state == "WIDE"):
            return
        if st["fz_right"] <= fz_exit:
            self._contact_loss_s["right"] += dt
        else:
            self._contact_loss_s["right"] = 0.0
        if st["fz_left"] <= fz_exit:
            self._contact_loss_s["left"] += dt
        else:
            self._contact_loss_s["left"] = 0.0

        # Multi-sample low-load confirmation (< 20 N for >= swing_debounce_s = 10 ms)
        if st["fz_right"] < 20.0:
            self._unload_confirm_s["right"] += dt
        else:
            self._unload_confirm_s["right"] = 0.0
        if st["fz_left"] < 20.0:
            self._unload_confirm_s["left"] += dt
        else:
            self._unload_confirm_s["left"] = 0.0

        if st["support_valid"] and len(st["supporting_feet"]) == 1:
            self._single_sup_s += dt
        else:
            self._single_sup_s = 0.0

        if step_state == "IDLE" and st["support_valid"] and len(st["supporting_feet"]) == 1:
            lost_side = "right" if st["supporting_feet"][0] == "left" else "left"
            if self._contact_loss_s[lost_side] < self.cfg.swing_debounce_s - 1e-9:
                st["mos_sagittal"] = float(max(st["mos_sagittal"], -0.045))
                st["mos_coronal"] = float(max(st["mos_coronal"], -0.045))

    def get_effective_kp_hip_cop_y(self, base_kp_hip_cop_y: float) -> float:
        """
        Returns M50 scaled hip-CoP gain when post_ho_armed, smooth cosine ramp during
        RELEASE_CLEANUP (0.75 -> 1.00), and unmodified base gain when INACTIVE/RECOVERY.
        """
        if self.post_ho_armed:
            return float(base_kp_hip_cop_y * self.cfg.kp_hip_cop_y_scale)
        if self.mode == "RELEASE_CLEANUP":
            return float(base_kp_hip_cop_y * self._release_kp_scale)
        return float(base_kp_hip_cop_y)

    # ------------------------------------------------------------------
    # Pre-Control Hook (runs before balance.py Sections 2-5 compute u_bal)
    # ------------------------------------------------------------------
    def pre_control_update(self, ctrl, data: mujoco.MjData, st: dict, dt: float):
        """
        Updates nominal_pose targets during POST_HO_SETTLE and manages smooth
        RELEASE_CLEANUP -> INACTIVE(wide) retirement, including Stage ZF-3 oblique /
        short-push / yielded post-handoff settling headroom & G3-L4 flattening rates.
        Strictly a no-op when mode is INACTIVE or RECOVERY.
        """
        if not self._parity_active:
            ob_or_yld = (
                (self._fx_pre_latched and abs(self._fx_pre_N) > 10.0)
                or self._a1_short_skip
                or self._sag_yield_launch
            )
            if self.mode == "POST_HO_SETTLE" and ob_or_yld:
                orig_cfg = self.cfg
                post_flat = bool(self._g3l_done and self._lpf_state == "DONE")
                is_hf_ob = bool(self._cfz4_hf_ob)
                fx_abs = abs(float(self._fx_pre_N))
                g2_ki_eff = (
                    2.8
                    if post_flat
                    else (2.4 if ((self._a1_short_skip and fx_abs < 90.0) or is_hf_ob) else orig_cfg.g2_ki)
                )
                self.cfg = replace(
                    orig_cfg,
                    g3l_base_rate_dps=max(orig_cfg.g3l_base_rate_dps, 11.0),
                    g3l_seat_rate_dps=max(orig_cfg.g3l_seat_rate_dps, 13.0),
                    g2_tau_leak_s=(60.0 if post_flat else orig_cfg.g2_tau_leak_s),
                    g2_ki=g2_ki_eff,
                    g2_u_max_rad=(0.16 if post_flat else max(orig_cfg.g2_u_max_rad, 0.14)),
                    a1_short_g2_u_max_rad=(0.16 if post_flat else max(orig_cfg.a1_short_g2_u_max_rad, 0.15)),
                    heavy_g2_u_max_rad=(0.16 if post_flat else max(orig_cfg.heavy_g2_u_max_rad, 0.15)),
                    g3l_enter_roll_deg=max(orig_cfg.g3l_enter_roll_deg, 1.85),
                    g3l_pre_roll_deg=max(orig_cfg.g3l_pre_roll_deg, 2.30),
                    heavy_g3l_enter_roll_deg=max(orig_cfg.heavy_g3l_enter_roll_deg, 2.10),
                    heavy_g3l_pre_roll_deg=max(orig_cfg.heavy_g3l_pre_roll_deg, 2.50),
                )
                try:
                    return self._pre_control_update_core(ctrl, data, st, dt)
                finally:
                    self.cfg = orig_cfg
        return self._pre_control_update_core(ctrl, data, st, dt)

    def _pre_control_update_core(self, ctrl, data: mujoco.MjData, st: dict, dt: float):
        """
        Core pre-control update for POST_HO_SETTLE and RELEASE_CLEANUP -> INACTIVE(wide).
        """
        self._tick_u_trim = 0.0
        self._tick_in_stage4 = False
        self._tick_trail_out_z_mm = float("nan")
        self._tick_dt = dt

        # Update INACTIVE(WIDE) -> INACTIVE(NARROW) only once feet physically settle narrow (< 0.34 m) in double support
        if self.mode == "INACTIVE" and self.stance_state == "WIDE" and not self._yield_relax_active:
            if ctrl.step_state == "IDLE" and st["support_valid"] and len(st["supporting_feet"]) == 2:
                sw_m = self._physical_stance_width_m(data)
                if sw_m is not None and sw_m < 0.34:
                    self.stance_state = "NARROW"
                    self._reset_wide_stance_ankle_lpf()
                    self._contact_loss_s = {"right": 0.0, "left": 0.0}
                    self._unload_confirm_s = {"right": 0.0, "left": 0.0}
                    self._single_sup_s = 0.0
                    self._held_lat_cop = None
                    self._cop_hold_active = False
                    self._cop_resume_s_elapsed = -1.0
                    self._cop_cont_mode = "NORMAL"
            return

        # Smooth kp_hip_cop_y cosine ramp during RELEASE_CLEANUP (atomic fold already completed)
        if self.mode == "RELEASE_CLEANUP":
            if ctrl.step_state != "IDLE":
                return
            self._release_elapsed_s += max(0.0, dt)
            s_rel = min(1.0, self._release_elapsed_s / max(self.cfg.release_ramp_T_s, 1e-6))
            w_rel = 0.5 * (1.0 - math.cos(math.pi * s_rel))
            self._release_kp_scale = float((1.0 - w_rel) * self.cfg.kp_hip_cop_y_scale + w_rel * 1.0)
            if s_rel >= 1.0 - 1e-9:
                self.mode = "INACTIVE"
                self.stance_state = "WIDE"
                self._release_kp_scale = 1.0
                self._contact_loss_s = {"right": 0.0, "left": 0.0}
                self._unload_confirm_s = {"right": 0.0, "left": 0.0}
                self._single_sup_s = 0.0
                self._retire_count += 1
            return

        if not self.post_ho_armed or self._t_ho is None:
            return

        sim_t = float(data.time)
        t_since_ho = sim_t - self._t_ho

        # Transition HANDOFF_BLEND -> POST_HO_SETTLE once cosine blend finishes
        if self.mode == "HANDOFF_BLEND" and t_since_ho >= self.cfg.blend_T_s - 1e-9:
            self.mode = "POST_HO_SETTLE"

        if t_since_ho < self.cfg.blend_T_s - 1e-9:
            return

        # Never mutate nominal_pose or settling state if balance.py is stepping
        if ctrl.step_state != "IDLE":
            return

        # Track post-blend double-support streak for M46 knee equalization
        if st["fz_left"] > 20.0 and st["fz_right"] > 20.0:
            self._post_blend_ds_s += dt
        else:
            self._post_blend_ds_s = 0.0

        # M46 Knee Equalization (50 ms DS -> 0.75 s cosine)
        if self._knee_eq_t0 is None and self._post_blend_ds_s >= self.cfg.eq_knees_ds_s - 1e-9:
            self._knee_eq_t0 = sim_t
            self._knee_eq_rk0 = float(ctrl.nominal_pose["right_knee_act"])
            self._knee_eq_lk0 = float(ctrl.nominal_pose["left_knee_act"])
            self._knee_eq_tgt = 0.5 * (self._knee_eq_rk0 + self._knee_eq_lk0)
        if self._knee_eq_t0 is not None and not self._knee_eq_done:
            s_eq = min(1.0, max(0.0, (sim_t - self._knee_eq_t0) / max(self.cfg.eq_knees_T_s, 1e-6)))
            ke_a = 0.5 * (1.0 - math.cos(math.pi * s_eq))
            ctrl.nominal_pose["right_knee_act"] = float((1.0 - ke_a) * self._knee_eq_rk0 + ke_a * self._knee_eq_tgt)
            ctrl.nominal_pose["left_knee_act"] = float((1.0 - ke_a) * self._knee_eq_lk0 + ke_a * self._knee_eq_tgt)
            if s_eq >= 1.0 - 1e-9:
                self._knee_eq_done = True

        # Deferred Stage-2a snapshot guard (Rev 2.1 Sec. 6.4):
        # If |fy_lpf| >= 15 N on POST_HO_SETTLE entry, wait for sustained 100 ms < 15 N (bounded by 1.5 s timeout).
        # On all single pushes, |fy_lpf| < 15 N immediately -> zero delay, exact parity.
        if not self._stage2_init and not self._parity_active:
            fy_mag = abs(float(self.observer.fy_lpf))
            if (not self._stage2_defer_active) and fy_mag >= self.cfg.retire_fy_max_N:
                self._stage2_defer_active = True
                self._stage2_defer_s = 0.0
                self._stage2_quiet_s = 0.0
            if self._stage2_defer_active:
                self._stage2_defer_s += max(0.0, dt)
                if fy_mag < self.cfg.retire_fy_max_N:
                    self._stage2_quiet_s += max(0.0, dt)
                else:
                    self._stage2_quiet_s = 0.0
                if (
                    self._stage2_quiet_s < self.cfg.stage2_defer_quiet_s - 1e-9
                    and self._stage2_defer_s < self.cfg.stage2_defer_timeout_s - 1e-9
                ):
                    return
                self._stage2_defer_active = False

        # Initialize Stage 2/3/4 geometry targets once at t_ho + blend_T (or after deferred quiet window)
        if not self._stage2_init:
            self._stage2_init = True
            self._g3_ramp_t0 = sim_t
            self._g3_lhr0 = float(ctrl.nominal_pose["left_hip_roll_act"])
            self._g3_rhr0 = float(ctrl.nominal_pose["right_hip_roll_act"])
            self._g3_lar0 = float(ctrl.nominal_pose["left_ankle_roll_act"])
            self._g3_rar0 = float(ctrl.nominal_pose["right_ankle_roll_act"])

            th_pb = self._compute_theta_sym_from_stance(data)
            self._g3_lhr_tgt = float(+th_pb)
            self._g3_rhr_tgt = float(-th_pb)
            lar_flat, rar_flat = self._solve_flat_ankle_roll_3d(data, self._g3_lhr_tgt, self._g3_rhr_tgt)
            self._g3_lar_tgt = float(lar_flat)
            self._g3_rar_tgt = float(rar_flat)

            self._g2_u = 0.0
            self._g2_settle_s = 0.0

            self._g3l_cur_ar = self._g3_lar0 if self.trail_side == "left" else self._g3_rar0
            self._g3l_gate_s = 0.0
            self._g3l_engaged = False
            self._g3l_seating = False
            self._g3l_done = False
            self._g3l_emg_l_s = 0.0
            self._g3l_emg_r_s = 0.0
            self._g3l_emg_roll_s = 0.0
            self._lpf_state = "OFF"
            self._lpf_delta_filt = 0.0
            self._lpf_blend_s = 0.0
            self._lpf_prev_applied = None

        # Stage 2a: G1 SYM100_POST hips + G3 geometric stepping-foot ankle nominal (1.50 s ramp)
        s_r = min(1.0, max(0.0, (sim_t - self._g3_ramp_t0) / max(self.cfg.g1_g3_ramp_T_s, 1e-6)))
        ctrl.nominal_pose["left_hip_roll_act"] = float((1.0 - s_r) * self._g3_lhr0 + s_r * self._g3_lhr_tgt)
        ctrl.nominal_pose["right_hip_roll_act"] = float((1.0 - s_r) * self._g3_rhr0 + s_r * self._g3_rhr_tgt)
        if self.out_side == "right":
            ctrl.nominal_pose["right_ankle_roll_act"] = float((1.0 - s_r) * self._g3_rar0 + s_r * self._g3_rar_tgt)
        else:
            ctrl.nominal_pose["left_ankle_roll_act"] = float((1.0 - s_r) * self._g3_lar0 + s_r * self._g3_lar_tgt)

        pelvis_rot = data.xmat[self.pelvis_id].reshape(3, 3)
        roll_abs = float(np.arctan2(-pelvis_rot[1, 2], pelvis_rot[2, 2]))
        omega_w = pelvis_rot @ data.qvel[3:6]
        rvel = float(omega_w[0])
        com_vy = float(st["com_vel"][1])
        fz_l = float(st["fz_left"])
        fz_r = float(st["fz_right"])

        # Stage 2b: G2_R1_PARA pelvis-roll integral trim (naturally odd/symmetric in roll)
        heavy_ob_post = (
            self._fx_pre_latched
            and (not self._parity_active)
            and abs(self._fx_pre_N) > self.cfg.heavy_oblique_fx_gate_N
        )
        _a1_g2_boost = (
            (not self._parity_active)
            and (not self._launched_from_wide)
            and (self._a1_short_skip or self._a1_obs_end_before_sw2)
        )
        g2_u_max_eff = (
            (self.cfg.heavy_s3_g2_u_max_rad if self._e3_s3_done else self.cfg.heavy_g2_u_max_rad)
            if heavy_ob_post
            else (self.cfg.a1_short_g2_u_max_rad if _a1_g2_boost else self.cfg.g2_u_max_rad)
        )
        if (not self._parity_active) and self._d4_mid_latched and _a1_g2_boost and (not heavy_ob_post):
            g2_u_max_eff = max(g2_u_max_eff, self.cfg.heavy_s3_g2_u_max_rad)
        is_settled = (
            ctrl.step_state == "IDLE"
            and fz_l >= self.cfg.g2_fz_min_N
            and fz_r >= self.cfg.g2_fz_min_N
            and abs(rvel) <= self.cfg.g2_rvel_max_rps
            and abs(com_vy) <= self.cfg.g2_vy_max_mps
            and abs(roll_abs) <= self.cfg.g2_roll_max_rad
        )
        if is_settled:
            self._g2_settle_s += dt
        else:
            self._g2_settle_s = 0.0

        if dt > 0.0:
            if self._g2_settle_s >= self.cfg.g2_settle_s - 1e-9:
                u_i = self._g2_u * math.exp(-dt / self.cfg.g2_tau_leak_s)
                at_hi = u_i >= g2_u_max_eff - 1e-9 and roll_abs > 0.0
                at_lo = u_i <= -g2_u_max_eff + 1e-9 and roll_abs < 0.0
                if not (at_hi or at_lo):
                    u_i = float(np.clip(u_i + self.cfg.g2_ki * roll_abs * dt, -g2_u_max_eff, g2_u_max_eff))
                self._g2_u = u_i
            else:
                self._g2_u *= math.exp(-dt / max(2.0, self.cfg.g2_tau_leak_s))
        self._tick_u_trim = self._g2_u

        # Stage 3 & 4: G3-L4 roll-gated soft trailing-ankle flattening
        if s_r >= 1.0 - 1e-9:
            self._tick_in_stage4 = True
            trail_out_z = self._sole_outer_edge_z_mm(data, self.trail_side)
            self._tick_trail_out_z_mm = trail_out_z
            trail_ar_name = f"{self.trail_side}_ankle_roll_act"
            trail_ar_ai = self.act_map[trail_ar_name]
            trail_ar0 = self._g3_lar0 if self.trail_side == "left" else self._g3_rar0
            trail_ar_tgt = self._g3_lar_tgt if self.trail_side == "left" else self._g3_rar_tgt
            t_trail_ar = float(data.actuator_force[trail_ar_ai])
            _, _, _, _, _, _, l_mask, r_mask = self._measure_foot_forces_xy_z(data)
            l_lost = (l_mask == "NONE")
            r_lost = (r_mask == "NONE")

            if heavy_ob_post:
                g3l_enter_roll_deg = self.cfg.heavy_g3l_enter_roll_deg
                g3l_pre_roll_deg = self.cfg.heavy_g3l_pre_roll_deg
            else:
                g3l_enter_roll_deg = (
                    self.cfg.wide_g3l_enter_roll_deg if self._launched_from_wide else self.cfg.g3l_enter_roll_deg
                )
                g3l_pre_roll_deg = (
                    self.cfg.wide_g3l_pre_roll_deg if self._launched_from_wide else self.cfg.g3l_pre_roll_deg
                )
            if (not self._parity_active) and self._d4_mid_latched:
                g3l_enter_roll_deg = max(g3l_enter_roll_deg, self.cfg.heavy_g3l_enter_roll_deg)
                g3l_pre_roll_deg = max(g3l_pre_roll_deg, self.cfg.heavy_g3l_pre_roll_deg)
            enter_ok = (
                ctrl.step_state == "IDLE"
                and fz_l >= self.cfg.g3l_enter_fz_N
                and fz_r >= self.cfg.g3l_enter_fz_N
                and abs(roll_abs) <= math.radians(g3l_enter_roll_deg)
                and abs(rvel) <= self.cfg.g3l_enter_rvel_rps
                and abs(com_vy) <= self.cfg.g3l_enter_vy_mps
            )
            pre_hold_ok = (
                ctrl.step_state == "IDLE"
                and fz_l >= self.cfg.g3l_enter_fz_N
                and fz_r >= self.cfg.g3l_enter_fz_N
                and abs(roll_abs) <= math.radians(g3l_pre_roll_deg)
                and abs(rvel) <= self.cfg.g3l_pre_rvel_rps
                and abs(com_vy) <= self.cfg.g3l_pre_vy_mps
            )

            self._g3l_emg_l_s = (self._g3l_emg_l_s + dt) if (fz_l < self.cfg.g3l_emg_fz_N or l_lost) else 0.0
            self._g3l_emg_r_s = (self._g3l_emg_r_s + dt) if (fz_r < self.cfg.g3l_emg_fz_N or r_lost) else 0.0
            self._g3l_emg_roll_s = (self._g3l_emg_roll_s + dt) if (abs(roll_abs) > math.radians(self.cfg.g3l_emg_roll_deg)) else 0.0

            emg_trip = (
                ctrl.step_state != "IDLE"
                or self._g3l_emg_l_s >= self.cfg.g3l_emg_persist_s - 1e-9
                or self._g3l_emg_r_s >= self.cfg.g3l_emg_persist_s - 1e-9
                or self._g3l_emg_roll_s >= self.cfg.g3l_emg_persist_s - 1e-9
            )

            if not self._g3l_engaged:
                if enter_ok:
                    self._g3l_gate_s += dt
                    if self._g3l_gate_s >= self.cfg.g3l_enter_hold_s - 1e-9:
                        self._g3l_engaged = True
                        if self._g3l_start_t is None:
                            self._g3l_start_t = sim_t
                else:
                    self._g3l_gate_s = 0.0
            else:
                if (not self._g3l_seating) and trail_out_z <= self.cfg.g3l_seat_outz_mm:
                    self._g3l_seating = True
                if self._g3l_seating:
                    if emg_trip and not self._g3l_done:
                        self._g3l_engaged = False
                        self._g3l_seating = False
                        self._g3l_gate_s = 0.0
                        self._g3l_emg_l_s = self._g3l_emg_r_s = self._g3l_emg_roll_s = 0.0
                        diff0 = trail_ar0 - self._g3l_cur_ar
                        if abs(diff0) > 1e-9:
                            self._g3l_cur_ar += math.copysign(min(abs(diff0), math.radians(self.cfg.g3l_emg_backoff_deg)), diff0)
                        self._g3l_emg_aborts += 1
                else:
                    if (not pre_hold_ok) and (not self._g3l_done):
                        self._g3l_engaged = False
                        self._g3l_gate_s = 0.0
                        self._g3l_pre_pauses += 1

            if self._g3l_engaged and dt > 0.0:
                in_grazing = self._g3l_seating and (abs(t_trail_ar) >= self.cfg.g3l_seat_trq_Nm)
                rate_rps = math.radians(self.cfg.g3l_seat_rate_dps if in_grazing else self.cfg.g3l_base_rate_dps)
                rem = trail_ar_tgt - self._g3l_cur_ar
                self._g3l_cur_ar += float(np.clip(rem, -rate_rps * dt, rate_rps * dt))
                if (not self._g3l_done) and abs(trail_ar_tgt - self._g3l_cur_ar) <= 1e-6:
                    self._g3l_done = True
                    self._g3l_done_t = sim_t

            ctrl.nominal_pose[trail_ar_name] = float(self._g3l_cur_ar)

            # Calm Retirement Gate (POST_HO_SETTLE -> RELEASE_CLEANUP -> INACTIVE(wide))
            if (not self._parity_active) and self._g3l_done and self._lpf_state == "DONE":
                retire_ok = (
                    ctrl.step_state == "IDLE"
                    and fz_l >= self.cfg.retire_fz_min_N
                    and fz_r >= self.cfg.retire_fz_min_N
                    and abs(roll_abs) <= math.radians(self.cfg.retire_roll_deg)
                    and abs(rvel) <= self.cfg.retire_rvel_rps
                    and abs(com_vy) <= self.cfg.retire_vy_mps
                    and abs(float(self.observer.fy_lpf)) <= self.cfg.retire_fy_max_N
                )
                if retire_ok:
                    self._retire_streak_s += max(0.0, dt)
                else:
                    self._retire_streak_s = 0.0

                if self._retire_streak_s >= self.cfg.retire_hold_s - 1e-9:
                    # Atomic bumpless fold of G2_R1_PARA + M54 into ctrl.nominal_pose (zero command jump)
                    self._fold_post_ho_offsets_into_nominal(ctrl)
                    self._clear_post_ho_runtime_state()
                    self.mode = "RELEASE_CLEANUP"
                    self.stance_state = "WIDE"
                    self._release_elapsed_s = 0.0
                    self._release_kp_scale = float(self.cfg.kp_hip_cop_y_scale)

    # ------------------------------------------------------------------
    # Post-Control Hook (runs after balance.py computes u_bal, before clamp)
    # ------------------------------------------------------------------
    def post_control_shape(
        self,
        ctrl,
        data: mujoco.MjData,
        st: dict,
        targets: np.ndarray,
        dt: float,
        pelvis_roll: float,
        roll_vel: float,
        gesture_offsets: Optional[dict] = None,
    ) -> np.ndarray:
        """
        Applies direction-agnostic recovery override (RECOVERY / HANDOFF_BLEND) or
        post-handoff shaping, plus Stage ZF-3 wide-stance sagittal bracing and C0
        predictive waist_roll / LAND_DS ankle_pitch / SWING_1 hip-pitch safety layers.
        Strictly a no-op when INACTIVE(NARROW) or parity-locked.
        """
        out = self._post_control_shape_core(
            ctrl, data, st, targets, dt, pelvis_roll, roll_vel, gesture_offsets=gesture_offsets
        )
        if self._parity_active:
            return out

        # Stage ZF-3 (CF-Z3): Wide-stance / HANDOFF_BLEND / POST_HO_SETTLE sagittal push bracing
        # Strictly gated on pure-lateral origin (|fx_pre| < 35 N) + sustained |fx_obs| >= 55 N & |fy_obs| < 35 N
        if ctrl.step_state == "IDLE":
            in_post_or_wide = (
                self.mode in ("HANDOFF_BLEND", "POST_HO_SETTLE", "RELEASE_CLEANUP")
                or (self.mode == "INACTIVE" and self.stance_state == "WIDE")
            )
            if not in_post_or_wide:
                self._cfz3_ws_sag_active = False
                self._cfz3_ws_sag_trig_t = 0.0
            else:
                fx_obs = float(self.observer.fx_lpf)
                fy_obs = float(self.observer.fy_lpf)
                if abs(self._fx_pre_N) < 35.0 and abs(fx_obs) >= 55.0 and abs(fy_obs) < 35.0:
                    self._cfz3_ws_sag_trig_t += dt
                    if self._cfz3_ws_sag_trig_t >= 0.016 - 1e-9:
                        self._cfz3_ws_sag_active = True
                        self._cfz3_ws_sag_calm_t = 0.0
                else:
                    self._cfz3_ws_sag_trig_t = max(0.0, self._cfz3_ws_sag_trig_t - 2.0 * dt)
                    if self._cfz3_ws_sag_active:
                        if abs(fx_obs) < 20.0:
                            self._cfz3_ws_sag_calm_t += dt
                            if self._cfz3_ws_sag_calm_t >= 0.25:
                                self._cfz3_ws_sag_active = False
                        else:
                            self._cfz3_ws_sag_calm_t = 0.0

                if self._cfz3_ws_sag_active:
                    rot = data.xmat[self.pelvis_id].reshape(3, 3)
                    pitch_rad = float(np.arcsin(np.clip(-rot[2, 0], -0.99, 0.99)))
                    omega_w = rot @ data.qvel[3:6]
                    pitch_vel = float(omega_w[1])
                    com_vx = float(st["com_vel"][0])
                    w_fx = float(np.clip((abs(fx_obs) - 20.0) / 50.0, 0.0, 1.0))
                    ap_add = float(np.clip(0.0018 * fx_obs + 0.35 * com_vx * w_fx, -0.22, 0.22))
                    hp_add = float(np.clip(0.0012 * fx_obs + 0.20 * com_vx * w_fx, -0.18, 0.18))
                    wp_add = float(
                        np.clip(
                            -0.0022 * fx_obs - 0.30 * com_vx * w_fx - 0.8 * pitch_rad * w_fx - 0.12 * pitch_vel * w_fx,
                            -0.28,
                            0.28,
                        )
                    )
                    hr_rol = float(np.clip(-1.6 * pelvis_roll - 0.22 * roll_vel, -0.20, 0.20)) * w_fx
                    ar_rol = float(np.clip(+1.2 * pelvis_roll + 0.16 * roll_vel, -0.16, 0.16)) * w_fx
                    for side in ("left", "right"):
                        ai_ap = self.act_map[f"{side}_ankle_pitch_act"]
                        ai_hp = self.act_map[f"{side}_hip_pitch_act"]
                        ai_hr = self.act_map[f"{side}_hip_roll_act"]
                        ai_ar = self.act_map[f"{side}_ankle_roll_act"]
                        out[ai_ap] = np.float32(np.clip(float(out[ai_ap]) + ap_add, -0.75, 0.75))
                        out[ai_hp] = np.float32(np.clip(float(out[ai_hp]) + hp_add, -1.30, 0.75))
                        out[ai_hr] = np.float32(np.clip(float(out[ai_hr]) + hr_rol, -0.58, 0.58))
                        out[ai_ar] = np.float32(np.clip(float(out[ai_ar]) + ar_rol, -0.38, 0.38))
                    ai_wp = self.act_map["waist_pitch_act"]
                    out[ai_wp] = np.float32(np.clip(float(out[ai_wp]) + wp_add, -0.40, 0.40))
                    if self.mode == "HANDOFF_BLEND" and self._t_ho is not None and abs(fx_obs) >= 40.0:
                        self._t_ho = min(float(data.time) - 0.08, self._t_ho + 0.95 * dt)

        # Stage ZF-3 (CF-Z1 + P4): C0 zero-jump waist_roll / LAND_DS ankle_pitch barriers & SWING_1 hip-pitch relief
        if self.mode in ("RECOVERY", "HANDOFF_BLEND"):
            # 1. C0 zero-jump predictive waist_roll boundary barrier
            wr_ai = self.act_map["waist_roll_act"]
            q_wr = float(data.qpos[self._wr_qadr])
            qd_wr = float(data.qvel[self._wr_dofadr])
            bwd_ob = bool(self._fx_pre_latched and (-95.0 <= float(self._fx_pre_N) <= -40.0))
            q0_e = 0.372 if bwd_ob else 0.362
            tau_e = 0.026 if bwd_ob else 0.030
            k_e = 5.5 if bwd_ob else 4.8
            q_pred = q_wr + tau_e * qd_wr
            u_wr = float(out[wr_ai])
            if q_pred > q0_e:
                u_max = 0.380 - k_e * (q_pred - q0_e)
                if u_wr > u_max:
                    out[wr_ai] = np.float32(max(-0.38, u_max))
            elif q_pred < -q0_e:
                u_min = -0.380 - k_e * (q_pred + q0_e)
                if u_wr < u_min:
                    out[wr_ai] = np.float32(min(0.38, u_min))

            # 2. Gentle SWING_1 forward hip-pitch relief (CF-Z1 + P4)
            fx_l = abs(float(self.observer.fx_lpf))
            fy_l = abs(float(self.observer.fy_lpf))
            fx_p = abs(float(self._fx_pre_N)) if self._fx_pre_latched else 0.0
            sw1_ap_trig = (
                (not self._sag_yield_launch)
                and (not self._cfz4_hf_ob)
                and (
                    (80.0 <= fx_p <= 185.0)
                    or (102.0 <= fx_l <= 185.0 and fy_l >= 92.0)
                )
            )
            sw1_yld_hf = bool(self._sag_yield_launch and self._a2_hf_active)
            if self._phase == "SWING_1" and (sw1_ap_trig or sw1_yld_hf):
                s_p = min(1.0, self._t_ph / max(self.cfg.T_sw1_s, 1e-6))
                w_hp = 0.5 * (1.0 - math.cos(math.pi * min(1.0, s_p / 0.50)))
                hp_deg = -4.0 if sw1_yld_hf else -2.8
                out_hp_ai = self.act_map[f"{self.out_side}_hip_pitch_act"]
                out[out_hp_ai] = np.float32(np.clip(float(out[out_hp_ai]) + w_hp * math.radians(hp_deg), -1.30, 0.75))

            # 3. C0 zero-jump LAND_DS ankle_pitch dorsiflexion boundary barrier
            if self._phase == "LAND_DS":
                hi_sag_imp = bool(
                    (self._fx_pre_latched and abs(float(self._fx_pre_N)) >= 111.0)
                    or self._cfz4_hf_ob
                )
                for side in ("left", "right"):
                    q_ap = float(data.qpos[self._qadrs[side][4]])
                    if hi_sag_imp and q_ap < -0.725:
                        qd_ap = float(data.qvel[self._dofadrs[side][4]])
                        q_ap_eff = q_ap + 0.015 * min(0.0, qd_ap)
                        if q_ap_eff < -0.735:
                            ap_ai = self._act_ids[side][4]
                            u_cur = float(out[ap_ai])
                            u_floor = min(0.75, u_cur + 24.0 * (-0.735 - q_ap_eff))
                            if q_ap_eff < -0.755:
                                u_floor = max(u_floor, min(0.75, -0.35 + 28.0 * (-0.755 - q_ap_eff)))
                            out[ap_ai] = np.float32(max(u_cur, u_floor))
                    elif q_ap < -0.760:
                        ap_ai = self._act_ids[side][4]
                        du_ap = min(0.75, 14.0 * (-0.760 - q_ap))
                        out[ap_ai] = np.float32(min(0.75, float(out[ap_ai]) + du_ap))

            # 4. P4 secondary SWING_1 hip-pitch relief (76-80 N or high-force 50-80 N)
            extra_sw1 = (
                self._phase == "SWING_1"
                and (not self._sag_yield_launch)
                and (not self._cfz4_hf_ob)
                and (
                    (76.0 <= fx_p < 80.0)
                    or (self._a2_hf_active and 50.0 <= fx_p < 80.0)
                )
            )
            if extra_sw1:
                s_p = min(1.0, self._t_ph / max(self.cfg.T_sw1_s, 1e-6))
                w_hp = 0.5 * (1.0 - math.cos(math.pi * min(1.0, s_p / 0.50)))
                out_hp_ai = self.act_map[f"{self.out_side}_hip_pitch_act"]
                out[out_hp_ai] = np.float32(np.clip(float(out[out_hp_ai]) + w_hp * math.radians(-2.8), -1.30, 0.75))

        return out

    def _post_control_shape_core(
        self,
        ctrl,
        data: mujoco.MjData,
        st: dict,
        targets: np.ndarray,
        dt: float,
        pelvis_roll: float,
        roll_vel: float,
        gesture_offsets: Optional[dict] = None,
    ) -> np.ndarray:
        """
        Core direction-agnostic recovery override (RECOVERY / HANDOFF_BLEND) or
        post-handoff shaping (M48 CoP continuity, M54 ap_eq_comp, G3-L4 trailing-ankle LPF,
        and G2_R1_PARA trim). Strictly a no-op when INACTIVE(NARROW) or RELEASE_CLEANUP(NARROW).
        """
        if self.mode in ("INACTIVE", "RELEASE_CLEANUP"):
            # In WIDE stance (INACTIVE(WIDE) / RELEASE_CLEANUP), run companion M48
            # brief-loss (< 10 ms) CoP continuity paired with M47. Strictly a no-op during
            # normal double support and strictly skipped in INACTIVE(NARROW). G2/M54/G3-L4 remain off.
            if self.stance_state == "WIDE":
                self._update_post_ho_cop_continuity(
                    ctrl, st, targets, dt, pelvis_roll, roll_vel, gesture_offsets, apply_override=True
                )
            # G3-P2-D2c: Bumpless 50 ms ankle-roll feedback LPF strictly in INACTIVE(WIDE) + IDLE
            if self.mode == "INACTIVE" and self.stance_state == "WIDE" and ctrl.step_state == "IDLE":
                self._apply_wide_stance_ankle_lpf(ctrl, targets, dt)
            else:
                self._reset_wide_stance_ankle_lpf()
            return targets

        self._reset_wide_stance_ankle_lpf()

        # 1. Active Recovery or Handoff Blend
        if self.mode in ("RECOVERY", "HANDOFF_BLEND"):
            u_bal = targets.copy()
            targets = self._compute_recovery_commands(ctrl, data, st, u_bal, dt)
            # If recovery just transitioned into HANDOFF_BLEND on this tick, also initialize held CoP
            if self.post_ho_armed:
                self._update_post_ho_cop_continuity(ctrl, st, targets, dt, pelvis_roll, roll_vel, gesture_offsets, apply_override=False)
            return targets

        # 2. POST_HO_SETTLE shaping
        # 2a. M48 Brief-Loss CoP Continuity (<10 ms single-foot contact flicker)
        self._update_post_ho_cop_continuity(ctrl, st, targets, dt, pelvis_roll, roll_vel, gesture_offsets, apply_override=True)

        # 2b. M54 Ankle-Pitch Equalization Compensation (-0.50 * delta_knee_nom)
        if self.cfg.ap_eq_comp_gain != 0.0 and ctrl.step_state == "IDLE":
            if self._ap_eq_k0 is None:
                self._ap_eq_k0 = (
                    float(ctrl.nominal_pose["right_knee_act"]),
                    float(ctrl.nominal_pose["left_knee_act"]),
                )
            d_rk = float(ctrl.nominal_pose["right_knee_act"]) - self._ap_eq_k0[0]
            d_lk = float(ctrl.nominal_pose["left_knee_act"]) - self._ap_eq_k0[1]
            for nm, dk in (("right_ankle_pitch_act", d_rk), ("left_ankle_pitch_act", d_lk)):
                ai = self.act_map[nm]
                targets[ai] = np.float32(float(targets[ai]) - self.cfg.ap_eq_comp_gain * dk)

        # 2c. G3-L4 First-Order LPF on trailing ankle ONLY (tau=50ms, bumpless <=2mm, 300ms C1 blend-out)
        if self._tick_in_stage4:
            trail_ar_name = f"{self.trail_side}_ankle_roll_act"
            ar_id = self.act_map[trail_ar_name]
            nom_ar = float(ctrl.nominal_pose[trail_ar_name])
            u_ar_bal = float(targets[ar_id])
            delta_raw = u_ar_bal - nom_ar
            delta_applied = delta_raw

            if self._lpf_state == "OFF":
                if self._g3l_engaged and self._tick_trail_out_z_mm <= self.cfg.g3l_lpf_activate_outz_mm:
                    self._lpf_delta_filt = delta_raw
                    self._lpf_state = "ACTIVE"
                    delta_applied = self._lpf_delta_filt
                    self._lpf_init_jump_deg = abs(math.degrees(delta_applied - delta_raw))
            elif self._lpf_state == "ACTIVE":
                alpha = 1.0 - math.exp(-dt / self.cfg.g3l_lpf_tau_s) if dt > 0.0 else 0.0
                self._lpf_delta_filt = (1.0 - alpha) * self._lpf_delta_filt + alpha * delta_raw
                delta_applied = self._lpf_delta_filt
                if self._g3l_done:
                    self._lpf_state = "BLEND_OUT"
                    self._lpf_blend_s = 0.0
            elif self._lpf_state == "BLEND_OUT":
                alpha = 1.0 - math.exp(-dt / self.cfg.g3l_lpf_tau_s) if dt > 0.0 else 0.0
                self._lpf_delta_filt = (1.0 - alpha) * self._lpf_delta_filt + alpha * delta_raw
                self._lpf_blend_s += dt
                s_b = min(1.0, self._lpf_blend_s / max(self.cfg.g3l_lpf_blend_out_s, 1e-6))
                w_filt = 0.5 * (1.0 + math.cos(math.pi * s_b))
                delta_applied = w_filt * self._lpf_delta_filt + (1.0 - w_filt) * delta_raw
                if self._lpf_prev_applied is not None:
                    self._lpf_max_blendout_du_deg = max(
                        self._lpf_max_blendout_du_deg,
                        abs(math.degrees(delta_applied - self._lpf_prev_applied)),
                    )
                if s_b >= 1.0 - 1e-9:
                    self._lpf_state = "DONE"
            else:
                delta_applied = delta_raw

            self._lpf_prev_applied = delta_applied
            targets[ar_id] = np.float32(nom_ar + delta_applied)

        # 2d. G2_R1_PARA 1:1 leg parallelogram trim (+u hips / -u ankles)
        if self._tick_u_trim != 0.0:
            u_t = self._tick_u_trim
            targets[self.act_map["left_hip_roll_act"]] = np.float32(float(targets[self.act_map["left_hip_roll_act"]]) + u_t)
            targets[self.act_map["right_hip_roll_act"]] = np.float32(float(targets[self.act_map["right_hip_roll_act"]]) + u_t)
            targets[self.act_map["left_ankle_roll_act"]] = np.float32(float(targets[self.act_map["left_ankle_roll_act"]]) - u_t)
            targets[self.act_map["right_ankle_roll_act"]] = np.float32(float(targets[self.act_map["right_ankle_roll_act"]]) - u_t)

        return targets

    # ------------------------------------------------------------------
    # Internal: M48 CoP Continuity Helper
    # ------------------------------------------------------------------
    def _update_post_ho_cop_continuity(
        self,
        ctrl,
        st: dict,
        targets: np.ndarray,
        dt: float,
        pelvis_roll: float,
        roll_vel: float,
        gesture_offsets: Optional[dict],
        apply_override: bool,
    ):
        if ctrl.step_state != "IDLE":
            self._cop_hold_active = False
            self._cop_resume_s_elapsed = -1.0
            self._cop_cont_mode = "NORMAL"
            return

        sup_feet = st["supporting_feet"]
        sup_valid = bool(st["support_valid"])
        cop_valid = bool(st["cop_valid"])
        fz_total = float(st["fz_total"])

        if sup_valid and ctrl._ctrl_support_center is not None and ctrl._cop_filt is not None:
            support_center = ctrl._ctrl_support_center
            cop_des = ctrl._last_cop_des
            cop_fb_y = float((cop_des[1] - ctrl._cop_filt[1]) + ctrl.ki_cop_trim * ctrl._cop_trim[1])
            fz_eff = max(250.0, fz_total) if cop_valid else (ctrl.total_mass * ctrl.gravity)
            kp_ank_r_sum = max(
                1.0,
                float(ctrl.act_kp[self.act_map["right_ankle_roll_act"]] + ctrl.act_kp[self.act_map["left_ankle_roll_act"]]),
            )
            u_ff_roll = float(-(fz_eff / kp_ank_r_sum) * (cop_des[1] - support_center[1]) * 0.60)
            kp_hip_eff = self.get_effective_kp_hip_cop_y(ctrl.kp_hip_cop_y)
            kp_cop_eff = float(ctrl.kp_cop_y * self.cfg.kp_cop_y_scale)
            cur_lat = np.array([
                u_ff_roll - kp_cop_eff * cop_fb_y,
                1.25 * (cop_des[1] - support_center[1]) + kp_hip_eff * cop_fb_y,
                0.85 * (cop_des[1] - support_center[1]) + 0.35 * cop_fb_y,
            ], dtype=np.float64)
        else:
            cur_lat = np.zeros(3, dtype=np.float64)

        if not apply_override:
            if sup_valid and len(sup_feet) == 2:
                self._held_lat_cop = cur_lat.copy()
            return

        if sup_valid and len(sup_feet) == 2:
            if self._cop_hold_active:
                self._cop_hold_active = False
                self._cop_resume_s_elapsed = 0.0
            if 0.0 <= self._cop_resume_s_elapsed < self.cfg.cop_resume_s - 1e-9 and self._held_lat_cop is not None:
                self._cop_resume_s_elapsed += dt
                s_res = min(1.0, self._cop_resume_s_elapsed / max(1e-6, self.cfg.cop_resume_s))
                w_res = 0.5 * (1.0 - math.cos(math.pi * s_res))
                eff_lat = (1.0 - w_res) * self._held_lat_cop + w_res * cur_lat
                self._cop_cont_mode = "RESUME"
                if self._cop_resume_s_elapsed >= self.cfg.cop_resume_s - 1e-9:
                    self._cop_resume_s_elapsed = -1.0
            else:
                eff_lat = cur_lat
                self._held_lat_cop = cur_lat.copy()
                self._cop_cont_mode = "NORMAL"
        elif sup_valid and len(sup_feet) == 1:
            lost_side = "right" if sup_feet[0] == "left" else "left"
            loss_s = self._contact_loss_s[lost_side]
            if (
                (self._cop_hold_active or loss_s > 0.0)
                and self._single_sup_s < self.cfg.swing_debounce_s - 1e-9
                and loss_s < self.cfg.swing_debounce_s - 1e-9
                and self._held_lat_cop is not None
            ):
                self._cop_hold_active = True
                self._cop_resume_s_elapsed = -1.0
                eff_lat = self._held_lat_cop
                self._cop_cont_mode = "HOLD"
            else:
                self._cop_hold_active = False
                self._cop_resume_s_elapsed = -1.0
                eff_lat = cur_lat
                self._cop_cont_mode = "SINGLE_SUP"
        else:
            self._cop_hold_active = False
            self._cop_resume_s_elapsed = -1.0
            eff_lat = cur_lat
            self._cop_cont_mode = "AIR"

        if self._cop_cont_mode in ("HOLD", "RESUME"):
            sup_y = float(ctrl._ctrl_support_center[1]) if ctrl._ctrl_support_center is not None else float(st["support_center"][1])
            com_err_y = float(st["com"][1] - sup_y)
            com_vel_y = float(st["com_vel"][1])
            cmd_roll = float(np.clip(eff_lat[0] - 0.12 * com_vel_y + ctrl.kp_roll * pelvis_roll + ctrl.kd_roll * roll_vel, -0.38, 0.38))
            hip_r = float(np.clip(-2.0 * pelvis_roll - 0.18 * roll_vel + eff_lat[1], -0.45, 0.45))
            waist_r = float(np.clip(-1.6 * pelvis_roll - 0.18 * roll_vel + eff_lat[2] + 1.2 * com_err_y + 0.18 * com_vel_y, -0.38, 0.38))
            for nm, off in (
                ("right_ankle_roll_act", cmd_roll),
                ("left_ankle_roll_act", cmd_roll),
                ("right_hip_roll_act", hip_r),
                ("left_hip_roll_act", hip_r),
                ("waist_roll_act", waist_r),
            ):
                ai = self.act_map[nm]
                val = float(ctrl.nominal_pose.get(nm, 0.0)) + off
                if gesture_offsets and nm in gesture_offsets:
                    val += float(gesture_offsets[nm])
                targets[ai] = np.float32(val)

    # ------------------------------------------------------------------
    # Internal: Direction-Agnostic Multi-Step Recovery State Machine
    # ------------------------------------------------------------------
    def _compute_recovery_commands(self, ctrl, data: mujoco.MjData, st: dict, u_bal: np.ndarray, dt: float) -> np.ndarray:
        """
        Computes direction-agnostic multi-step lateral recovery commands, wrapped with
        Stage ZF-3 prompt stall-breaker latching, marginal oblique Step-2 reach cap,
        LAND_2 chatter-breaker LPF, and high-force oblique yaw damping & ankle_roll barrier.
        """
        if self._parity_active:
            return self._compute_recovery_commands_core(ctrl, data, st, u_bal, dt)

        vx_now = abs(float(st["com_vel"][0]))
        is_hf_ob = bool(self._cfz4_hf_ob)
        is_140b = bool(is_hf_ob and self._fx_pre_latched and self._fx_pre_N < -90.0)
        is_140f = bool(is_hf_ob and self._fx_pre_latched and self._fx_pre_N > 90.0)

        # Prompt _d4_mid_latched (P4 + CF-Z6) to prevent post-push inward stance creep
        if self._phase == "LAND_DS" and self._seq == "LAND_2" and self._t_ho is None and (not self._e3_s4_done):
            if self._sag_yield_launch and self.observer.push_ended and self._d4_post_push_land2_s > 0.15:
                self._d4_mid_latched = True
            elif is_140b and self.observer.push_ended and self._d4_post_push_land2_s > 0.10:
                self._d4_mid_latched = True
            elif is_140f and self.observer.push_ended and self._d4_post_push_land2_s > 0.55 and vx_now <= 0.14:
                self._d4_mid_latched = True

            if (
                self._e3_s3_done
                and (not self._e3_s4_active)
                and (not self._a1_short_skip)
                and self.observer.push_ended
                and self._fx_pre_latched
                and (-100.0 <= self._fx_pre_N <= -78.0)
                and self._e3_post_t >= self.cfg.e3_s3_blend_s
            ):
                self._d4_mid_latched = True
            elif (
                self._fx_pre_latched
                and (32.0 < self._fx_pre_N < 95.0)
                and (not self._a1_short_skip)
                and self.observer.push_ended
                and self._d4_post_push_land2_s > 0.65
                and vx_now <= 0.12
            ):
                self._d4_mid_latched = True

        # Evaluate CF-Z6 staggered-foot limit-cycle chatter guard prior to core execution
        chatter_guard = (
            self._phase == "LAND_DS"
            and self._seq == "LAND_2"
            and self._t_ho is None
            and self._d4_mid_latched
            and (not self._e3_s4_done)
            and (not self._e3_s3_active)
            and (not self._e3_s4_active)
            and self.observer.push_ended
            and (
                (self._e3_s3_done and (not self._a1_short_skip) and self._fx_pre_latched and (-100.0 <= self._fx_pre_N <= -78.0))
                or ((self._a1_short_skip or self._sag_yield_launch) and self._t_seq >= 0.45 and vx_now <= 0.08)
            )
        )

        # P4 marginal backward oblique Step-2 reach cap (e.g. 90N 60d -X+Y)
        is_90_marg = bool(
            self._fx_pre_latched
            and (-55.0 <= self._fx_pre_N <= -35.0)
            and abs(float(self.observer.fy_lpf)) < 85.0
        )
        if is_90_marg:
            orig_cfg = self.cfg
            self.cfg = replace(orig_cfg, adapt_u_hi_mag=0.50, out_hr_step2_sw_mag=0.50)
            try:
                u = self._compute_recovery_commands_core(ctrl, data, st, u_bal, dt).astype(np.float64)
            finally:
                self.cfg = orig_cfg
        else:
            u = self._compute_recovery_commands_core(ctrl, data, st, u_bal, dt).astype(np.float64)

        # CF-Z4 baseline yaw damping strictly on _cfz4_hf_ob
        if is_hf_ob and self._phase == "LAND_DS" and self._t_ho is None:
            rot = data.xmat[self.pelvis_id].reshape(3, 3)
            yaw_rad = float(np.arctan2(rot[1, 0], rot[0, 0]))
            yaw_vel = float((rot @ data.qvel[3:6])[2])
            hy_cmd = float(np.clip(-0.80 * yaw_rad - 0.14 * yaw_vel, -0.52, 0.52))
            out_hy = self._act_ids[self.out_side][0]
            tr_hy = self._act_ids[self.trail_side][0]
            if self._seq in ("M30_BASE", "LAND_2") and (not self._e3_s3_active) and (not self._e3_s4_active):
                u[out_hy] = hy_cmd
                u[tr_hy] = hy_cmd

        # CF-Z6 LAND_2 chatter-breaker midpoint pitch & 25 ms LPF
        if chatter_guard and self._t_ho is None:
            out = self.out_side
            trail = self.trail_side
            out_hy, out_hr, out_hp, out_k, out_ap, out_ar = self._act_ids[out]
            tr_hy, tr_hr, tr_hp, tr_k, tr_ap, tr_ar = self._act_ids[trail]
            out_sid = self.r_sole_id if out == "right" else self.l_sole_id
            tr_sid = self.l_sole_id if trail == "left" else self.r_sole_id
            out_sx = float(data.site_xpos[out_sid, 0])
            tr_sx = float(data.site_xpos[tr_sid, 0])
            com_x = float(st["com"][0])
            com_vx = float(st["com_vel"][0])
            rot = data.xmat[self.pelvis_id].reshape(3, 3)
            pitch_rad = float(np.arcsin(np.clip(-rot[2, 0], -0.99, 0.99)))
            pitch_vel = float(data.qvel[4])
            x_mid = 0.5 * (tr_sx + out_sx) - 0.01
            if self._cfz6_u_lpf is None:
                self._cfz6_u_lpf = u.copy()
            push_x_m = float(np.clip(1.4 * pitch_rad + 0.25 * pitch_vel + 2.0 * (com_x - x_mid) + 0.55 * com_vx, -0.55, 0.55))
            u[out_hp] = float(np.clip(-0.50 * u[out_k] + push_x_m, -1.30, 0.75))
            u[out_ap] = float(np.clip(-0.50 * u[out_k] + 1.8 * (com_x - x_mid) + 0.45 * com_vx + 0.6 * pitch_rad + 0.10 * pitch_vel, -0.75, 0.75))
            u[tr_hp] = float(np.clip(-0.52 * u[tr_k] + 0.5 * push_x_m + 0.5 * pitch_rad, -1.30, 0.75))
            u[tr_ap] = float(np.clip(-0.48 * u[tr_k] + 0.4 * (1.8 * (com_x - x_mid) + 0.45 * com_vx + 0.6 * pitch_rad), -0.75, 0.75))
            alpha_f = 1.0 - math.exp(-dt / 0.025)
            for ai in (out_hr, out_hp, out_k, out_ap, out_ar, tr_hr, tr_hp, tr_k, tr_ap, tr_ar):
                self._cfz6_u_lpf[ai] = (1.0 - alpha_f) * self._cfz6_u_lpf[ai] + alpha_f * u[ai]
                u[ai] = self._cfz6_u_lpf[ai]
        else:
            self._cfz6_u_lpf = None

        # P4 extended LAND_DS yaw damping & backward C0 predictive ankle_roll barrier on _cfz4_hf_ob
        if is_hf_ob and self._phase == "LAND_DS" and self._t_ho is None:
            rot = data.xmat[self.pelvis_id].reshape(3, 3)
            yaw_rad = float(np.arctan2(rot[1, 0], rot[0, 0]))
            yaw_vel = float((rot @ data.qvel[3:6])[2])
            out_hy = self._act_ids[self.out_side][0]
            tr_hy = self._act_ids[self.trail_side][0]
            if is_140f:
                hy_cmd = float(np.clip(-1.10 * yaw_rad - 0.18 * yaw_vel, -0.52, 0.52))
                if self._seq == "SWING_2":
                    u[tr_hy] = hy_cmd
                elif self._seq in ("M30_BASE", "TRAIL_PLACE", "TRANSFER_2", "LAND_2") and (not self._e3_s3_active) and (not self._e3_s4_active):
                    u[out_hy] = hy_cmd
                    u[tr_hy] = hy_cmd
            elif is_140b:
                hy_cmd = float(np.clip(-0.55 * yaw_rad - 0.12 * yaw_vel, -0.45, 0.45))
                if self._seq in ("M30_BASE", "TRAIL_PLACE", "TRANSFER_2", "LAND_2"):
                    u[out_hy] = hy_cmd
                    u[tr_hy] = hy_cmd
                for side in ("left", "right"):
                    q_ar = float(data.qpos[self._qadrs[side][5]])
                    qd_ar = float(data.qvel[self._dofadrs[side][5]])
                    q_p = q_ar + 0.022 * qd_ar
                    ai = self._act_ids[side][5]
                    if q_p > 0.365:
                        u[ai] = min(u[ai], max(-0.39, 0.39 - 11.0 * (q_p - 0.365)))
                    elif q_p < -0.365:
                        u[ai] = max(u[ai], min(0.39, -0.39 - 11.0 * (q_p + 0.365)))

        return u.astype(np.float32)

    def _finalize_hlm7_arm_stabilization(self, ctrl, u: np.ndarray, dt: float) -> np.ndarray:
        """
        Stage 4 HLM-7b (CF-H7-LOCK Component 3): pure-lateral LAND_DS inward ribcage
        shoulder-roll barrier & event-triggered hysteretic arm spike damper in native float64.
        """
        arm_ids = [ctrl.act_map[nm] for nm in self._HLM7_ARM_ACT_NAMES if nm in ctrl.act_map]
        avg_abs_fx_06_15 = (self._cfz4_pre_fx_sum / self._cfz4_pre_cnt) if self._cfz4_pre_cnt > 0 else 0.0
        is_pure_lat = bool(
            self._fx_pre_latched
            and (abs(self._fx_pre_N) <= 32.0)
            and (avg_abs_fx_06_15 <= 5.0)
        )
        if (
            self._parity_active
            or (not is_pure_lat)
            or self._sag_yield_launch
            or self.mode not in ("RECOVERY", "HANDOFF_BLEND")
            or self._phase != "LAND_DS"
        ):
            self._h7l_buf = np.array([u[i] for i in arm_ids], dtype=np.float64)
            self._h7l_active = [False] * len(arm_ids)
            return u.astype(np.float32)

        u[ctrl.act_map["right_shoulder_roll_act"]] = min(u[ctrl.act_map["right_shoulder_roll_act"]], -0.02)
        u[ctrl.act_map["left_shoulder_roll_act"]] = max(u[ctrl.act_map["left_shoulder_roll_act"]], +0.02)

        cur = np.array([u[i] for i in arm_ids], dtype=np.float64)
        if self._h7l_buf is None or len(self._h7l_buf) != len(arm_ids):
            self._h7l_buf = cur.copy()
            self._h7l_active = [False] * len(arm_ids)
            return u

        if len(self._h7l_active) != len(arm_ids):
            self._h7l_active = [False] * len(arm_ids)

        trig_r = math.radians(4.0)
        mx = math.radians(420.0) * dt
        a = 1.0 - math.exp(-dt / 0.012)
        for k, ai in enumerate(arm_ids):
            if (not self._h7l_active[k]) and abs(cur[k] - self._h7l_buf[k]) > trig_r:
                self._h7l_active[k] = True
            if self._h7l_active[k]:
                t = (1.0 - a) * self._h7l_buf[k] + a * cur[k]
                du = t - self._h7l_buf[k]
                if abs(du) > mx:
                    t = self._h7l_buf[k] + math.copysign(mx, du)
                u[ai] = t
                self._h7l_buf[k] = t
                if abs(cur[k] - t) <= 0.5 * mx:
                    self._h7l_active[k] = False
            else:
                self._h7l_buf[k] = cur[k]
        return u

    def _compute_recovery_commands_core(self, ctrl, data: mujoco.MjData, st: dict, u_bal: np.ndarray, dt: float) -> np.ndarray:
        s = float(self.step_dir)  # -1.0 (-Y push, right steps) | +1.0 (+Y push, left steps)
        out = self.out_side
        trail = self.trail_side
        sim_t = float(data.time)
        t_el = sim_t - self._t_onset

        # HLM-8 CF-H8-1: Accelerated PRE escalation when triggered by confirmed high-rate ball impulse
        if (not self._parity_active) and self._phase == "PRE" and self._h8_imp_latched:
            vy_out = s * float(st["com_vel"][1])
            if (t_el >= self.cfg.imp_obs_t_trig_s - 1e-9) and (
                vy_out >= 0.05 or abs(self._h8_imp_jy) >= self.cfg.imp_obs_j_min_Ns
            ):
                self._a2_hf_active = True
                t_trig_eff_orig = self.cfg.t_trig_s - self.cfg.a2_hf_t_shift_s
                if t_el < t_trig_eff_orig - 1e-9:
                    self._t_onset = sim_t - t_trig_eff_orig
                    t_el = sim_t - self._t_onset

        u = u_bal.copy().astype(np.float64)

        out_hy, out_hr, out_hp, out_k, out_ap, out_ar = self._act_ids[out]
        tr_hy, tr_hr, tr_hp, tr_k, tr_ap, tr_ar = self._act_ids[trail]
        out_q = self._qadrs[out]
        tr_q = self._qadrs[trail]
        out_d = self._dofadrs[out]
        tr_d = self._dofadrs[trail]

        fz_out = float(st["fz_right"] if out == "right" else st["fz_left"])
        fz_trail = float(st["fz_left"] if trail == "left" else st["fz_right"])
        out_sole_id = self.r_sole_id if out == "right" else self.l_sole_id
        tr_sole_id = self.l_sole_id if trail == "left" else self.r_sole_id
        out_shin_id = self.r_shin_id if out == "right" else self.l_shin_id
        tr_shin_id = self.l_shin_id if trail == "left" else self.r_shin_id

        rot = data.xmat[self.pelvis_id].reshape(3, 3)
        roll_rad = float(np.arctan2(-rot[1, 2], rot[2, 2]))
        pitch_rad = float(np.arcsin(np.clip(-rot[2, 0], -0.99, 0.99)))
        roll_vel = float(data.qvel[3])
        pitch_vel = float(data.qvel[4])
        yaw_rad = float(np.arctan2(rot[1, 0], rot[0, 0]))
        yaw_vel = float(data.qvel[5])

        R_os = data.xmat[out_shin_id].reshape(3, 3)
        ar_flat_out = float(np.clip(np.arcsin(np.clip(-R_os[2, 1], -0.99, 0.99)), -0.38, 0.38))
        ap_flat_out = float(np.clip(np.arctan2(R_os[2, 0], max(R_os[2, 2], 1e-4)), -0.75, 0.75))

        R_ts = data.xmat[tr_shin_id].reshape(3, 3)
        ar_flat_tr = float(np.clip(np.arcsin(np.clip(-R_ts[2, 1], -0.99, 0.99)), -0.38, 0.38))
        ap_flat_tr = float(np.clip(np.arctan2(R_ts[2, 0], max(R_ts[2, 2], 1e-4)), -0.75, 0.75))

        # Step-1 constants (mirrored identically via s in {-1, +1})
        t_trig = self.cfg.t_trig_s
        T_trans = self.cfg.T_trans_s
        T_sw = self.cfg.T_sw1_s
        tr_k_sw, out_k_pk = 1.35, 1.80
        out_hr_sw = s * 0.59
        out_hr_ds = s * 0.56
        out_ar_b = -s * 0.20
        yoff, tr_k_ds = 0.14, 1.22
        t_hold, t_ramp, s0, s1 = 0.050, 0.250, 0.60, 0.86
        ramp_frac, s_coord, d_hp, d_k = 0.085 / 0.190, 0.65, -0.054, -0.018

        out_hr_lo, out_hr_hi = (-0.59, 0.20) if s < 0.0 else (-0.20, 0.59)
        tr_hr_lo, tr_hr_hi = (-0.55, 0.45) if s < 0.0 else (-0.45, 0.55)

        # G3-P2-E2: Accumulate grounded PRE sagittal force estimate and latch once PRE exits
        if self._phase == "PRE":
            if self.cfg.oblique_fx_pre_t_lo_s - 1e-9 <= t_el <= self.cfg.oblique_fx_pre_t_hi_s + 1e-9:
                self._fx_pre_sum += float(self.observer.fx_lpf)
                self._fx_pre_cnt += 1
        elif not self._fx_pre_latched:
            self._fx_pre_N = (self._fx_pre_sum / self._fx_pre_cnt) if self._fx_pre_cnt > 0 else 0.0
            self._fx_pre_latched = True

        oblique_active = (
            self._fx_pre_latched
            and (not self._parity_active)
            and (abs(self._fx_pre_N) > self.cfg.oblique_fx_deadband_N)
        )
        oblique_fx_eff = (
            math.copysign(abs(self._fx_pre_N) - self.cfg.oblique_fx_deadband_N, self._fx_pre_N)
            if oblique_active
            else 0.0
        )
        oblique_is_fwd = oblique_fx_eff > 0.0

        if self._phase == "PRE":
            u[tr_hy] = float(np.clip(-0.35 * yaw_rad - 0.06 * yaw_vel, -0.5, 0.5))
            u[out_hy] = float(np.clip(-0.35 * yaw_rad - 0.06 * yaw_vel, -0.5, 0.5))
            u[tr_ar] = float(np.clip(-s * 0.30 + 0.35 * roll_rad + 0.06 * roll_vel, -0.38, 0.38))
            u[out_ar] = float(np.clip(-s * 0.30 + 0.35 * roll_rad + 0.06 * roll_vel, -0.38, 0.38))
            u[tr_hr] = float(np.clip(+s * 0.15 + 0.65 * roll_rad + 0.08 * roll_vel, -0.55, 0.55))
            u[out_hr] = float(np.clip(+s * 0.15 + 0.65 * roll_rad + 0.08 * roll_vel, -0.55, 0.55))

        # G3-P2-A2c: High-force (>122.5 N) narrow-launch grounded PRE force latch
        if self._phase == "PRE" and (not self._parity_active) and (not self._launched_from_wide):
            if self.cfg.a2_hf_fy_t_lo_s - 1e-9 <= t_el <= self.cfg.a2_hf_fy_t_hi_s + 1e-9:
                self._a2_fy_pre_sum += s * float(self.observer.fy_lpf)
                self._a2_fy_pre_cnt += 1
                self._a2_fy_pre_N = self._a2_fy_pre_sum / float(self._a2_fy_pre_cnt)
            if (
                (not self._a2_hf_active)
                and t_el >= self.cfg.a2_hf_fy_t_hi_s - 1e-9
                and self._a2_fy_pre_cnt > 0
                and self._a2_fy_pre_N > self.cfg.a2_hf_fy_thresh_N
            ):
                self._a2_hf_active = True

        # G3-P2-A1b: Narrow-launch PRE early calm exit (0-step) when short push ends calmly
        if self._phase == "PRE" and (not self._parity_active) and (not self._launched_from_wide):
            if (
                (not self._a1_pre_abort)
                and self.observer.push_ended
                and (st["fz_left"] >= self.cfg.a1_pre_abort_fz_min_N)
                and (st["fz_right"] >= self.cfg.a1_pre_abort_fz_min_N)
                and abs(float(st["com_vel"][1])) <= self.cfg.a1_pre_abort_vy_max_mps
            ):
                cL_p = ctrl._sole_corners_xy(data, self.lf_gid)
                cR_p = ctrl._sole_corners_xy(data, self.rf_gid)
                poly_p = ctrl._convex_hull_2d(np.vstack([cL_p, cR_p]))
                w0_p = math.sqrt(self.gravity / max(float(st["com"][2]), 0.15))
                cp_p = np.array(
                    [
                        float(st["com"][0]) + float(st["com_vel"][0]) / w0_p,
                        float(st["com"][1]) + float(st["com_vel"][1]) / w0_p,
                    ],
                    dtype=np.float64,
                )
                if float(min(_edge_distances(poly_p, cp_p))) >= self.cfg.a1_pre_abort_mos_min_m:
                    self._a1_pre_abort = True
                    self._a1_pre_abort_t = 0.0
            if self._a1_pre_abort:
                self._a1_pre_abort_t += dt
                t_blend = max(self.cfg.a1_pre_abort_blend_s, 1e-6)
                ab_p = 0.5 * (1.0 - math.cos(math.pi * min(1.0, self._a1_pre_abort_t / t_blend)))
                for ai in self._leg_act_ids:
                    u[ai] = float((1.0 - ab_p) * u[ai] + ab_p * float(u_bal[ai]))
                if self._a1_pre_abort_t >= self.cfg.a1_pre_abort_blend_s - 1e-9:
                    self._clear_post_ho_runtime_state()
                    self.mode = "INACTIVE"
                    self.stance_state = "NARROW"
                    self.step_dir = 0
                    self.out_side = "right"
                    self.trail_side = "left"
                    self._phase = "PRE"
                    self._seq = "M30_BASE"
                return self._finalize_hlm7_arm_stabilization(ctrl, u, dt)

        # G3-P2-A1b: Latch observer push-ended state before LAND_2 for narrow-launch Step-2 skip & G2 headroom
        if (
            (not self._parity_active)
            and self.observer.push_ended
            and (self._phase != "LAND_DS" or self._seq != "LAND_2")
        ):
            self._a1_obs_end_before_sw2 = True

        t_trig_eff = (t_trig - self.cfg.a2_hf_t_shift_s) if self._a2_hf_active else t_trig
        if self._phase == "PRE" and t_el >= t_trig_eff - 1e-9:
            self._phase, self._t_ph = "TRANSFER_1", 0.0
            self._trail_k_t0 = float(data.qpos[tr_q[3]])
            self._out_k_t0 = float(data.qpos[out_q[3]])

        if self._phase == "TRANSFER_1":
            self._t_ph += dt
            s_p = min(1.0, self._t_ph / T_trans)
            a = 0.5 * (1.0 - math.cos(math.pi * s_p))
            tr_kc = float((1.0 - a) * self._trail_k_t0 + a * 0.50)
            out_kc = float((1.0 - a) * self._out_k_t0 + a * 0.75)

            u[tr_hy] = float(np.clip(-0.35 * yaw_rad - 0.08 * yaw_vel, -0.5, 0.5))
            u[tr_hr] = float(np.clip(-s * 0.05 + 0.90 * roll_rad + 0.12 * roll_vel, -0.55, 0.55))
            u[tr_k] = tr_kc
            u[tr_hp] = float(np.clip(-0.5 * tr_kc + 0.9 * pitch_rad + 0.14 * pitch_vel, -1.30, 0.75))
            u[tr_ap] = float(np.clip(-0.5 * tr_kc - 0.3 * pitch_rad - 0.04 * pitch_vel, -0.75, 0.75))
            u[tr_ar] = float(np.clip(-s * 0.30 + 0.45 * roll_rad + 0.06 * roll_vel, -0.38, 0.38))

            u[out_hy] = 0.0
            u[out_hr] = float(s * 0.20 * a)
            u[out_k] = out_kc
            u[out_hp] = float(-0.5 * out_kc + 0.5 * pitch_rad)
            u[out_ap] = float(-0.5 * out_kc)
            u[out_ar] = 0.0

            if s_p >= 1.0 - 1e-9:
                self._phase, self._t_ph = "SWING_1", 0.0
                self._trail_k_t0 = float(data.qpos[tr_q[3]])

        elif self._phase in ("SWING_1", "LAND_DS"):
            if self._phase == "SWING_1":
                s_chk = min(1.0, (self._t_ph + dt) / T_sw)
                if s_chk >= 1.0 - 1e-9 or (s_chk >= 0.80 - 1e-9 and fz_out >= self.cfg.fz_contact_N):
                    self._phase, self._t_ph = "LAND_DS", 0.0
                    self._out_k_land_ref = float(data.qpos[out_q[3]])

            if self._phase == "SWING_1":
                self._t_ph += dt
                s_p = min(1.0, self._t_ph / T_sw)
                tr_kc = float(self._trail_k_t0 + (tr_k_sw - self._trail_k_t0) * (0.5 * (1.0 - math.cos(math.pi * min(1.0, s_p / 0.80)))))

                u[tr_hy] = float(np.clip(-0.35 * yaw_rad - 0.08 * yaw_vel, -0.5, 0.5))
                u[tr_hr] = float(np.clip(-s * 0.05 + 0.90 * roll_rad + 0.12 * roll_vel, -0.55, 0.55))
                u[tr_k] = tr_kc
                u[tr_hp] = float(np.clip(-0.5 * tr_kc + 0.9 * pitch_rad + 0.14 * pitch_vel, -1.30, 0.75))
                u[tr_ap] = float(np.clip(-0.5 * tr_kc - 0.3 * pitch_rad - 0.04 * pitch_vel, -0.75, 0.75))
                u[tr_ar] = float(np.clip(-s * 0.25 + 0.45 * roll_rad + 0.06 * roll_vel, -0.38, 0.38))

                if s_p < 0.65:
                    a_up_k = 0.5 * (1.0 - math.cos(math.pi * (s_p / 0.30))) if s_p < 0.30 else 1.0
                    ok = 0.65 + (out_k_pk - 0.65) * a_up_k
                    ok_base = ok
                else:
                    a_dn_base = 0.5 * (1.0 - math.cos(math.pi * ((s_p - 0.65) / 0.35)))
                    ok_base = out_k_pk * (1.0 - a_dn_base) + 0.12 * a_dn_base
                    a_dn = 0.5 * (1.0 - math.cos(math.pi * min(1.0, (s_p - 0.65) / ramp_frac)))
                    ok = out_k_pk * (1.0 - a_dn) + 0.12 * a_dn

                ohp = _rhp_smooth_td(s_p)
                if s_p >= s_coord:
                    g_c = 0.5 * (1.0 - math.cos(math.pi * min(1.0, (s_p - s_coord) / max(1.0 - s_coord, 1e-6))))
                    ohp += g_c * d_hp
                    ok += g_c * d_k

                a_hr = 0.5 * (1.0 - math.cos(math.pi * min(1.0, s_p / 0.42)))
                u[out_hy] = 0.0
                u[out_hr] = float(a_hr * out_hr_sw)
                u[out_k] = float(np.clip(ok, 0.03, 2.30))
                ohp_cmd = ohp + 0.6 * pitch_rad
                if self._launched_from_wide:
                    # G3-P2-D4 Fix A: smooth forward hip-pitch placement on wide-stance launch
                    w_hp = 0.5 * (1.0 - math.cos(math.pi * min(1.0, s_p / max(self.cfg.wide_sw1_hp_ramp_s, 1e-6))))
                    ohp_cmd += w_hp * math.radians(self.cfg.wide_sw1_hp_offset_deg)
                u[out_hp] = float(np.clip(ohp_cmd, -1.30, 0.75))
                if oblique_active:
                    # G3-P2-E2: diagonal SWING_1 hip-pitch placement (inactive when |fx_pre| <= 32 N or parity)
                    self._oblique_active_ticks += 1
                    w_ob1 = 0.5 * (1.0 - math.cos(math.pi * min(1.0, s_p / 0.50)))
                    k_sw1 = self.cfg.oblique_sw1_k_fwd if oblique_is_fwd else self.cfg.oblique_sw1_k_bwd
                    dhp_ob1 = float(np.clip(-k_sw1 * oblique_fx_eff, -0.30, 0.30))
                    u[out_hp] = float(np.clip(u[out_hp] + w_ob1 * dhp_ob1, -1.30, 0.75))

                ap_sw = -0.45 * ok_base
                ar_sw = -0.35 * (a_hr * out_hr_sw)
                if s_p >= s0:
                    bp = 0.5 * (1.0 - math.cos(math.pi * min(1.0, (s_p - s0) / max(s1 - s0, 1e-6))))
                    u[out_ap] = float(np.clip((1.0 - bp) * ap_sw + bp * ap_flat_out, -0.75, 0.75))
                else:
                    u[out_ap] = float(np.clip(ap_sw, -0.75, 0.75))
                if s_p >= 0.72:
                    br = (s_p - 0.72) / 0.28
                    u[out_ar] = float(np.clip((1.0 - br) * ar_sw + br * (ar_flat_out - s * 0.05), -0.38, 0.38))
                else:
                    u[out_ar] = float(np.clip(ar_sw, -0.38, 0.38))

                # Stage 3 HLM-6 (LP2_LAT_SW1_MILD): Late SWING_1 slowdown for pure-lateral narrow recovery
                if (
                    (not self._parity_active)
                    and (not self._launched_from_wide)
                    and (not self._sag_yield_launch)
                    and (not self._a2_hf_active)
                    and ((not self._fx_pre_latched) or (abs(self._fx_pre_N) <= self.cfg.oblique_fx_deadband_N))
                    and s_p >= 0.78
                ):
                    a_dn_h6 = 0.5 * (1.0 - math.cos(math.pi * min(1.0, (s_p - 0.78) / 0.22)))
                    dk_h6 = (0.24 - 0.12) * a_dn_h6
                    u[out_k] = float(np.clip(u[out_k] + dk_h6, 0.03, 2.30))
                    u[out_hp] = float(np.clip(u[out_hp] - 0.45 * dk_h6, -1.30, 0.75))
                    u[out_ap] = float(np.clip(u[out_ap] - 0.35 * dk_h6, -0.75, 0.75))

            elif self._phase == "LAND_DS":
                self._t_ph += dt
                com_x = float(st["com"][0])
                com_vx = float(st["com_vel"][0])
                com_y = float(st["com"][1])
                com_vy = float(st["com_vel"][1])
                tr_sx = float(data.site_xpos[tr_sole_id, 0])
                out_sx = float(data.site_xpos[out_sole_id, 0])
                tr_sy = float(data.site_xpos[tr_sole_id, 1])
                out_sy = float(data.site_xpos[out_sole_id, 1])

                # Track Step-2 contact confirmation (>= 30 ms after lift and fz_out >= 40 N)
                if (
                    self._seq in ("SWING_2", "LAND_2")
                    and self._t_step2_contact is None
                    and self._t_step2_lift is not None
                    and sim_t >= self._t_step2_lift + 0.030 - 1e-9
                    and fz_out >= self.cfg.fz_contact_N
                ):
                    self._t_step2_contact = sim_t

                # G3-P3-D2 Block D4 + B2_LOCK: Latched post-push LAND_2 y_mid stall-breaker
                _d4_ob_short_bwd = False
                _d4_ob_ramp_active = False
                if (not self._parity_active) and self._seq == "LAND_2" and (not self._e3_s4_done):
                    if self._sag_yield_launch:
                        if self._t_ho is None and self.observer.push_ended:
                            self._d4_post_push_land2_s += dt
                        if self._d4_post_push_land2_s > 0.90:
                            self._d4_mid_latched = True
                    elif self._fx_pre_latched and abs(self._fx_pre_N) > 32.0:
                        _d4_ob_short_bwd = bool(self._a1_short_skip and self._fx_pre_N < -32.0)
                        if self._t_ho is None and self.observer.push_ended and self._fx_pre_N > 32.0:
                            self._d4_post_push_land2_s += dt
                        if _d4_ob_short_bwd or (self._d4_post_push_land2_s > 1.40):
                            self._d4_mid_latched = True
                        if self._d4_mid_latched:
                            _d4_ob_ramp_active = True
                elif self._seq != "LAND_2":
                    self._d4_post_push_land2_s = 0.0

                wt_tr = fz_trail / max(fz_trail + fz_out, 50.0)
                x_tgt = wt_tr * tr_sx + (1.0 - wt_tr) * out_sx - 0.01
                y_tgt_raw = (
                    0.5 * (tr_sy + out_sy)
                    if (self._e3_s4_done or self._d4_mid_latched)
                    else ((out_sy - s * yoff) if self._seq == "M30_BASE" else ((wt_tr * tr_sy + (1.0 - wt_tr) * out_sy) - s * 0.05))
                )

                if self._t_step2_contact is not None and self.cfg.y_tgt_lpf_tau_s > 0.0:
                    if self._y_tgt_filt is None:
                        self._y_tgt_filt = float(y_tgt_raw)
                    alpha_y = dt / (self.cfg.y_tgt_lpf_tau_s + dt)
                    self._y_tgt_filt = float(self._y_tgt_filt + alpha_y * (y_tgt_raw - self._y_tgt_filt))
                    y_tgt = self._y_tgt_filt
                else:
                    self._y_tgt_filt = float(y_tgt_raw)
                    y_tgt = y_tgt_raw

                err_y = com_y - y_tgt
                self._int_y = float(np.clip(self._int_y - 1.2 * err_y * dt, -0.35, +0.35))
                py_lo, py_hi = (-1.6, +1.8) if s < 0.0 else (-1.8, +1.6)
                push_y = float(np.clip(-5.0 * err_y - 2.0 * com_vy + self._int_y + 1.6 * roll_rad + 0.35 * roll_vel, py_lo, py_hi))
                push_out = -s * push_y
                push_x = float(np.clip(1.6 * pitch_rad + 0.25 * pitch_vel + 2.5 * (com_x - x_tgt) + 0.65 * com_vx, -0.7, +0.7))

                # Stage transitions: M30_BASE -> TRAIL_PLACE -> TRANSFER_2 -> SWING_2 -> LAND_2
                t_trail_eff = (
                    self.cfg.t_trail_start_s - self.cfg.a2_hf_t_shift_s
                    if self._a2_hf_active
                    else self.cfg.t_trail_start_s
                )
                if self._seq == "M30_BASE" and t_el + dt >= t_trail_eff - 1e-9:
                    self._seq, self._t_seq = "TRAIL_PLACE", 0.0
                    self._q_trail_t0 = np.array([data.qpos[qa] for qa in tr_q], dtype=np.float64)
                elif self._seq == "TRAIL_PLACE":
                    self._t_seq += dt
                    if (self._t_seq >= 0.40 * self.cfg.T_trail_sw_s - 1e-9 and fz_trail >= self.cfg.fz_contact_N) or (
                        self._t_seq >= self.cfg.T_trail_sw_s + 0.040 - 1e-9
                    ):
                        if (
                            (not self._parity_active)
                            and (not self._launched_from_wide)
                            and self._a1_obs_end_before_sw2
                            and (-s * com_vy >= self.cfg.a1_skip_sw2_inward_vy_min_mps)
                        ):
                            self._seq, self._t_seq = "LAND_2", 0.0
                            self._out_k_land_ref = float(data.qpos[out_q[3]])
                            self._t_step2_contact = sim_t
                            self._a1_short_skip = True
                        else:
                            self._seq, self._t_seq = "TRANSFER_2", 0.0
                            self._trail_k_x0 = float(data.qpos[tr_q[3]])
                            self._trail_hr_x0 = float(data.qpos[tr_q[1]])
                elif self._seq == "TRANSFER_2":
                    self._t_seq += dt
                    if self._t_seq >= self.cfg.t_xfer_min_s - 1e-9 and (
                        fz_trail >= self.cfg.fz_trail_req_N or self._t_seq >= self.cfg.t_xfer_min_s + 0.060 - 1e-9
                    ):
                        self._seq, self._t_seq = "SWING_2", 0.0
                        self._q_out_t0 = np.array([data.qpos[qa] for qa in out_q], dtype=np.float64)
                        self._t_step2_lift = sim_t + dt
                        # Adaptive Step-2 reach (Approach 2, direction-agnostic)
                        self._step2_q_hr0 = float(data.qpos[out_q[1]])
                        mujoco.mj_subtreeVel(self.model, data)
                        self._step2_vy_lift = s * float(data.subtree_linvel[0][1])
                        lo_v, hi_v = self.cfg.adapt_vy_lo, self.cfg.adapt_vy_hi
                        self._step2_alpha = float(np.clip((self._step2_vy_lift - lo_v) / max(hi_v - lo_v, 1e-6), 0.0, 1.0))
                        u_mag = (1.0 - self._step2_alpha) * self.cfg.adapt_u_lo_mag + self._step2_alpha * self.cfg.adapt_u_hi_mag
                        self._step2_u_tgt = s * u_mag
                elif self._seq == "SWING_2":
                    self._t_seq += dt
                    s2 = min(1.0, self._t_seq / self.cfg.T_step2_sw_s)
                    if (s2 >= 0.65 - 1e-9 and fz_out >= self.cfg.fz_contact_N) or (s2 >= 1.0 - 1e-9):
                        self._seq, self._t_seq = "LAND_2", 0.0
                        self._out_k_land_ref = float(data.qpos[out_q[3]])
                        if self._t_step2_contact is None and fz_out >= self.cfg.fz_contact_N:
                            self._t_step2_contact = sim_t
                elif self._seq == "LAND_2":
                    self._t_seq += dt

                # Default M30 base commands
                tr_k_cmd = float(np.clip(tr_k_ds + 0.35 * push_out - 0.03 * float(data.qvel[tr_d[3]]), 0.25, 1.65))
                out_k_dyn = float(np.clip(0.16 - 0.14 * push_out - 0.03 * float(data.qvel[out_d[3]]), 0.03, 0.70))
                push_contact = push_y * float(np.clip(fz_out / 250.0, 0.0, 1.0))

                if self._t_ph <= t_hold:
                    out_k_cmd = self._out_k_land_ref
                elif self._t_ph <= t_hold + t_ramp:
                    ar = 0.5 * (1.0 - math.cos(math.pi * ((self._t_ph - t_hold) / t_ramp)))
                    out_k_cmd = float((1.0 - ar) * self._out_k_land_ref + ar * out_k_dyn)
                else:
                    out_k_cmd = out_k_dyn

                sag_ap = float(np.clip(-0.5 * out_k_cmd + 2.2 * (com_x - x_tgt) + 0.45 * com_vx + 0.6 * pitch_rad + 0.10 * pitch_vel, -0.75, 0.75))
                sag_hp = float(np.clip(-0.5 * out_k_cmd + push_x, -1.30, 0.75))

                u[out_hy] = float(np.clip(-0.3 * yaw_rad - 0.05 * yaw_vel, -0.55, 0.55))
                u[out_hr] = float(np.clip(out_hr_ds + 0.28 * push_contact + 1.4 * roll_rad + 0.18 * roll_vel, out_hr_lo, out_hr_hi))
                u[out_hp] = sag_hp
                u[out_k] = out_k_cmd
                u[out_ap] = sag_ap
                u[out_ar] = float(np.clip(out_ar_b + 0.30 * roll_rad + 0.30 * push_y, -0.39, 0.39))

                u[tr_hy] = float(np.clip(-0.3 * yaw_rad - 0.05 * yaw_vel, -0.55, 0.55))
                u[tr_hr] = float(np.clip(-s * 0.05 + 0.18 * push_y + 0.8 * roll_rad + 0.12 * roll_vel, -0.55, 0.55))
                u[tr_ar] = s * 0.38
                u[tr_hp] = float(np.clip(-0.55 * tr_k_cmd + 0.5 * pitch_rad, -1.30, 0.75))
                u[tr_k] = tr_k_cmd
                u[tr_ap] = float(np.clip(-0.45 * tr_k_cmd, -0.75, 0.75))

                trail_hr_place = -s * self.cfg.trail_hr_place_mag
                trail_hr_sup = -s * self.cfg.trail_hr_sup_mag
                out_hr_step2_sw = s * self.cfg.out_hr_step2_sw_mag

                # G3-P2-E3 (E3D_LOCK) Problem-A knee modulation strictly on heavy backward oblique (fx_pre < -55 N)
                heavy_bwd = (
                    self._fx_pre_latched
                    and (not self._parity_active)
                    and (self._fx_pre_N < -self.cfg.heavy_oblique_fx_gate_N)
                )
                eff_trail_k_sup = float(self.cfg.trail_k_sup)
                if heavy_bwd:
                    if self._seq in ("TRANSFER_2", "SWING_2"):
                        eff_trail_k_sup = float(self.cfg.heavy_bwd_trail_k_sup)
                    elif self._seq == "LAND_2":
                        t_l2_pre = max(0.0, self._t_seq - dt)
                        a_ksup = 0.5 * (
                            1.0 - math.cos(math.pi * min(1.0, t_l2_pre / max(self.cfg.heavy_bwd_k_sup_ramp_s, 1e-6)))
                        )
                        eff_trail_k_sup = float(
                            (1.0 - a_ksup) * self.cfg.heavy_bwd_trail_k_sup + a_ksup * self.cfg.trail_k_sup
                        )

                if self._seq == "TRAIL_PLACE":
                    s_tr = min(1.0, (self._t_seq + dt) / self.cfg.T_trail_sw_s)
                    a_tr = 0.5 * (1.0 - math.cos(math.pi * s_tr))
                    tr_kc = float((1.0 - a_tr) * self._q_trail_t0[3] + a_tr * self.cfg.trail_k_td)
                    u[tr_hy] = float(np.clip(-0.3 * yaw_rad - 0.05 * yaw_vel, -0.55, 0.55))
                    u[tr_hr] = float(np.clip((1.0 - a_tr) * self._q_trail_t0[1] + a_tr * trail_hr_place, -0.55, 0.55))
                    u[tr_k] = tr_kc
                    u[tr_hp] = float(np.clip(-0.52 * tr_kc + 0.65 * pitch_rad + 0.08 * pitch_vel, -1.30, 0.75))
                    if oblique_active:
                        # G3-P2-E2: diagonal TRAIL_PLACE hip-pitch placement
                        self._oblique_active_ticks += 1
                        s_tr_ob = min(1.0, self._t_seq / self.cfg.T_trail_sw_s)
                        w_tr_ob = 0.5 * (1.0 - math.cos(math.pi * s_tr_ob))
                        k_tr = self.cfg.oblique_tr_k_fwd if oblique_is_fwd else self.cfg.oblique_tr_k_bwd
                        vx_term = 0.0 if oblique_is_fwd else (self.cfg.oblique_tr_kvx_bwd * com_vx)
                        dhp_tr = float(np.clip(-k_tr * oblique_fx_eff - vx_term, -0.25, 0.45))
                        u[tr_hp] = float(np.clip(u[tr_hp] + w_tr_ob * dhp_tr, -1.30, 0.75))
                    u[tr_ap] = float(np.clip((1.0 - a_tr) * self._q_trail_t0[4] + a_tr * ap_flat_tr, -0.75, 0.75))
                    u[tr_ar] = float(np.clip((1.0 - a_tr) * self._q_trail_t0[5] + a_tr * ar_flat_tr, -0.38, 0.38))

                elif self._seq == "TRANSFER_2":
                    s_xf = min(1.0, self._t_seq / max(self.cfg.t_xfer_min_s, dt))
                    a_xf = 0.5 * (1.0 - math.cos(math.pi * s_xf))
                    tr_kc = float((1.0 - a_xf) * self._trail_k_x0 + a_xf * eff_trail_k_sup)
                    u[tr_hy] = float(np.clip(-0.3 * yaw_rad - 0.05 * yaw_vel, -0.55, 0.55))
                    u[tr_hr] = float(np.clip((1.0 - a_xf) * self._trail_hr_x0 + a_xf * (trail_hr_sup + 0.9 * roll_rad + 0.14 * roll_vel), tr_hr_lo, tr_hr_hi))
                    u[tr_k] = tr_kc
                    u[tr_hp] = float(np.clip(-0.52 * tr_kc + 1.4 * (com_x - tr_sx) + 0.35 * com_vx + 0.6 * pitch_rad, -1.30, 0.75))
                    u[tr_ap] = float(np.clip(-0.50 * tr_kc + 1.8 * (com_x - tr_sx) + 0.40 * com_vx + 0.6 * pitch_rad, -0.75, 0.75))
                    u[tr_ar] = float(np.clip(-s * 0.10 + 0.35 * roll_rad + 0.20 * push_y, -0.38, 0.38))
                    # Smoothly unload outward leg
                    u[out_k] = float(out_k_cmd + 0.40 * a_xf)
                    u[out_hp] = float(-0.5 * u[out_k] + 0.5 * pitch_rad)
                    u[out_ap] = float(-0.5 * u[out_k])
                    u[out_ar] = float((1.0 - a_xf) * u[out_ar] + a_xf * ar_flat_out)

                elif self._seq == "SWING_2":
                    s2 = min(1.0, self._t_seq / self.cfg.T_step2_sw_s)
                    # Trailing leg holds single support
                    u[tr_hy] = float(np.clip(-0.35 * yaw_rad - 0.08 * yaw_vel, -0.55, 0.55))
                    u[tr_hr] = float(np.clip(trail_hr_sup + 1.4 * roll_rad + 0.18 * roll_vel, tr_hr_lo, tr_hr_hi))
                    u[tr_k] = eff_trail_k_sup
                    u[tr_hp] = float(np.clip(-0.52 * eff_trail_k_sup + 1.6 * (com_x - tr_sx) + 0.40 * com_vx + 0.8 * pitch_rad + 0.12 * pitch_vel, -1.30, 0.75))
                    u[tr_ap] = float(np.clip(-0.50 * eff_trail_k_sup + 2.0 * (com_x - tr_sx) + 0.45 * com_vx + 0.6 * pitch_rad, -0.75, 0.75))
                    u[tr_ar] = float(np.clip(-s * 0.18 + 0.35 * roll_rad + 0.25 * push_y, -0.38, 0.38))

                    # Outward leg swings via Approach 2 adaptive reach
                    if s2 < 0.55:
                        ak = 0.5 * (1.0 - math.cos(math.pi * (s2 / 0.35))) if s2 < 0.35 else 1.0
                        ok2 = float(self._q_out_t0[3] + (self.cfg.out_k_step2_pk - self._q_out_t0[3]) * ak)
                    else:
                        adn = 0.5 * (1.0 - math.cos(math.pi * min(1.0, (s2 - 0.55) / 0.45)))
                        ok2 = float(self.cfg.out_k_step2_pk * (1.0 - adn) + self.cfg.out_k_step2_td * adn)
                    ahr2_base = 0.5 * (1.0 - math.cos(math.pi * min(1.0, s2 / 0.32)))
                    ohr2_base = float((1.0 - ahr2_base) * self._q_out_t0[1] + ahr2_base * out_hr_step2_sw)
                    rf = self.cfg.adapt_ramp_frac
                    ahr2_ad = 1.0 if rf <= 1e-6 else 0.5 * (1.0 - math.cos(math.pi * min(1.0, s2 / rf)))
                    ohr2_ad = float((1.0 - ahr2_ad) * self._step2_q_hr0 + ahr2_ad * self._step2_u_tgt)
                    u[out_hy] = 0.0
                    u[out_hr] = float(
                        np.clip(ohr2_ad, min(-0.59, self._step2_u_tgt), 0.20)
                        if s < 0.0
                        else np.clip(ohr2_ad, -0.20, max(+0.59, self._step2_u_tgt))
                    )
                    u[out_k] = float(np.clip(ok2, 0.03, 2.20))
                    u[out_hp] = float(np.clip(-0.52 * ok2 + 0.55 * pitch_rad, -1.30, 0.75))
                    ap_sw2 = -0.45 * ok2
                    ar_sw2 = -0.25 * ohr2_base
                    if s2 >= 0.52:
                        bp2 = 0.5 * (1.0 - math.cos(math.pi * min(1.0, (s2 - 0.52) / 0.38)))
                        u[out_ap] = float(np.clip((1.0 - bp2) * ap_sw2 + bp2 * ap_flat_out, -0.75, 0.75))
                        u[out_ar] = float(np.clip((1.0 - bp2) * ar_sw2 + bp2 * (ar_flat_out - s * 0.05), -0.38, 0.38))
                    else:
                        u[out_ap] = float(np.clip(ap_sw2, -0.75, 0.75))
                        u[out_ar] = float(np.clip(ar_sw2, -0.38, 0.38))
                    if oblique_active:
                        # G3-P2-E2: diagonal SWING_2 hip-pitch placement + level-foot ankle pitch compensation
                        self._oblique_active_ticks += 1
                        w_ob2 = 0.5 * (1.0 - math.cos(math.pi * min(1.0, s2 / 0.50)))
                        k_sw2 = self.cfg.oblique_sw2_k_fwd if oblique_is_fwd else self.cfg.oblique_sw2_k_bwd
                        kvx_sw2 = self.cfg.oblique_sw2_kvx_fwd if oblique_is_fwd else self.cfg.oblique_sw2_kvx_bwd
                        dhp_ob2 = float(np.clip(-k_sw2 * oblique_fx_eff - kvx_sw2 * com_vx, -0.40, 0.55))
                        u[out_hp] = float(np.clip(u[out_hp] + w_ob2 * dhp_ob2, -1.30, 0.75))
                        u[out_ap] = float(np.clip(u[out_ap] - 0.5 * w_ob2 * dhp_ob2, -0.75, 0.75))
                    if self._sag_yield_launch and (not self._parity_active):
                        # G3-P3-D2 / B2_LOCK: Stagger-aware backward SWING_2 velocity catch (0 ticks on non-staggered pushes)
                        x_hip_s2 = float(data.xpos[self.pelvis_id, 0])
                        if (com_vx < -0.05) or (x_hip_s2 - tr_sx > 0.04):
                            w_s2 = 0.5 * (1.0 - math.cos(math.pi * min(1.0, s2 / 0.50)))
                            dhp_st = float(np.clip(-1.60 * min(0.0, com_vx) + 0.65 * max(0.0, x_hip_s2 - tr_sx - 0.04), -0.35, 0.55))
                            u[out_hp] = float(np.clip(u[out_hp] + w_s2 * dhp_st, -1.30, 0.75))
                            u[out_ap] = float(np.clip(u[out_ap] - 0.50 * w_s2 * dhp_st, -0.75, 0.75))

                elif self._seq == "LAND_2":
                    q_out_hr = float(data.qpos[out_q[1]])
                    out_contact_raw = fz_out >= self.cfg.fz_contact_N
                    latch_elig = (
                        self._t_step2_contact is not None
                        and (sim_t + dt) >= self._t_step2_contact + self.cfg.latch_delay_s - 1e-9
                    )
                    if latch_elig:
                        if out_contact_raw:
                            self._out_low_fz_s = 0.0
                            self._out_sustained_loss = False
                        else:
                            self._out_low_fz_s += dt
                            if self._out_low_fz_s >= self.cfg.stance_latch_loss_timeout_s - 1e-9:
                                self._out_sustained_loss = True
                    out_latch_active = bool(latch_elig and not self._out_sustained_loss)
                    out_in_contact = out_contact_raw or out_latch_active

                    # Trailing leg
                    u[tr_hy] = float(np.clip(-0.3 * yaw_rad - 0.05 * yaw_vel, -0.55, 0.55))
                    u[tr_hr] = float(np.clip(trail_hr_sup + 0.15 * push_y + 1.0 * roll_rad + 0.14 * roll_vel, tr_hr_lo, tr_hr_hi))
                    tr_k2 = float(np.clip(eff_trail_k_sup + 0.25 * push_out, 0.20, 1.45))
                    u[tr_k] = tr_k2
                    u[tr_hp] = float(np.clip(-0.52 * tr_k2 + sag_hp * 0.5 + 0.5 * pitch_rad, -1.30, 0.75))
                    u[tr_ap] = float(np.clip(-0.48 * tr_k2 + sag_ap * 0.4, -0.75, 0.75))
                    u[tr_ar] = float(np.clip(-s * 0.10 + 0.25 * roll_rad + 0.20 * push_y, -0.38, 0.38))

                    # Outward braking hip-roll (exact direction-agnostic form)
                    u_brk_mag = max(s * q_out_hr + 0.20, self.cfg.out_hr_step2_sw_mag) + s * (0.45 * roll_rad + 0.10 * roll_vel)
                    u_brk_out_hr = float(s * np.clip(u_brk_mag, 0.15, 0.59))

                    def _compute_m37_out_hr():
                        denom_v = max(self.cfg.vy_zero_mps + self.cfg.vy_full_mps, 1e-6)
                        phase_v = float(np.clip((-s * com_vy + self.cfg.vy_full_mps) / denom_v, 0.0, 1.0))
                        w_brk = 0.5 * (1.0 + math.cos(math.pi * phase_v))
                        u_neut = (
                            -s * self.cfg.u_neut_val
                            + self.cfg.kr_neut * roll_rad
                            + self.cfg.krd_neut * roll_vel
                        )
                        if self.cfg.kv_in_hr > 0.0 and (-s * com_vy) > 0.0:
                            u_neut += self.cfg.kv_in_hr * com_vy
                        u_neut = float(np.clip(u_neut, -0.59 if s < 0.0 else -0.35, +0.35 if s < 0.0 else +0.59))
                        return float(np.clip(w_brk * u_brk_out_hr + (1.0 - w_brk) * u_neut, -0.59, +0.59))

                    # Push-ended determination: pure-physics observer in production, explicit in parity harness
                    if self._parity_active and self._parity_t_push_end is not None:
                        push_ended = sim_t >= self._parity_t_push_end - 1e-9
                        fy_for_cp = float(self._parity_fy_fn(sim_t)) if self._parity_fy_fn is not None else 0.0
                    else:
                        push_ended = self.observer.push_ended
                        fy_for_cp = 0.0 if push_ended else float(self.observer.fy_lpf)

                    if not out_in_contact:
                        ok2_c = float(np.clip(self.cfg.out_k_step2_td - 0.10 * min(1.0, self._t_seq / 0.08), 0.05, 0.35))
                        u[out_hy] = 0.0
                        if (
                            (not self._out_sustained_loss)
                            and latch_elig
                            and push_ended
                            and self._t_ho is None
                        ):
                            u[out_hr] = _compute_m37_out_hr()
                        else:
                            u[out_hr] = float(
                                np.clip(out_hr_step2_sw, -0.59, -0.10) if s < 0.0 else np.clip(out_hr_step2_sw, +0.10, +0.59)
                            )
                        u[out_k] = ok2_c
                        u[out_hp] = float(np.clip(-0.52 * ok2_c + 0.55 * pitch_rad, -1.30, 0.75))
                        u[out_ap] = float(np.clip(ap_flat_out, -0.75, 0.75))
                        u[out_ar] = float(np.clip(ar_flat_out - s * 0.05, -0.38, 0.38))
                    else:
                        ok2_dyn = float(np.clip(0.24 - 0.12 * push_out - 0.04 * float(data.qvel[out_d[3]]), 0.03, 0.70))
                        ao2 = 0.5 * (1.0 - math.cos(math.pi * min(1.0, self._t_seq / 0.12)))
                        ok2_c = float((1.0 - ao2) * self._out_k_land_ref + ao2 * ok2_dyn)
                        u[out_hy] = float(np.clip(-0.3 * yaw_rad - 0.05 * yaw_vel, -0.55, 0.55))
                        if self._t_ho is None:
                            u[out_hr] = _compute_m37_out_hr()
                        elif self._u_out_hr_ho is not None:
                            u[out_hr] = float(self._u_out_hr_ho)
                        else:
                            u[out_hr] = u_brk_out_hr
                        u[out_k] = ok2_c
                        u[out_hp] = float(np.clip(-0.50 * ok2_c + push_x, -1.30, 0.75))
                        u[out_ap] = float(np.clip(-0.50 * ok2_c + 2.2 * (com_x - x_tgt) + 0.45 * com_vx + 0.6 * pitch_rad + 0.10 * pitch_vel, -0.75, 0.75))
                        u[out_ar] = float(np.clip(out_ar_b + 0.45 * roll_rad + 0.35 * push_y, -0.39, 0.39))

                    # G3-P2-E3 (E3D_LOCK): suppress handoff during Step-3/Step-4 and post-Step-4 sagittal braking
                    heavy_ob_land2 = (
                        self._fx_pre_latched
                        and (not self._parity_active)
                        and abs(self._fx_pre_N) > self.cfg.heavy_oblique_fx_gate_N
                    )
                    if self._t_ho is None and heavy_ob_land2:
                        e3_busy = self._e3_s3_active or self._e3_s4_active
                        e3_post_s4_wait = (self._e3_s4_done or self._d4_mid_latched) and (
                            (self._e3_s4_done and self._e3_s4_post_t < self.cfg.e3_s4_ho_post_min_s)
                            or abs(com_vx) > self.cfg.e3_s4_ho_vx_max_mps
                        )
                        if e3_busy or e3_post_s4_wait:
                            self._ready_streak_s = 0.0
                            self._ready_qleg_win.clear()

                    # Handoff readiness gate (50 ms sustained)
                    if self._t_ho is None and latch_elig:
                        vy_ok = abs(com_vy) <= self.cfg.vy_abs_thresh_mps
                        ds_ok = (st["fz_left"] > 20.0) and (st["fz_right"] > 20.0)
                        cL_pre = ctrl._sole_corners_xy(data, self.lf_gid)
                        cR_pre = ctrl._sole_corners_xy(data, self.rf_gid)
                        pts_pre = [p for p, fz in ((cL_pre, st["fz_left"]), (cR_pre, st["fz_right"])) if fz > 10.0]
                        if pts_pre:
                            poly_pre = ctrl._convex_hull_2d(np.vstack(pts_pre))
                            omega_pre = math.sqrt(self.gravity / max(float(st["com"][2]), 0.15))
                            cp_y_ext = com_y + com_vy / omega_pre + (float(st["com"][2]) / (self.total_mass * self.gravity)) * fy_for_cp
                            cp_pre = np.array([com_x + com_vx / omega_pre, cp_y_ext], dtype=np.float64)
                            m_cp_pre = float(min(_edge_distances(poly_pre, cp_pre)))
                        else:
                            m_cp_pre = -1.0
                        rvel_ok = abs(math.degrees(roll_vel)) <= self.cfg.roll_vel_abs_thresh_dps
                        elig_now = bool(push_ended and vy_ok and ds_ok and (m_cp_pre > 0.0) and rvel_ok)
                        if elig_now:
                            if self._ready_streak_s <= 0.0:
                                self._ready_qleg_win.clear()
                            self._ready_streak_s += dt
                            self._ready_qleg_win.append(np.array([float(data.qpos[qa]) for qa in self._leg_q_adrs], dtype=np.float64))
                        else:
                            self._ready_streak_s = 0.0
                            self._ready_qleg_win.clear()

                        if self._ready_streak_s >= self.cfg.ds_hold_s - 1e-9:
                            self._t_ho = sim_t + dt
                            self._u_out_hr_ho = float(u[out_hr])
                            ctrl._com_err_int[1] = 0.0
                            ctrl._cop_trim[1] = 0.0
                            if self._ready_qleg_win:
                                q_mean_win = np.mean(np.vstack(self._ready_qleg_win), axis=0)
                                skip_act = f"{self.out_side}_hip_roll_act"
                                for an, qv in zip(self._LEG_ACT_NAMES, q_mean_win):
                                    if an != skip_act:
                                        ctrl.nominal_pose[an] = float(qv)
                                    elif self._base_nominal_pose is not None and skip_act in self._base_nominal_pose:
                                        # G3-P2-D4 Fix B1: restore neutral base hip-roll nominal instead of stale Push-1 offset
                                        ctrl.nominal_pose[skip_act] = float(self._base_nominal_pose[skip_act])
                            self.mode = "HANDOFF_BLEND"

                    # Cosine blend u_rec -> u_bal over blend_T = 0.60 s
                    if self._t_ho is not None:
                        bT = self.cfg.blend_T_s
                        ab = 1.0 if bT <= 1e-6 else 0.5 * (1.0 - math.cos(math.pi * min(1.0, max(0.0, ((sim_t + dt) - self._t_ho) / bT))))
                        for ai in self._leg_act_ids:
                            u[ai] = float((1.0 - ab) * u[ai] + ab * u_bal[ai])

                    # Trailing-leg pkDrop = 0.05 protection during LAND_2 pre-HO
                    if self._t_ho is None:
                        if not self._pk_trail_air and self._t_seq >= self.cfg.pkdrop_air_delay_s - 1e-9:
                            if fz_trail < self.cfg.pkdrop_air_fz_N:
                                self._pk_air_s += dt
                                if self._pk_air_s >= self.cfg.pkdrop_air_persist_s - 1e-9:
                                    self._pk_trail_air = True
                                    self._pk_t_air0 = sim_t
                            else:
                                self._pk_air_s = 0.0
                        if self._pk_trail_air and (not self._pk_trail_landed) and fz_trail >= self.cfg.pkdrop_land_fz_N:
                            self._pk_trail_landed = True
                            self._pk_t_land = sim_t
                        if self._pk_trail_air:
                            u_base = float(u[tr_hr])
                            if self._pk_trail_landed:
                                a_rel = 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, (sim_t - self._pk_t_land) / self.cfg.pkdrop_rel_T_s))))
                            else:
                                a_rel = min(1.0, max(0.0, (sim_t - self._pk_t_air0) / self.cfg.pkdrop_ramp_in_s))
                            if a_rel > 1e-6:
                                if not self._pk_trail_landed:
                                    self._pk_peak_mag = max(self._pk_peak_mag, -s * u_base)
                                u_pres_mag = max(-s * u_base, self._pk_peak_mag - self.cfg.pkdrop_param)
                                u_pres = float(np.clip(-s * u_pres_mag, tr_hr_lo, tr_hr_hi))
                                u[tr_hr] = float((1.0 - a_rel) * u_base + a_rel * u_pres)

                        # G3-P2-D4 Fix B2: Post-push LAND_2 stance-width splits guard (dy > 0.54 m)
                        if (not self._parity_active) and push_ended:
                            dy_now = self._physical_stance_width_m(data)
                            if dy_now is not None and dy_now > self.cfg.land2_post_push_dy_guard_m:
                                ex = min(
                                    1.0,
                                    (dy_now - self.cfg.land2_post_push_dy_guard_m) / max(self.cfg.land2_post_push_dy_span_m, 1e-6),
                                )
                                max_o = (1.0 - ex) * self.cfg.out_hr_step2_sw_mag + ex * self.cfg.land2_post_push_out_hr_cap
                                max_t = (1.0 - ex) * 0.55 + ex * self.cfg.land2_post_push_tr_hr_cap
                                if s * u[out_hr] > max_o:
                                    u[out_hr] = float(s * max_o)
                                if (-s) * u[tr_hr] > max_t:
                                    u[tr_hr] = float(-s * max_t)

                    # G3-P2-E3 (E3D_LOCK): Heavy-oblique LAND_2 forward braking, backward Step-3, and sagittal-only Step-4
                    if heavy_ob_land2:
                        fx_pre = float(self._fx_pre_N)
                        fx_gate = float(self.cfg.heavy_oblique_fx_gate_N)
                        if fx_pre > fx_gate:
                            # Forward heavy oblique (+X): bilateral LAND_2 sagittal braking
                            w_fwd = float(np.clip((fx_pre - fx_gate) / max(self.cfg.heavy_fwd_ramp_N, 1e-6), 0.0, 1.0))
                            self._e3_act_ticks += 1
                            wt_tr_e3 = fz_trail / max(fz_trail + fz_out, 50.0)
                            x_mid_e3 = 0.5 * (tr_sx + out_sx)
                            x_tgt_e3 = 0.5 * (wt_tr_e3 * tr_sx + (1.0 - wt_tr_e3) * out_sx) + 0.5 * x_mid_e3
                            ap_add = float(
                                np.clip(2.0 * (com_x - x_tgt_e3) + 0.55 * com_vx + 0.5 * pitch_rad + 0.08 * pitch_vel, -0.35, 0.35)
                            )
                            tr_ap_new = float(
                                np.clip(
                                    -0.48 * u[tr_k] + 3.2 * (com_x - x_tgt_e3) + 0.85 * com_vx + 0.8 * pitch_rad + 0.12 * pitch_vel,
                                    -0.75,
                                    0.75,
                                )
                            )
                            out_ap_new = float(np.clip(u[out_ap] + 0.6 * ap_add, -0.75, 0.75))
                            hp_tr_add = float(
                                np.clip(1.8 * (com_x - x_tgt_e3) + 0.40 * com_vx + 0.8 * pitch_rad + 0.12 * pitch_vel, -0.45, 0.45)
                            )
                            tr_hp_new = float(np.clip(-0.52 * u[tr_k] + hp_tr_add, -1.30, 0.75))
                            wp_ai = self.act_map["waist_pitch_act"]
                            wp_new = float(
                                np.clip(-1.6 * pitch_rad - 0.18 * pitch_vel - 1.5 * (com_x - x_tgt_e3) - 0.35 * com_vx, -0.40, 0.40)
                            )
                            u[tr_ap] = (1.0 - w_fwd) * u[tr_ap] + w_fwd * tr_ap_new
                            u[out_ap] = (1.0 - w_fwd) * u[out_ap] + w_fwd * out_ap_new
                            u[tr_hp] = (1.0 - w_fwd) * u[tr_hp] + w_fwd * tr_hp_new
                            u[wp_ai] = (1.0 - w_fwd) * u[wp_ai] + w_fwd * wp_new
                        else:
                            # Backward heavy oblique (-X): trailing-foot Step-3 + physics-gated sagittal-only Step-4
                            tr_sole_id = self.l_sole_id if self.trail_side == "left" else self.r_sole_id
                            tr_sz = float(data.site_xpos[tr_sole_id, 2])
                            w0_e3 = math.sqrt(self.gravity / max(float(st["com"][2]), 0.20))
                            cp_x_e3 = com_x + com_vx / w0_e3
                            rear_x = min(out_sx, tr_sx)
                            cp_behind_rear = rear_x - cp_x_e3

                            # 1. Step-3 trigger (trailing-foot sagittal catch)
                            if (
                                (not self._e3_s3_active)
                                and (not self._e3_s3_done)
                                and self._t_ho is None
                                and self._t_seq >= self.cfg.e3_s3_t_seq_min_s
                                and fz_out >= self.cfg.e3_s3_fz_out_min_N
                                and (tr_sx >= out_sx - 0.02)
                                and (cp_behind_rear > self.cfg.e3_s3_cp_rear_th_m)
                                and (com_vx < self.cfg.e3_s3_vx_max_mps)
                                and abs(com_vy) < self.cfg.e3_s3_vy_max_mps
                            ):
                                self._e3_s3_active = True
                                self._e3_s3_t = 0.0
                                self._e3_q0 = np.array([float(data.qpos[qa]) for qa in tr_q], dtype=np.float64)
                                self._e3_out_hr0 = float(data.qpos[out_q[1]])
                                self._e3_req_travel = max(0.0, tr_sx - cp_x_e3)
                                self._e3_s3_t_start = float(data.time)

                            if self._e3_s3_active:
                                self._e3_act_ticks += 1
                                self._e3_s3_ticks += 1
                                self._e3_s3_t += dt
                                T_sw = float(self.cfg.e3_s3_T_sw_s)
                                s3 = min(1.0, self._e3_s3_t / T_sw)
                                t_rem = max(0.0, T_sw - self._e3_s3_t)
                                w_long = float(np.clip((self._e3_req_travel - 0.24) / 0.05, 0.0, 1.0))

                                k_td = float(self.cfg.e3_s3_k_td)
                                k_pk = (1.0 - w_long) * self.cfg.e3_s3_k_pk_med + w_long * self.cfg.e3_s3_k_pk_long
                                k_up_end = (1.0 - w_long) * 0.32 + w_long * 0.30
                                k_hold = (1.0 - w_long) * 0.32 + w_long * 0.34
                                if s3 < k_up_end:
                                    ak = 0.5 * (1.0 - math.cos(math.pi * (s3 / k_up_end)))
                                    k_tgt = (1.0 - ak) * self._e3_q0[3] + ak * k_pk
                                elif s3 < k_hold:
                                    k_tgt = k_pk
                                else:
                                    ad = 0.5 * (1.0 - math.cos(math.pi * ((s3 - k_hold) / max(1.0 - k_hold, 1e-6))))
                                    k_tgt = (1.0 - ad) * k_pk + ad * k_td

                                if self.cfg.e3_s3_kz_clr > 0.0 and w_long > 0.0 and 0.15 <= s3 <= 0.86:
                                    wz = (s3 - 0.15) / 0.10 if s3 < 0.25 else (1.0 if s3 <= 0.72 else (0.86 - s3) / 0.14)
                                    k_tgt += w_long * wz * float(
                                        np.clip(self.cfg.e3_s3_kz_clr * max(0.0, self.cfg.e3_s3_kz_ref_m - tr_sz), 0.0, self.cfg.e3_s3_kz_max)
                                    )
                                k_tgt = float(np.clip(k_tgt, 0.20, 1.90))

                                pred_gain = (1.0 - w_long) * 0.30 + w_long * 0.32
                                com_x_td = com_x + pred_gain * com_vx * t_rem
                                cp_x_td = com_x_td + com_vx / w0_e3
                                margin = (1.0 - w_long) * 0.06 + w_long * 0.05
                                x_des = cp_x_td - margin
                                dx_des = float(np.clip(x_des - com_x_td, -0.45, -0.05))
                                l_eff = 2.0 * 0.37 * math.cos(0.5 * k_td)
                                hp_ik = -pitch_rad - 0.5 * k_td - math.asin(float(np.clip(dx_des / l_eff, -0.82, 0.82)))
                                hp_end = float(np.clip(hp_ik, -0.95, 0.65 + 0.05 * w_long))

                                s_hp = float(np.clip((s3 - 0.10) / 0.90, 0.0, 1.0))
                                a_hp = 0.5 * (1.0 - math.cos(math.pi * s_hp))
                                hp_cmd = (1.0 - a_hp) * self._e3_q0[2] + a_hp * hp_end
                                k_fx = (1.0 - w_long) * 1.0 + w_long * 1.5
                                if s3 >= 0.25:
                                    w_fx = min(1.0, (s3 - 0.25) / 0.35)
                                    hp_cmd += w_fx * float(np.clip(k_fx * (tr_sx - x_des), -0.25, 0.35 + 0.07 * w_long))

                                u[tr_k] = k_tgt
                                u[tr_hp] = float(np.clip(hp_cmd, -1.30, 0.72 + 0.03 * w_long))
                                u[tr_ap] = ap_flat_tr
                                u[tr_ar] = ar_flat_tr
                                hr_tgt = -s * 0.22
                                a_hr = 0.5 * (1.0 - math.cos(math.pi * s3))
                                u[tr_hr] = float(np.clip((1.0 - a_hr) * self._e3_q0[1] + a_hr * hr_tgt, -0.55, 0.55))

                                roll_ref = -s * ((1.0 - w_long) * 0.12)
                                roll_err = roll_rad - roll_ref
                                k_ohr = (1.0 - w_long) * 2.2 + w_long * 1.8
                                k_ohrd = (1.0 - w_long) * 0.24 + w_long * 0.22
                                ohr_bias = self._e3_out_hr0 - s * ((1.0 - w_long) * 0.08 + w_long * 0.04)
                                u[out_hr] = float(np.clip(ohr_bias - k_ohr * roll_err - k_ohrd * roll_vel, out_hr_lo, out_hr_hi))
                                oar_b = -s * (0.05 * w_long)
                                k_oard = (1.0 - w_long) * 0.14 + w_long * 0.12
                                u[out_ar] = float(np.clip(oar_b + 0.8 * roll_err + k_oard * roll_vel - 0.12 * com_vy, -0.38, 0.38))
                                u[out_ap] = float(
                                    np.clip(-0.50 * u[out_k] + 2.5 * (com_x - out_sx) + 0.55 * com_vx + 0.6 * pitch_rad + 0.10 * pitch_vel, -0.75, 0.75)
                                )

                                if (s3 >= 0.75 and fz_trail >= 60.0) or s3 >= 1.0 - 1e-9:
                                    self._e3_s3_active = False
                                    self._e3_s3_done = True
                                    self._e3_s3_t_end = float(data.time)
                                    self._e3_s3_td_tx = tr_sx
                                    self._e3_s3_td_cpx = cp_x_e3
                                    self._e3_s3_s3_exit = s3
                                    self._e3_post_t = 0.0
                                    self._e3_u_exit = (
                                        float(data.qpos[tr_q[2]]),
                                        float(data.qpos[tr_q[3]]),
                                        float(data.qpos[tr_q[4]]),
                                        float(data.qpos[tr_q[1]]),
                                        float(data.qpos[out_q[1]]),
                                    )
                            else:
                                # 2. Physics-gated Sagittal-Only Step-4 (armed only if Step-3 landed >40 mm short of cpX)
                                s4_armed = (
                                    self._e3_s3_done
                                    and (not self._e3_s4_active)
                                    and (not self._e3_s4_done)
                                    and (self._e3_s3_td_tx is not None)
                                    and (self._e3_s3_td_cpx is not None)
                                    and ((self._e3_s3_td_tx - self._e3_s3_td_cpx) > self.cfg.e3_s4_s3_short_min_m)
                                )
                                if (
                                    s4_armed
                                    and self._t_ho is None
                                    and self._e3_post_t >= self.cfg.e3_s4_post_min_s
                                    and fz_trail >= self.cfg.e3_s4_fz_tr_min_N
                                    and cp_behind_rear > self.cfg.e3_s4_cp_th_m
                                    and com_vx < self.cfg.e3_s4_vx_max_mps
                                ):
                                    self._e3_s4_active = True
                                    self._e3_s4_t = 0.0
                                    self._e3_s4_q0 = np.array([float(data.qpos[qa]) for qa in out_q], dtype=np.float64)
                                    self._e3_s4_tr_hr0 = float(data.qpos[tr_q[1]])
                                    self._e3_s4_t_start = float(data.time)

                                if self._e3_s4_active:
                                    self._e3_act_ticks += 1
                                    self._e3_s4_ticks += 1
                                    self._e3_s4_t += dt
                                    T_sw4 = float(self.cfg.e3_s4_T_sw_s)
                                    s4 = min(1.0, self._e3_s4_t / T_sw4)
                                    t_rem4 = max(0.0, T_sw4 - self._e3_s4_t)
                                    k_td4 = float(self.cfg.e3_s4_k_td)
                                    k_pk4 = float(self.cfg.e3_s4_k_pk)
                                    if s4 < 0.35:
                                        ak4 = 0.5 * (1.0 - math.cos(math.pi * (s4 / 0.35)))
                                        k_tgt4 = (1.0 - ak4) * self._e3_s4_q0[3] + ak4 * k_pk4
                                    else:
                                        ad4 = 0.5 * (1.0 - math.cos(math.pi * ((s4 - 0.35) / 0.65)))
                                        k_tgt4 = (1.0 - ad4) * k_pk4 + ad4 * k_td4
                                    k_tgt4 = float(np.clip(k_tgt4, 0.18, 1.65))

                                    com_x_td4 = com_x + 0.25 * com_vx * t_rem4
                                    cp_x_td4 = com_x_td4 + com_vx / w0_e3
                                    x_des4 = max(cp_x_td4 - self.cfg.e3_s4_margin_m, tr_sx - self.cfg.e3_s4_dx_cap_m)
                                    dx_des4 = float(np.clip(x_des4 - com_x_td4, -0.35, -0.02))
                                    l_eff4 = 2.0 * 0.37 * math.cos(0.5 * k_td4)
                                    hp_ik4 = -pitch_rad - 0.5 * k_td4 - math.asin(float(np.clip(dx_des4 / l_eff4, -0.78, 0.78)))
                                    hp_end4 = float(np.clip(hp_ik4, -0.95, 0.55))

                                    s_hp4 = float(np.clip((s4 - 0.08) / 0.92, 0.0, 1.0))
                                    a_hp4 = 0.5 * (1.0 - math.cos(math.pi * s_hp4))
                                    hp_cmd4 = (1.0 - a_hp4) * self._e3_s4_q0[2] + a_hp4 * hp_end4
                                    if s4 >= 0.25:
                                        w_fx4 = min(1.0, (s4 - 0.25) / 0.35)
                                        hp_cmd4 += w_fx4 * float(np.clip(1.2 * (out_sx - x_des4), -0.25, 0.30))

                                    u[out_k] = k_tgt4
                                    u[out_hp] = float(np.clip(hp_cmd4, -1.30, 0.65))
                                    u[out_ap] = ap_flat_out
                                    u[out_ar] = ar_flat_out
                                    u[out_hr] = float(np.clip(s * self.cfg.e3_s4_ohr_fixed_rad, out_hr_lo, out_hr_hi))

                                    y_tgt_s4 = float(self._y_tgt_filt) if self._y_tgt_filt is not None else com_y
                                    push_y_s4 = float(np.clip(-4.0 * (com_y - y_tgt_s4) - 0.8 * com_vy - 0.8 * self._int_y, -1.5, 1.5))
                                    u[tr_hr] = float(np.clip(trail_hr_sup + 0.15 * push_y_s4 + 1.0 * roll_rad + 0.14 * roll_vel, tr_hr_lo, tr_hr_hi))
                                    u[tr_ar] = float(np.clip(-s * 0.10 + 0.25 * roll_rad + 0.20 * push_y_s4, -0.38, 0.38))
                                    u[tr_ap] = float(
                                        np.clip(-0.48 * u[tr_k] + 2.2 * (com_x - tr_sx) + 0.55 * com_vx + 0.6 * pitch_rad + 0.10 * pitch_vel, -0.75, 0.75)
                                    )

                                    if (s4 >= 0.72 and fz_out >= 60.0) or s4 >= 1.0 - 1e-9:
                                        self._e3_s4_active = False
                                        self._e3_s4_done = True
                                        self._e3_s4_t_end = float(data.time)
                                        self._e3_s4_td_ox = out_sx
                                        self._e3_s4_td_cpx = cp_x_e3
                                        self._e3_s4_post_t = 0.0
                                        self._e3_s4_u_exit = (
                                            float(data.qpos[out_q[2]]),
                                            float(data.qpos[out_q[3]]),
                                            float(data.qpos[out_q[4]]),
                                            float(data.qpos[out_q[1]]),
                                            float(data.qpos[tr_q[1]]),
                                        )
                                else:
                                    # 3. Smooth post-Step-4 or post-Step-3 cosine exit blend back into LAND_2
                                    if self._e3_s4_done and self._e3_s4_u_exit is not None:
                                        blend4 = float(self.cfg.e3_s4_blend_s)
                                        if self._e3_s4_post_t < blend4:
                                            self._e3_act_ticks += 1
                                            self._e3_s4_post_t += dt
                                            w_b4 = 0.5 * (1.0 - math.cos(math.pi * min(1.0, self._e3_s4_post_t / max(blend4, 1e-6))))
                                            hp0, k0, ap0, hr0, thr0 = self._e3_s4_u_exit
                                            u[out_hp] = (1.0 - w_b4) * hp0 + w_b4 * u[out_hp]
                                            u[out_k] = (1.0 - w_b4) * k0 + w_b4 * u[out_k]
                                            u[out_ap] = (1.0 - w_b4) * ap0 + w_b4 * u[out_ap]
                                            u[out_hr] = (1.0 - w_b4) * hr0 + w_b4 * u[out_hr]
                                            u[tr_hr] = (1.0 - w_b4) * thr0 + w_b4 * u[tr_hr]
                                    elif self._e3_s3_done and self._e3_u_exit is not None:
                                        blend3 = float(self.cfg.e3_s3_blend_s)
                                        self._e3_post_t += dt
                                        if self._e3_post_t <= blend3 + 1e-9:
                                            self._e3_act_ticks += 1
                                            w_b3 = 0.5 * (1.0 - math.cos(math.pi * min(1.0, self._e3_post_t / max(blend3, 1e-6))))
                                            hp0, k0, ap0, hr0, ohr0 = self._e3_u_exit
                                            u[tr_hp] = (1.0 - w_b3) * hp0 + w_b3 * u[tr_hp]
                                            u[tr_k] = (1.0 - w_b3) * k0 + w_b3 * u[tr_k]
                                            u[tr_ap] = (1.0 - w_b3) * ap0 + w_b3 * u[tr_ap]
                                            u[tr_hr] = (1.0 - w_b3) * hr0 + w_b3 * u[tr_hr]
                                            u[out_hr] = (1.0 - w_b3) * ohr0 + w_b3 * u[out_hr]

                                    # 4. Post-Step-3 _out_sustained_loss outward hip-roll cap (medium-step 35-40 deg regime)
                                    if (
                                        self._e3_s3_done
                                        and (not self._e3_s4_done)
                                        and self._t_ho is None
                                        and self._out_sustained_loss
                                        and self._e3_req_travel <= 0.24
                                    ):
                                        cap_s3 = float(self.cfg.e3_post_s3_sust_cap_rad)
                                        if s * u[out_hr] > cap_s3:
                                            u[out_hr] = float(s * cap_s3)

                    # G3-P3-D2 Block D4: Post-push oblique LAND_2 knee-relaxation ramp when stall-breaker is latched
                    if _d4_ob_ramp_active and self._t_ho is None and self.observer.push_ended:
                        t_ramp_in = (self._t_seq - 0.35) if _d4_ob_short_bwd else (self._d4_post_push_land2_s - 1.40)
                        if t_ramp_in > 0.0:
                            dk_d4 = float(np.clip(0.08 * min(1.0, t_ramp_in / 0.40), 0.0, 0.08))
                            u[out_k] = max(0.06, u[out_k] - dk_d4)
                            u[out_hp] = float(np.clip(u[out_hp] + 0.5 * dk_d4, -1.30, 0.75))
                            u[out_ap] = float(np.clip(u[out_ap] + 0.5 * dk_d4, -0.75, 0.75))
                            u[tr_k] = min(1.50, u[tr_k] + 0.5 * dk_d4)

        # Smooth command slew when preempting out of HANDOFF_BLEND (no blend restart, zero jump)
        if self._preempt_slew_u0 is not None:
            self._preempt_slew_elapsed += max(0.0, dt)
            s_sl = min(1.0, self._preempt_slew_elapsed / max(self.cfg.preempt_slew_T_s, 1e-6))
            a_sl = 0.5 * (1.0 - math.cos(math.pi * s_sl))
            u = (1.0 - a_sl) * self._preempt_slew_u0 + a_sl * u
            if s_sl >= 1.0 - 1e-9:
                self._preempt_slew_u0 = None
                self._preempt_slew_elapsed = 0.0

        return self._finalize_hlm7_arm_stabilization(ctrl, u, dt)

    def get_diagnostic_snapshot(self) -> dict:
        return {
            "mode": self.mode,
            "stance_state": self.stance_state,
            "launched_from_wide": self._launched_from_wide,
            "step_dir": self.step_dir,
            "out_side": self.out_side,
            "trail_side": self.trail_side,
            "phase": self._phase,
            "seq": self._seq,
            "fy_ext_lpf": float(self.observer.fy_lpf),
            "fx_ext_lpf": float(self.observer.fx_lpf),
            "fx_pre_N": float(self._fx_pre_N),
            "fx_pre_latched": bool(self._fx_pre_latched),
            "oblique_active_ticks": int(self._oblique_active_ticks),
            "e3_act_ticks": int(self._e3_act_ticks),
            "e3_s3_ticks": int(self._e3_s3_ticks),
            "e3_s4_ticks": int(self._e3_s4_ticks),
            "a1_pre_abort": bool(self._a1_pre_abort),
            "a1_short_skip": bool(self._a1_short_skip),
            "a1_obs_end_before_sw2": bool(self._a1_obs_end_before_sw2),
            "a2_fy_pre_N": float(self._a2_fy_pre_N),
            "a2_hf_active": bool(self._a2_hf_active),
            "t_onset_est": float(self._t_onset),
            "t_detect": float(self._t_detect),
            "t_ho": self._t_ho,
            "g2_u_deg": math.degrees(self._g2_u),
            "g3l_engaged": self._g3l_engaged,
            "g3l_done": self._g3l_done,
            "g3l_pre_pauses": self._g3l_pre_pauses,
            "g3l_emg_aborts": self._g3l_emg_aborts,
            "lpf_state": self._lpf_state,
            "lpf_init_jump_deg": self._lpf_init_jump_deg,
            "lpf_max_blendout_du_deg": self._lpf_max_blendout_du_deg,
            "wide_ar_lpf_state": self._wide_ar_lpf_state,
            "wide_ar_lpf_raw_left_deg": math.degrees(self._wide_ar_lpf_raw["left"]),
            "wide_ar_lpf_raw_right_deg": math.degrees(self._wide_ar_lpf_raw["right"]),
            "wide_ar_lpf_filt_left_deg": (
                math.degrees(self._wide_ar_lpf_filt["left"]) if self._wide_ar_lpf_filt["left"] is not None else 0.0
            ),
            "wide_ar_lpf_filt_right_deg": (
                math.degrees(self._wide_ar_lpf_filt["right"]) if self._wide_ar_lpf_filt["right"] is not None else 0.0
            ),
            "wide_ar_lpf_init_jump_deg": self._wide_ar_lpf_init_jump_deg,
            "wide_ar_lpf_max_du_raw_deg": self._wide_ar_lpf_max_du_raw_deg,
            "wide_ar_lpf_max_du_filt_deg": self._wide_ar_lpf_max_du_filt_deg,
            "retire_count": self._retire_count,
            "yield_count": self._yield_count,
            "preempt_count": self._preempt_count,
            "yield_relax_active": self._yield_relax_active,
        }
