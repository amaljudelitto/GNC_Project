import sys
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

from asv_model import ASVModel, wrap_angle
from controllers import PolePlacedAutopilot
from observers import LuenbergerObserver, ExtendedKalmanFilter
from guidance import WaypointLOSGuidance, TargetTrackingGuidance
from simulate import simulate_path_following, simulate_target_tracking

os.makedirs("outputs", exist_ok=True)
WAYPOINTS = [(0, 0), (140, 0), (140, 70), (20, 70), (20, 140), (160, 140)]
CURRENT_DIST = (0.35, -0.55)  # 0.65 m/s cross-current in NED
WAVE_AMP = 45.0               # N*m wave yaw moment


def print_system_verification(model, ctrl):
    info = model.system_analysis()
    pm, dm, w_gc = ctrl.yaw_stability_margins()
    print("=" * 68)
    print("OE5310 ASV GNC — MODEL, LINEARIZATION & STABILITY VERIFICATION")
    print("=" * 68)
    print(f"Operating point: U0 = {model.U0:.1f} m/s, Trim Thrust Tp0 = {model.Tp0:.1f} N")
    print(f"Analytic vs Finite-Diff Jacobian max error : {info['jac_err']:.2e}")
    print(f"Controllability rank (6-state)             : {info['rank_C']}/6 (PBH: {info['pbh_ctrl']})")
    print(f"Observability rank   (6-state)             : {info['rank_O']}/6 (PBH: {info['pbh_obs']})")
    print(f"Directional Stability Index C              : {info['C_index']:.1f} (> 0 => Stable)")
    print(f"Open-loop sway-yaw eigenvalues             : {np.round(info['vr_eigs'], 4)}")
    print("-" * 68)
    print(f"Yaw PID Gains   : Kp={ctrl.Kp_psi:.3f}, Ki={ctrl.Ki_psi:.3f}, Kd={ctrl.Kd_psi:.3f}")
    print(f"Yaw CL Poles    : {np.round(ctrl.yaw_poles, 4)}")
    print(f"Yaw Margins     : Phase Margin = {pm:.1f} deg, Delay Margin = {dm:.2f} s (w_gc={w_gc:.2f} rad/s)")
    print(f"Surge PI Gains  : Kp={ctrl.Kp_u:.1f}, Ki={ctrl.Ki_u:.1f}")
    print(f"Surge CL Poles  : {np.round(ctrl.surge_poles, 4)}")
    print("=" * 68)


def run_noise_sweep(model, ctrl):
    mults = [0.25, 0.5, 1.0, 2.0, 4.0]
    n_runs = 5
    x0 = [0.0, 12.0, 0.0, model.U0, 0.0, 0.0]

    lu_pos, lu_psi, lu_v = [], [], []
    ekf_pos, ekf_psi, ekf_v, ekf_ye = [], [], [], []

    print("\nOBSERVER NOISE SWEEP (Luenberger vs EKF, 5 runs/level):")
    print(f"{'Noise':>6} | {'Pos RMSE (LU/EKF) [m]':>22} | {'Psi RMSE (LU/EKF) [deg]':>24} | {'Sway RMSE (LU/EKF)':>18}")
    for m in mults:
        lp, lpsi, lv, ep, epsi, ev, eye = [], [], [], [], [], [], []
        for s in range(n_runs):
            g1 = WaypointLOSGuidance(WAYPOINTS, use_ilos=False)
            r_lu = simulate_path_following(model, ctrl, LuenbergerObserver(model), g1, x0, noise_mult=m, seed=100 + s)
            g2 = WaypointLOSGuidance(WAYPOINTS, use_ilos=False)
            r_ekf = simulate_path_following(model, ctrl, ExtendedKalmanFilter(model), g2, x0, noise_mult=m, seed=100 + s)

            lp.append(np.sqrt(np.mean(np.sum((r_lu["x"][:, :2] - r_lu["x_hat"][:, :2])**2, axis=1))))
            lpsi.append(np.rad2deg(np.sqrt(np.mean(wrap_angle(r_lu["x"][:, 2] - r_lu["x_hat"][:, 2])**2))))
            lv.append(np.sqrt(np.mean((r_lu["x"][:, 4] - r_lu["x_hat"][:, 4])**2)))

            ep.append(np.sqrt(np.mean(np.sum((r_ekf["x"][:, :2] - r_ekf["x_hat"][:, :2])**2, axis=1))))
            epsi.append(np.rad2deg(np.sqrt(np.mean(wrap_angle(r_ekf["x"][:, 2] - r_ekf["x_hat"][:, 2])**2))))
            ev.append(np.sqrt(np.mean((r_ekf["x"][:, 4] - r_ekf["x_hat"][:, 4])**2)))
            eye.append(np.sqrt(np.mean(r_ekf["ye"]**2)))

        lu_pos.append(np.mean(lp)); lu_psi.append(np.mean(lpsi)); lu_v.append(np.mean(lv))
        ekf_pos.append(np.mean(ep)); ekf_psi.append(np.mean(epsi)); ekf_v.append(np.mean(ev))
        ekf_ye.append(np.mean(eye))
        print(f"{m:5.2f}x | {lu_pos[-1]:9.3f} / {ekf_pos[-1]:<9.3f} | {lu_psi[-1]:10.3f} / {ekf_psi[-1]:<10.3f} | {lu_v[-1]:7.3f} / {ekf_v[-1]:<7.3f}")

    fig, axes = plt.subplots(1, 4, figsize=(16, 3.8))
    for ax, lu_d, ekf_d, title, ylabel in [
        (axes[0], lu_pos, ekf_pos, "Position RMSE", "RMSE [m]"),
        (axes[1], lu_psi, ekf_psi, "Heading RMSE", "RMSE [deg]"),
        (axes[2], lu_v, ekf_v, "Sway-Speed RMSE", "RMSE [m/s]"),
    ]:
        ax.plot(mults, lu_d, "o-", label="Luenberger")
        ax.plot(mults, ekf_d, "s-", label="EKF")
        ax.set_xscale("log", base=2); ax.set_xticks(mults); ax.set_xticklabels(mults)
        ax.set_title(title); ax.set_xlabel("Noise Multiplier"); ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.4); ax.legend()

    axes[3].plot(mults, ekf_ye, "s-", color="tab:green")
    axes[3].set_xscale("log", base=2); axes[3].set_xticks(mults); axes[3].set_xticklabels(mults)
    axes[3].set_ylim(0, max(ekf_ye) * 1.5)
    axes[3].set_title("Closed-Loop RMS Cross-Track (EKF)")
    axes[3].set_xlabel("Noise Multiplier"); axes[3].set_ylabel("RMS ye [m]")
    axes[3].grid(True, alpha=0.4)
    plt.tight_layout()
    plt.savefig("outputs/fig1_observer_noise_sweep.png", dpi=300)
    plt.close()


def run_path_following_suite(model, ctrl):
    x0 = [0.0, 12.0, 0.0, model.U0, 0.0, 0.0]
    cases = [
        ("Nominal (LOS)", 0.0, (0.0, 0.0), 0.0, False),
        ("Noise only (LOS)", 1.0, (0.0, 0.0), 0.0, False),
        ("Noise + Current (LOS)", 1.0, CURRENT_DIST, WAVE_AMP, False),
        ("Noise + Current (ILOS)", 1.0, CURRENT_DIST, WAVE_AMP, True),
    ]
    results = {}
    print("\nPATH FOLLOWING METRICS (Lawnmower Survey Pattern):")
    for name, nm, cur, wamp, ilos in cases:
        res = simulate_path_following(
            model, ctrl, ExtendedKalmanFilter(model),
            WaypointLOSGuidance(WAYPOINTS, use_ilos=ilos),
            x0, noise_mult=nm, current_ned=cur, wave_amp=wamp
        )
        results[name] = res
        rms_ye = np.sqrt(np.mean(res["ye"]**2))
        mean_ye = np.mean(np.abs(res["ye"]))
        rud_eff = np.trapezoid(np.rad2deg(res["u"][:, 1])**2, res["t"])
        print(f"  {name:24s} | RMS ye = {rms_ye:5.2f} m | Mean |ye| = {mean_ye:5.2f} m | Rudder Effort = {rud_eff:7.1f} deg^2*s")

    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
    wp = np.array(WAYPOINTS)
    axes[0, 0].plot(wp[:, 0], wp[:, 1], "k--o", lw=1.5, label="Waypoints")
    for name, res in results.items():
        axes[0, 0].plot(res["x"][:, 0], res["x"][:, 1], label=name)
        axes[0, 1].plot(res["t"], res["ye"], label=name)
    axes[0, 0].set_title("Path Following: Lawnmower Survey Trajectory")
    axes[0, 0].set_xlabel("North x [m]"); axes[0, 0].set_ylabel("East y [m]")
    axes[0, 0].axis("equal"); axes[0, 0].grid(True, alpha=0.4); axes[0, 0].legend(fontsize=8)

    axes[0, 1].set_title("Cross-Track Error y_e(t)")
    axes[0, 1].set_xlabel("Time [s]"); axes[0, 1].set_ylabel("y_e [m]")
    axes[0, 1].grid(True, alpha=0.4); axes[0, 1].legend(fontsize=8)

    r_ilos = results["Noise + Current (ILOS)"]
    axes[1, 0].plot(r_ilos["t"], r_ilos["u"][:, 0], color="tab:blue")
    axes[1, 0].set_title("Propeller Thrust T_p (Noise + Current, ILOS)")
    axes[1, 0].set_xlabel("Time [s]"); axes[1, 0].set_ylabel("Thrust [N]"); axes[1, 0].grid(True, alpha=0.4)

    axes[1, 1].plot(r_ilos["t"], np.rad2deg(r_ilos["u"][:, 1]), color="tab:red")
    axes[1, 1].axhline(35, ls="--", color="k", alpha=0.5); axes[1, 1].axhline(-35, ls="--", color="k", alpha=0.5)
    axes[1, 1].set_title("Rudder Deflection delta (Noise + Current, ILOS)")
    axes[1, 1].set_xlabel("Time [s]"); axes[1, 1].set_ylabel("Rudder [deg]"); axes[1, 1].grid(True, alpha=0.4)

    plt.tight_layout()
    plt.savefig("outputs/fig2_path_following.png", dpi=300)
    plt.close()
    return results


def run_target_tracking_suite(model, ctrl):
    x0 = [0.0, 0.0, 0.0, 4.5, 0.0, 0.0]
    cases = [
        ("True PN (Nominal)", "PN", 0.0, (0.0, 0.0), 0.0),
        ("True PN (Noise)", "PN", 1.0, (0.0, 0.0), 0.0),
        ("True PN (Noise + Current)", "PN", 1.0, CURRENT_DIST, WAVE_AMP),
        ("Pure Pursuit (Noise + Current)", "PP", 1.0, CURRENT_DIST, WAVE_AMP),
    ]
    results = {}
    print("\nTARGET TRACKING METRICS (Curving Evasive Target):")
    for name, mode, nm, cur, wamp in cases:
        res = simulate_target_tracking(
            model, ctrl, ExtendedKalmanFilter(model),
            TargetTrackingGuidance(mode=mode, N_nav=4.0),
            x0, noise_mult=nm, current_ned=cur, wave_amp=wamp
        )
        results[name] = res
        t_int = res["t"][-1]
        rud_eff = np.trapezoid(np.rad2deg(res["u"][:, 1])**2, res["t"])
        mask = res["R"] > 15.0
        peak_ldot = np.max(np.abs(np.rad2deg(res["lam_dot"][mask]))) if np.any(mask) else 0.0
        print(f"  {name:30s} | Intercept = {t_int:5.1f} s ({res['intercepted']}) | Rudder Effort = {rud_eff:7.1f} | Peak |lam_dot| = {peak_ldot:5.2f} deg/s")

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for name, res in results.items():
        axes[0, 0].plot(res["x"][:, 0], res["x"][:, 1], label=name)
        axes[0, 1].plot(res["t"], res["R"], label=name)
        axes[0, 2].plot(res["t"], np.rad2deg(res["lam"]), label=name)
        axes[1, 0].plot(res["t"], np.rad2deg(res["lam_dot"]), label=name)
        axes[1, 1].plot(res["t"], res["u"][:, 0], label=name)
        axes[1, 2].plot(res["t"], np.rad2deg(res["u"][:, 1]), label=name)

    # Plot target track from longest run
    longest = max(results.values(), key=lambda r: len(r["t"]))
    axes[0, 0].plot(longest["p_T"][:, 0], longest["p_T"][:, 1], "k:", lw=2, label="Target Path")

    titles = [
        ("Interception Trajectory", "North x [m]", "East y [m]"),
        ("Range to Target R(t)", "Time [s]", "Range [m]"),
        ("LOS Angle lambda(t)", "Time [s]", "Angle [deg]"),
        ("LOS Rate lambda_dot(t)", "Time [s]", "Rate [deg/s]"),
        ("Propeller Thrust T_p", "Time [s]", "Thrust [N]"),
        ("Rudder Angle delta(t)", "Time [s]", "Rudder [deg]"),
    ]
    for ax, (ti, xl, yl) in zip(axes.flat, titles):
        ax.set_title(ti); ax.set_xlabel(xl); ax.set_ylabel(yl)
        ax.grid(True, alpha=0.4); ax.legend(fontsize=7)

    plt.tight_layout()
    plt.savefig("outputs/fig3_target_tracking.png", dpi=300)
    plt.close()
    return results


def run_delay_robustness(model, ctrl):
    x0 = [0.0, 12.0, 0.0, model.U0, 0.0, 0.0]
    est_delays = [0.0, 0.5, 1.0]
    act_delays = [0.0, 0.25, 0.5, 1.0]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    print("\nDELAY ROBUSTNESS SWEEP (Path Following, EKF in loop):")
    for ed in est_delays:
        rms_list, eff_list = [], []
        for ad in act_delays:
            res = simulate_path_following(
                model, ctrl, ExtendedKalmanFilter(model),
                WaypointLOSGuidance(WAYPOINTS, use_ilos=False),
                x0, T_max=100.0, noise_mult=1.0,
                est_delay_s=ed, act_delay_s=ad
            )
            rms_ye = np.sqrt(np.mean(res["ye"]**2))
            rud_eff = np.trapezoid(np.rad2deg(res["u"][:, 1])**2, res["t"]) / 1e3
            rms_list.append(rms_ye)
            eff_list.append(rud_eff)
            print(f"  est={ed:.2f}s, act={ad:.2f}s (total={ed+ad:.2f}s) | RMS ye={rms_ye:6.2f} m | Rudder Effort={rud_eff:6.2f} x10^3 deg^2*s")
        ax1.plot(act_delays, rms_list, "o-", label=f"Est. delay {ed:.2f} s")
        ax2.plot(act_delays, eff_list, "o-", label=f"Est. delay {ed:.2f} s")

    ax1.set_title("Delay Robustness: Cross-Track Error"); ax1.set_xlabel("Actuation Delay [s]"); ax1.set_ylabel("RMS ye [m]")
    ax2.set_title("Delay Robustness: Rudder Effort"); ax2.set_xlabel("Actuation Delay [s]"); ax2.set_ylabel("Effort [10^3 deg^2 s]")
    for ax in (ax1, ax2):
        ax.grid(True, alpha=0.4); ax.legend()
    plt.tight_layout()
    plt.savefig("outputs/fig4_delay_robustness.png", dpi=300)
    plt.close()


def run_live_demo(pf_res, tt_res):
    """Side-by-side live animation for 5-10 min presentation demo."""
    r_pf = pf_res["Noise + Current (ILOS)"]
    r_tt = tt_res["True PN (Noise + Current)"]
    wp = np.array(WAYPOINTS)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))
    fig.suptitle("OE5310 Live Demo — ASV Closed-Loop GNC (Noise + Ocean Current + Waves)", fontsize=13)

    # Path Following axis
    ax1.plot(wp[:, 0], wp[:, 1], "k--o", alpha=0.6, label="Waypoints")
    pf_line, = ax1.plot([], [], "b-", lw=2, label="ASV (ILOS + EKF)")
    pf_dot, = ax1.plot([], [], "ro", ms=7)
    ax1.set_xlim(-20, 180); ax1.set_ylim(-20, 165); ax1.set_aspect("equal")
    ax1.set_title("Path Following (Lawnmower Survey)"); ax1.set_xlabel("North [m]"); ax1.set_ylabel("East [m]")
    ax1.grid(True, alpha=0.4); ax1.legend()

    # Target Tracking axis
    tt_asv, = ax2.plot([], [], "g-", lw=2, label="Interceptor ASV (True PN)")
    tt_tgt, = ax2.plot([], [], "k:", lw=2, label="Curving Target")
    tt_asv_dot, = ax2.plot([], [], "go", ms=7)
    tt_tgt_dot, = ax2.plot([], [], "ks", ms=7)
    ax2.set_xlim(-10, 190); ax2.set_ylim(-70, 60); ax2.set_aspect("equal")
    ax2.set_title("Target Interception (True PN + EKF)"); ax2.set_xlabel("North [m]"); ax2.set_ylabel("East [m]")
    ax2.grid(True, alpha=0.4); ax2.legend()

    n_frames = max(len(r_pf["t"]), len(r_tt["t"]))
    stride = 6

    def update(frame):
        i_pf = min(frame * stride, len(r_pf["t"]) - 1)
        i_tt = min(frame * stride, len(r_tt["t"]) - 1)

        pf_line.set_data(r_pf["x"][:i_pf, 0], r_pf["x"][:i_pf, 1])
        pf_dot.set_data([r_pf["x"][i_pf, 0]], [r_pf["x"][i_pf, 1]])

        tt_asv.set_data(r_tt["x"][:i_tt, 0], r_tt["x"][:i_tt, 1])
        tt_tgt.set_data(r_tt["p_T"][:i_tt, 0], r_tt["p_T"][:i_tt, 1])
        tt_asv_dot.set_data([r_tt["x"][i_tt, 0]], [r_tt["x"][i_tt, 1]])
        tt_tgt_dot.set_data([r_tt["p_T"][i_tt, 0]], [r_tt["p_T"][i_tt, 1]])
        return pf_line, pf_dot, tt_asv, tt_tgt, tt_asv_dot, tt_tgt_dot

    ani = FuncAnimation(fig, update, frames=n_frames // stride, interval=30, blit=True)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    model = ASVModel()
    ctrl = PolePlacedAutopilot(model)

    print_system_verification(model, ctrl)
    run_noise_sweep(model, ctrl)
    pf_results = run_path_following_suite(model, ctrl)
    tt_results = run_target_tracking_suite(model, ctrl)
    run_delay_robustness(model, ctrl)
    print("\nAll figures saved to ./outputs/ (300 DPI).")

    if "--demo" in sys.argv:
        run_live_demo(pf_results, tt_results)
