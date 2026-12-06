import numpy as np
from collections import deque
from asv_model import wrap_angle


def simulate_path_following(
    model, controller, observer, guidance,
    x0, u_d=4.0, T_max=170.0, dt=0.05,
    noise_mult=1.0, sigma_pos=0.4, sigma_psi_deg=0.6,
    current_ned=(0.0, 0.0), wave_amp=0.0,
    est_delay_s=0.0, act_delay_s=0.0, seed=42
):
    rng = np.random.default_rng(seed)
    controller.reset()
    observer.reset(x0)
    guidance.reset()

    x = np.array(x0, dtype=float).copy()
    n_steps = int(T_max / dt)

    est_buf_len = max(1, int(round(est_delay_s / dt)) + 1)
    act_buf_len = max(1, int(round(act_delay_s / dt)) + 1)
    est_buf = deque([x.copy()] * est_buf_len, maxlen=est_buf_len)
    act_buf = deque([np.array([model.Tp0, 0.0])] * act_buf_len, maxlen=act_buf_len)

    t_hist, x_hist, xhat_hist, u_hist, ye_hist = [], [], [], [], []

    for k in range(n_steps):
        t = k * dt
        # Noisy GPS + Compass measurement
        v_meas = np.array([
            rng.normal(0.0, noise_mult * sigma_pos),
            rng.normal(0.0, noise_mult * sigma_pos),
            rng.normal(0.0, noise_mult * np.deg2rad(sigma_psi_deg)),
        ]) if noise_mult > 0 else np.zeros(3)
        z = model.H @ x + v_meas
        z[2] = wrap_angle(z[2])

        # Control computed from delayed estimate
        x_hat_delayed = est_buf[0]
        psi_d, _, finished = guidance.compute(x_hat_delayed, dt)

        # True cross-track error for evaluation
        p_k = guidance.waypoints[guidance.seg_idx]
        p_next = guidance.waypoints[guidance.seg_idx + 1]
        alpha_k = np.arctan2(p_next[1] - p_k[1], p_next[0] - p_k[0])
        ye_true = -(x[0] - p_k[0]) * np.sin(alpha_k) + (x[1] - p_k[1]) * np.cos(alpha_k)

        u_cmd = controller.compute(x_hat_delayed, u_d, psi_d, dt)
        act_buf.append(u_cmd)
        u_applied = act_buf[0]

        # Observer step (uses commanded input & current measurement)
        x_hat = observer.step(u_cmd, z, dt)
        est_buf.append(x_hat)

        # Log
        t_hist.append(t)
        x_hist.append(x.copy())
        xhat_hist.append(x_hat.copy())
        u_hist.append(u_applied.copy())
        ye_hist.append(ye_true)

        if finished:
            break

        # Plant RK4 integration with ocean current & wave yaw disturbance
        wave_dr = wave_amp * np.sin(0.35 * t)
        f = lambda s: model.dynamics(s, u_applied, current_ned=current_ned, wave_dr=wave_dr)
        k1 = f(x)
        k2 = f(x + 0.5 * dt * k1)
        k3 = f(x + 0.5 * dt * k2)
        k4 = f(x + dt * k3)
        x = x + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        x[2] = wrap_angle(x[2])

    return {
        "t": np.array(t_hist),
        "x": np.array(x_hist),
        "x_hat": np.array(xhat_hist),
        "u": np.array(u_hist),
        "ye": np.array(ye_hist),
    }


def simulate_target_tracking(
    model, controller, observer, guidance,
    x0, u_d=4.5, T_max=90.0, dt=0.05,
    noise_mult=1.0, sigma_pos=0.4, sigma_psi_deg=0.6,
    current_ned=(0.0, 0.0), wave_amp=0.0,
    capture_radius=4.0, seed=42
):
    rng = np.random.default_rng(seed)
    controller.reset()
    observer.reset(x0)
    guidance.reset()

    x = np.array(x0, dtype=float).copy()
    # Curving evasive target: starts at (165, -55), speed 1.8 m/s, gentle turn
    p_T = np.array([165.0, -55.0])
    v_T_speed = 1.8
    psi_T = np.deg2rad(105.0)
    omega_T = 0.012  # rad/s curving turn

    n_steps = int(T_max / dt)
    t_hist, x_hist, pT_hist, u_hist = [], [], [], []
    R_hist, lam_hist, lamdot_hist = [], [], []
    intercepted = False

    for k in range(n_steps):
        t = k * dt
        v_T = np.array([v_T_speed * np.cos(psi_T), v_T_speed * np.sin(psi_T)])

        v_meas = np.array([
            rng.normal(0.0, noise_mult * sigma_pos),
            rng.normal(0.0, noise_mult * sigma_pos),
            rng.normal(0.0, noise_mult * np.deg2rad(sigma_psi_deg)),
        ]) if noise_mult > 0 else np.zeros(3)
        z = model.H @ x + v_meas
        z[2] = wrap_angle(z[2])

        x_hat = observer.x_hat.copy()
        psi_d, _, _, _ = guidance.compute(x_hat, p_T, v_T, dt)

        # True LOS metrics for evaluation
        c, s = np.cos(x[2]), np.sin(x[2])
        v_I_true = np.array([x[3] * c - x[4] * s, x[3] * s + x[4] * c])
        R_vec = p_T - x[:2]
        R_true = np.linalg.norm(R_vec)
        R_dot = v_T - v_I_true
        lam_true = np.arctan2(R_vec[1], R_vec[0])
        lamdot_true = (R_vec[0] * R_dot[1] - R_vec[1] * R_dot[0]) / max(R_true**2, 1e-4)

        u_cmd = controller.compute(x_hat, u_d, psi_d, dt)
        observer.step(u_cmd, z, dt)

        t_hist.append(t)
        x_hist.append(x.copy())
        pT_hist.append(p_T.copy())
        u_hist.append(u_cmd.copy())
        R_hist.append(R_true)
        lam_hist.append(lam_true)
        lamdot_hist.append(lamdot_true)

        if R_true <= capture_radius:
            intercepted = True
            break

        # Advance plant (RK4) and curving target
        wave_dr = wave_amp * np.sin(0.35 * t)
        f = lambda s_: model.dynamics(s_, u_cmd, current_ned=current_ned, wave_dr=wave_dr)
        k1 = f(x)
        k2 = f(x + 0.5 * dt * k1)
        k3 = f(x + 0.5 * dt * k2)
        k4 = f(x + dt * k3)
        x = x + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        x[2] = wrap_angle(x[2])

        p_T = p_T + v_T * dt
        psi_T = wrap_angle(psi_T + omega_T * dt)

    return {
        "t": np.array(t_hist),
        "x": np.array(x_hist),
        "p_T": np.array(pT_hist),
        "u": np.array(u_hist),
        "R": np.array(R_hist),
        "lam": np.array(lam_hist),
        "lam_dot": np.array(lamdot_hist),
        "intercepted": intercepted,
    }
