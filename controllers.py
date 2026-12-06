import numpy as np
from asv_model import wrap_angle


class PolePlacedAutopilot:
    """
    Yaw PID (rudder delta) + Surge PI (thrust Tp) tuned via exact pole placement.
    Includes feedforward cruise trim, derivative on estimated yaw rate, and anti-windup.
    """

    def __init__(self, model, wn_psi=0.70, zeta_psi=0.90, p_psi=0.30,
                 wn_u=0.45, zeta_u=0.90):
        self.model = model

        # SISO Yaw linearization: r_dot = -a_r * r + b_r * delta, psi_dot = r
        self.a_r = model.dr1 / model.m33
        self.b_r = (model.N_delta * model.U0**2) / model.m33

        # Match s^3 + (a_r + b_r*Kd)s^2 + b_r*Kp*s + b_r*Ki = (s + p)(s^2 + 2*zeta*wn*s + wn^2)
        self.Kd_psi = (p_psi + 2.0 * zeta_psi * wn_psi - self.a_r) / self.b_r
        self.Kp_psi = (wn_psi**2 + 2.0 * zeta_psi * wn_psi * p_psi) / self.b_r
        self.Ki_psi = (p_psi * wn_psi**2) / self.b_r

        # Closed-loop yaw matrix eigenvalues verification
        A_cl_psi = np.array([
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [-self.b_r * self.Ki_psi, -self.b_r * self.Kp_psi, -(self.a_r + self.b_r * self.Kd_psi)],
        ])
        self.yaw_poles = np.linalg.eigvals(A_cl_psi)

        # SISO Surge linearization: u_dot = -a_u * du + b_u * dTp
        self.a_u = (model.du1 + 2.0 * model.du2 * model.U0) / model.m11
        self.b_u = 1.0 / model.m11

        self.Kp_u = (2.0 * zeta_u * wn_u - self.a_u) / self.b_u
        self.Ki_u = (wn_u**2) / self.b_u

        A_cl_u = np.array([
            [0.0, 1.0],
            [-self.b_u * self.Ki_u, -(self.a_u + self.b_u * self.Kp_u)],
        ])
        self.surge_poles = np.linalg.eigvals(A_cl_u)

        self.reset()

    def reset(self):
        self.int_psi = 0.0
        self.int_u = 0.0

    def compute(self, x_hat, u_d, psi_d, dt):
        _, _, psi_hat, u_hat, _, r_hat = x_hat

        # --- Surge PI with trim feedforward & anti-windup ---
        e_u = u_d - u_hat
        Tp_ff = self.model.du1 * u_d + self.model.du2 * abs(u_d) * u_d
        Tp_unsat = Tp_ff + self.Kp_u * e_u + self.Ki_u * self.int_u
        Tp = np.clip(Tp_unsat, self.model.Tp_min, self.model.Tp_max)
        if Tp == Tp_unsat or (Tp == self.model.Tp_max and e_u < 0) or (Tp == self.model.Tp_min and e_u > 0):
            self.int_u += e_u * dt

        # --- Yaw PID (derivative on estimated yaw rate r_hat) & anti-windup ---
        e_psi = wrap_angle(psi_d - psi_hat)
        delta_unsat = self.Kp_psi * e_psi + self.Ki_psi * self.int_psi - self.Kd_psi * r_hat
        delta = np.clip(delta_unsat, -self.model.delta_max, self.model.delta_max)
        if abs(delta_unsat) < self.model.delta_max or (delta_unsat * e_psi < 0):
            self.int_psi += e_psi * dt

        return np.array([Tp, delta], dtype=float)

    def yaw_stability_margins(self):
        """Compute exact phase margin (deg) and delay margin (s) of the yaw open-loop."""
        w = np.logspace(-3, 2, 20000)
        s = 1j * w
        # Open-loop L(s) = (Kp + Ki/s + Kd*s) * b_r / (s*(s + a_r))
        L = (self.Kp_psi + self.Ki_psi / s + self.Kd_psi * s) * (self.b_r / (s * (s + self.a_r)))
        mag = np.abs(L)
        idx = np.argmin(np.abs(mag - 1.0))
        w_gc = w[idx]
        phase_deg = np.rad2deg(np.angle(L[idx]))
        pm_deg = 180.0 + phase_deg
        delay_margin_s = np.deg2rad(pm_deg) / w_gc
        return pm_deg, delay_margin_s, w_gc
