import numpy as np
from asv_model import wrap_angle


class WaypointLOSGuidance:
    """
    Lookahead LOS (Method B with sideslip compensation) and Bounded Integral LOS (ILOS)
    for multi-waypoint path following.
    """

    def __init__(self, waypoints, delta_lookahead=32.0, R_accept=14.0,
                 use_ilos=False, kappa=0.18):
        self.waypoints = np.array(waypoints, dtype=float)
        self.Delta = delta_lookahead
        self.R_accept = R_accept
        self.use_ilos = use_ilos
        self.kappa = kappa
        self.reset()

    def reset(self):
        self.seg_idx = 0
        self.y_int = 0.0
        self.finished = False

    def compute(self, x_hat, dt):
        x, y, _, u, v, _ = x_hat
        p = np.array([x, y])

        p_k = self.waypoints[self.seg_idx]
        p_next = self.waypoints[self.seg_idx + 1]
        seg_vec = p_next - p_k
        seg_len = np.linalg.norm(seg_vec)
        alpha_k = np.arctan2(seg_vec[1], seg_vec[0])

        dx, dy = p[0] - p_k[0], p[1] - p_k[1]
        s_along = dx * np.cos(alpha_k) + dy * np.sin(alpha_k)

        # Switch if within acceptance circle OR past the end of the segment
        if np.linalg.norm(p_next - p) < self.R_accept or s_along >= seg_len:
            if self.seg_idx < len(self.waypoints) - 2:
                self.seg_idx += 1
                self.y_int *= 0.25
                p_k = self.waypoints[self.seg_idx]
                p_next = self.waypoints[self.seg_idx + 1]
                alpha_k = np.arctan2(p_next[1] - p_k[1], p_next[0] - p_k[0])
                dx, dy = p[0] - p_k[0], p[1] - p_k[1]
            else:
                self.finished = True

        ye = -dx * np.sin(alpha_k) + dy * np.cos(alpha_k)

        if self.use_ilos:
            self.y_int += dt * (self.Delta * ye) / (self.Delta**2 + (ye + self.kappa * self.y_int)**2)
            chi_r = np.arctan2(-(ye + self.kappa * self.y_int), self.Delta)
        else:
            chi_r = np.arctan2(-ye, self.Delta)

        chi_d = alpha_k + chi_r
        beta_hat = np.arctan2(v, max(u, 0.5))
        psi_d = wrap_angle(chi_d - beta_hat)
        return psi_d, ye, self.finished


class TargetTrackingGuidance:
    """
    True Proportional Navigation (TPN) vs. Pure Pursuit (LOS Pursuit)
    against a moving/maneuvering target.
    """

    def __init__(self, mode="PN", N_nav=4.0):
        self.mode = mode  # "PN" or "PP"
        self.N = N_nav
        self.psi_d = None

    def reset(self):
        self.psi_d = None

    def compute(self, x_hat, p_T, v_T, dt):
        x, y, psi, u, v, _ = x_hat
        p_I = np.array([x, y])
        c, s = np.cos(psi), np.sin(psi)
        v_I = np.array([u * c - v * s, u * s + v * c])
        U = max(np.linalg.norm(v_I), 0.5)

        R_vec = p_T - p_I
        R = max(np.linalg.norm(R_vec), 1e-3)
        R_hat = R_vec / R
        R_dot = v_T - v_I

        lam = np.arctan2(R_vec[1], R_vec[0])
        lam_dot = (R_vec[0] * R_dot[1] - R_vec[1] * R_dot[0]) / (R**2)
        Vc = -np.dot(R_hat, R_dot)

        beta_hat = np.arctan2(v, max(u, 0.5))

        if self.mode == "PP":
            psi_d = wrap_angle(lam - beta_hat)
        else:
            if self.psi_d is None:
                self.psi_d = wrap_angle(lam - beta_hat)
            a_n = self.N * max(Vc, 0.5) * lam_dot
            psi_dot_d = np.clip(a_n / U, -0.45, 0.45)
            self.psi_d = wrap_angle(self.psi_d + psi_dot_d * dt)
            psi_d = self.psi_d

        return psi_d, R, lam, lam_dot
