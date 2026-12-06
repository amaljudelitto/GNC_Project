import numpy as np
from scipy.signal import place_poles
from asv_model import wrap_angle


class LuenbergerObserver:
    """
    Nonlinear 6-state Luenberger Observer with heading-rotated gain matrix L(psi_hat).
    Poles placed 2-5x faster than controller poles on the nominal linearization.
    """

    def __init__(self, model, poles=None):
        self.model = model
        if poles is None:
            poles = np.array([-0.9, -1.1, -1.3, -1.5, -1.8, -2.1])
        A, _ = model.linearize_nominal()
        res = place_poles(A.T, model.H.T, poles)
        self.L0 = res.gain_matrix.T  # 6x3 gain at psi = 0
        self.poles = poles
        self.x_hat = np.zeros(6)

    def reset(self, x0):
        self.x_hat = np.array(x0, dtype=float).copy()

    def _L_rotated(self, psi):
        c, s = np.cos(psi), np.sin(psi)
        R2 = np.array([[c, -s], [s, c]])
        T_state = np.eye(6)
        T_state[:2, :2] = R2
        T_meas = np.eye(3)
        T_meas[:2, :2] = R2.T
        return T_state @ self.L0 @ T_meas

    def step(self, u_ctrl, z, dt):
        def obs_rhs(xh):
            L = self._L_rotated(xh[2])
            innov = z - self.model.H @ xh
            innov[2] = wrap_angle(innov[2])
            return self.model.dynamics(xh, u_ctrl) + L @ innov

        # RK4 integration
        k1 = obs_rhs(self.x_hat)
        k2 = obs_rhs(self.x_hat + 0.5 * dt * k1)
        k3 = obs_rhs(self.x_hat + 0.5 * dt * k2)
        k4 = obs_rhs(self.x_hat + dt * k3)
        self.x_hat = self.x_hat + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        self.x_hat[2] = wrap_angle(self.x_hat[2])
        return self.x_hat.copy()


class ExtendedKalmanFilter:
    """
    6-state Continuous-Discrete EKF with Joseph-form covariance update.
    Measurements: z = [x_N, y_E, psi]^T.
    """

    def __init__(self, model, sigma_pos=0.4, sigma_psi_deg=0.6):
        self.model = model
        self.R = np.diag([sigma_pos**2, sigma_pos**2, np.deg2rad(sigma_psi_deg)**2])
        # Process noise spectral density (accounts for unmodeled currents/waves)
        self.Q_cont = np.diag([1e-4, 1e-4, 1e-5, 0.005, 0.005, 0.002])
        self.x_hat = np.zeros(6)
        self.P = np.eye(6)

    def reset(self, x0):
        self.x_hat = np.array(x0, dtype=float).copy()
        self.P = np.diag([1.0, 1.0, 0.05, 0.5, 0.5, 0.1])

    def step(self, u_ctrl, z, dt):
        # 1. Nonlinear state prediction (RK4)
        f = lambda x: self.model.dynamics(x, u_ctrl)
        k1 = f(self.x_hat)
        k2 = f(self.x_hat + 0.5 * dt * k1)
        k3 = f(self.x_hat + 0.5 * dt * k2)
        k4 = f(self.x_hat + dt * k3)
        x_pred = self.x_hat + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        x_pred[2] = wrap_angle(x_pred[2])

        # 2. Covariance prediction (2nd-order matrix exponential approx)
        F, _ = self.model.jacobians(self.x_hat, u_ctrl)
        Phi = np.eye(6) + F * dt + 0.5 * (F @ F) * (dt**2)
        P_pred = Phi @ self.P @ Phi.T + self.Q_cont * dt

        # 3. Measurement update (Joseph form for numerical PSD stability)
        H = self.model.H
        innov = z - H @ x_pred
        innov[2] = wrap_angle(innov[2])

        S = H @ P_pred @ H.T + self.R
        K = P_pred @ H.T @ np.linalg.inv(S)

        self.x_hat = x_pred + K @ innov
        self.x_hat[2] = wrap_angle(self.x_hat[2])

        I_KH = np.eye(6) - K @ H
        self.P = I_KH @ P_pred @ I_KH.T + K @ self.R @ K.T
        return self.x_hat.copy()
