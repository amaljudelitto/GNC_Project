import numpy as np


def wrap_angle(angle):
    # Wrap angles to (-pi, pi].
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


class ASVModel:
    # 3-DOF Planar Rudder-Propeller Autonomous Surface Vessel (NED frame).
    # State x = [x_N, y_E, psi, u, v, r]^T
    # Input u_ctrl = [T_p (N), delta (rad)]^T
    

    def __init__(self):
        # Rigid-body + added mass inertia
        self.m11 = 450.0   # kg (m - X_udot)
        self.m22 = 500.0   # kg (m - Y_vdot)
        self.m33 = 480.0   # kg*m^2 (I_z - N_rdot)

        # Linear and quadratic hydrodynamic damping
        self.du1, self.du2 = 45.0, 18.0
        self.dv1, self.dv2 = 380.0, 140.0
        self.dr1, self.dr2 = 420.0, 160.0

        # Rudder hydrodynamic coefficients (scaled by u_r^2)
        self.Y_delta = 12.0    # N / (rad * (m/s)^2)
        self.N_delta = 120.0   # N*m / (rad * (m/s)^2) -> strong turning authority

        # Actuator saturation limits
        self.Tp_min, self.Tp_max = 0.0, 2200.0
        self.delta_max = np.deg2rad(35.0)

        # Nominal cruise operating point
        self.U0 = 4.0
        self.Tp0 = self.du1 * self.U0 + self.du2 * self.U0**2

        # Measurement matrix H for z = [x_N, y_E, psi]^T
        self.H = np.zeros((3, 6))
        self.H[0, 0] = 1.0
        self.H[1, 1] = 1.0
        self.H[2, 2] = 1.0

    def saturate(self, u_ctrl):
        Tp = np.clip(u_ctrl[0], self.Tp_min, self.Tp_max)
        delta = np.clip(u_ctrl[1], -self.delta_max, self.delta_max)
        return np.array([Tp, delta], dtype=float)

    def dynamics(self, x, u_ctrl, current_ned=(0.0, 0.0), wave_dr=0.0):
        """Nonlinear 3-DOF dynamics with 2D irrotational ocean current & wave moment."""
        _, _, psi, u, v, r = x
        Tp, delta = self.saturate(u_ctrl)

        c, s = np.cos(psi), np.sin(psi)

        # Ocean current rotated into body frame: nu_r = nu - R^T * nu_c
        vc_n, vc_e = current_ned
        uc = c * vc_n + s * vc_e
        vc = -s * vc_n + c * vc_e
        ur = u - uc
        vr = v - vc

        # Kinematics (NED)
        x_dot = u * c - v * s
        y_dot = u * s + v * c
        psi_dot = r

        # Kinetics (body frame, hydrodynamic forces depend on relative velocity)
        u_dot = (Tp - self.du1 * ur - self.du2 * abs(ur) * ur + self.m22 * vr * r) / self.m11
        v_dot = (-self.dv1 * vr - self.dv2 * abs(vr) * vr - self.m11 * ur * r
                 + self.Y_delta * (ur**2) * delta) / self.m22
        r_dot = (-self.dr1 * r - self.dr2 * abs(r) * r
                 + (self.m22 - self.m11) * ur * vr
                 + self.N_delta * (ur**2) * delta + wave_dr) / self.m33

        return np.array([x_dot, y_dot, psi_dot, u_dot, v_dot, r_dot], dtype=float)

    def jacobians(self, x, u_ctrl):
        """Analytic Jacobians A = df/dx and B = df/du at (x, u_ctrl)."""
        _, _, psi, u, v, r = x
        _, delta = self.saturate(u_ctrl)
        c, s = np.cos(psi), np.sin(psi)

        A = np.zeros((6, 6))
        # Kinematics
        A[0, 2] = -u * s - v * c
        A[0, 3] = c
        A[0, 4] = -s
        A[1, 2] = u * c - v * s
        A[1, 3] = s
        A[1, 4] = c
        A[2, 5] = 1.0

        # Surge
        A[3, 3] = -(self.du1 + 2.0 * self.du2 * abs(u)) / self.m11
        A[3, 4] = (self.m22 * r) / self.m11
        A[3, 5] = (self.m22 * v) / self.m11

        # Sway
        A[4, 3] = (-self.m11 * r + 2.0 * self.Y_delta * u * delta) / self.m22
        A[4, 4] = -(self.dv1 + 2.0 * self.dv2 * abs(v)) / self.m22
        A[4, 5] = -(self.m11 * u) / self.m22

        # Yaw
        A[5, 3] = ((self.m22 - self.m11) * v + 2.0 * self.N_delta * u * delta) / self.m33
        A[5, 4] = ((self.m22 - self.m11) * u) / self.m33
        A[5, 5] = -(self.dr1 + 2.0 * self.dr2 * abs(r)) / self.m33

        B = np.zeros((6, 2))
        B[3, 0] = 1.0 / self.m11
        B[4, 1] = (self.Y_delta * u**2) / self.m22
        B[5, 1] = (self.N_delta * u**2) / self.m33
        return A, B

    def linearize_nominal(self):
        """Linearize about straight-line cruise u = U0, v = r = psi = 0."""
        x0 = np.array([0.0, 0.0, 0.0, self.U0, 0.0, 0.0])
        u0 = np.array([self.Tp0, 0.0])
        return self.jacobians(x0, u0)

    def system_analysis(self):
        """Verify Jacobian accuracy, directional stability, controllability, observability, PBH."""
        x0 = np.array([0.0, 0.0, 0.0, self.U0, 0.0, 0.0])
        u0 = np.array([self.Tp0, 0.0])
        A, B = self.jacobians(x0, u0)

        # Central finite-difference Jacobian verification
        eps = 1e-6
        A_fd = np.zeros_like(A)
        for i in range(6):
            dx = np.zeros(6)
            dx[i] = eps
            A_fd[:, i] = (self.dynamics(x0 + dx, u0) - self.dynamics(x0 - dx, u0)) / (2 * eps)
        jac_err = np.max(np.abs(A - A_fd))

        # Controllability & Observability (6-state)
        C_mat = np.hstack([np.linalg.matrix_power(A, k) @ B for k in range(6)])
        O_mat = np.vstack([self.H @ np.linalg.matrix_power(A, k) for k in range(6)])
        rank_C = np.linalg.matrix_rank(C_mat)
        rank_O = np.linalg.matrix_rank(O_mat)

        # PBH test on every eigenvalue of A
        eigvals = np.linalg.eigvals(A)
        pbh_ctrl = all(
            np.linalg.matrix_rank(np.hstack([lam * np.eye(6) - A, B])) == 6
            for lam in eigvals
        )
        pbh_obs = all(
            np.linalg.matrix_rank(np.vstack([lam * np.eye(6) - A, self.H])) == 6
            for lam in eigvals
        )

        # Sway-Yaw directional stability (decisive criterion C > 0)
        A_vr = A[4:6, 4:6]
        vr_eigs = np.linalg.eigvals(A_vr)
        C_index = self.dv1 * self.dr1 + self.m11 * self.U0 * (self.m22 - self.m11) * self.U0

        return {
            "A": A, "B": B, "jac_err": jac_err,
            "rank_C": rank_C, "rank_O": rank_O,
            "pbh_ctrl": pbh_ctrl, "pbh_obs": pbh_obs,
            "vr_eigs": vr_eigs, "C_index": C_index,
        }
