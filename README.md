# OE5310 — Guidance, Navigation, and Control (GNC) of an Autonomous Surface Vessel (ASV)

Closed-loop Guidance, Navigation, and Control (GNC) simulation and evaluation for a **3-DOF planar rudder-and-propeller Autonomous Surface Vessel (ASV)** in the North-East-Down (NED) frame, covering both **Target Tracking** and **Path Following** under Gaussian sensor noise, ocean currents, wave disturbances, and estimation/actuation delays.

## Repository Structure

* `asv_model.py` — Nonlinear 3-DOF ASV dynamics (`[x_N, y_E, psi, u, v, r]^T`), thrust/rudder saturation (`|delta| <= 35 deg`), analytic + finite-difference Jacobian linearization, controllability/observability rank and PBH checks, and directional stability index (`C > 0`).
* `controllers.py` — Pole-placed Yaw PID (rudder) and Surge PI (propeller thrust) controllers with trim feedforward, derivative action on estimated yaw rate, anti-windup, and open-loop phase/delay margin calculation.
* `observers.py` — Heading-rotated nonlinear Luenberger observer and 6-state continuous-discrete Extended Kalman Filter (EKF) with Joseph-form covariance updates.
* `guidance.py` — Lookahead Line-of-Sight (LOS, Method B with sideslip compensation), Bounded Integral LOS (ILOS) for waypoint path following, and True Proportional Navigation (PN) vs. Pure Pursuit (PP) for target interception.
* `simulate.py` — RK4 closed-loop simulation runners for path following and target tracking with configurable sensor noise multipliers, 2D ocean currents, wave yaw moments, and discrete estimation/actuation delay buffers.
* `main.py` — Entry point that prints all numerical system checks and benchmark tables, generates 300-DPI figures in `outputs/`, and runs the live side-by-side animation (`--demo`).

## Requirements

* Python 3.9+
* `numpy`
* `scipy`
* `matplotlib`
* `pillow` (optional, only if saving `.gif` animations in headless environments)

Install dependencies:

```bash
pip install numpy scipy matplotlib
