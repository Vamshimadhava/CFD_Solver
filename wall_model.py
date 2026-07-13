"""
wall_model.py
-------------
Equilibrium log-law wall model for WMLES.

THEORY
------
The equilibrium log-law relates the wall-tangential velocity at the first
off-wall cell centre (u_|| at height y1) to the wall friction velocity u_tau:

    Viscous sublayer  (y+ < Y_PLUS_MATCH):   u+ = y+
    Log layer         (y+ >= Y_PLUS_MATCH):   u+ = (1/kappa) * ln(y+) + B

where:
    u+   = u_|| / u_tau          (inner-scaled velocity)
    y+   = rho * u_tau * y1 / mu (inner-scaled distance)
    u_tau = sqrt(tau_w / rho)    (friction velocity)

Given (u_||, y1, rho, mu) we need to SOLVE for u_tau because y+ itself
depends on u_tau.  This is an implicit equation → Newton iteration.

Once u_tau is known:
    tau_w = rho * u_tau^2          [Pa]   (wall shear stress magnitude)

Limitation:
    This is an equilibrium wall model. It is applied uniformly on airfoil wall
    cells, including stagnation and separated-flow regions where a log-law
    layer is not physically established. Treat local wall shear there as a
    modeling approximation rather than a resolved prediction.
"""

import numpy as np
import config as cfg


# =====================================================================
# FUNCTION 1 — u+ given y+ (the log-law profile)
# =====================================================================

def u_plus(y_plus):
    """
    Inner-scaled velocity profile (log-law with sublayer switching).

    Parameters
    ----------
    y_plus : ndarray or float

    Returns
    -------
    u_plus : ndarray or float
        u+ = y+                               for y+ < Y_PLUS_MATCH
        u+ = (1/kappa)*ln(y+) + B            for y+ >= Y_PLUS_MATCH

    YOUR TASK
    ---------
    Use np.where(condition, x, y) to apply both branches simultaneously:
        result = np.where(y_plus < cfg.Y_PLUS_MATCH,
                          y_plus,
                          (1.0/cfg.KAPPA_VK) * np.log(y_plus) + cfg.B_LOG)
    Add a clip: y_plus = np.maximum(y_plus, 1e-10) before the log.
    """
    y_plus = np.maximum(y_plus, 1e-10)
    return np.where(
        y_plus < cfg.Y_PLUS_MATCH,
        y_plus,
        (1.0 / cfg.KAPPA_VK) * np.log(y_plus) + cfg.B_LOG,
    )
    
    


# =====================================================================
# FUNCTION 2 — Newton solve for u_tau
# =====================================================================

def log_law_wall_stress(u_tan_mag, y1, rho, mu):
    """
    Compute wall shear stress magnitude using the equilibrium log-law.

    Solves the implicit equation:
        u_tan_mag / u_tau = u_plus( rho * u_tau * y1 / mu )
    for u_tau via Newton-Raphson iteration.

    Parameters
    ----------
    u_tan_mag : ndarray, shape (Ni, Nk_wing)
        Magnitude of wall-tangential velocity at first cell centre [m/s].
    y1  : float or ndarray
        Distance from wall to first cell centre [m].  Use cfg.WALL_DS / 2.
    rho : ndarray, shape (Ni, Nk_wing)
        Density at first cell centre [kg/m^3].
    mu  : ndarray, shape (Ni, Nk_wing)
        Dynamic viscosity at first cell centre [Pa.s].

    Returns
    -------
    tau_w : ndarray, shape (Ni, Nk_wing)
        Wall shear stress magnitude [Pa].

    YOUR TASK
    ---------
    Newton iteration (typically 10-20 iterations to machine precision):

    Initial guess:  u_tau = u_tan_mag / (u_plus(cfg.Y_PLUS_MATCH) + 1.0)
                         (or just u_tan_mag / 10 — rough but fine for startup)

    For each iteration:
        y_plus_k  = rho * u_tau * y1 / mu
        u_plus_k  = u_plus(y_plus_k)
        f         = u_tau * u_plus_k - u_tan_mag       # residual = 0 at solution
        # derivative df/d(u_tau): use finite difference or analytic
        # Analytic is tricky (piecewise), so finite difference is fine here:
        eps       = 1e-6 * u_tau
        y_plus_e  = rho * (u_tau + eps) * y1 / mu
        df        = (((u_tau+eps)*u_plus(y_plus_e)) - u_tau*u_plus(y_plus_k)) / eps
        u_tau    -= f / df
        u_tau     = np.maximum(u_tau, 1e-10)           # keep positive

    Iterate 15 times (no convergence check needed for vectorised code).

    Finally:
        tau_w = rho * u_tau**2
    Return tau_w.
    """
    u_tan_mag = np.asarray(u_tan_mag, dtype=np.float64)
    rho = np.asarray(rho, dtype=np.float64)
    mu = np.asarray(mu, dtype=np.float64)

    y1 = np.asarray(y1, dtype=np.float64)
    y1 = np.maximum(y1, 1e-14)
    rho = np.maximum(rho, 1e-14)
    mu = np.maximum(mu, 1e-14)

    # If the tangential velocity is exactly zero, the physically correct
    # wall stress is zero.  We still keep a tiny positive value internally
    # so Newton's method does not divide by zero.
    u_tan_safe = np.maximum(u_tan_mag, 1e-12)

    # A robust first guess: assume u+ is O(10-20) near the first LES cell.
    # This puts u_tau in the right ballpark without needing a previous step.
    u_tau = np.maximum(u_tan_safe / (u_plus(cfg.Y_PLUS_MATCH) + 1.0), 1e-10)

    for _ in range(15):
        y_plus_k = rho * u_tau * y1 / mu
        u_plus_k = u_plus(y_plus_k)
        f = u_tau * u_plus_k - u_tan_safe

        # Finite-difference derivative of:
        #     F(u_tau) = u_tau * u_plus(rho*u_tau*y1/mu) - u_tan
        #
        # Use a relative perturbation, but keep it nonzero even when u_tau
        # is tiny.  This makes startup/stagnation cells behave nicely.
        eps = np.maximum(1e-6 * u_tau, 1e-12)
        u_tau_e = u_tau + eps
        y_plus_e = rho * u_tau_e * y1 / mu
        f_e = u_tau_e * u_plus(y_plus_e) - u_tan_safe
        df = (f_e - f) / eps

        # Guard against pathological tiny derivatives.
        df = np.where(np.abs(df) > 1e-14, df, 1e-14)

        u_tau = u_tau - f / df
        u_tau = np.maximum(u_tau, 1e-10)

    tau_w = rho * u_tau**2

    # Restore the exact zero-stress limit for stagnant tangential flow.
    return np.where(u_tan_mag > 1e-12, tau_w, 0.0)
