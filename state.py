"""
state.py
--------
Conserved variable array, equation of state, and primitive/conserved conversions.

STATE VECTOR  Q[5, Ni+2, Nj+2, Nk+2]
--------------------------------------
The +2 in each dimension is for ghost cells (one layer on each side).
Interior cells occupy Q[:, 1:-1, 1:-1, 1:-1].

    Q[0] = rho        density
    Q[1] = rho*u      x-momentum
    Q[2] = rho*v      y-momentum
    Q[3] = rho*w      z-momentum
    Q[4] = rho*E      total energy per unit volume
       where E = e + 0.5*(u^2+v^2+w^2),  e = Cv*T = p / ((gamma-1)*rho)

EQUATION OF STATE (calorically perfect ideal gas)
--------------------------------------------------
    p = (gamma - 1) * (rhoE - 0.5*rho*(u^2+v^2+w^2))
    T = p / (rho * R_GAS)
    a = sqrt(gamma * p / rho)    speed of sound

NOTATION IN THIS FILE
---------------------
'prim'  refers to the primitive variable tuple  (rho, u, v, w, p)
'cons'  refers to the conserved variable array  Q[5, ...]
"""

import numpy as np
import config as cfg


# =====================================================================
# FUNCTION 1 — primitive → conserved
# =====================================================================

def prim_to_cons(rho, u, v, w, p):
    """
    Convert primitive variables to conserved form.

    Parameters
    ----------
    rho, u, v, w, p : ndarray, all same shape  (...,)
        Primitive variables: density, velocity components, pressure.

    Returns
    -------
    Q : ndarray, shape (5, ...)
        Conserved variable array.

    YOUR TASK
    ---------
    Compute and stack:
        Q[0] = rho
        Q[1] = rho * u
        Q[2] = rho * v
        Q[3] = rho * w
        Q[4] = p / (gamma - 1)  +  0.5 * rho * (u^2 + v^2 + w^2)
                 ^^^ internal energy      ^^^ kinetic energy

    Hint: use np.array([...]) to stack along axis=0.
    """
    kinetic = 0.5 * rho * (u**2 + v**2 + w**2)
    rhoE = p / (cfg.GAMMA - 1.0) + kinetic
    return np.array([rho, rho*u, rho*v, rho*w, rhoE])


# =====================================================================
# FUNCTION 2 — conserved → primitive
# =====================================================================

def cons_to_prim(Q):
    """
    Convert conserved variables to primitive form.

    Parameters
    ----------
    Q : ndarray, shape (5, ...)
        Conserved variables.

    Returns
    -------
    rho : ndarray, shape (...)
    u   : ndarray, shape (...)
    v   : ndarray, shape (...)
    w   : ndarray, shape (...)
    p   : ndarray, shape (...)

    YOUR TASK
    ---------
    1. rho = Q[0]
    2. u   = Q[1] / rho,   v = Q[2] / rho,   w = Q[3] / rho
    3. KE  = 0.5 * rho * (u^2 + v^2 + w^2)
    4. p   = (gamma - 1) * (Q[4] - KE)

    Add a safety clip: p = np.maximum(p, 1e-10) to prevent negative pressure
    blowing up in unphysical transient states.
    """
    rho = Q[0]
    rho_safe = np.maximum(rho, 1e-14)
    u = Q[1] / rho_safe
    v = Q[2] / rho_safe
    w = Q[3] / rho_safe
    kinetic = 0.5 * rho_safe * (u**2 + v**2 + w**2)
    p = (cfg.GAMMA - 1.0) * (Q[4] - kinetic)
    p = np.maximum(p, 1e-10)
    return rho, u, v, w, p


def pressure_from_cons(Q):
    """
    Compute pressure from conserved variables without clipping.

    Use this for diagnostics/positivity checks.  `cons_to_prim()` clips
    pressure so downstream formulas do not instantly crash, but this helper
    exposes the raw physical value.
    """
    rho = Q[0]
    rho_safe = np.maximum(rho, 1e-14)
    u = Q[1] / rho_safe
    v = Q[2] / rho_safe
    w = Q[3] / rho_safe
    kinetic = 0.5 * rho_safe * (u**2 + v**2 + w**2)
    return (cfg.GAMMA - 1.0) * (Q[4] - kinetic)


def check_physical_state(Q, context="state"):
    """
    Raise ValueError if conserved variables contain nonphysical rho or p.

    This is intentionally separate from `cons_to_prim()`: conversion may clip
    pressure for numerical survival, but solver control logic should still be
    able to catch the real failure.
    """
    rho = Q[0]
    p_raw = pressure_from_cons(Q)

    if not np.isfinite(Q).all():
        raise ValueError(f"{context}: conserved state contains NaN/Inf")
    if np.any(rho <= 0.0):
        raise ValueError(
            f"{context}: non-positive density detected "
            f"(min rho = {np.min(rho):.6e})"
        )
    if np.any(p_raw <= 0.0):
        raise ValueError(
            f"{context}: non-positive pressure detected "
            f"(min p = {np.min(p_raw):.6e})"
        )


# =====================================================================
# FUNCTION 3 — Sutherland's law
# =====================================================================

def sutherland(T):
    """
    Compute dynamic viscosity using Sutherland's law.

    Parameters
    ----------
    T : ndarray or float
        Temperature field [K].

    Returns
    -------
    mu : ndarray or float
        Dynamic viscosity [Pa·s].

    YOUR TASK
    ---------
    mu = MU_REF * (T / T_REF_SUTH)^1.5 * (T_REF_SUTH + S_SUTH) / (T + S_SUTH)

    Use constants from config: cfg.MU_REF, cfg.T_REF_SUTH, cfg.S_SUTH
    Clip T from below: T = np.maximum(T, 1.0) to avoid division by near-zero.
    """
    T_safe = np.maximum(T, 1.0)
    return (cfg.MU_REF * (T_safe / cfg.T_REF_SUTH)**1.5
            * (cfg.T_REF_SUTH + cfg.S_SUTH) / (T_safe + cfg.S_SUTH))


# =====================================================================
# FUNCTION 4 — speed of sound
# =====================================================================

def speed_of_sound(rho, p):
    """
    Compute local speed of sound.

    Parameters
    ----------
    rho, p : ndarray, same shape

    Returns
    -------
    a : ndarray, same shape

    YOUR TASK
    ---------
    a = sqrt(gamma * p / rho)

    Clip p/rho from below (> 1e-10) to avoid sqrt of negative in
    pathological cells.
    """
    ratio = np.maximum(p / np.maximum(rho, 1e-14), 1e-10)
    return np.sqrt(cfg.GAMMA * ratio)


# =====================================================================
# FUNCTION 5 — temperature from primitives
# =====================================================================

def temperature(rho, p):
    """
    Compute static temperature from density and pressure.

    Parameters
    ----------
    rho, p : ndarray, same shape

    Returns
    -------
    T : ndarray, same shape  [K]

    YOUR TASK
    ---------
    Ideal gas: T = p / (rho * R_GAS)
    Use cfg.R_GAS.
    """
    return p / (np.maximum(rho, 1e-14) * cfg.R_GAS)


# =====================================================================
# FUNCTION 6 — initialise freestream state
# =====================================================================

def init_freestream(Ni, Nj, Nk):
    """
    Fill the entire Q array (including ghost cells) with the freestream state.

    This is the initial condition for the simulation: uniform flow everywhere.

    Parameters
    ----------
    Ni, Nj, Nk : int  (number of interior cells)

    Returns
    -------
    Q : ndarray, shape (5, Ni+2, Nj+2, Nk+2)
        All cells set to the freestream state.

    YOUR TASK
    ---------
    Freestream primitive variables (from config):
        rho_inf = cfg.RHO_INF
        u_inf   = cfg.U_INF * cos(cfg.ALPHA)   # x-component
        v_inf   = cfg.U_INF * sin(cfg.ALPHA)   # y-component  (AoA in x-y plane)
        w_inf   = 0.0                           # no spanwise freestream
        p_inf   = cfg.P_INF

    1. Create arrays of shape (Ni+2, Nj+2, Nk+2) filled with the above scalars.
    2. Call prim_to_cons(...) to get Q.
    3. Return Q.

    Hint: np.full((Ni+2, Nj+2, Nk+2), rho_inf) creates a filled array.
    """
    shape = (Ni + 2, Nj + 2, Nk + 2)
    rho = np.full(shape, cfg.RHO_INF)
    u = np.full(shape, cfg.U_INF * np.cos(cfg.ALPHA))
    v = np.full(shape, cfg.U_INF * np.sin(cfg.ALPHA))
    w = np.zeros(shape)
    p = np.full(shape, cfg.P_INF)
    return prim_to_cons(rho, u, v, w, p)
