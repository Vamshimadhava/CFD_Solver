"""
boundary.py
-----------
Ghost-cell filling for all boundary types.

Ghost cell layout in Q[5, Ni+2, Nj+2, Nk+2]:
    Interior          Q[:, 1:-1, 1:-1, 1:-1]
    Airfoil wall      Q[:, 1:-1,  0,   1:Nk_wing+2]   j=0, wing k — WMLES wall BC
    Wake axis         Q[:, 1:-1,  0,   Nk_wing+2:-1]  j=0, wake k — axis/symmetry
    Far field (r)     Q[:, 1:-1, -1,   1:-1]           j=Nj+1, all k
    Root symmetry     Q[:, 1:-1, 1:-1,  0]             k=0
    Wake far field    Q[:, 1:-1, 1:-1, -1]             k=Nk+1 — outflow
    Seam lo/hi        Q[:,  0,   1:-1, 1:-1] / Q[:,-1,...]  i-periodic

SIGN CONVENTION for reflection
-------------------------------
For a face with outward normal n_hat, the ghost cell velocity is:
    u_ghost = u_interior - 2 * (u_interior . n_hat) * n_hat
This reflects the normal component and keeps the tangential component.
For symmetry planes this is exact; for the wall it enforces no-penetration.

WMLES WALL BC
-------------
Instead of no-slip (u_ghost = -u_interior), we:
1. Compute wall shear stress tau_w from the log-law (wall_model.py).
2. Set ghost cell momentum to enforce that stress in the flux computation.
See apply_wall_wmles() below.

CHARACTERISTIC FARFIELD BC
----------------------------
At subsonic inflow/outflow boundaries, only some characteristics enter the
domain. We use the 1D normal-direction Riemann invariants to set the
ghost state:
    R+ = u_n + 2*a / (gamma-1)   — travels in +n direction
    R- = u_n - 2*a / (gamma-1)   — travels in -n direction

At an inflow boundary (u_n < 0, flow entering):
    R+ is carried by the incoming flow  → set from freestream
    R- is carried by the outgoing wave  → set from interior
At an outflow boundary (u_n > 0, flow leaving):
    R- is carried by the incoming wave  → set from freestream
    R+ is carried by the interior flow  → set from interior
"""

import numpy as np
import config as cfg
from state import cons_to_prim, prim_to_cons, sutherland, speed_of_sound, temperature
from wall_model import log_law_wall_stress


# =====================================================================
# BC 1 — Periodic seam (O-grid wrap-around in i)
# =====================================================================

def apply_periodic_seam(Q):
    """
    Copy interior data into the i=0 and i=Ni+1 ghost cells.

    Parameters
    ----------
    Q : ndarray, shape (5, Ni+2, Nj+2, Nk+2)   modified in-place.

    YOUR TASK
    ---------
    The O-grid wraps around in the i-direction.
    Ghost cell at i=0 (index 0) mirrors the last interior cell (index Ni, i.e. -2).
    Ghost cell at i=Ni+1 (index -1) mirrors the first interior cell (index 1).

        Q[:, 0,  :, :] = Q[:, -2, :, :]    # seam lo ghost  ← last interior i
        Q[:, -1, :, :] = Q[:,  1, :, :]    # seam hi ghost  ← first interior i
    """
    Q[:, 0, :, :] = Q[:, -2, :, :]
    Q[:, -1, :, :] = Q[:, 1, :, :]



# =====================================================================
# BC 2 — Root symmetry plane (k=0)
# =====================================================================

def apply_symmetry_root(Q):
    """
    Enforce symmetry at the wing root (k=0 ghost cell).

    For a symmetry plane with outward normal in the -z direction:
        rho, p, u, v  are copied unchanged (even variables)
        w             is negated           (odd: normal velocity flips)

    Parameters
    ----------
    Q : ndarray, shape (5, Ni+2, Nj+2, Nk+2)   modified in-place.

    YOUR TASK
    ---------
    Ghost cell index for root: k=0 (i.e., Q[:, :, :, 0]).
    Interior mirror cell:       k=1 (i.e., Q[:, :, :, 1]).

    1. Copy rho, rho*u, rho*v:
           Q[0, :, :, 0] = Q[0, :, :, 1]
           Q[1, :, :, 0] = Q[1, :, :, 1]
           Q[2, :, :, 0] = Q[2, :, :, 1]
           Q[4, :, :, 0] = Q[4, :, :, 1]   (total energy also symmetric)

    2. Flip the z-momentum:
           Q[3, :, :, 0] = -Q[3, :, :, 1]
    """
    # raise NotImplementedError
    Q[0, :, :, 0] = Q[0, :, :, 1]
    Q[1, :, :, 0] = Q[1, :, :, 1]
    Q[2, :, :, 0] = Q[2, :, :, 1]
    Q[3, :, :, 0] = -Q[3, :, :, 1]
    Q[4, :, :, 0] = Q[4, :, :, 1]


# =====================================================================
# BC 3 — Outflow at wake far end (k=Nk+1)
# =====================================================================

def apply_outflow_wake(Q):
    """
    Zero-gradient (extrapolation) outflow at the downstream wake boundary.

    Parameters
    ----------
    Q : ndarray, shape (5, Ni+2, Nj+2, Nk+2)   modified in-place.

    YOUR TASK
    ---------
    Zero-gradient: ghost cell = interior cell next to boundary.
        Q[:, :, :, -1] = Q[:, :, :, -2]

    That's it. Simple and stable for subsonic outflow.
    """
    Q[:, :, :, -1] = Q[:, :, :, -2]


# =====================================================================
# BC 4 — Wake axis (j=0 in wake region)
# =====================================================================

def apply_axis_wake(Q, Nk_wing, geo=None):
    """
    Axis boundary condition at the wake centreline (vortex axis).

    In the wake region, the j=0 ghost cells sit on the axis of the
    cylindrical domain. The correct BC here is:
        - Extrapolate (zero-gradient) for scalars: rho, p, rhoE
        - For the radial velocity: reflect (u_r_ghost = -u_r_interior)
          because the radial direction flips across the axis.

    For simplicity we use zero-gradient for ALL variables here.
    This is acceptable because the wake axis cells are small and far
    from the airfoil.

    Parameters
    ----------
    Q       : ndarray, shape (5, Ni+2, Nj+2, Nk+2)   modified in-place.
    Nk_wing : int  — index separating wing and wake zones.
    geo     : dict or None
        If provided, use actual first-cell-centre coordinates to define the
        local radial direction. If omitted, fall back to the ideal circular
        O-grid angle.
    """
    # Ghost-offset index for Q:  interior k starts at 1, so wake k starts
    # at Nk_wing + 2 in the ghost-inclusive array.
    kw_q = Nk_wing + 1
    # Geometry arrays (xc, etc.) have NO ghost offset; wake interior cells
    # start at index Nk_wing + 1 in geo arrays (which run 0..Nk-1).
    # Q[:, 1:-1, 1, kw_q:-1] covers interior k = (kw_q - 1) .. (Nk)
    #   = (Nk_wing + 1) .. (Nk - 1)  →  (Nk - Nk_wing - 1) cells.
    # geo["xc"][:, 0, kw_geo:, :2] with kw_geo = Nk_wing + 1 covers
    #   the same range  →  (Nk - Nk_wing - 1) cells.  Shapes match.
    kw_geo = Nk_wing

    # Wake-axis cells are arranged circumferentially around the vortex axis.
    # At the axis, scalar quantities are even, while the radial velocity
    # component is odd and must be reflected.
    Q[0, 1:-1, 0, kw_q:-1] = Q[0, 1:-1, 1, kw_q:-1]   # rho
    Q[4, 1:-1, 0, kw_q:-1] = Q[4, 1:-1, 1, kw_q:-1]   # rhoE

    Ni = Q.shape[1] - 2
    if geo is not None and "xc" in geo:
        # Use first off-axis cell centres (j=0 in geo) to infer
        # the actual radial direction in the x-y plane.
        xy_c = geo["xc"][:, 0, kw_geo:, :2]
        centre_xy = np.mean(xy_c, axis=0, keepdims=True)
        e_r = xy_c - centre_xy
        norm = np.linalg.norm(e_r, axis=-1, keepdims=True)

        if e_r.shape[:2] != Q[1, 1:-1, 1, kw_q:-1].shape:
            raise ValueError(
                "wake-axis geometry/Q shape mismatch: "
                f"e_r={e_r.shape[:2]}, Q_slice={Q[1, 1:-1, 1, kw_q:-1].shape}"
            )

        use_fallback = norm[..., 0] <= 1e-14
        e_rx = np.divide(e_r[..., 0], norm[..., 0],
                         out=np.zeros_like(e_r[..., 0]), where=~use_fallback)
        e_ry = np.divide(e_r[..., 1], norm[..., 0],
                         out=np.zeros_like(e_r[..., 1]), where=~use_fallback)

        if np.any(use_fallback):
            theta = (np.arange(Ni) + 0.5) * (2.0 * np.pi / Ni)
            e_rx_fb = np.cos(theta)[:, np.newaxis]
            e_ry_fb = np.sin(theta)[:, np.newaxis]
            e_rx = np.where(use_fallback, e_rx_fb, e_rx)
            e_ry = np.where(use_fallback, e_ry_fb, e_ry)
    else:
        theta = (np.arange(Ni) + 0.5) * (2.0 * np.pi / Ni)
        e_rx = np.cos(theta)[:, np.newaxis]
        e_ry = np.sin(theta)[:, np.newaxis]

    # mx_i = Q[1, 1:-1, 1, kw_q:-1]
    # my_i = Q[2, 1:-1, 1, kw_q:-1]
    # mz_i = Q[3, 1:-1, 1, kw_q:-1]

    # m_radial = mx_i * e_rx + my_i * e_ry

    # Q[1, 1:-1, 0, kw_q:-1] = mx_i - 2.0 * m_radial * e_rx
    # Q[2, 1:-1, 0, kw_q:-1] = my_i - 2.0 * m_radial * e_ry
    # Q[3, 1:-1, 0, kw_q:-1] = mz_i
    Q[1, 1:-1, 0, kw_q:-1] = Q[1, 1:-1, 1, kw_q:-1]
    Q[2, 1:-1, 0, kw_q:-1] = Q[2, 1:-1, 1, kw_q:-1]
    Q[3, 1:-1, 0, kw_q:-1] = Q[3, 1:-1, 1, kw_q:-1]


# =====================================================================
# BC 5 — Characteristic far-field (j = Nj+1)
# =====================================================================

def apply_farfield(Q, Sf_j):
    """
    Subsonic characteristic (Riemann invariant) far-field boundary condition.

    At each far-field ghost cell, determine whether the face is inflow
    or outflow by checking the sign of the normal velocity at the boundary.
    Then blend interior and freestream using 1D Riemann invariants.

    Parameters
    ----------
    Q    : ndarray, shape (5, Ni+2, Nj+2, Nk+2)   modified in-place.
    Sf_j : ndarray, shape (Ni, Nj+1, Nk, 3)
        Radial face area-vectors. We need Sf_j[:, -1, :, :] (last j-face)
        to get the outward normal direction.

    YOUR TASK
    ---------
    Let Qi = Q[:, 1:-1, -2, 1:-1]  (interior cells adjacent to far field)
    and Sf = Sf_j[:, -1, :, :]     (far-field face vectors, shape (Ni, Nk, 3))

    Step 1: Convert Qi to primitives → rho_i, u_i, v_i, w_i, p_i
    Step 2: Compute face unit normal  n = Sf / |Sf|
    Step 3: Normal velocity at interior: u_n_i = u_i*n_x + v_i*n_y + w_i*n_z
    Step 4: Speed of sound at interior:  a_i = speed_of_sound(rho_i, p_i)

    Step 5: Freestream values:
        rho_inf = cfg.RHO_INF
        u_inf   = cfg.U_INF * cos(cfg.ALPHA),  v_inf = cfg.U_INF * sin(cfg.ALPHA)
        w_inf   = 0.0,  p_inf = cfg.P_INF
        a_inf   = cfg.A_INF

    Step 6: Riemann invariants along normal:
        Rm = u_n_i - 2*a_i / (cfg.GAMMA - 1)       # outgoing  (from interior)
        Rp = u_n_inf + 2*a_inf / (cfg.GAMMA - 1)   # incoming  (from freestream)
                                                     # u_n_inf = u_inf.n_hat

    Step 7: From Rm and Rp solve for ghost state:
        u_n_g = 0.5*(Rp + Rm)
        a_g   = 0.25*(cfg.GAMMA - 1)*(Rp - Rm)
        For INFLOW  (u_n_g < 0): entropy from freestream → rho_g, p_g from a_g & rho_inf
        For OUTFLOW (u_n_g > 0): entropy from interior   → rho_g, p_g from a_g & rho_i
        Entropy s = p / rho^gamma is conserved along characteristics.

    Step 8: Reconstruct full velocity in ghost cell:
        u_g = u_inf + (u_n_g - u_n_inf) * n_hat   (inflow — freestream tangential)
        u_g = u_i   + (u_n_g - u_n_i)   * n_hat   (outflow — interior tangential)

    Step 9: Convert ghost primitives to conserved and write to Q[:, 1:-1, -1, 1:-1].

    NOTE: This is the most complex BC in the solver. Take it step by step.
    The docstring above already gives you the complete algorithm.
    """

    # raise NotImplementedError
    Qi = Q[:, 1:-1, -2, 1:-1]  # interior cells adjacent to far field
    Sf = Sf_j[:, -1, :, :]     # far-field face vectors, shape (Ni, Nk, 3)

    Qi_prim = cons_to_prim(Qi)
    rho_i, u_i, v_i, w_i, p_i = Qi_prim
    area = np.linalg.norm(Sf, axis=-1, keepdims=True)
    if not np.isfinite(area).all() or np.any(area <= 0.0):
        raise ValueError("farfield face area must be finite and positive")
    n = Sf / area  # unit normal
    u_n_i = u_i * n[..., 0] + v_i * n[..., 1] + w_i * n[..., 2]
    a_i = speed_of_sound(rho_i, p_i)

    #freestream values 
    rho_inf = cfg.RHO_INF
    u_inf = cfg.U_INF * np.cos(cfg.ALPHA)
    v_inf = cfg.U_INF * np.sin(cfg.ALPHA)
    w_inf = 0.0
    p_inf = cfg.P_INF
    a_inf = cfg.A_INF  
    
    #Riemann invariants along normal    
    if not np.isfinite(n).all():
        raise ValueError("farfield face normal contains NaN/Inf")

    u_n_inf = u_inf * n[..., 0] + v_inf * n[..., 1] + w_inf * n[..., 2]

    # Clean split for subsonic inflow vs. outflow characteristics
    is_inflow = u_n_i < 0.0
    Rp = np.where(is_inflow, 
                  u_n_inf + 2.0 * a_inf / (cfg.GAMMA - 1.0), 
                  u_n_i   + 2.0 * a_i   / (cfg.GAMMA - 1.0))
    Rm = np.where(is_inflow, 
                  u_n_i   - 2.0 * a_i   / (cfg.GAMMA - 1.0), 
                  u_n_inf - 2.0 * a_inf / (cfg.GAMMA - 1.0))

    #Solve for ghost state
    u_n_g = 0.5 * (Rp + Rm)
    a_g = 0.25 * (cfg.GAMMA - 1.0) * (Rp - Rm)
    a_g = np.maximum(a_g, 1e-8)

    rho_g_inflow  = rho_inf * (a_g / a_inf) ** (2.0 / (cfg.GAMMA - 1.0))
    rho_g_outflow = rho_i   * (a_g / a_i)   ** (2.0 / (cfg.GAMMA - 1.0))
    # rho_g = np.where(u_n_g < 0.0, rho_g_inflow, rho_g_outflow)
    # Use u_n_i (interior normal velocity) to classify inflow/outflow,
    # consistent with the Rp/Rm characteristic split above.
    rho_g = np.where(is_inflow, rho_g_inflow, rho_g_outflow)

    p_g = rho_g * a_g**2 / cfg.GAMMA

    #Reconstruct full velocity in ghost cell
    inflow = is_inflow

    u_g_inflow = u_inf + (u_n_g - u_n_inf) * n[..., 0]
    v_g_inflow = v_inf + (u_n_g - u_n_inf) * n[..., 1]
    w_g_inflow = w_inf + (u_n_g - u_n_inf) * n[..., 2]

    u_g_outflow = u_i + (u_n_g - u_n_i) * n[..., 0]
    v_g_outflow = v_i + (u_n_g - u_n_i) * n[..., 1]
    w_g_outflow = w_i + (u_n_g - u_n_i) * n[..., 2]

    u_g = np.where(inflow, u_g_inflow, u_g_outflow)
    v_g = np.where(inflow, v_g_inflow, v_g_outflow)
    w_g = np.where(inflow, w_g_inflow, w_g_outflow)

    # Supersonic boundaries are not governed by the same subsonic
    # characteristic split.  If everything enters, impose freestream.  If
    # everything leaves, extrapolate the interior state.
    supersonic_inflow = u_n_i <= -a_i
    supersonic_outflow = u_n_i >= a_i

    rho_g = np.where(supersonic_inflow, rho_inf, rho_g)
    p_g = np.where(supersonic_inflow, p_inf, p_g)
    u_g = np.where(supersonic_inflow, u_inf, u_g)
    v_g = np.where(supersonic_inflow, v_inf, v_g)
    w_g = np.where(supersonic_inflow, w_inf, w_g)

    rho_g = np.where(supersonic_outflow, rho_i, rho_g)
    p_g = np.where(supersonic_outflow, p_i, p_g)
    u_g = np.where(supersonic_outflow, u_i, u_g)
    v_g = np.where(supersonic_outflow, v_i, v_g)
    w_g = np.where(supersonic_outflow, w_i, w_g)

    rho_g = np.maximum(rho_g, 1e-14)
    p_g = np.maximum(p_g, 1e-10)
    if not all(np.isfinite(arr).all() for arr in (rho_g, u_g, v_g, w_g, p_g)):
        raise ValueError("farfield produced non-finite ghost state")

    #Convert ghost primitives to conserved and write to Q[:, 1:-1, -1, 1:-1]
    Q[:, 1:-1, -1, 1:-1] = prim_to_cons(rho_g, u_g, v_g, w_g, p_g)




# =====================================================================
# BC 6 — WMLES wall (j=0, wing zone only)
# =====================================================================

def apply_wall_wmles(Q, geo, Nk_wing):
    """
    Wall-modeled LES boundary condition at the airfoil surface.

    Instead of no-slip, we:
    1. Keep the wall-normal velocity = 0  (no penetration, exact).
    2. Compute the wall shear stress tau_w from the equilibrium log-law.
    3. Set the ghost cell state to reflect that stress.

    For an adiabatic wall, the ghost cell temperature mirrors the interior.

    Parameters
    ----------
    Q       : ndarray, shape (5, Ni+2, Nj+2, Nk+2)   modified in-place.
    geo     : dict   returned by geometry.compute_geometry()
    Nk_wing : int

    YOUR TASK
    ---------
    kw  = Nk_wing + 1   # last wing k-index in ghost array (1-based)
    Qi  = Q[:, 1:-1, 1, 1:kw+1]    # interior cells adjacent to wall, wing only

    Step 1: Primitives at first interior cell:
        rho, u, v, w, p = cons_to_prim(Qi)
        T_i = temperature(rho, p)
        mu  = sutherland(T_i)

    Step 2: Get face unit normal at wall face (j=0):
        Sf_wall = geo['Sf_j'][:, 0, :Nk_wing, :]   # shape (Ni, Nk_wing, 3)
        n_hat   = Sf_wall / norm(Sf_wall)            # inward normal (towards wall)
        n_hat   = -n_hat                             # flip to outward (away from wall)

    Step 3: Wall-normal and tangential velocity:
        u_vec   = stack [u, v, w] along last axis
        u_n     = dot(u_vec, n_hat)
        u_tan   = u_vec - u_n * n_hat               # tangential velocity vector

    Step 4: Distance from first cell centre to wall:
        xc_wall = geo['xc'][:, 0, :Nk_wing, :]     # centroids of first interior cells
        y1      = dot(xc_wall - wall_position, n_hat)
        (Simplification: y1 ≈ WALL_DS / 2  from config — valid for structured mesh)

    Step 5: Wall stress magnitude from log-law:
        u_tan_mag = norm(u_tan)
        tau_w = log_law_wall_stress(u_tan_mag, cfg.WALL_DS/2, rho, mu)

    Step 6: Adiabatic ghost state:
        rho_ghost = rho                              # extrapolate density
        T_ghost   = T_i                             # adiabatic → mirror temperature
        p_ghost   = rho_ghost * cfg.R_GAS * T_ghost
        # Velocity: reflect to impose wall stress in the viscous flux later.
        # Ghost velocity = -interior velocity (no-slip for now; viscous.py
        # will use tau_w to override the stress). This is the simplest approach.
        u_ghost = -u,  v_ghost = -v,  w_ghost = -w

    Step 7: Write ghost conserved state to Q[:, 1:-1, 0, 1:kw+1].

    NOTE: The full wall-stress correction enters through viscous.py.
    This ghost cell just ensures no-penetration at the face midpoint.
    """
    # raise NotImplementedError

    rho, u, v, w, p = cons_to_prim(Q[:, 1:-1, 1, 1:Nk_wing+1])
    T_i = temperature(rho, p)
    mu = sutherland(T_i)
    
    Sf_wall = geo['Sf_j'][:, 0, :Nk_wing, :]
    n_hat = Sf_wall / np.linalg.norm(Sf_wall, axis=-1, keepdims=True)
    n_hat = -n_hat  # flip to outward normal    
    

    u_vec = np.stack([u, v, w], axis=-1)
    u_n = np.sum(u_vec * n_hat, axis=-1, keepdims=True)
    u_tan = u_vec - u_n * n_hat 

    u_tan_mag = np.linalg.norm(u_tan, axis=-1)
    # Wall shear is applied in viscous.py.  We still evaluate it here as a
    # sanity check that the wall-model inputs are well-formed.
    dn_wall = np.maximum(geo["dn_j"][:, 0, :Nk_wing], 1e-5)
    _tau_w = log_law_wall_stress(u_tan_mag, dn_wall, rho, mu)

    # rho_ghost = rho
    # T_ghost = T_i
    # p_ghost = rho_ghost * cfg.R_GAS * T_ghost   
    # u_ghost = -u
    # v_ghost = -v
    # w_ghost = -w

    # Q[:, 1:-1, 0, 1:Nk_wing+2] = prim_to_cons(rho_ghost, u_ghost, v_ghost, w_ghost, p_ghost)
    # Reflect only the wall-normal component; preserve tangential velocity.
    # This enforces no-penetration without imposing a spurious no-slip condition
    # that would conflict with the log-law stress applied in viscous.py.
    u_n_scalar = u_n[..., 0]                          # shape (Ni, Nk_wing+1)
    u_ghost_vec = u_vec - 2.0 * u_n_scalar[..., np.newaxis] * n_hat  # reflect normal only

    rho_ghost = rho
    T_ghost   = T_i                                    # adiabatic: mirror temperature
    p_ghost   = rho_ghost * cfg.R_GAS * T_ghost

    Q[:, 1:-1, 0, 1:Nk_wing+1] = prim_to_cons(
        rho_ghost,
        u_ghost_vec[..., 0],
        u_ghost_vec[..., 1],
        u_ghost_vec[..., 2],
        p_ghost,
    )



# =====================================================================
# TOP-LEVEL — fill all ghost cells in order
# =====================================================================

def fill_all_ghosts(Q, geo, Nk_wing):
    """
    Apply all boundary conditions to fill ghost cells.

    Call this ONCE per RK3 sub-step, before computing fluxes.

    Parameters
    ----------
    Q       : ndarray, shape (5, Ni+2, Nj+2, Nk+2)   modified in-place.
    geo     : dict   from geometry.compute_geometry()
    Nk_wing : int

    YOUR TASK
    ---------
    Call each BC function in the order below.
    Order matters: periodic seam must go first (other BCs may read seam cells).

        1. apply_periodic_seam(Q)
        2. apply_symmetry_root(Q)
        3. apply_outflow_wake(Q)
        4. apply_axis_wake(Q, Nk_wing, geo)
        5. apply_farfield(Q, geo['Sf_j'])
        6. apply_wall_wmles(Q, geo, Nk_wing)
    """
    # raise NotImplementedError
    
    apply_periodic_seam(Q)
    apply_symmetry_root(Q)
    apply_outflow_wake(Q)
    apply_axis_wake(Q, Nk_wing, geo)
    apply_farfield(Q, geo['Sf_j'])
    apply_wall_wmles(Q, geo, Nk_wing)