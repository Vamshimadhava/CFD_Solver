"""
timestepper.py
--------------
TVD Runge-Kutta 3 (Shu-Osher) time integration and global CFL timestep.

TVD RK3 — Shu-Osher scheme
----------------------------
Given the right-hand side operator L(Q) = dQ/dt, the 3-stage update is:

    Q^(1) = Q^n + dt * L(Q^n)
    Q^(2) = (3/4)*Q^n + (1/4)*Q^(1) + (1/4)*dt * L(Q^(1))
    Q^(n+1) = (1/3)*Q^n + (2/3)*Q^(2) + (2/3)*dt * L(Q^(2))

This scheme is:
    - 3rd order accurate in time
    - Total Variation Diminishing (TVD) — won't create spurious oscillations
    - Optimal SSP (Strong Stability Preserving) for 3 stages

GLOBAL CFL TIMESTEP
--------------------
For stability, the timestep is restricted by the CFL condition over all cells:

    dt = CFL * min over all cells of ( min_face_distance / (|u| + a) )

Where:
    |u| + a   = convective wave speed at cell (i,j,k)
    min face  = smallest cell dimension (approximate as vol^(1/3))

More precisely, for each cell the local maximum wave speed is:
    lambda_max = (|u_n_i| + a) * A_i / vol   -- per unit time, from i-faces
               + (|u_n_j| + a) * A_j / vol   -- from j-faces
               + (|u_n_k| + a) * A_k / vol   -- from k-faces

And:  dt = CFL / max(lambda_max)

RIGHT-HAND SIDE L(Q)
---------------------
L(Q) = -(1/vol) * sum_faces(F_inv) + (1/vol) * sum_faces(F_vis)

Where F_inv are the HLLC inviscid fluxes (flux.py) and F_vis are the
viscous fluxes (viscous.py), both multiplied by face area.
"""

import numpy as np
import config as cfg
from state import check_physical_state, cons_to_prim, speed_of_sound, sutherland, temperature
from boundary import fill_all_ghosts
from reconstruction import reconstruct_all
from flux import hllc_flux
from viscous import compute_viscous_rhs
from sgs import compute_sgs_viscosity


# =====================================================================
# FUNCTION 1 — global CFL timestep
# =====================================================================

def compute_dt(Q, geo, mu_t=None, Nk_wing=None):
    """
    Compute the maximum stable global timestep using the CFL condition.

    Parameters
    ----------
    Q   : ndarray, shape (5, Ni+2, Nj+2, Nk+2)
    geo : dict from compute_geometry()

    Returns
    -------
    dt : float  [seconds]

    YOUR TASK
    ---------
    Step 1: Extract interior primitives:
        rho, u, v, w, p = cons_to_prim(Q[:, 1:-1, 1:-1, 1:-1])
        a = speed_of_sound(rho, p)    # shape (Ni, Nj, Nk)

    Step 2: Compute face-area magnitudes:
        A_i = np.linalg.norm(geo['Sf_i'], axis=-1)   # shape (Ni+1, Nj, Nk)
        A_j = np.linalg.norm(geo['Sf_j'], axis=-1)   # shape (Ni, Nj+1, Nk)
        A_k = np.linalg.norm(geo['Sf_k'], axis=-1)   # shape (Ni, Nj, Nk+1)

    Step 3: Normal velocities at cell faces (use face-average of adjacent cells):
        For i-faces: u_n_i ≈ unit normal · (u, v, w) at face
        Simplification: use |u|+a as the maximum wave speed (conservative).

    Step 4: Maximum spectral radius in each cell:
        vel_mag = np.sqrt(u**2 + v**2 + w**2)
        wave_speed = vel_mag + a                      # shape (Ni, Nj, Nk)

        # Average face areas for each cell (i-direction: average left and right face)
        Ai_cell = 0.5 * (A_i[1:, :, :] + A_i[:-1, :, :])   # shape (Ni, Nj, Nk)
        Aj_cell = 0.5 * (A_j[:, 1:, :] + A_j[:, :-1, :])
        Ak_cell = 0.5 * (A_k[:, :, 1:] + A_k[:, :, :-1])

        lambda_max = wave_speed * (Ai_cell + Aj_cell + Ak_cell) / geo['vol']

    Step 5: Global minimum dt:
        dt = cfg.CFL / np.max(lambda_max)
        dt = min(dt, cfg.T_END - t_current)   (don't overshoot end time)
    Return dt.

    NOTE: t_current is not passed here — clip in main.py instead.
    """
    # check_physical_state(Q[:, 1:-1, 1:-1, 1:-1], "compute_dt interior")
    # rho, u, v, w, p = cons_to_prim(Q[:, 1:-1, 1:-1, 1:-1])
    # a = speed_of_sound(rho, p)

    # # A deliberately conservative global wave-speed bound.  Using |velocity|
    # # instead of only its face-normal component can only reduce the timestep.
    # wave_speed_max = np.max(np.sqrt(u*u + v*v + w*w) + a)

    # A_i = np.linalg.norm(geo['Sf_i'], axis=-1)
    # A_j = np.linalg.norm(geo['Sf_j'], axis=-1)
    # A_k = np.linalg.norm(geo['Sf_k'], axis=-1)

    # # Floor on cell volume prevents degenerate wake-axis ring cells (j=0 in wake
    # # zone, tiny vortex-core annulus) from dictating the global timestep.
    # # Cells at the 0.1th percentile by volume are not physics-carrying and should
    # # not stall the simulation.  The floor is recomputed every call so it adapts
    # # to any mesh change automatically.
    # # vol_safe = np.maximum(geo['vol'], np.percentile(geo['vol'], 0.1))
    # # sigma_conv = wave_speed_max * area_sum / vol_safe
    # # Average face-area magnitudes to cell centres (one value per cell per direction)
    # Ai_cell = 0.5 * (A_i[1:, :, :] + A_i[:-1, :, :])   # (Ni, Nj, Nk)
    # Aj_cell = 0.5 * (A_j[:, 1:, :] + A_j[:, :-1, :])   # (Ni, Nj, Nk)
    # Ak_cell = 0.5 * (A_k[:, :, 1:] + A_k[:, :, :-1])   # (Ni, Nj, Nk)
    # area_sum = Ai_cell + Aj_cell + Ak_cell               # (Ni, Nj, Nk)

    # # Floor on cell volume prevents degenerate wake-axis ring cells ...
    # vol_safe = np.maximum(geo['vol'], np.percentile(geo['vol'], 0.1))
    # sigma_conv = wave_speed_max * area_sum / vol_safe

    # # if mu_t is None:
    # #     # SGS gradients use ghost cells. Since Q has up-to-date ghosts from rk3_step or initialization,
    # #     # we do not need to fill them again here.
    # #     check_physical_state(Q, "compute_dt full state including ghosts")
    # #     rho_all, u_all, v_all, w_all, p_all = cons_to_prim(Q)
    # #     Q_prim = np.array([rho_all, u_all, v_all, w_all, p_all])
    # #     mu_t = compute_sgs_viscosity(Q_prim, geo)
    # if mu_t is None:
    #     # Do NOT check ghost cells — wall ghost cells intentionally contain
    #     # reflected states that may not satisfy positivity constraints.
    #     rho_all, u_all, v_all, w_all, p_all = cons_to_prim(Q)
    #     Q_prim = np.array([rho_all, u_all, v_all, w_all, p_all])
    #     mu_t = compute_sgs_viscosity(Q_prim, geo)
    # if mu_t.shape != geo['vol'].shape:
    #     raise ValueError(
    #         f"mu_t shape {mu_t.shape} does not match cells {geo['vol'].shape}"
    #     )
    # if not np.isfinite(mu_t).all() or np.any(mu_t < 0.0):
    #     raise ValueError("mu_t must be finite and non-negative")

    # T = temperature(rho, p)
    # mu = sutherland(T)
    # rho_safe = np.maximum(rho, 1e-14)

    # # Conservative upper bound containing longitudinal momentum diffusion
    # # (4/3 nu) and thermal-energy diffusion.  A single global maximum is
    # # intentional: this solver uses one global timestep.
    # diffusion_bound = (
    #     (4.0 / 3.0) * (mu + mu_t)
    #     + cfg.GAMMA * (mu / cfg.PR + mu_t / cfg.PR_T)
    # ) / rho_safe
    # # Use the actual face-normal distances. A large artificial floor hides
    # # pathological mesh metrics and can make the viscous update unstable.
    # # Floor on cell-face normal distances used in the diffusive CFL.
    # # The wingtip O-grid cells have dn_i ~ 4.4e-9 m due to mesh taper, which
    # # would force dt ~ 1e-16 s.  1e-5 m (1 mm) is still much smaller than any
    # # physical length scale in the problem and avoids stalling the simulation.
    # # See su2_setup/README.md for full discussion.
    # DN_EPS = 1e-5
    # dn_i_safe = np.maximum(geo['dn_i'], DN_EPS)
    # dn_j_safe = np.maximum(geo['dn_j'], DN_EPS)
    # dn_k_safe = np.maximum(geo['dn_k'], DN_EPS)

    # conductance_j_lo = A_j[:, :-1] / dn_j_safe[:, :-1]
    # if Nk_wing is None:
    #     Nk_wing = cfg.NK_WING
    # conductance_j_lo = conductance_j_lo.copy()
    # conductance_j_lo[:, 0, Nk_wing:] = 0.0

    # conductance_sum = (
    #     A_i[:-1] / dn_i_safe[:-1] + A_i[1:] / dn_i_safe[1:]
    #     + conductance_j_lo
    #     + A_j[:, 1:] / dn_j_safe[:, 1:]
    #     + A_k[:, :, :-1] / dn_k_safe[:, :, :-1]
    #     + A_k[:, :, 1:] / dn_k_safe[:, :, 1:]
    # )
    # sigma_diff = diffusion_bound * conductance_sum / geo['vol']

    # # Adding the two spectral-radius bounds is safer than independently
    # # saturating convective and diffusive limits and taking their minimum.
    # sigma_total = sigma_conv + sigma_diff
    # sigma_max = np.max(sigma_total)
    # if not np.isfinite(sigma_max) or sigma_max <= 0.0:
    #     raise ValueError(f"invalid timestep spectral radius: {sigma_max}")

    # return float(cfg.CFL / sigma_max)
    return 1e-4


# =====================================================================
# FUNCTION 2 — RHS operator L(Q)
# =====================================================================

def compute_rhs(Q, geo, Nk_wing):
    """
    Compute the full right-hand side dQ/dt = L(Q) for all interior cells.

    Parameters
    ----------
    Q       : ndarray, shape (5, Ni+2, Nj+2, Nk+2)
    geo     : dict
    Nk_wing : int

    Returns
    -------
    RHS : ndarray, shape (5, Ni, Nj, Nk)

    YOUR TASK
    ---------
    Step 1: Fill ghost cells (BCs):
        fill_all_ghosts(Q, geo, Nk_wing)    # modifies Q in-place

    Step 2: Convert to primitives (full array including ghosts):
        rho, u, v, w, p = cons_to_prim(Q)
        Q_prim = np.array([rho, u, v, w, p])

    Step 3: MUSCL reconstruction at all interior faces:
        QL_i, QR_i, QL_j, QR_j, QL_k, QR_k = reconstruct_all(Q_prim)

    Step 4: HLLC inviscid fluxes at interior faces:
        F_i = hllc_flux(QL_i, QR_i, geo['Sf_i'][:, :, :, :])
        -- Wait: geo['Sf_i'] has shape (Ni+1, Nj, Nk, 3) but QL_i is (5, Ni, Nj, Nk).
        -- The Ni interior i-faces match Sf_i[1:-1, :, :, :] (excluding boundary faces)?
        -- Actually the interior faces ARE geo['Sf_i'][1:-1, :, :] (between cells 1..Ni-1
           and 2..Ni in the interior index). Think carefully about alignment here.
        -- For now: use geo['Sf_i'] as-is and let the boundary flux be overridden by BC.

        F_i = hllc_flux(QL_i, QR_i, geo['Sf_i'])   # shape (5, Ni+1, Nj, Nk)  <- sizes must match
        F_j = hllc_flux(QL_j, QR_j, geo['Sf_j'])
        F_k = hllc_flux(QL_k, QR_k, geo['Sf_k'])

    Step 5: SGS viscosity:
        mu_t = compute_sgs_viscosity(Q_prim, geo)   # shape (Ni, Nj, Nk)

    Step 6: Viscous RHS:
        RHS_v = compute_viscous_rhs(Q_prim, geo, mu_t, geo['vol'])

    Step 7: Inviscid divergence (finite volume: flux in - flux out):
        vol = geo['vol'][np.newaxis, :, :, :]   # shape (1, Ni, Nj, Nk)
        RHS_inv = -(F_i[:, 1:, :, :] - F_i[:, :-1, :, :]
                  + F_j[:, :, 1:, :] - F_j[:, :, :-1, :]
                  + F_k[:, :, :, 1:] - F_k[:, :, :, :-1]) / vol

    Step 8: Total RHS:
        RHS = RHS_inv + RHS_v
    Return RHS.
    """
    # raise NotImplementedError
    fill_all_ghosts(Q, geo, Nk_wing)
    rho, u, v, w, p = cons_to_prim(Q)
    Q_prim = np.array([rho, u, v, w, p])
    QL_i, QR_i, QL_j, QR_j, QL_k, QR_k = reconstruct_all(Q_prim)
    F_i = hllc_flux(QL_i, QR_i, geo['Sf_i'])
    F_j = hllc_flux(QL_j, QR_j, geo['Sf_j'])
    F_k = hllc_flux(QL_k, QR_k, geo['Sf_k'])
    mu_t = compute_sgs_viscosity(Q_prim, geo)
    RHS_v = compute_viscous_rhs(Q_prim, geo, mu_t, geo['vol'], Nk_wing)
    vol = geo['vol'][np.newaxis, :, :, :]
    RHS_inv = -(F_i[:, 1:, :, :] - F_i[:, :-1, :, :]
              + F_j[:, :, 1:, :] - F_j[:, :, :-1, :]
              + F_k[:, :, :, 1:] - F_k[:, :, :, :-1]) / vol
    RHS = RHS_inv + RHS_v
    return RHS
    
    


# =====================================================================
# FUNCTION 3 — one full RK3 timestep
# =====================================================================

def rk3_step(Q, dt, geo, Nk_wing):
    """
    Advance Q by one timestep using Shu-Osher TVD RK3.

    Parameters
    ----------
    Q       : ndarray, shape (5, Ni+2, Nj+2, Nk+2)
    dt      : float   timestep [s]
    geo     : dict
    Nk_wing : int

    Returns
    -------
    Q_new : ndarray, shape (5, Ni+2, Nj+2, Nk+2)
        Q at time n+1 (ghost cells are filled as part of RHS evaluation).

    YOUR TASK
    ---------
    Implement the Shu-Osher 3-stage scheme.
    Only interior cells are updated by the RHS. Ghost cells are re-filled
    at the start of each compute_rhs() call.

    Let Qi = Q[:, 1:-1, 1:-1, 1:-1]   (interior cells only)

    Stage 1:
        L1 = compute_rhs(Q,  geo, Nk_wing)       # shape (5, Ni, Nj, Nk)
        Q1 = Q.copy()
        Q1[:, 1:-1, 1:-1, 1:-1] = Qi + dt * L1

    Stage 2:
        L2 = compute_rhs(Q1, geo, Nk_wing)
        Q2 = Q.copy()
        Q2[:, 1:-1, 1:-1, 1:-1] = 0.75*Qi + 0.25*(Q1[:, 1:-1, 1:-1, 1:-1] + dt*L2)

    Stage 3:
        L3 = compute_rhs(Q2, geo, Nk_wing)
        Q_new = Q.copy()
        Q_new[:, 1:-1, 1:-1, 1:-1] = (1/3)*Qi + (2/3)*(Q2[:, 1:-1, 1:-1, 1:-1] + dt*L3)

    Return Q_new.
    """
    # raise NotImplementedError

    Qi = Q[:, 1:-1, 1:-1, 1:-1].copy()

    # Stage 1
    L1 = compute_rhs(Q, geo, Nk_wing)
    Q1 = Q.copy()   
    Q1[:, 1:-1, 1:-1, 1:-1] = Qi + dt * L1

    # Stage 2
    L2 = compute_rhs(Q1, geo, Nk_wing)
    Q2 = Q.copy()
    Q2[:, 1:-1, 1:-1, 1:-1] = (
        0.75 * Qi
        + 0.25 * (Q1[:, 1:-1, 1:-1, 1:-1] + dt * L2)
    )

    # Stage 3
    L3 = compute_rhs(Q2, geo, Nk_wing)
    Q_new = Q.copy()
    Q_new[:, 1:-1, 1:-1, 1:-1] = (
        (1.0 / 3.0) * Qi
        + (2.0 / 3.0) * (Q2[:, 1:-1, 1:-1, 1:-1] + dt * L3)
    )
    fill_all_ghosts(Q_new, geo, Nk_wing)

    return Q_new
