"""
flux.py
-------
HLLC approximate Riemann solver for the compressible Euler equations.

CONTEXT
-------
At each cell face we have a LEFT state (QL) and a RIGHT state (QR) — primitive
variables reconstructed by MUSCL in reconstruction.py.

The Riemann solver takes QL, QR, and the face area-vector Sf, and returns
the numerical flux F (conserved variables per unit time crossing the face).

The flux is then used to update the conserved state:
    d(Q_cell)/dt = -(1/vol) * sum_faces(F_face * |Sf|)

HLLC SOLVER — THREE-WAVE STRUCTURE
------------------------------------
HLLC (Harten-Lax-van Leer-Contact) uses three wave speeds:
    S_L : leftmost wave (fast left-going)
    S_R : rightmost wave (fast right-going)
    S_* : contact wave (middle, separating two "star" regions)

The HLLC flux is:

    if   S_L >= 0:  F = F_L                    (supersonic right)
    elif S_* >= 0:  F = F_L + S_L*(Q*_L - Q_L) (subsonic, left star)
    elif S_R >= 0:  F = F_R + S_R*(Q*_R - Q_R) (subsonic, right star)
    else         :  F = F_R                    (supersonic left)

WAVE SPEED ESTIMATES (Roe-averaged)
-------------------------------------
Roe-average density:    rho_hat = sqrt(rho_L * rho_R)
Roe-average velocity:   u_hat   = (sqrt(rho_L)*u_L + sqrt(rho_R)*u_R)
                                   / (sqrt(rho_L) + sqrt(rho_R))
Roe-average enthalpy:   H_hat   = (sqrt(rho_L)*H_L + sqrt(rho_R)*H_R)
                                   / (sqrt(rho_L) + sqrt(rho_R))
    where H = (rhoE + p) / rho  (specific total enthalpy)
Roe-average sound speed: a_hat = sqrt((gamma-1)*(H_hat - 0.5*u_hat^2))

Wave speeds:
    S_L = min(u_n_L - a_L,  u_hat_n - a_hat)
    S_R = max(u_n_R + a_R,  u_hat_n + a_hat)

Contact wave speed:
    S_* = (p_R - p_L + rho_L*u_n_L*(S_L - u_n_L) - rho_R*u_n_R*(S_R - u_n_R))
          / (rho_L*(S_L - u_n_L) - rho_R*(S_R - u_n_R))

STAR STATE (Q*_K for K = L or R)
----------------------------------
    Q*_K = rho_K * ((S_K - u_n_K) / (S_K - S_*)) * [
        1,
        u_K + (S_* - u_n_K) * n_x,
        v_K + (S_* - u_n_K) * n_y,
        w_K + (S_* - u_n_K) * n_z,
        E_K + (S_* - u_n_K) * (S_* + p_K / (rho_K*(S_K - u_n_K)))
    ]

EULER FLUX IN NORMAL DIRECTION
--------------------------------
For state (rho, u, v, w, p) with normal velocity u_n = u*n_x + v*n_y + w*n_z:
    F[0] = rho * u_n
    F[1] = rho * u * u_n + p * n_x
    F[2] = rho * v * u_n + p * n_y
    F[3] = rho * w * u_n + p * n_z
    F[4] = (rhoE + p) * u_n
"""

import numpy as np
import config as cfg


# =====================================================================
# HELPER — Euler flux in normal direction
# =====================================================================

def _euler_flux(rho, u, v, w, p, rhoE, nx, ny, nz):
    """
    Physical Euler flux in the direction (nx, ny, nz).

    Parameters
    ----------
    rho, u, v, w, p, rhoE : ndarray, same shape (...,)
    nx, ny, nz : ndarray, same shape — face unit normal components

    Returns
    -------
    F : ndarray, shape (5, ...)

    YOUR TASK
    ---------
    Compute u_n = u*nx + v*ny + w*nz, then assemble F as described in the
    module docstring. Stack along axis=0 using np.array([...]).
    """
    # raise NotImplementedError
    u_n = u * nx + v * ny + w * nz
    F = np.array([
        rho * u_n,
        rho * u * u_n + p * nx, 
        rho * v * u_n + p * ny,
        rho * w * u_n + p * nz,
        (rhoE + p) * u_n
    ])
    return F



# =====================================================================
# MAIN — HLLC flux
# =====================================================================

def hllc_flux(QL_prim, QR_prim, Sf):
    """
    Compute the HLLC numerical flux across a set of faces.

    Parameters
    ----------
    QL_prim : ndarray, shape (5, Nf_i, Nf_j, Nf_k)
        Primitive left  states at each face: (rho, u, v, w, p).
    QR_prim : ndarray, shape (5, Nf_i, Nf_j, Nf_k)
        Primitive right states at each face: (rho, u, v, w, p).
    Sf : ndarray, shape (Nf_i, Nf_j, Nf_k, 3)
        Face area-vectors (NOT unit normals — magnitude = face area).

    Returns
    -------
    F : ndarray, shape (5, Nf_i, Nf_j, Nf_k)
        HLLC flux (conserved quantities crossing each face per unit time).
        Already multiplied by face area: F = F_hllc * |Sf|.

    YOUR TASK
    ---------
    Step 1 — unpack primitives:
        rho_L, u_L, v_L, w_L, p_L = QL_prim[0..4]
        rho_R, u_R, v_R, w_R, p_R = QR_prim[0..4]

    Step 2 — face unit normal and area:
        area = np.linalg.norm(Sf, axis=-1)           # shape (...,)
        n_x  = Sf[..., 0] / (area + 1e-30)
        n_y  = Sf[..., 1] / (area + 1e-30)
        n_z  = Sf[..., 2] / (area + 1e-30)
        NOTE: Sf has shape (..., 3) but QL_prim has shape (5, ...).
              You'll need to move axes or index carefully.
              Sf[..., 0] has shape (Nf_i, Nf_j, Nf_k) matching the trailing
              dims of QL_prim. This is fine for elementwise ops.

    Step 3 — normal velocities:
        u_n_L = u_L*n_x + v_L*n_y + w_L*n_z
        u_n_R = u_R*n_x + v_R*n_y + w_R*n_z

    Step 4 — speeds of sound and total energy:
        a_L = sqrt(gamma * p_L / rho_L)   (clip p/rho > 0)
        a_R = sqrt(gamma * p_R / rho_R)
        E_L = p_L / ((gamma-1)*rho_L) + 0.5*(u_L^2+v_L^2+w_L^2)
        E_R = p_R / ((gamma-1)*rho_R) + 0.5*(u_R^2+v_R^2+w_R^2)
        rhoE_L = rho_L * E_L
        rhoE_R = rho_R * E_R
        H_L = E_L + p_L/rho_L    (specific total enthalpy)
        H_R = E_R + p_R/rho_R

    Step 5 — Roe averages:
        sqrt_rho_L = sqrt(rho_L)
        sqrt_rho_R = sqrt(rho_R)
        denom = sqrt_rho_L + sqrt_rho_R
        u_hat  = (sqrt_rho_L*u_L + sqrt_rho_R*u_R) / denom
        v_hat  = (sqrt_rho_L*v_L + sqrt_rho_R*v_R) / denom
        w_hat  = (sqrt_rho_L*w_L + sqrt_rho_R*w_R) / denom
        H_hat  = (sqrt_rho_L*H_L + sqrt_rho_R*H_R) / denom
        a_hat  = sqrt(max((gamma-1)*(H_hat - 0.5*(u_hat^2+v_hat^2+w_hat^2)), 1e-10))
        u_n_hat = u_hat*n_x + v_hat*n_y + w_hat*n_z

    Step 6 — wave speeds:
        S_L = min(u_n_L - a_L,  u_n_hat - a_hat)   element-wise np.minimum
        S_R = max(u_n_R + a_R,  u_n_hat + a_hat)   element-wise np.maximum

    Step 7 — contact speed S_*:
        numerator   = p_R - p_L + rho_L*u_n_L*(S_L - u_n_L) - rho_R*u_n_R*(S_R - u_n_R)
        denominator = rho_L*(S_L - u_n_L) - rho_R*(S_R - u_n_R)
        S_star = numerator / (denominator + 1e-30)

    Step 8 — physical fluxes F_L and F_R:
        F_L = _euler_flux(rho_L, u_L, v_L, w_L, p_L, rhoE_L, n_x, n_y, n_z)
        F_R = _euler_flux(rho_R, u_R, v_R, w_R, p_R, rhoE_R, n_x, n_y, n_z)

    Step 9 — star states Q*_L and Q*_R:
        For K = L:
            coeff_L = rho_L * (S_L - u_n_L) / (S_L - S_star)
            Q_star_L[0] = coeff_L
            Q_star_L[1] = coeff_L * (u_L + (S_star - u_n_L)*n_x)
            Q_star_L[2] = coeff_L * (v_L + (S_star - u_n_L)*n_y)
            Q_star_L[3] = coeff_L * (w_L + (S_star - u_n_L)*n_z)
            Q_star_L[4] = coeff_L * (E_L + (S_star - u_n_L)*(S_star + p_L/(rho_L*(S_L - u_n_L))))
        Same for K = R (replace L with R).

    Step 10 — HLLC flux selection (vectorised with np.where):
        For each face, select based on wave speed signs:
        F_hllc = np.where(S_L[np.newaxis] >= 0,
                    F_L,
                 np.where(S_star[np.newaxis] >= 0,
                    F_L + S_L * (Q_star_L - Q_cons_L),
                 np.where(S_R[np.newaxis] >= 0,
                    F_R + S_R * (Q_star_R - Q_cons_R),
                    F_R)))

        where Q_cons_L = prim_to_cons(rho_L, u_L, v_L, w_L, p_L), etc.

    Step 11 — multiply by face area and return:
        return F_hllc * area[np.newaxis, ...]

    IMPORTANT NUMPY NOTES
    ----------------------
    - S_L, S_R, S_star have shape (Nf_i, Nf_j, Nf_k) (no leading 5-axis).
    - F_L, F_R, Q_star_L, Q_star_R have shape (5, Nf_i, Nf_j, Nf_k).
    - Use S_L[np.newaxis, ...] or S_L[None] to broadcast against the 5-axis.
    - np.where is fully vectorised — no loops needed.
    """
    # raise NotImplementedError
    rho_L, u_L, v_L, w_L, p_L = QL_prim
    rho_R, u_R, v_R, w_R, p_R = QR_prim

    area = np.linalg.norm(Sf, axis=-1)
    n_x = Sf[..., 0] / (area + 1e-30)
    n_y = Sf[..., 1] / (area + 1e-30)
    n_z = Sf[..., 2] / (area + 1e-30)

    #Normal velocities
    u_n_L = u_L * n_x + v_L * n_y + w_L * n_z
    u_n_R = u_R * n_x + v_R * n_y + w_R * n_z   

    # Speeds of sound and total energy 
    rho_L_safe = np.maximum(rho_L, 1e-14)
    rho_R_safe = np.maximum(rho_R, 1e-14)
    p_L_safe = np.maximum(p_L, 1e-10)
    p_R_safe = np.maximum(p_R, 1e-10)

    a_L = np.sqrt(cfg.GAMMA * p_L_safe / rho_L_safe)
    a_R = np.sqrt(cfg.GAMMA * p_R_safe / rho_R_safe)
    a_L = np.clip(a_L, 1e-10, None)
    a_R = np.clip(a_R, 1e-10, None)

    E_L = p_L_safe / ((cfg.GAMMA - 1) * rho_L_safe) + 0.5 * (u_L**2 + v_L**2 + w_L**2)
    E_R = p_R_safe / ((cfg.GAMMA - 1) * rho_R_safe) + 0.5 * (u_R**2 + v_R**2 + w_R**2)
    rhoE_L = rho_L_safe * E_L
    rhoE_R = rho_R_safe * E_R
    H_L = E_L + p_L_safe / rho_L_safe
    H_R = E_R + p_R_safe / rho_R_safe

    # Roe averages
    sqrt_rho_L = np.sqrt(rho_L_safe)
    sqrt_rho_R = np.sqrt(rho_R_safe)
    denom = sqrt_rho_L + sqrt_rho_R
    u_hat = (sqrt_rho_L * u_L + sqrt_rho_R * u_R) / denom
    v_hat = (sqrt_rho_L * v_L + sqrt_rho_R * v_R) / denom
    w_hat = (sqrt_rho_L * w_L + sqrt_rho_R * w_R) / denom
    H_hat = (sqrt_rho_L * H_L + sqrt_rho_R * H_R) / denom
    
    # a_hat = np.sqrt(np.maximum((cfg.GAMMA - 1) * (H_hat - 0.5 * (u_hat**2 + v_hat**2 + w_hat**2)), 1e-10))
    kin_hat = 0.5 * (u_hat**2 + v_hat**2 + w_hat**2)
    a2_hat  = (cfg.GAMMA - 1.0) * (H_hat - kin_hat)
    if not np.isfinite(a2_hat).all():
        raise ValueError("Roe-average enthalpy produced non-finite a^2")
    a_hat = np.sqrt(np.maximum(a2_hat, 1e-10))

    u_n_hat = u_hat * n_x + v_hat * n_y + w_hat * n_z   

    # Wave speeds
    S_L = np.minimum(u_n_L - a_L, u_n_hat - a_hat)
    S_R = np.maximum(u_n_R + a_R, u_n_hat + a_hat)  

    # Contact speed S_*
    numerator = (
        p_R_safe - p_L_safe
        + rho_L_safe * u_n_L * (S_L - u_n_L)
        - rho_R_safe * u_n_R * (S_R - u_n_R)
    )
    denominator = rho_L_safe * (S_L - u_n_L) - rho_R_safe * (S_R - u_n_R)
    S_star = numerator / (denominator + 1e-30)

    # Physical fluxes F_L and F_R
    F_L = _euler_flux(rho_L_safe, u_L, v_L, w_L, p_L_safe, rhoE_L, n_x, n_y, n_z)
    F_R = _euler_flux(rho_R_safe, u_R, v_R, w_R, p_R_safe, rhoE_R, n_x, n_y, n_z)
    
    # Star states Q*_L and Q*_R
    # Avoid division by zero at sonic points where S_K - u_n_K approaches 0.
    # As S_K -> u_n_K, the term p_K / (rho_K * (S_K - u_n_K)) can blow up.
    # The correct physical limit is that the entire bracket goes to zero.
    bracket_L = (S_star - u_n_L)
    bracket_R = (S_star - u_n_R)

    # safe_denom_L = np.where(np.abs(S_L - u_n_L) > 1e-14, S_L - u_n_L, np.sign(S_L - u_n_L + 1e-30) * 1e-14)
    # safe_denom_R = np.where(np.abs(S_R - u_n_R) > 1e-14, S_R - u_n_R, np.sign(S_R - u_n_R + 1e-30) * 1e-14)

    # energy_add_L = bracket_L * (S_star + p_L_safe / (rho_L_safe * safe_denom_L))
    # energy_add_R = bracket_R * (S_star + p_R_safe / (rho_R_safe * safe_denom_R))
    denom_energy_L = np.where(np.abs(S_L - u_n_L) > 1e-14, S_L - u_n_L,
                            np.where(S_L - u_n_L >= 0.0, 1e-14, -1e-14))
    denom_energy_R = np.where(np.abs(S_R - u_n_R) > 1e-14, S_R - u_n_R,
                            np.where(S_R - u_n_R >= 0.0, 1e-14, -1e-14))

    energy_add_L = bracket_L * (S_star + p_L_safe / (rho_L_safe * denom_energy_L))
    energy_add_R = bracket_R * (S_star + p_R_safe / (rho_R_safe * denom_energy_R))

    # safe_coeff_denom_L = np.maximum(np.abs(S_L - S_star), 1e-10) * np.sign(S_L - S_star + 1e-30)
    # safe_coeff_denom_R = np.maximum(np.abs(S_R - S_star), 1e-10) * np.sign(S_R - S_star + 1e-30)

    # coeff_L = rho_L_safe * (S_L - u_n_L) / safe_coeff_denom_L
    # coeff_R = rho_R_safe * (S_R - u_n_R) / safe_coeff_denom_R
    denom_coeff_L = np.where(np.abs(S_L - S_star) > 1e-14, S_L - S_star,
                            np.where(S_L - S_star >= 0.0, 1e-14, -1e-14))
    denom_coeff_R = np.where(np.abs(S_R - S_star) > 1e-14, S_R - S_star,
                            np.where(S_R - S_star >= 0.0, 1e-14, -1e-14))

    coeff_L = rho_L_safe * (S_L - u_n_L) / denom_coeff_L
    coeff_R = rho_R_safe * (S_R - u_n_R) / denom_coeff_R

    Q_star_L = np.array([
        coeff_L,
        coeff_L * (u_L + bracket_L * n_x),
        coeff_L * (v_L + bracket_L * n_y),
        coeff_L * (w_L + bracket_L * n_z),
        coeff_L * (E_L + energy_add_L)
    ])
    Q_star_R = np.array([
        coeff_R,
        coeff_R * (u_R + bracket_R * n_x),
        coeff_R * (v_R + bracket_R * n_y),
        coeff_R * (w_R + bracket_R * n_z),
        coeff_R * (E_R + energy_add_R)
    ])

    # HLLC flux selection
    Q_cons_L = np.array([rho_L_safe, rho_L_safe * u_L, rho_L_safe * v_L, rho_L_safe * w_L, rhoE_L])
    Q_cons_R = np.array([rho_R_safe, rho_R_safe * u_R, rho_R_safe * v_R, rho_R_safe * w_R, rhoE_R])
    # F_hllc = np.where(S_L[np.newaxis] >= 0,
    #                   F_L,
    #                   np.where(S_star[np.newaxis] >= 0,
    #                            F_L + S_L * (Q_star_L - Q_cons_L),
    #                            np.where(S_R[np.newaxis] >= 0,
    #                                     F_R + S_R * (Q_star_R - Q_cons_R),
    #                                     F_R)))
    # # Multiply by face area and return
    SL  = S_L[np.newaxis]       # (1, Nf_i, Nf_j, Nf_k)
    SR  = S_R[np.newaxis]
    SST = S_star[np.newaxis]

    F_hllc = np.where(SL >= 0,
                    F_L,
                    np.where(SST >= 0,
                            F_L + SL * (Q_star_L - Q_cons_L),
                            np.where(SR >= 0,
                                        F_R + SR * (Q_star_R - Q_cons_R),
                                        F_R)))
                                    
    return F_hllc * area[np.newaxis, ...]