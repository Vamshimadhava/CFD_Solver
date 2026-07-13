"""
viscous.py
----------
Viscous and SGS stress tensor, heat flux, and face viscous fluxes.

THEORY
------
The full compressible Navier-Stokes equations (LES-filtered) have a viscous
flux term at each face in addition to the HLLC inviscid flux.

The viscous stress tensor (molecular + SGS combined):
    tau_ij = (mu + mu_t) * (du_i/dx_j + du_j/dx_i - (2/3)*delta_ij * du_k/dx_k)

The heat flux vector:
    q_i = -(kappa + kappa_t) * dT/dx_i
where:
    kappa   = mu   * Cp / Pr     (molecular thermal conductivity)
    kappa_t = mu_t * Cp / Pr_t  (SGS thermal conductivity)

The viscous contribution to the flux through a face with area-vector Sf:
    Fv[0] = 0                                        (no viscous mass flux)
    Fv[1] = (tau_x1 * n1 + tau_x2 * n2 + tau_x3 * n3) * |Sf|
    Fv[2] = (tau_y1 * n1 + tau_y2 * n2 + tau_y3 * n3) * |Sf|
    Fv[3] = (tau_z1 * n1 + tau_z2 * n2 + tau_z3 * n3) * |Sf|
    Fv[4] = (tau_ij * u_j * n_i  -  q_i * n_i) * |Sf|
         = (u . (tau . n)  -  q . n) * |Sf|

Where n = Sf / |Sf| is the face unit normal.

GRADIENT COMPUTATION AT FACES
------------------------------
The stress tensor needs velocity gradients at face centres.
We use the Green-Gauss approach from sgs.py but interpolated to the face:
    For interior faces: average the cell-centroid gradients of the two
    adjacent cells (linear interpolation).
    For boundary faces: use the ghost-cell gradient.

BOUNDARY TREATMENT
------------------
Face families and their boundary handling:

i-faces (O-grid wrap direction):
    - All faces treated normally: ghost cells are periodically filled,
      so seam faces (i=0 and i=Ni) behave like interior faces.

j-faces (wall-normal direction):
    - j=0 (wall faces): wall model override.
          tau_w magnitude from log_law_wall_stress(),
          direction from tangential velocity unit vector t_hat.
          Energy flux = 0 (stationary adiabatic wall).
    - j=Nj (farfield faces): one-sided gradient using interior + ghost cell.

k-faces (spanwise direction):
    - All faces use interior or ghost cell values; treated normally.
"""

import numpy as np
import config as cfg
from state import sutherland, temperature
from sgs import velocity_gradient
from wall_model import log_law_wall_stress


# =====================================================================
# FUNCTION 1 — stress tensor at face centres (one face family)
# =====================================================================

def _stress_at_face(g_L, g_R, mu_L, mu_R, mu_t_L, mu_t_R):
    """
    Compute viscous stress tensor tau_ij at a set of faces.

    Face values are obtained by averaging left and right cell values.

    Parameters
    ----------
    g_L, g_R     : ndarray, shape (3, 3, Nf...)
        Velocity gradient tensors at left and right cells.
    mu_L, mu_R   : ndarray, shape (Nf...)
        Molecular viscosity at left and right cells.
    mu_t_L, mu_t_R : ndarray, shape (Nf...)
        SGS (turbulent) viscosity at left and right cells.

    Returns
    -------
    tau : ndarray, shape (3, 3, Nf...)
        Stress tensor at face.
    """
    g_f = 0.5 * (g_L + g_R)
    mu_eff = 0.5 * (mu_L + mu_R) + 0.5 * (mu_t_L + mu_t_R)

    S = 0.5 * (g_f + np.swapaxes(g_f, 0, 1))
    div_u = g_f[0, 0] + g_f[1, 1] + g_f[2, 2]

    tau = 2.0 * mu_eff[np.newaxis, np.newaxis, ...] * S
    bulk = (2.0 / 3.0) * mu_eff * div_u
    tau[0, 0] -= bulk
    tau[1, 1] -= bulk
    tau[2, 2] -= bulk

    return tau


# =====================================================================
# INTERNAL HELPERS
# =====================================================================

def _face_geometry(Sf):
    """Return face area and unit normal, with the normal moved to axis 0."""
    area = np.linalg.norm(Sf, axis=-1)
    if not np.isfinite(area).all() or np.any(area <= 0.0):
        raise ValueError("face areas must be finite and positive")
    n = np.moveaxis(Sf / area[..., np.newaxis], -1, 0)
    return area, n


def _assemble_flux(tau, u_f, T_L, T_R, mu_L, mu_R, mu_t_L, mu_t_R, dn, Sf):
    """Assemble area-weighted viscous flux from face quantities."""
    area, n = _face_geometry(Sf)

    tau_dot_n = np.einsum("cd...,d...->c...", tau, n)
    F_mom = tau_dot_n * area[np.newaxis, ...]

    mu_f = 0.5 * (mu_L + mu_R)
    mu_t_f = 0.5 * (mu_t_L + mu_t_R)
    kappa_eff = mu_f * cfg.CP / cfg.PR + mu_t_f * cfg.CP / cfg.PR_T

    dT_dn = (T_R - T_L) / np.maximum(dn, 1e-5)
    q_n = -kappa_eff * dT_dn

    F_energy = np.sum(u_f * tau_dot_n, axis=0) * area - q_n * area

    Fv = np.zeros((5,) + area.shape, dtype=np.result_type(tau, u_f, T_L))
    Fv[1:4] = F_mom
    Fv[4] = F_energy
    return Fv


def _primitive_slices(Q_prim, face_family):
    """Return left/right primitive states at all faces of one family."""
    if face_family == "i":
        return Q_prim[:, :-1, 1:-1, 1:-1], Q_prim[:, 1:, 1:-1, 1:-1]
    if face_family == "j":
        return Q_prim[:, 1:-1, :-1, 1:-1], Q_prim[:, 1:-1, 1:, 1:-1]
    if face_family == "k":
        return Q_prim[:, 1:-1, 1:-1, :-1], Q_prim[:, 1:-1, 1:-1, 1:]
    raise ValueError(f"face_family must be 'i', 'j', or 'k', got '{face_family}'")


def _padded_gradients_and_mut(g, mu_t, face_family):
    """
    Return left/right gradients and SGS viscosity for every face.

    The i-direction seam is topological, so ghost gradient/mu_t are periodic.
    Physical j/k boundaries replicate the nearest gradient and use zero SGS
    viscosity in ghost cells.
    """
    Ni, Nj, Nk = mu_t.shape

    if face_family == "i":
        g_full = np.empty((3, 3, Ni + 2, Nj, Nk), dtype=g.dtype)
        g_full[:, :, 1:-1] = g
        g_full[:, :, 0] = g[:, :, -1]
        g_full[:, :, -1] = g[:, :, 0]

        mt_full = np.empty((Ni + 2, Nj, Nk), dtype=mu_t.dtype)
        mt_full[1:-1] = mu_t
        mt_full[0] = mu_t[-1]
        mt_full[-1] = mu_t[0]

        return g_full[:, :, :-1], g_full[:, :, 1:], mt_full[:-1], mt_full[1:]

    if face_family == "j":
        g_full = np.empty((3, 3, Ni, Nj + 2, Nk), dtype=g.dtype)
        g_full[:, :, :, 1:-1] = g
        g_full[:, :, :, 0] = g[:, :, :, 0]
        g_full[:, :, :, -1] = g[:, :, :, -1]

        mt_full = np.zeros((Ni, Nj + 2, Nk), dtype=mu_t.dtype)
        mt_full[:, 1:-1] = mu_t

        return g_full[:, :, :, :-1], g_full[:, :, :, 1:], mt_full[:, :-1], mt_full[:, 1:]

    if face_family == "k":
        g_full = np.empty((3, 3, Ni, Nj, Nk + 2), dtype=g.dtype)
        g_full[:, :, :, :, 1:-1] = g
        g_full[:, :, :, :, 0] = g[:, :, :, :, 0]
        g_full[:, :, :, :, -1] = g[:, :, :, :, -1]

        mt_full = np.zeros((Ni, Nj, Nk + 2), dtype=mu_t.dtype)
        mt_full[:, :, 1:-1] = mu_t

        return g_full[:, :, :, :, :-1], g_full[:, :, :, :, 1:], mt_full[:, :, :-1], mt_full[:, :, 1:]

    raise ValueError(f"face_family must be 'i', 'j', or 'k', got '{face_family}'")


def _apply_j_boundary_overrides(Fv, Q_prim, geo, Nk_wing):
    """
    Override the airfoil-wall part of j=0 with wall-model shear.

    Only k = 0..cfg.NK_WING-1 are true airfoil wall faces. Wake-axis faces
    at j=0 keep the ghost-cell viscous treatment.
    """
    Ni, Nj, Nk = geo["vol"].shape
    Nk_wall = min(Nk_wing, Nk)
    if Nk_wall <= 0:
        Fv[:, :, 0, :] = 0.0
        return

    rho = Q_prim[0, 1:-1, 1, 1:1 + Nk_wall]
    u = Q_prim[1, 1:-1, 1, 1:1 + Nk_wall]
    v = Q_prim[2, 1:-1, 1, 1:1 + Nk_wall]
    w = Q_prim[3, 1:-1, 1, 1:1 + Nk_wall]
    p = Q_prim[4, 1:-1, 1, 1:1 + Nk_wall]

    T = temperature(rho, p)
    mu = sutherland(T)

    Sf_wall = geo["Sf_j"][:, 0, :Nk_wall, :]
    area_wall, n_wall = _face_geometry(Sf_wall)

    u_vec = np.stack([u, v, w], axis=0)
    u_n = np.einsum("d...,d...->...", u_vec, n_wall)
    u_tan = u_vec - u_n[np.newaxis, ...] * n_wall
    u_tan_mag = np.linalg.norm(u_tan, axis=0)

    tau_w = log_law_wall_stress(u_tan_mag, np.maximum(geo["dn_j"][:, 0, :Nk_wall], 1e-5), rho, mu)

    t_hat = np.divide(
        u_tan,
        u_tan_mag[np.newaxis, ...],
        out=np.zeros_like(u_tan),
        where=u_tan_mag[np.newaxis, ...] > 1e-14,
    )

    # Stored j=0 flux is in +j direction and is subtracted from the first
    # cell in RHS assembly. Positive stored shear therefore damps positive
    # first-cell tangential momentum.
    Fv[0, :, 0, :Nk_wall] = 0.0
    Fv[1:4, :, 0, :Nk_wall] = tau_w[np.newaxis, ...] * t_hat * area_wall[np.newaxis, ...]
    Fv[4, :, 0, :Nk_wall] = 0.0  # stationary adiabatic wall
    Fv[:, :, 0, Nk_wall:] = 0.0  # wake-axis symmetry: no diffusive boundary flux


# =====================================================================
# FUNCTION 2 — viscous flux through one family of faces
# =====================================================================

def viscous_flux_family(Q_prim, geo, mu_t, face_family, g=None, Nk_wing=None):
    """
    Compute the viscous flux through all faces of one family (i, j, or k).

    Parameters
    ----------
    Q_prim      : ndarray, shape (5, Ni+2, Nj+2, Nk+2)
        Primitive variables [rho, u, v, w, p] with ghost cells.
    geo         : dict from compute_geometry()
    mu_t        : ndarray, shape (Ni, Nj, Nk)
        SGS viscosity at interior cells.
    face_family : str — 'i', 'j', or 'k'
    g : ndarray or None
        Optional precomputed velocity gradient, shape (3, 3, Ni, Nj, Nk).
        Passing this avoids recomputing the same gradient for i/j/k fluxes.

    Returns
    -------
    Fv : ndarray, shape (5, Nfaces_i, Nfaces_j, Nfaces_k)
        Viscous flux (area-weighted) through each face.
        For family 'i': shape (5, Ni+1, Nj, Nk)
        For family 'j': shape (5, Ni, Nj+1, Nk)
        For family 'k': shape (5, Ni, Nj, Nk+1)
    """
    if face_family not in ("i", "j", "k"):
        raise ValueError(f"face_family must be 'i', 'j', or 'k', got '{face_family}'")

    if mu_t.shape != geo["vol"].shape:
        raise ValueError(f"mu_t shape {mu_t.shape} does not match cells {geo['vol'].shape}")

    Sf = geo["Sf_" + face_family]
    dn = geo["dn_" + face_family]
    if face_family == "j":
        # Boundary j-faces compare an interior cell with a ghost cell mirrored
        # across the face, so the temperature jump spans twice the centre-face
        # distance stored in geo["dn_j"].
        dn = dn.copy()
        dn[:, 0, :] *= 2.0
        dn[:, -1, :] *= 2.0

    Q_L, Q_R = _primitive_slices(Q_prim, face_family)
    rho_L, u_L, v_L, w_L, p_L = Q_L
    rho_R, u_R, v_R, w_R, p_R = Q_R

    T_L = temperature(rho_L, p_L)
    T_R = temperature(rho_R, p_R)
    mu_L = sutherland(T_L)
    mu_R = sutherland(T_R)

    u_f = np.stack([
        0.5 * (u_L + u_R),
        0.5 * (v_L + v_R),
        0.5 * (w_L + w_R),
    ], axis=0)

    if g is None:
        g = velocity_gradient(Q_prim, geo)
    elif g.shape != (3, 3) + geo["vol"].shape:
        raise ValueError(
            f"g shape {g.shape} does not match expected {(3, 3) + geo['vol'].shape}"
        )
    g_L, g_R, mu_t_L, mu_t_R = _padded_gradients_and_mut(g, mu_t, face_family)

    tau = _stress_at_face(g_L, g_R, mu_L, mu_R, mu_t_L, mu_t_R)
    Fv = _assemble_flux(tau, u_f, T_L, T_R, mu_L, mu_R, mu_t_L, mu_t_R, dn, Sf)

    if face_family == "j":
        if Nk_wing is None:
            Nk_wing = cfg.NK_WING
        _apply_j_boundary_overrides(Fv, Q_prim, geo, Nk_wing)

    if not np.isfinite(Fv).all():
        raise ValueError(f"non-finite viscous flux in {face_family}-faces")
    return Fv


# =====================================================================
# TOP-LEVEL — compute total viscous RHS contribution
# =====================================================================

def compute_viscous_rhs(Q_prim, geo, mu_t, vol, Nk_wing=None):
    """
    Compute the viscous contribution to dQ/dt for all interior cells.

    Parameters
    ----------
    Q_prim : ndarray, shape (5, Ni+2, Nj+2, Nk+2)
    geo    : dict
    mu_t   : ndarray, shape (Ni, Nj, Nk)
    vol    : ndarray, shape (Ni, Nj, Nk)

    Returns
    -------
    RHS_v : ndarray, shape (5, Ni, Nj, Nk)
        Viscous contribution to dQ/dt.

    Sign convention:
        dQ/dt = -(div F_inv) + (div F_vis)
    Viscous fluxes add (diffusion), so divergence is taken with + sign.
    """
    # Viscous fluxes at each face family
    # Fv_i shape: (5, Ni+1, Nj,   Nk  )
    # Fv_j shape: (5, Ni,   Nj+1, Nk  )
    # Fv_k shape: (5, Ni,   Nj,   Nk+1)
    g = velocity_gradient(Q_prim, geo)

    Fv_i = viscous_flux_family(Q_prim, geo, mu_t, 'i', g=g, Nk_wing=Nk_wing)
    Fv_j = viscous_flux_family(Q_prim, geo, mu_t, 'j', g=g, Nk_wing=Nk_wing)
    Fv_k = viscous_flux_family(Q_prim, geo, mu_t, 'k', g=g, Nk_wing=Nk_wing)

    # Divergence: net flux out of each cell
    # For each direction, (right face flux) - (left face flux)
    RHS_v = (
          Fv_i[:, 1:,  :,  :] - Fv_i[:, :-1, :,   :  ]
        + Fv_j[:,  :, 1:,  :] - Fv_j[:,  :,  :-1, :  ]
        + Fv_k[:,  :,  :, 1:] - Fv_k[:,  :,  :,   :-1]
    ) / vol[np.newaxis, ...]

    return RHS_v
