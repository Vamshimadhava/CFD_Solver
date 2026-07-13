"""
sgs.py
------
WALE (Wall-Adapting Local Eddy-viscosity) Sub-Grid Scale model.

THEORY
------
In LES, the resolved velocity field u_i is filtered at the grid scale Δ.
Scales smaller than Δ are modelled by the SGS model via a turbulent
(eddy) viscosity μ_t:

    τ_ij^sgs ≈ -2 μ_t S_ij     (Boussinesq hypothesis)

where S_ij = 0.5*(∂u_i/∂x_j + ∂u_j/∂x_i) is the resolved strain rate.

THE WALE MODEL
--------------
The WALE model (Nicoud & Ducros 1999) computes μ_t as:

    μ_t = ρ (C_w Δ)^2 * Op / Denom

where:
    Δ    = Vol^(1/3)         filter width (cube-root of cell volume)
    C_w  = 0.5               model constant

    S_ij = 0.5*(g_ij + g_ji)              symmetric part of velocity gradient
    Ω_ij = 0.5*(g_ij - g_ji)              antisymmetric part (rotation tensor)

    g^2_ij = g_ik * g_kj                  square of velocity gradient tensor
           (matrix product of g with itself)

    Sd_ij = 0.5*(g^2_ij + g^2_ji) - (1/3)*δ_ij * g^2_kk
           (traceless symmetric part of g^2)

    Op    = (Sd_ij * Sd_ij)^(3/2)         numerator operation
    Denom = (S_ij * S_ij)^(5/2) + (Sd_ij * Sd_ij)^(5/4)  (denominator)
    (with a small ε added to Denom to prevent division by zero)

Why WALE is better than Smagorinsky for WMLES:
    1. Sd_ij → 0 at solid walls → μ_t → 0 naturally (no Van Driest damping).
    2. Correct cubic near-wall scaling: μ_t ~ y^3.
    3. Handles laminar/transitional flows correctly (zero in pure shear).

VELOCITY GRADIENT COMPUTATION
------------------------------
g_ij = ∂u_i/∂x_j is computed at each cell centre using the Green-Gauss
theorem (or central differences on the structured mesh).

For a structured mesh, central differences are simpler:
    ∂u/∂x ≈ (u_{i+1} - u_{i-1}) / (x_{i+1} - x_{i-1})   (central diff in i)
             + similar terms from j and k variations.

Since the mesh is curvilinear (not Cartesian), we use the FACE-BASED
Green-Gauss gradient:
    (∂u_i/∂x_j) * Vol = sum_faces [ u_i_face * Sf_j ]

where u_i_face is the face-average velocity and Sf_j is the j-component
of the face area-vector.
"""

import numpy as np
import config as cfg


# =====================================================================
# FUNCTION 1 — velocity gradient tensor at cell centres
# =====================================================================

def velocity_gradient(Q_prim, geo):
    """
    Compute the velocity gradient tensor g_ij = du_i/dx_j at each cell centre.

    Uses the Green-Gauss cell-centred method on the structured mesh.

    Parameters
    ----------
    Q_prim : ndarray, shape (5, Ni+2, Nj+2, Nk+2)
        Primitive variables including ghost cells.
    geo : dict
        Geometry dict from compute_geometry(). Needs 'Sf_i', 'Sf_j', 'Sf_k', 'vol'.

    Returns
    -------
    g : ndarray, shape (3, 3, Ni, Nj, Nk)
        g[i, j] = du_i / dx_j at each interior cell.
        Index 0 = velocity component (u, v, w)
        Index 1 = spatial direction  (x, y, z)

    YOUR TASK
    ---------
    Green-Gauss method for interior cells:

        g[vel_comp, dir, :, :, :] * vol = sum over faces of (u_face[vel_comp] * Sf[dir])

    For the i-faces:
        u_face_i = 0.5*(Q_prim[1:4, 1:-1, 1:-1, 1:-1] + Q_prim[1:4, 2:, 1:-1, 1:-1]) / ...
        Wait — we need velocity not momentum. Extract u,v,w from prim:
        u_int = Q_prim[1, 1:-1, 1:-1, 1:-1]   # shape (Ni, Nj, Nk)
        ... etc for v, w

        Face-average velocity (average of left and right cell values):
        For i-faces (Ni+1 faces between Ni+2 cells):
            u_face_i = 0.5*(u[:, :-1, :] + u[:, 1:, :])  (along dim 1)

        Green-Gauss accumulation for x-component of gradient of u:
        The contribution of i-faces to cell (I,J,K):
            face I (at i=I):   u_face_i[I, J, K] * Sf_i[I, J, K, 0]   (right face)
            face I-1 (at i=I-1): -u_face_i[I-1, J, K] * Sf_i[I-1, J, K, 0] (left face, inward)

        In vectorised form (for the x-gradient of u):
            contrib_i = u_face_i * Sf_i[:, :, :, 0]   need to be careful about dims

    SIMPLIFIED APPROACH (recommended for first implementation):
    Use central differences on the structured mesh:
        u at (i+1) minus u at (i-1) divided by distance.
        But for curvilinear meshes this is only approximate.

    EVEN SIMPLER (acceptable for WALE since it just needs |g|^2):
    Use one-sided differences at the interior:
        For the i-direction contribution to du/dx:
            du_dx_i = (u[1:, :, :] - u[:-1, :, :]) / dx_i
            where dx_i = xc[1:, :, :, 0] - xc[:-1, :, :, 0]   (cell centroid spacing)

    For a structured O-grid, the Green-Gauss approach is most correct.
    Implement Green-Gauss as follows:

    1. Extract primitive velocity at ALL cells (including ghosts):
        u_all = Q_prim[1, :, :, :]   (note: Q_prim[1] = u for primitive array)
        v_all = Q_prim[2, :, :, :]
        w_all = Q_prim[3, :, :, :]

    2. Compute face-averaged velocities:
        For i-faces (shape Ni+1, Nj, Nk -- matching geo['Sf_i']):
            u_fi = 0.5 * (u_all[:-1, 1:-1, 1:-1] + u_all[1:, 1:-1, 1:-1])
            v_fi = 0.5 * (v_all[:-1, 1:-1, 1:-1] + v_all[1:, 1:-1, 1:-1])
            w_fi = 0.5 * (w_all[:-1, 1:-1, 1:-1] + w_all[1:, 1:-1, 1:-1])
        (Slicing :-1 and 1: along the i-dimension of the full Ni+2 array
         gives Ni+1 values, matching the Ni+1 i-faces.)

    3. Green-Gauss accumulation for du_i/dx_j:
        For velocity component c (0=u, 1=v, 2=w) and direction d (0=x, 1=y, 2=z):

        g_cd = (
              u_fi_c * Sf_i[:, :, :, d]       -- right i-face contribution (shape Ni+1, Nj, Nk)
            + u_fj_c * Sf_j[:, :, :, d]       -- right j-face
            + u_fk_c * Sf_k[:, :, :, d]       -- right k-face
        )
        But this gives the SUM over faces, not the difference.

    CORRECT GREEN-GAUSS:
    For cell (I, J, K), the integral is:
        Vol * grad(u)_c_d = sum over 6 faces of u_c_face * Sf_face_d
    = u_fi_c[I, J, K] * Sf_i[I, J, K, d]          # +i face
    - u_fi_c[I-1, J, K] * Sf_i[I-1, J, K, d]     # -i face (Sf points +i, so subtract)
    ... same for j and k faces.

    In numpy (for one velocity component c and one direction d):
        Sf_i = geo['Sf_i']     # shape (Ni+1, Nj, Nk, 3)
        Sf_j = geo['Sf_j']     # shape (Ni, Nj+1, Nk, 3)
        Sf_k = geo['Sf_k']     # shape (Ni, Nj, Nk+1, 3)

        u_fi_c  # shape (Ni+1, Nj, Nk)
        u_fj_c  # shape (Ni, Nj+1, Nk)
        u_fk_c  # shape (Ni, Nj, Nk+1)

        G = (u_fi_c[1:, :, :] * Sf_i[1:, :, :, d]    # +i face: index 1..Ni+1
           - u_fi_c[:-1, :, :] * Sf_i[:-1, :, :, d]  # -i face: index 0..Ni
           + u_fj_c[:, 1:, :] * Sf_j[:, 1:, :, d]    # +j face
           - u_fj_c[:, :-1, :] * Sf_j[:, :-1, :, d]  # -j face
           + u_fk_c[:, :, 1:] * Sf_k[:, :, 1:, d]    # +k face
           - u_fk_c[:, :, :-1] * Sf_k[:, :, :-1, d]) # -k face

        g[c, d, :, :, :] = G / geo['vol']

    Implement this for all 9 combinations (c in 0,1,2; d in 0,1,2).
    A double loop over c and d is fine here (only 9 iterations).
    """
    Sf_i, Sf_j, Sf_k = geo['Sf_i'], geo['Sf_j'], geo['Sf_k']
    vol = geo['vol']
    velocity = Q_prim[1:4]
    g = np.empty((3, 3) + vol.shape, dtype=Q_prim.dtype)

    for c in range(3):
        q = velocity[c]
        q_fi = 0.5 * (q[:-1, 1:-1, 1:-1] + q[1:, 1:-1, 1:-1])
        q_fj = 0.5 * (q[1:-1, :-1, 1:-1] + q[1:-1, 1:, 1:-1])
        q_fk = 0.5 * (q[1:-1, 1:-1, :-1] + q[1:-1, 1:-1, 1:])

        for d in range(3):
            surface_sum = (
                q_fi[1:] * Sf_i[1:, :, :, d]
                - q_fi[:-1] * Sf_i[:-1, :, :, d]
                + q_fj[:, 1:] * Sf_j[:, 1:, :, d]
                - q_fj[:, :-1] * Sf_j[:, :-1, :, d]
                + q_fk[:, :, 1:] * Sf_k[:, :, 1:, d]
                - q_fk[:, :, :-1] * Sf_k[:, :, :-1, d]
            )
            g[c, d] = surface_sum / vol

    return g


# =====================================================================
# FUNCTION 2 — WALE eddy viscosity
# =====================================================================

def wale_viscosity(g, vol, rho):
    """
    Compute the WALE turbulent (eddy) viscosity mu_t at each interior cell.

    Parameters
    ----------
    g   : ndarray, shape (3, 3, Ni, Nj, Nk)
        Velocity gradient tensor from velocity_gradient().
    vol : ndarray, shape (Ni, Nj, Nk)
        Cell volumes.
    rho : ndarray, shape (Ni, Nj, Nk)
        Cell densities.

    Returns
    -------
    mu_t : ndarray, shape (Ni, Nj, Nk)
        Turbulent dynamic viscosity [Pa.s]. Must be >= 0 everywhere.

    YOUR TASK
    ---------
    Step 1: Filter width
        Delta = vol ** (1.0/3.0)

    Step 2: Strain rate tensor S_ij = 0.5*(g_ij + g_ji)
        S = 0.5 * (g + g.transpose(1, 0, 2, 3, 4))
        # g has shape (3, 3, Ni, Nj, Nk)
        # transpose(1, 0, 2, 3, 4) swaps the first two axes → g^T_{ij} = g_{ji}

    Step 3: g^2_ij = g_ik * g_kj  (matrix product over k, for each cell)
        g2 = np.einsum('ikxyz,kjxyz->ijxyz', g, g)
        # 'i,k,x,y,z' × 'k,j,x,y,z' → 'i,j,x,y,z' (sum over k)

    Step 4: Traceless symmetric part of g^2
        g2_sym = 0.5 * (g2 + g2.transpose(1, 0, 2, 3, 4))
        trace_g2 = g2[0,0] + g2[1,1] + g2[2,2]      # shape (Ni, Nj, Nk)
        Sd = g2_sym.copy()
        Sd[0,0] -= trace_g2 / 3.0
        Sd[1,1] -= trace_g2 / 3.0
        Sd[2,2] -= trace_g2 / 3.0

    Step 5: Invariants
        SijSij  = np.einsum('ijxyz,ijxyz->xyz', S, S)    # S_ij * S_ij (double contraction)
        SdijSdij = np.einsum('ijxyz,ijxyz->xyz', Sd, Sd)

    Step 6: WALE numerator and denominator
        numerator   = SdijSdij ** 1.5
        denominator = SijSij ** 2.5 + SdijSdij ** 1.25
        denominator = np.maximum(denominator, 1e-30)    # avoid div by zero

    Step 7: Turbulent viscosity
        mu_t = rho * (cfg.C_WALE * Delta)**2 * numerator / denominator
        mu_t = np.maximum(mu_t, 0.0)   # must be non-negative

    Return mu_t.
    """
    delta = np.cbrt(vol)
    S = 0.5 * (g + g.transpose(1, 0, 2, 3, 4))
    g2 = np.einsum('ikxyz,kjxyz->ijxyz', g, g)
    g2_sym = 0.5 * (g2 + g2.transpose(1, 0, 2, 3, 4))
    trace_g2 = g2[0, 0] + g2[1, 1] + g2[2, 2]
    Sd = g2_sym.copy()
    for d in range(3):
        Sd[d, d] -= trace_g2 / 3.0

    S2 = np.einsum('ijxyz,ijxyz->xyz', S, S)
    Sd2 = np.einsum('ijxyz,ijxyz->xyz', Sd, Sd)
    numerator = np.maximum(Sd2, 0.0)**1.5
    denominator = (np.maximum(S2, 0.0)**2.5
                   + np.maximum(Sd2, 0.0)**1.25)
    mu_t = rho * (cfg.C_WALE * delta)**2 * numerator / np.maximum(denominator, 1e-30)
    return np.maximum(mu_t, 0.0)


# =====================================================================
# TOP-LEVEL — compute SGS viscosity from primitive state
# =====================================================================

def compute_sgs_viscosity(Q_prim, geo):
    """
    Full pipeline: primitives + geometry → mu_t at every interior cell.

    Parameters
    ----------
    Q_prim : ndarray, shape (5, Ni+2, Nj+2, Nk+2)
    geo    : dict from geometry.compute_geometry()

    Returns
    -------
    mu_t : ndarray, shape (Ni, Nj, Nk)

    YOUR TASK
    ---------
    1. Extract interior density:  rho = Q_prim[0, 1:-1, 1:-1, 1:-1]
    2. Call velocity_gradient(Q_prim, geo)  → g
    3. Call wale_viscosity(g, geo['vol'], rho) → mu_t
    4. Return mu_t.
    """
    rho = Q_prim[0, 1:-1, 1:-1, 1:-1]
    g = velocity_gradient(Q_prim, geo)
    return wale_viscosity(g, geo['vol'], rho)
