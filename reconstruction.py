"""
reconstruction.py
-----------------
MUSCL reconstruction with van Leer limiter.

PURPOSE
-------
The HLLC Riemann solver (flux.py) needs LEFT and RIGHT primitive states at
every cell face.  MUSCL (Monotone Upstream-centred Scheme for Conservation Laws)
provides 2nd-order accurate reconstructed states:

    Q_L(face i+1/2) = Q_i  + 0.5 * phi(r_i)  * (Q_{i+1} - Q_i)
    Q_R(face i+1/2) = Q_{i+1} - 0.5 * phi(r_{i+1}) * (Q_{i+1} - Q_i)

where phi(r) is the limiter function and r is the ratio of successive differences.

We reconstruct in PRIMITIVE variables (rho, u, v, w, p) to avoid spurious
oscillations in momentum that arise from density gradients.

VAN LEER LIMITER
----------------
    phi(r) = (r + |r|) / (1 + |r|)

Properties:
    phi(r) = 0  for r <= 0  (local extremum — switch to 1st order)
    phi(r) → 1  for r → inf (smooth flow — full 2nd order)
    phi(1) = 1  (symmetric treatment of equal slopes)

r is the ratio of upwind to local slope:
    For face i+1/2, the local slope is (Q_{i+1} - Q_i)
    The upwind slope is (Q_i - Q_{i-1}) (for positive flow direction)

In practice for an unstructured-style structured grid we compute r as:

    r = (Q_C - Q_L) / (Q_R - Q_C)   for the left state
    r = (Q_R - Q_C) / (Q_C - Q_L)   (inverse) for the right state

where Q_L, Q_C, Q_R are the left, centre, and right cell values.

INDEX CONVENTION
----------------
Ghost cells are included in Q, so interior cells are Q[:, 1:-1, 1:-1, 1:-1].
For reconstruction in the i-direction at face (i+1/2, j, k):
    Q_left  = Q[:, i,   j, k]   (i ranges over 1..Ni)
    Q_right = Q[:, i+1, j, k]

We produce face arrays of shape (5, Ni+1, Nj, Nk) for i-faces, etc.
(The +1 accounts for Ni interior faces in that direction.)
"""

import numpy as np
import config as cfg


# =====================================================================
# FUNCTION 1 — van Leer limiter
# =====================================================================

def van_leer(r):
    """
    Van Leer limiter function.

    Parameters
    ----------
    r : ndarray
        Slope ratio (upwind slope / local slope).

    Returns
    -------
    phi : ndarray, same shape as r
        Limiter value in [0, 1].

    YOUR TASK
    ---------
    phi = (r + |r|) / (1 + |r|)

    This can be written as:
        phi = 2 * np.maximum(r, 0) / (1 + np.abs(r) + 1e-14)
    (the 1e-14 avoids division by zero when r → -inf)

    Note: phi is automatically 0 for r < 0 (no limiting needed at extrema).
    """
    # raise NotImplementedError
    phi = 2 * np.maximum(r, 0) / (1 + np.abs(r) + 1e-14)
    return phi


def minmod_limiter(r):
    """Minmod slope limiter in ratio form."""
    return np.maximum(0.0, np.minimum(1.0, r))


def limiter(r):
    """Dispatch to the limiter selected in config.py."""
    if cfg.LIMITER == "van_leer":
        return van_leer(r)
    if cfg.LIMITER == "minmod":
        return minmod_limiter(r)
    raise ValueError(f"Unknown limiter {cfg.LIMITER!r}; use 'van_leer' or 'minmod'")


# =====================================================================
# FUNCTION 2 — MUSCL reconstruction for one direction
# =====================================================================

def muscl_reconstruct_1d(Q_prim, axis):
    """
    Reconstruct left and right primitive states at all faces along ONE direction.

    Parameters
    ----------
    Q_prim : ndarray, shape (5, Ni+2, Nj+2, Nk+2)
        Primitive variables WITH ghost cells:  (rho, u, v, w, p)
        Ghost cells have already been filled by boundary.py.
    axis : int
        0 for i-direction, 1 for j-direction, 2 for k-direction.

    Returns
    -------
    QL : ndarray, shape (5, Nf_i, Nf_j, Nf_k)
        Left  state at each face (from cell to the LEFT of the face).
    QR : ndarray, shape (5, Nf_i, Nf_j, Nf_k)
        Right state at each face (from cell to the RIGHT of the face).

    Where Nf_i = Ni+1 faces in i (between i=1..Ni+1 cells in the extended array),
          Nf_j = Nj+1 faces in j,  Nf_k = Nk+1 faces in k.

    IMPORTANT: The faces here include the boundary faces (ghost-to-interior).
    The Riemann solver will be called on ALL faces; the flux at ghost-boundary
    interfaces will be discarded (only interior face fluxes update cells).

    YOUR TASK
    ---------
    Using np.roll or direct slicing, extract three successive slices along `axis`:
        QLL = Q_prim shifted by -1 (cell two to the left)
        QL_ = Q_prim at left cell
        QR_ = Q_prim at right cell
        QRR = Q_prim shifted by +1 (cell two to the right)

    Use np.take with indices or direct slicing.  Slicing is cleaner:

    For axis=0 (i-direction), faces are between indices [0:-1] and [1:]:
        QLL = Q_prim[:, :-2, 1:-1, 1:-1]   # i-2 to Ni-1
        QL_ = Q_prim[:,  1:-1, 1:-1, 1:-1]  # i-1 to Ni  -- wait, think carefully

    Actually the cleanest approach: think of the extended array having shape
    (5, Ni+2, Nj+2, Nk+2). Faces in the i-direction: there are Ni+1 of them
    (between cell 0 and 1, cell 1 and 2, ..., cell Ni and Ni+1).

    So:
        QLL = Q_prim[:,  :-2,  1:-1, 1:-1]    # shape (5, Ni,   Nj, Nk)
        QL_ = Q_prim[:,  1:-1, 1:-1, 1:-1]    # shape (5, Ni+1-1 = Ni, Nj, Nk) -- hmm
        -- no this doesn't work directly.

    Better approach: slice the FULL extended array:
        QLL = Q_prim[:,  0:-2, :, :]  (for axis=0, ignoring j,k ghosts for now)
        QL_ = Q_prim[:,  1:-1, :, :]
        QR_ = Q_prim[:,  2:,   :, :]  <- wait, this gives Ni faces for i
        QRR = Q_prim[:,  3:,   :, :]

    But we need to handle ghost cells in j and k too.
    The cleanest general approach:

        # Get array size along axis
        N = Q_prim.shape[axis + 1]   # +1 because axis=0 -> dim 1

        # Slices for the four stencil cells:
        def sl(start, end):
            idx = [slice(None)] * 4
            idx[axis + 1] = slice(start, end if end != 0 else None)
            return tuple(idx)

        QLL = Q_prim[sl(0, N-2)]    # left-left
        QLC = Q_prim[sl(1, N-1)]    # left-centre
        QRC = Q_prim[sl(2, N  )]    # right-centre  (this is the "face" boundary)
        QRR = Q_prim[sl(3, None)]   # right-right

        -- Hmm, this has shape mismatches.  Let me think again.

    SIMPLEST CORRECT APPROACH (use this):
    Work only with the interior + one ghost layer on each side.
    For faces in the i-direction (axis=0):
        There are Ni+1 interior+boundary faces (between cells 0..Ni+1 of Q_prim).
        The 4-cell stencil for face f (between cell f and f+1):
            C_LL = Q_prim[:, f-1, 1:-1, 1:-1]
            C_L  = Q_prim[:, f,   1:-1, 1:-1]
            C_R  = Q_prim[:, f+1, 1:-1, 1:-1]
            C_RR = Q_prim[:, f+2, 1:-1, 1:-1]
        f ranges from 0 to Ni (giving Ni+1 faces).
        But f-1==-1 when f==0, which means Q_prim[:, -1, ...] = ghost cell.
        This is fine since ghost cells are filled.

    To vectorise: define
        QLL = Q_prim[:, 0:-3, 1:-1, 1:-1]   # shape (5, Ni-1, Nj, Nk)
        -- still off by one.

    FINAL CLEAN FORMULATION:
        Total size in i: Ni+2 (including 2 ghost cells).
        Faces in i: Ni+1 (between consecutive pairs of the Ni+2 cells).
        Stencil for face f, f in [0, Ni]:
            LL: cell f-1 (may be ghost)
            L:  cell f
            R:  cell f+1
            RR: cell f+2

        For f in [0, Ni], f+2 in [2, Ni+2] → max index Ni+1 (valid, 0-based from 0..Ni+1)
        For f=0: LL = cell -1 → ghost at i=0 end. Use periodic ghost.

    So slices (for axis=0, axis dimension is dim 1):
        QLL = Q_prim[:,  0:Ni,   1:-1, 1:-1]   # cells 0..Ni-1
        Q_L = Q_prim[:,  1:Ni+1, 1:-1, 1:-1]   # cells 1..Ni    (left of each face)
        Q_R = Q_prim[:,  2:Ni+2, 1:-1, 1:-1]   # cells 2..Ni+1  (right of each face)
        QRR = Q_prim[:,  3:Ni+3, 1:-1, 1:-1]   -- out of bounds! Ni+3 > Ni+2

    The issue: we need 4 stencil cells but only have Ni+2 total. The outermost
    ghost cells (i=0 and i=Ni+1) are filled but they ARE the boundary; going
    one further would require a second ghost layer.

    SOLUTION: use only the 3-cell stencil (one-sided for boundary faces).
    This is fine because:
    - For ALL interior faces (f=1..Ni-1): 4-cell stencil available.
    - For boundary faces (f=0, f=Ni): use 1st-order (phi=0) — these flux values
      are overwritten by the BC anyway.

    FOR YOUR IMPLEMENTATION:
        For axis=0:
            Q_L  = Q_prim[:, 1:-1, 1:-1, 1:-1]   # all Ni interior cells  (5, Ni, Nj, Nk)
            Q_R  = Q_prim[:, 2:,   1:-1, 1:-1]   # cells shifted right     (5, Ni, Nj, Nk)
            QLL  = Q_prim[:, 0:-2, 1:-1, 1:-1]   # cells shifted left      (5, Ni, Nj, Nk)
            QRR  = Q_prim[:, 3:,   1:-1, 1:-1]   -- Ni+2-3 = Ni-1, shape mismatch!

    This is a classic off-by-one pain. Simplest working version:
    Use 3-cell stencil at interior faces only:

        N = Ni (or Nj, Nk)
        # Face array has N+1 faces (f=0..N)
        # Interior faces f=1..N-1: full stencil
        # Boundary faces f=0, f=N: copy cell state (1st order)

    OR simply use the 2-cell stencil (QL = cell to left, QR = cell to right,
    slope = Q_R - Q_L) and for each cell use the backward difference as the
    upwind slope.  This is the classic Fromm / MUSCL approach:

        delta_L = Q_C - Q_LL   (backward difference)
        delta_R = Q_RR - Q_C   (forward difference)
        r_L = delta_L / (Q_R - Q_L + eps)
        r_R = (Q_R - Q_C) / (delta_R + eps)

    For your implementation use this 4-point MUSCL:
        QLL[axis] = Q at i-1
        QL [axis] = Q at i    (left cell)
        QR [axis] = Q at i+1  (right cell)
        QRR[axis] = Q at i+2

    For the interior faces (i=1..Ni-1) of the full Q array (size Ni+2):
        QLL = Q_prim[:, 0:Ni,   ...]   shape (5, Ni, Nj, Nk) -- i=0..Ni-1
        QL  = Q_prim[:, 1:Ni+1, ...]   shape (5, Ni, Nj, Nk) -- i=1..Ni
        QR  = Q_prim[:, 2:Ni+2, ...]   shape (5, Ni, Nj, Nk) -- i=2..Ni+1
        # these are the Ni INTERIOR faces (between each pair of interior cells)
        # The Ni interior cells of Q are at indices 1..Ni (1-based in the Ni+2 array)
        # The Ni interior faces are between cells (1,2), (2,3), ..., (Ni, Ni+1)

    For the left reconstruction at face (i, i+1) [0-indexed in the above]:
        delta_minus = QL - QLL     # backward slope at left cell
        delta_plus  = QR - QL      # forward slope  (the face jump)
        r_L = delta_minus / (delta_plus + eps)
        phi_L = van_leer(r_L)
        QL_face = QL + 0.5 * phi_L * delta_plus

    For the right reconstruction at face (i, i+1):
        We need QRR = Q_prim[:, 3:Ni+3, ...] -- but Ni+3 > Ni+2 (out of bounds).
        WORKAROUND: pad QRR by repeating the last cell (1st order at far boundary).
        delta_plus2 = QRR - QR     # forward slope at right cell
        delta_minus2 = QR - QL    # = delta_plus (the face jump again)
        r_R = delta_plus2 / (delta_minus2 + eps)  -- inverted ratio for right state
        phi_R = van_leer(r_R)
        QR_face = QR - 0.5 * phi_R * delta_plus2

    RECOMMENDED SIMPLE IMPLEMENTATION (you may simplify even further):
        Given the complexity above, implement as follows:
        1. Extract QL, QR, QLL with the three slices above.
        2. Use np.concatenate or np.pad to get QRR (pad with last value).
        3. Compute phi_L and phi_R using van_leer().
        4. Compute QL_face and QR_face.
        5. Return both.

    Do this for all three axes.
    """
    if axis not in (0, 1, 2):
        raise ValueError("axis must be 0, 1, or 2")

    # Put the reconstruction direction in array dimension 1, and keep only
    # interior indices in the two transverse directions.  Then every direction
    # can use the same 1-D stencil code below.
    if axis == 0:
        q = Q_prim[:, :, 1:-1, 1:-1]                  # (5, Ni+2, Nj, Nk)
    elif axis == 1:
        q = np.moveaxis(Q_prim[:, 1:-1, :, 1:-1], 2, 1)  # (5, Nj+2, Ni, Nk)
    else:
        q = np.moveaxis(Q_prim[:, 1:-1, 1:-1, :], 3, 1)  # (5, Nk+2, Ni, Nj)

    N = q.shape[1] - 2
    if N < 1:
        raise ValueError("need at least one interior cell for reconstruction")

    # First-order states at all N+1 faces.  These include boundary faces:
    # face 0     : ghost cell 0     | interior cell 1
    # face N     : interior cell N  | ghost cell N+1
    # faces 1..N-1 get upgraded to MUSCL below.
    QL_face = q[:, :-1, ...].copy()
    QR_face = q[:, 1:,  ...].copy()

    if N > 1:
        # Interior faces f = 1..N-1.  For face f, the stencil is:
        #   q[f-1], q[f], q[f+1], q[f+2]
        QLL = q[:, 0:N-1, ...]
        QL_ = q[:, 1:N,   ...]
        QR_ = q[:, 2:N+1, ...]
        QRR = q[:, 3:N+2, ...]

        delta_left = QL_ - QLL
        delta_face = QR_ - QL_
        delta_right = QRR - QR_

        eps = 1e-14
        denom = np.where(
            np.abs(delta_face) > eps,
            delta_face,
            eps * np.where(delta_face >= 0.0, 1.0, -1.0),
        )

        # phi_L = limiter(delta_left / denom)
        # phi_R = limiter(delta_right / denom)

        # QL_face[:, 1:N, ...] = QL_ + 0.5 * phi_L * delta_face
        # QR_face[:, 1:N, ...] = QR_ - 0.5 * phi_R * delta_face
        phi_L = limiter(delta_left / denom)  # r = backward/face for left cell
        phi_R = limiter(delta_right / denom)  # r = forward/face  for right cell

        QL_face[:, 1:N, ...] = QL_ + 0.5 * phi_L * delta_face   # left state: step forward by face jump
        QR_face[:, 1:N, ...] = QR_ - 0.5 * phi_R * delta_face  # right state: step back by right cell's forward slope


    # Move reconstructed face dimension back to its physical axis.
    if axis == 1:
        QL_face = np.moveaxis(QL_face, 1, 2)
        QR_face = np.moveaxis(QR_face, 1, 2)
    elif axis == 2:
        QL_face = np.moveaxis(QL_face, 1, 3)
        QR_face = np.moveaxis(QR_face, 1, 3)

    # Enforce positivity of reconstructed density and pressure.
    # Without this, negative values near shocks cause NaN in the HLLC solver
    # (sqrt of negative in sound-speed computation).
    QL_face[0] = np.maximum(QL_face[0], 1e-14)   # rho >= 0
    QL_face[4] = np.maximum(QL_face[4], 1e-10)   # p >= 0
    QR_face[0] = np.maximum(QR_face[0], 1e-14)
    QR_face[4] = np.maximum(QR_face[4], 1e-10)

    return QL_face, QR_face
    

    



# =====================================================================
# FUNCTION 3 — reconstruct all three face families
# =====================================================================

def reconstruct_all(Q_prim):
    """
    Reconstruct primitive states at all faces in all three directions.

    Parameters
    ----------
    Q_prim : ndarray, shape (5, Ni+2, Nj+2, Nk+2)

    Returns
    -------
    QL_i, QR_i : ndarray, shape (5, Ni+1, Nj,   Nk)   left/right at i-faces
    QL_j, QR_j : ndarray, shape (5, Ni,   Nj+1, Nk)   left/right at j-faces
    QL_k, QR_k : ndarray, shape (5, Ni,   Nj,   Nk+1) left/right at k-faces

    Note: these are the INTERIOR faces only (not the boundary faces).
    The boundary ghost cells have already imposed the far-field / wall / etc.
    states, so the flux at those faces comes from the ghost cell naturally.

    YOUR TASK
    ---------
    Call muscl_reconstruct_1d(Q_prim, axis=0),
          muscl_reconstruct_1d(Q_prim, axis=1),
          muscl_reconstruct_1d(Q_prim, axis=2)
    and return the six arrays.
    """
    QL_i, QR_i = muscl_reconstruct_1d(Q_prim, axis=0)
    QL_j, QR_j = muscl_reconstruct_1d(Q_prim, axis=1)
    QL_k, QR_k = muscl_reconstruct_1d(Q_prim, axis=2)

    return QL_i, QR_i, QL_j, QR_j, QL_k, QR_k
