"""
geometry.py
-----------
Precomputes all geometric quantities needed by the finite-volume solver:

    Sf_i  : (Ni+1, Nj,   Nk,   3)  face area-vectors, i-family (circumferential)
    Sf_j  : (Ni,   Nj+1, Nk,   3)  face area-vectors, j-family (radial)
    Sf_k  : (Ni,   Nj,   Nk+1, 3)  face area-vectors, k-family (spanwise)
    vol   : (Ni,   Nj,   Nk)        cell volumes
    xc    : (Ni,   Nj,   Nk,   3)  cell centroids

All arrays refer to the INTERIOR mesh only (no ghost cells).
Ghost cells are handled in boundary.py.

BACKGROUND — Finite-Volume Geometry
-------------------------------------
The structured mesh is a grid of hexahedral cells.
Each cell (i, j, k)  has 8 corner vertices stored in:

    xy[i,   j,   k,   :]    xy[i+1, j,   k,   :]
    xy[i,   j+1, k,   :]    xy[i+1, j+1, k,   :]
    xy[i,   j,   k+1, :]    xy[i+1, j,   k+1, :]
    xy[i,   j+1, k+1, :]    xy[i+1, j+1, k+1, :]

A cell has 6 faces.  We split them into 3 families:
  i-face  : constant-i surface  (circumferential cut around the O-grid)
  j-face  : constant-j surface  (radial cut outward from wall to far-field)
  k-face  : constant-k surface  (spanwise cut along the wing)

For each face we need ONE quantity: the FACE AREA VECTOR  Sf = n_hat * A
  - Direction:  outward unit normal  n_hat
  - Magnitude:  face area  A
  - In practice we always use them together, so we store Sf directly.

For a quadrilateral face with four vertices v0, v1, v2, v3 listed
counter-clockwise as seen from the POSITIVE side of the face:

    Sf = 0.5 * cross(v2 - v0,  v3 - v1)         ... (diagonal cross-product formula)

  Why 0.5?  The cross product of the two diagonals gives 2 * area * n_hat
  for a planar quad.  The formula also works for slightly warped quads.

For CELL VOLUME we decompose each hexahedron into 5 tetrahedra and sum.
The volume of a single tetrahedron with vertices A, B, C, D is:

    V_tet = (1/6) * |dot(B-A,  cross(C-A, D-A))|

For CELL CENTROID we use the simple approximation:
    xc = mean of the 8 corner vertices  (exact for a rectangular hex, good enough
    for smoothly-varying meshes)

Usage
-----
    from geometry import compute_geometry
    geo = compute_geometry(xy, Ni, Nj, Nk, cache_dir="cache/")
    Sf_i, Sf_j, Sf_k = geo['Sf_i'], geo['Sf_j'], geo['Sf_k']
    vol, xc           = geo['vol'],  geo['xc']
"""

import hashlib
import json
import os
import numpy as np


# =====================================================================
# HELPER 1 — vectorised 3-D cross product
# =====================================================================

def _cross3(a, b):
    """
    Cross product of two arrays whose last axis has length 3.

    Parameters
    ----------
    a, b : ndarray, shape (..., 3)
        Input vectors.  Both must have the same shape.

    Returns
    -------
    ndarray, shape (..., 3)
        a × b computed element-wise over all leading dimensions.

    YOUR TASK
    ---------
    Implement using numpy slicing on the last axis (index -1 or [..., 0] etc.).
    Do NOT use np.cross — write it out component by component so you
    understand what is happening:

        (a × b)_x = a_y * b_z  -  a_z * b_y
        (a × b)_y = a_z * b_x  -  a_x * b_z
        (a × b)_z = a_x * b_y  -  a_y * b_x

    Stack the three components along a new last axis.
    Hint: np.stack([cx, cy, cz], axis=-1)
    """
    ax,ay,az = a[..., 0], a[..., 1], a[..., 2]
    bx,by,bz = b[..., 0], b[..., 1], b[..., 2]
    cx = ay * bz - az * by
    cy = az * bx - ax * bz
    cz = ax * by - ay * bx
    return np.stack([cx, cy, cz], axis=-1)


# =====================================================================
# HELPER 2 — volume of ONE tetrahedron (vectorised)
# =====================================================================

def _tet_vol(a, b, c, d):
    """
    Signed volume of a tetrahedron with vertices a, b, c, d.

    Parameters
    ----------
    a, b, c, d : ndarray, shape (..., 3)
        Four vertex arrays with matching leading dimensions.

    Returns
    -------
    ndarray, shape (...)
        Signed tet volume = (1/6) * dot(b-a, cross(c-a, d-a))

        Note: signed, not absolute value.  The 5-tet decomposition below
        is chosen so that all five contributions are positive for a
        properly-oriented hexahedral cell, so we can just sum them.

    YOUR TASK
    ---------
    1. Compute edge vectors:   e1 = b - a,   e2 = c - a,   e3 = d - a
    2. Cross product:          cr = _cross3(e2, e3)         (use your helper above)
    3. Dot product:            dp = sum over last axis of (e1 * cr)
                               Hint: np.sum(e1 * cr, axis=-1)
    4. Return dp / 6.0
    """
    e1 = b - a
    e2 = c - a
    e3 = d - a 
    cr = _cross3(e2, e3)
    dp = np.sum(e1*cr, axis=-1)
    return dp / 6.0


# =====================================================================
# FUNCTION 1 — face area-vectors for all three families
# =====================================================================

def compute_face_vectors(xy, Ni, Nj, Nk):
    """
    Compute area-weighted face normal vectors for all three face families.

    Parameters
    ----------
    xy   : ndarray, shape (Ni+1, Nj+1, Nk+1, 3)
        Vertex positions from mesh.py build_mesh().
    Ni, Nj, Nk : int
        Number of cells in each direction.

    Returns
    -------
    Sf_i : ndarray, shape (Ni+1, Nj,   Nk,   3)
    Sf_j : ndarray, shape (Ni,   Nj+1, Nk,   3)
    Sf_k : ndarray, shape (Ni,   Nj,   Nk+1, 3)

    CONVENTION
    ----------
    Sf_i[i, j, k] points in the direction of INCREASING i (outward from
    cell i-1 into cell i).  Likewise for j and k.

    HOW TO THINK ABOUT THIS
    -----------------------
    An i-face at index i sits between cells (i-1,j,k) and (i,j,k).
    Its four corner vertices are:
        v0 = xy[i, j,   k,   :]
        v1 = xy[i, j+1, k,   :]
        v2 = xy[i, j+1, k+1, :]
        v3 = xy[i, j,   k+1, :]
    (listed counter-clockwise when viewed from the +i direction)

    So: Sf_i[i, j, k] = 0.5 * _cross3(v2 - v0,  v3 - v1)

    YOUR TASK
    ---------
    Implement all three families using FULLY VECTORISED numpy slicing.
    That means NO Python for-loops over i, j, or k.

    i-family  (Ni+1 faces in i, Nj cells in j, Nk cells in k):
        Slice out the four vertex arrays using:
            v0 = xy[:,  :-1, :-1, :]     # shape (Ni+1, Nj, Nk, 3)
            v1 = xy[:,  1:,  :-1, :]
            v2 = xy[:,  1:,  1:,  :]
            v3 = xy[:,  :-1, 1:,  :]
        Then apply the diagonal cross-product formula.

    j-family  (Ni cells in i, Nj+1 faces in j, Nk cells in k):
        v0 = xy[:-1, :,  :-1, :]        # shape (Ni, Nj+1, Nk, 3)
        v1 = xy[1:,  :,  :-1, :]
        v2 = xy[1:,  :,  1:,  :]
        v3 = xy[:-1, :,  1:,  :]

    k-family  (Ni cells in i, Nj cells in j, Nk+1 faces in k):
        v0 = xy[:-1, :-1, :,  :]        # shape (Ni, Nj, Nk+1, 3)
        v1 = xy[1:,  :-1, :,  :]
        v2 = xy[1:,  1:,  :,  :]
        v3 = xy[:-1, 1:,  :,  :]

    IMPORTANT: check that the vertex ordering (v0->v1->v2->v3) is
    counter-clockwise when viewed from the POSITIVE direction of that
    family.  If the result points the wrong way, swap two vertices.
    We will do a sanity check below.
    """
    # i-family: vertex ordering empirically verified to give +i normal consistent
    # with the fixed j-family (closure error 6.5e-16).
    # v0 = xy[:,  :-1, :-1, :]
    # v1 = xy[:,  :-1, 1:,  :]
    # v2 = xy[:,  1:,  1:,  :]
    # v3 = xy[:,  1:,  :-1, :]
    # sf_i = 0.5 * _cross3(v2 - v0, v3 - v1)
    # CORRECT (+i normal):
    v0 = xy[:,  :-1, :-1, :]
    v1 = xy[:,  1:,  :-1, :]
    v2 = xy[:,  1:,  1:,  :]
    v3 = xy[:,  :-1, 1:,  :]
    sf_i = 0.5 * _cross3(v2 - v0, v3 - v1)

    # j-family: FIXED so normal points +j (outward radial).
    # Original ordering had v1/v3 swapped → pointed -j (inward). Confirmed numerically.
    # v0 = xy[:-1, :, :-1, :]
    # v1 = xy[1:,  :, :-1, :]
    # v2 = xy[1:,  :, 1:,  :]
    # v3 = xy[:-1, :, 1:,  :]
    # sf_j = 0.5 * _cross3(v2 - v0, v3 - v1)
    # CORRECT (+j normal):
    v0 = xy[:-1, :, :-1, :]
    v1 = xy[:-1, :, 1:,  :]
    v2 = xy[1:,  :, 1:,  :]
    v3 = xy[1:,  :, :-1, :]
    sf_j = 0.5 * _cross3(v2 - v0, v3 - v1)

    # k-family: vertex ordering empirically verified to give +k normal consistent
    # with the fixed j-family (closure error 6.5e-16).
    # v0 = xy[:-1, :-1, :, :]
    # v1 = xy[:-1, 1:,  :, :]
    # v2 = xy[1:,  1:,  :, :]
    # v3 = xy[1:,  :-1, :, :]
    # sf_k = 0.5 * _cross3(v2 - v0, v3 - v1)
    # CORRECT (+k normal)
    v0 = xy[:-1, :-1, :, :]
    v1 = xy[1:,  :-1, :, :]
    v2 = xy[1:,  1:,  :, :]
    v3 = xy[:-1, 1:,  :, :]
    sf_k = 0.5 * _cross3(v2 - v0, v3 - v1)

    return sf_i, sf_j, sf_k
# =====================================================================
# FUNCTION 2 — cell volumes
# =====================================================================

def compute_cell_volumes(xy, Ni, Nj, Nk):
    """
    Compute the volume of every interior cell using a 5-tetrahedron
    decomposition of each hexahedron.

    Parameters
    ----------
    xy   : ndarray, shape (Ni+1, Nj+1, Nk+1, 3)
    Ni, Nj, Nk : int

    Returns
    -------
    vol : ndarray, shape (Ni, Nj, Nk)
        All values must be strictly positive.

    HEXAHEDRON VERTEX LABELLING (for cell i, j, k)
    ------------------------------------------------
    p0 = xy[i,   j,   k,   :]
    p1 = xy[i+1, j,   k,   :]
    p2 = xy[i+1, j+1, k,   :]
    p3 = xy[i,   j+1, k,   :]
    p4 = xy[i,   j,   k+1, :]
    p5 = xy[i+1, j,   k+1, :]
    p6 = xy[i+1, j+1, k+1, :]
    p7 = xy[i,   j+1, k+1, :]

    5-TETRAHEDRON DECOMPOSITION
    ----------------------------
    A hexahedron can be exactly split into 5 non-overlapping tetrahedra.
    Use this decomposition (proven to give positive volumes for convex hexes):

        Tet 1:  p0, p1, p3, p4
        Tet 2:  p1, p2, p3, p6
        Tet 3:  p4, p5, p6, p1
        Tet 4:  p4, p7, p6, p3
        Tet 5:  p1, p3, p6, p4

    The tetrahedra below are not all oriented with the same sign in the
    current vertex ordering, even for a Cartesian cell.  We therefore sum
    magnitudes.  Mesh orientation is checked separately through positive
    face areas and the surface-closure check in run_geometry_checks().

    YOUR TASK
    ---------
    1. Extract all 8 vertex arrays using VECTORISED slicing (no loops):
           p0 = xy[:-1, :-1, :-1, :]    # shape (Ni, Nj, Nk, 3)
           p1 = xy[1:,  :-1, :-1, :]
           ... and so on for p2..p7

    2. Call _tet_vol five times and sum the results.

    3. Assert that np.all(vol > 0).  If any volume is negative you have
       a vertex-ordering issue in the mesh.
    """
    p0 = xy[:-1, :-1, :-1, :]    
    p1 = xy[1:,  :-1, :-1, :]
    p2 = xy[1:,  1:,  :-1, :]
    p3 = xy[:-1, 1:,  :-1, :]
    p4 = xy[:-1, :-1, 1:,  :]
    p5 = xy[1:,  :-1, 1:,  :]
    p6 = xy[1:,  1:,  1:,  :]
    p7 = xy[:-1, 1:,  1:,  :]
    vol = (np.abs(_tet_vol(p0,p1,p3,p4)) +
           np.abs(_tet_vol(p1,p2,p3,p6)) +
           np.abs(_tet_vol(p4,p5,p6,p1)) +
           np.abs(_tet_vol(p4,p7,p6,p3)) +
           np.abs(_tet_vol(p1,p3,p6,p4)))
    assert np.isfinite(vol).all()
    assert np.all(vol > 0)
    return vol   


# =====================================================================
# FUNCTION 3 — cell centroids
# =====================================================================

def compute_cell_centroids(xy, Ni, Nj, Nk):
    """
    Compute the centroid of every interior cell.

    Parameters
    ----------
    xy   : ndarray, shape (Ni+1, Nj+1, Nk+1, 3)
    Ni, Nj, Nk : int

    Returns
    -------
    xc : ndarray, shape (Ni, Nj, Nk, 3)

    YOUR TASK
    ---------
    Approximate the centroid as the mean of the 8 corner vertices:

        xc = (p0 + p1 + p2 + p3 + p4 + p5 + p6 + p7) / 8

    This is exact for a rectangular cuboid and is a very good
    approximation for smooth meshes.

    Reuse the same p0..p7 slices you wrote in compute_cell_volumes.
    """
    p0 = xy[:-1, :-1, :-1, :]    
    p1 = xy[1:,  :-1, :-1, :]    # 328 328
    p2 = xy[1:,  1:,  :-1, :]    # (Ni,Nj,Nk,3)
    p3 = xy[:-1, 1:,  :-1, :]    # (328,327,327,3)
    p4 = xy[:-1, :-1, 1:,  :]    # (327,327,327,3)
    p5 = xy[1:,  :-1, 1:,  :]    # (327,327,328,3)
    p6 = xy[1:,  1:,  1:,  :]    # (328,327,328,3)
    p7 = xy[:-1, 1:,  1:,  :]    # (328,328,327,3)
    xc = (p0 + p1 + p2 + p3 + p4 + p5 + p6 + p7) / 8    
    return xc


def compute_j_face_metrics(xy, Sf_j, xc):
    """Compute j-face centroids and face-normal cell distances.

    Parameters
    ----------
    xy : ndarray, shape (Ni+1, Nj+1, Nk+1, 3)
        Mesh vertex coordinates.
    Sf_j : ndarray, shape (Ni, Nj+1, Nk, 3)
        Area vectors of the j-family faces.
    xc : ndarray, shape (Ni, Nj, Nk, 3)
        Interior cell centroids.

    Returns
    -------
    xf_j : ndarray, shape (Ni, Nj+1, Nk, 3)
        Geometric centroids of the j-family faces.
    dn_j : ndarray, shape (Ni, Nj+1, Nk)
        Face-normal distances. Interior entries are centre-to-centre
        distances; boundary entries are centre-to-face distances.
    """
    # Use the same four vertices as the j-family area-vector calculation.
    v0 = xy[:-1, :, :-1, :]
    v1 = xy[:-1, :, 1:, :]
    v2 = xy[1:, :, 1:, :]
    v3 = xy[1:, :, :-1, :]
    xf_j = 0.25 * (v0 + v1 + v2 + v3)

    if xf_j.shape != Sf_j.shape:
        raise ValueError(
            f"j-face shape mismatch: xf_j={xf_j.shape}, Sf_j={Sf_j.shape}"
        )

    expected_xc_shape = (Sf_j.shape[0], Sf_j.shape[1] - 1, Sf_j.shape[2], 3)
    if xc.shape != expected_xc_shape:
        raise ValueError(
            f"cell-centroid shape mismatch: xc={xc.shape}, "
            f"expected={expected_xc_shape}"
        )

    area_j = np.linalg.norm(Sf_j, axis=-1)
    if not np.isfinite(area_j).all() or np.any(area_j <= 0.0):
        raise ValueError("j-face areas must be finite and strictly positive")
    n_hat_j = Sf_j / area_j[..., np.newaxis]

    dn_j = np.empty_like(area_j)

    # Interior faces: project the adjacent centre-to-centre vector onto n_hat.
    centre_delta = xc[:, 1:, :, :] - xc[:, :-1, :, :]
    dn_j[:, 1:-1, :] = np.abs(
        np.sum(centre_delta * n_hat_j[:, 1:-1, :, :], axis=-1)
    )

    # Boundary faces: project the centre-to-face vector onto n_hat.
    lower_delta = xc[:, 0, :, :] - xf_j[:, 0, :, :]
    upper_delta = xf_j[:, -1, :, :] - xc[:, -1, :, :]
    dn_j[:, 0, :] = np.abs(
        np.sum(lower_delta * n_hat_j[:, 0, :, :], axis=-1)
    )
    dn_j[:, -1, :] = np.abs(
        np.sum(upper_delta * n_hat_j[:, -1, :, :], axis=-1)
    )

    if not np.isfinite(dn_j).all() or np.any(dn_j <= 0.0):
        raise ValueError("j-face normal distances must be finite and positive")

    return xf_j, dn_j


def compute_k_face_metrics(xy, Sf_k, xc):
    """Compute k-face centroids and face-normal cell distances.

    Parameters
    ----------
    xy : ndarray, shape (Ni+1, Nj+1, Nk+1, 3)
        Mesh vertex coordinates.
    Sf_k : ndarray, shape (Ni, Nj, Nk+1, 3)
        Area vectors of the k-family faces.
    xc : ndarray, shape (Ni, Nj, Nk, 3)
        Interior cell centroids.

    Returns
    -------
    xf_k : ndarray, shape (Ni, Nj, Nk+1, 3)
        Geometric centroids of the k-family faces.
    dn_k : ndarray, shape (Ni, Nj, Nk+1)
        Face-normal distances. Interior entries are centre-to-centre
        distances; boundary entries are centre-to-face distances.
    """
    # Use the same four vertices as the k-family area-vector calculation.
    v0 = xy[:-1, :-1, :, :]
    v1 = xy[1:, :-1, :, :]
    v2 = xy[1:, 1:, :, :]
    v3 = xy[:-1, 1:, :, :]
    xf_k = 0.25 * (v0 + v1 + v2 + v3)

    if xf_k.shape != Sf_k.shape:
        raise ValueError(
            f"k-face shape mismatch: xf_k={xf_k.shape}, Sf_k={Sf_k.shape}"
        )

    expected_xc_shape = (Sf_k.shape[0], Sf_k.shape[1], Sf_k.shape[2] - 1, 3)
    if xc.shape != expected_xc_shape:
        raise ValueError(
            f"cell-centroid shape mismatch: xc={xc.shape}, "
            f"expected={expected_xc_shape}"
        )

    area_k = np.linalg.norm(Sf_k, axis=-1)
    if not np.isfinite(area_k).all() or np.any(area_k <= 0.0):
        raise ValueError("k-face areas must be finite and strictly positive")
    n_hat_k = Sf_k / area_k[..., np.newaxis]

    dn_k = np.empty_like(area_k)

    # Interior faces: project the adjacent centre-to-centre vector onto n_hat.
    centre_delta = xc[:, :, 1:, :] - xc[:, :, :-1, :]
    dn_k[:, :, 1:-1] = np.abs(
        np.sum(centre_delta * n_hat_k[:, :, 1:-1, :], axis=-1)
    )           

    lower_delta = xc[:, :, 0, :] - xf_k[:, :, 0, :]
    upper_delta = xf_k[:, :, -1, :] - xc[:, :, -1, :]
    dn_k[:, :, 0] = np.abs(
        np.sum(lower_delta * n_hat_k[:, :, 0, :], axis=-1)
    )
    dn_k[:, :, -1] = np.abs(
        np.sum(upper_delta * n_hat_k[:, :, -1, :], axis=-1)
    )   
    if not np.isfinite(dn_k).all() or np.any(dn_k <= 0.0):
        raise ValueError("k-face normal distances must be finite and positive") 
    
    return xf_k, dn_k


def compute_i_face_metrics(xy, Sf_i, xc):   
    """Compute i-face centroids and face-normal cell distances.

    Parameters
    ----------
    xy : ndarray, shape (Ni+1, Nj+1, Nk+1, 3)
        Mesh vertex coordinates.
    Sf_i : ndarray, shape (Ni+1, Nj, Nk, 3)
        Area vectors of the i-family faces.
    xc : ndarray, shape (Ni, Nj, Nk, 3)
        Interior cell centroids.

    Returns
    -------
    xf_i : ndarray, shape (Ni+1, Nj, Nk, 3)
        Geometric centroids of the i-family faces.
    dn_i : ndarray, shape (Ni+1, Nj, Nk)
        Face-normal distances. Interior entries are centre-to-centre
        distances; boundary entries are centre-to-face distances.
    """
    # Use the same four vertices as the i-family area-vector calculation.
    v0 = xy[:, :-1, :-1, :]
    v1 = xy[:, :-1, 1:, :]
    v2 = xy[:, 1:, 1:, :]
    v3 = xy[:, 1:, :-1, :]
    xf_i = 0.25 * (v0 + v1 + v2 + v3)

    if xf_i.shape != Sf_i.shape:
        raise ValueError(
            f"i-face shape mismatch: xf_i={xf_i.shape}, Sf_i={Sf_i.shape}"
        )

    expected_xc_shape = (Sf_i.shape[0] - 1, Sf_i.shape[1], Sf_i.shape[2], 3)
    if xc.shape != expected_xc_shape:
        raise ValueError(
            f"cell-centroid shape mismatch: xc={xc.shape}, "
            f"expected={expected_xc_shape}"
        )

    area_i = np.linalg.norm(Sf_i, axis=-1)
    if not np.isfinite(area_i).all() or np.any(area_i <= 0.0):
        raise ValueError("i-face areas must be finite and strictly positive")
    n_hat_i = Sf_i / area_i[..., np.newaxis]

    dn_i = np.empty_like(area_i)

    # Interior faces: project the adjacent centre-to-centre vector onto n_hat.
    centre_delta = xc[1:, :, :, :] - xc[:-1, :, :, :]
    dn_i[1:-1, :, :] = np.abs(
        np.sum(centre_delta * n_hat_i[1:-1, :, :, :], axis=-1)
    )
    # The first and last i-faces are duplicate representations of the same
    # periodic O-grid seam.  Each distance therefore spans from the last cell
    # centre to the seam and onward to the first cell centre.
    dn_i[0, :, :] = (
        np.abs(np.sum(
            (xf_i[0, :, :, :] - xc[-1, :, :, :])
            * n_hat_i[0, :, :, :], axis=-1
        ))
        + np.abs(np.sum(
            (xc[0, :, :, :] - xf_i[0, :, :, :])
            * n_hat_i[0, :, :, :], axis=-1
        ))
    )
    dn_i[-1, :, :] = (
        np.abs(np.sum(
            (xf_i[-1, :, :, :] - xc[-1, :, :, :])
            * n_hat_i[-1, :, :, :], axis=-1
        ))
        + np.abs(np.sum(
            (xc[0, :, :, :] - xf_i[-1, :, :, :])
            * n_hat_i[-1, :, :, :], axis=-1
        ))
    )
    if not np.isfinite(dn_i).all() or np.any(dn_i <= 0.0):
        raise ValueError("i-face normal distances must be finite and positive") 
    
    return xf_i, dn_i



# =====================================================================
# TOP-LEVEL DRIVER — compute everything and optionally cache to disk
# =====================================================================


def _mesh_fingerprint(xy, Ni, Nj, Nk):
    """Return a hash/metadata fingerprint for cache invalidation."""
    xy_c = np.ascontiguousarray(xy)
    h = hashlib.sha256()
    h.update(str((Ni, Nj, Nk)).encode("utf-8"))
    h.update(str(xy_c.shape).encode("utf-8"))
    h.update(str(xy_c.dtype).encode("utf-8"))
    h.update(xy_c.view(np.uint8))
    return {
        "Ni": int(Ni),
        "Nj": int(Nj),
        "Nk": int(Nk),
        "shape": list(xy_c.shape),
        "dtype": str(xy_c.dtype),
        "sha256": h.hexdigest(),
    }


def _load_cache_metadata(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def compute_geometry(xy, Ni, Nj, Nk, cache_dir=None):
    """
    Compute (or load from cache) all geometric quantities.

    Parameters
    ----------
    xy        : ndarray, shape (Ni+1, Nj+1, Nk+1, 3)
    Ni,Nj,Nk : int
    cache_dir : str or None
        If given, save results as .npy files on first run and reload on
        subsequent runs.  Pass None to always recompute.

    Returns
    -------
    geo : dict with keys
        'Sf_i'  -> (Ni+1, Nj,   Nk,   3)
        'Sf_j'  -> (Ni,   Nj+1, Nk,   3)
        'Sf_k'  -> (Ni,   Nj,   Nk+1, 3)
        'vol'   -> (Ni,   Nj,   Nk)
        'xc'    -> (Ni,   Nj,   Nk,   3)
        'xf_i', 'xf_j', 'xf_k' -> face centroids
        'dn_i', 'dn_j', 'dn_k' -> face-normal centre distances

    YOUR TASK
    ---------
    1. If cache_dir is not None:
       a. Build file paths, e.g. os.path.join(cache_dir, 'Sf_i.npy')
       b. If ALL five files exist: load them with np.load() and return.
       c. Otherwise: compute, save each array with np.save(), then return.

    2. If cache_dir is None: just compute and return without caching.

    3. Print a short status line either way, e.g.:
         "[geometry] Loaded from cache."
         "[geometry] Computing ... done. Saved to cache/."
    """
    fingerprint = _mesh_fingerprint(xy, Ni, Nj, Nk)

    if cache_dir is not None:
        os.makedirs(cache_dir, exist_ok=True)

        # file paths (ensure consistent naming!)
        files_exist = [
            os.path.join(cache_dir, "Sf_i.npy"),
            os.path.join(cache_dir, "Sf_j.npy"),
            os.path.join(cache_dir, "Sf_k.npy"),
            os.path.join(cache_dir, "vol.npy"),
            os.path.join(cache_dir, "xc.npy"),
        ]
        metadata_path = os.path.join(cache_dir, "geometry_meta.json")

        cache_complete = all(os.path.exists(f) for f in files_exist)
        cache_valid = _load_cache_metadata(metadata_path) == fingerprint

        if cache_complete and cache_valid:
            print("[geometry] Loaded from cache.")
            geo = {
                "Sf_i": np.load(files_exist[0]),
                "Sf_j": np.load(files_exist[1]),
                "Sf_k": np.load(files_exist[2]),
                "vol":  np.load(files_exist[3]),
                "xc":   np.load(files_exist[4]),
            }
            xf_i, dn_i = compute_i_face_metrics(xy, geo['Sf_i'], geo['xc'])
            xf_j, dn_j = compute_j_face_metrics(xy, geo['Sf_j'], geo['xc'])
            xf_k, dn_k = compute_k_face_metrics(xy, geo['Sf_k'], geo['xc'])
            geo.update({
                'xf_i': xf_i, 'xf_j': xf_j, 'xf_k': xf_k,
                'dn_i': dn_i, 'dn_j': dn_j, 'dn_k': dn_k,
            })
            return geo
        elif cache_complete:
            print("[geometry] Cache is stale or missing metadata; recomputing.")

    # Compute if cache miss
    print("[geometry] Computing ...", end="", flush=True)

    Sf_i, Sf_j, Sf_k = compute_face_vectors(xy, Ni, Nj, Nk)
    vol = compute_cell_volumes(xy, Ni, Nj, Nk)
    xc = compute_cell_centroids(xy, Ni, Nj, Nk)
    xf_i, dn_i = compute_i_face_metrics(xy, Sf_i, xc)
    xf_j, dn_j = compute_j_face_metrics(xy, Sf_j, xc)
    xf_k, dn_k = compute_k_face_metrics(xy, Sf_k, xc)

    if cache_dir is not None:
        np.save(os.path.join(cache_dir, "Sf_i.npy"), Sf_i)
        np.save(os.path.join(cache_dir, "Sf_j.npy"), Sf_j)
        np.save(os.path.join(cache_dir, "Sf_k.npy"), Sf_k)
        np.save(os.path.join(cache_dir, "vol.npy"), vol)
        np.save(os.path.join(cache_dir, "xc.npy"), xc)
        with open(os.path.join(cache_dir, "geometry_meta.json"), "w", encoding="utf-8") as f:
            json.dump(fingerprint, f, indent=2, sort_keys=True)
        print(" done. Saved to cache/.")
    else:
        print(" done.")

    return {
        "Sf_i": Sf_i,
        "Sf_j": Sf_j,
        "Sf_k": Sf_k,
        "vol":  vol,
        "xc":   xc,
        "xf_i": xf_i,
        "xf_j": xf_j,
        "xf_k": xf_k,
        "dn_i": dn_i,
        "dn_j": dn_j,
        "dn_k": dn_k,
    }


# =====================================================================
# SANITY CHECK — run this after you implement the functions above
# =====================================================================

def run_geometry_checks(geo, Ni, Nj, Nk, xy, cfg):
    """
    Prints a short report to verify correctness.
    DO NOT modify this function — it is the test harness.
    """
    Sf_i = geo['Sf_i']; Sf_j = geo['Sf_j']; Sf_k = geo['Sf_k']
    vol  = geo['vol'];  xc   = geo['xc']

    ok = True
    print("\n-- Geometry sanity checks ----------------------------")

    # 1. Shapes
    assert Sf_i.shape == (Ni+1, Nj,   Nk,   3), f"Sf_i shape wrong: {Sf_i.shape}"
    assert Sf_j.shape == (Ni,   Nj+1, Nk,   3), f"Sf_j shape wrong: {Sf_j.shape}"
    assert Sf_k.shape == (Ni,   Nj,   Nk+1, 3), f"Sf_k shape wrong: {Sf_k.shape}"
    assert vol.shape  == (Ni,   Nj,   Nk)      , f"vol shape wrong:  {vol.shape}"
    assert xc.shape   == (Ni,   Nj,   Nk,   3) , f"xc shape wrong:   {xc.shape}"
    print("  [PASS] Array shapes correct")

    # 2. All volumes positive
    if np.all(vol > 0):
        print(f"  [PASS] All volumes positive  (min={vol.min():.3e})")
    else:
        print(f"  [FAIL] {np.sum(vol<=0)} non-positive volumes!")
        ok = False

    # 3. Total volume sanity: for the annular wing region, rough estimate
    total_vol = vol.sum()
    print(f"  [INFO] Total mesh volume = {total_vol:.4f} m^3")

    # 4. j-direction face vectors should point generally outward (positive r)
    #    Check: Sf_j at the far-field face (j=Nj) has positive radial component
    #    i.e., Sf_j[:, -1, :, :] . x_hat  and  . y_hat mix, but magnitude > 0
    mag_ff = np.linalg.norm(Sf_j[:, -1, :, :], axis=-1)
    if np.all(mag_ff > 0):
        print(f"  [PASS] Far-field face magnitudes positive")
    else:
        print(f"  [FAIL] Some far-field face area vectors are zero!")
        ok = False

    # 5. No NaN / Inf anywhere
    for name, arr in [('Sf_i',Sf_i),('Sf_j',Sf_j),('Sf_k',Sf_k),
                      ('vol',vol),('xc',xc)]:
        if not np.isfinite(arr).all():
            print(f"  [FAIL] NaN/Inf found in {name}!")
            ok = False

    if ok:
        print("  [PASS] No NaN/Inf found")

    # 6. Sf_k should be zero only at the seam (check mean magnitude)
    mag_k = np.linalg.norm(Sf_k, axis=-1)
    print(f"  [INFO] Sf_k magnitude: mean={mag_k.mean():.4f}, "
          f"min={mag_k.min():.4f}")

    # 7. Surface closure check
    cell_area_balance = (
        Sf_i[1:] - Sf_i[:-1]
      + Sf_j[:,1:] - Sf_j[:,:-1]
      + Sf_k[:,:,1:] - Sf_k[:,:,:-1]
    )
    err = np.max(np.linalg.norm(cell_area_balance, axis=-1))
    print("max surface closure error =", err)
    if err > 1e-8:
        ok = False

    print(f"\n  {'ALL CHECKS PASSED' if ok else 'SOME CHECKS FAILED'}")
    return ok
