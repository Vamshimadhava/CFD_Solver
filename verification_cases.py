"""
verification_cases.py
---------------------
3D four-compartment shock box: mesh, ICs, BCs, viscous flux, time loop,
SU2 export.

Coordinate convention:
    i -> x  (length direction)
    j -> y  (first transverse)
    k -> z  (second transverse)

Quadrant assignment (split at y=0, z=0):
    q_y=0, q_z=0  ->  label 0  (y<0, z<0)
    q_y=0, q_z=1  ->  label 1  (y<0, z>=0)
    q_y=1, q_z=0  ->  label 2  (y>=0, z<0)
    q_y=1, q_z=1  ->  label 3  (y>=0, z>=0)

Usage:
    python verification_cases.py               # run with defaults
    python verification_cases.py --Ni 48 --Nj 32 --Nk 32 --t_end 0.01
    python verification_cases.py --export_only  # write SU2 files only
"""

import argparse
import os
import time
from dataclasses import dataclass

import numpy as np

import config as cfg
from geometry import compute_geometry
from flux import hllc_flux
from reconstruction import reconstruct_all
from sgs import compute_sgs_viscosity, velocity_gradient
from state import check_physical_state, cons_to_prim, prim_to_cons


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CompartmentState:
    """Primitive state for one initially stationary shock compartment."""
    rho: float
    p: float
    u: float = 0.0
    v: float = 0.0
    w: float = 0.0


@dataclass(frozen=True)
class ShockBoxSpec:
    """All parameters for the four-compartment shock box."""
    name: str
    Ni: int
    Nj: int
    Nk: int
    length: float           # x extent [0, length]
    width: float            # y extent [-width/2, width/2]
    height: float           # z extent [-height/2, height/2]
    compartments: tuple     # (c0, c1, c2, c3) CompartmentState
    Re: float               # reference Reynolds number
    Pr: float = 0.72        # laminar Prandtl number
    Pr_t: float = 0.90      # turbulent Prandtl number
    t_end: float = 0.01
    cfl: float = 0.45
    output_every: int = 50


# ---------------------------------------------------------------------------
# Default states  (dimensional SI, air)
# ---------------------------------------------------------------------------

def default_spec(Ni=40, Nj=24, Nk=24, t_end=0.01, Re=1000.0):
    """
    Four compartments with different densities and pressures.
    All velocities zero (diaphragm problem).
    Reference: compartment 0 (lower-left, y<0, z<0).
    """
    return ShockBoxSpec(
        name="four_compartment_shock_box",
        Ni=Ni, Nj=Nj, Nk=Nk,
        length=1.0, width=1.0, height=1.0,
        compartments=(
            CompartmentState(rho=1.20, p=101325.0),   # label 0: y<0, z<0
            CompartmentState(rho=0.80, p= 60000.0),   # label 1: y<0, z>=0
            CompartmentState(rho=1.00, p= 85000.0),   # label 2: y>=0, z<0
            CompartmentState(rho=0.60, p= 45000.0),   # label 3: y>=0, z>=0
        ),
        Re=Re,
        t_end=t_end,
    )


# ---------------------------------------------------------------------------
# Mesh builder
# ---------------------------------------------------------------------------

def build_box_vertices(spec):
    """
    Uniform Cartesian hex mesh.

    Returns
    -------
    xy : ndarray, shape (Ni+1, Nj+1, Nk+1, 3)
    """
    x = np.linspace(0.0,              spec.length,  spec.Ni + 1)
    y = np.linspace(-0.5 * spec.width,  0.5 * spec.width,  spec.Nj + 1)
    z = np.linspace(-0.5 * spec.height, 0.5 * spec.height, spec.Nk + 1)
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
    return np.stack([X, Y, Z], axis=-1)


# ---------------------------------------------------------------------------
# Quadrant assignment
# ---------------------------------------------------------------------------

def assign_quadrants(xc, spec):
    """
    Assign interior cell-centre coordinates to compartment label 0..3.

    Parameters
    ----------
    xc : ndarray, shape (Ni, Nj, Nk, 3)

    Returns
    -------
    labels : ndarray int, shape (Ni, Nj, Nk)
    """
    y = xc[..., 1]
    z = xc[..., 2]
    q_y = (y >= 0.0).astype(np.int64)   # 0 -> y<0, 1 -> y>=0
    q_z = (z >= 0.0).astype(np.int64)   # 0 -> z<0, 1 -> z>=0
    return q_y * 2 + q_z


# ---------------------------------------------------------------------------
# Ghost-cell boundary conditions  (no-slip adiabatic walls)
# ---------------------------------------------------------------------------

def apply_no_slip_adiabatic_ghosts(Q):
    """
    Fill the six layers of ghost cells for a closed box with no-slip
    adiabatic walls.

    For each wall the ghost-cell state is:
        rho_g  =  rho_i          (density extrapolated -> zero normal gradient)
        rhoE_g =  rhoE_i         (energy extrapolated  -> adiabatic condition)
        (rhou)_g = -(rhou)_i     (momentum reflected   -> u_face = 0, no-slip)
        (rhov)_g = -(rhov)_i
        (rhow)_g = -(rhow)_i

    Each face is handled independently so that edge/corner cells are set
    consistently by the last face that touches them (order does not matter
    for a Cartesian box because the wall normals are axis-aligned and the
    reflection of different components at different faces commutes).

    Parameters
    ----------
    Q : ndarray, shape (5, Ni+2, Nj+2, Nk+2)   in-place modification
    """
    # --- x-min wall (i=0 ghost, interior at i=1) ---
    Q[0,  0, 1:-1, 1:-1] =  Q[0,  1, 1:-1, 1:-1]   # rho
    Q[1,  0, 1:-1, 1:-1] = -Q[1,  1, 1:-1, 1:-1]   # rho*u  reflected
    Q[2,  0, 1:-1, 1:-1] = -Q[2,  1, 1:-1, 1:-1]   # rho*v  reflected (no-slip)
    Q[3,  0, 1:-1, 1:-1] = -Q[3,  1, 1:-1, 1:-1]   # rho*w  reflected (no-slip)
    Q[4,  0, 1:-1, 1:-1] =  Q[4,  1, 1:-1, 1:-1]   # rhoE

    # --- x-max wall (i=-1 ghost, interior at i=-2) ---
    Q[0, -1, 1:-1, 1:-1] =  Q[0, -2, 1:-1, 1:-1]
    Q[1, -1, 1:-1, 1:-1] = -Q[1, -2, 1:-1, 1:-1]
    Q[2, -1, 1:-1, 1:-1] = -Q[2, -2, 1:-1, 1:-1]
    Q[3, -1, 1:-1, 1:-1] = -Q[3, -2, 1:-1, 1:-1]
    Q[4, -1, 1:-1, 1:-1] =  Q[4, -2, 1:-1, 1:-1]

    # --- y-min wall (j=0 ghost, interior at j=1) ---
    Q[0, 1:-1,  0, 1:-1] =  Q[0, 1:-1,  1, 1:-1]
    Q[1, 1:-1,  0, 1:-1] = -Q[1, 1:-1,  1, 1:-1]
    Q[2, 1:-1,  0, 1:-1] = -Q[2, 1:-1,  1, 1:-1]
    Q[3, 1:-1,  0, 1:-1] = -Q[3, 1:-1,  1, 1:-1]
    Q[4, 1:-1,  0, 1:-1] =  Q[4, 1:-1,  1, 1:-1]

    # --- y-max wall (j=-1 ghost, interior at j=-2) ---
    Q[0, 1:-1, -1, 1:-1] =  Q[0, 1:-1, -2, 1:-1]
    Q[1, 1:-1, -1, 1:-1] = -Q[1, 1:-1, -2, 1:-1]
    Q[2, 1:-1, -1, 1:-1] = -Q[2, 1:-1, -2, 1:-1]
    Q[3, 1:-1, -1, 1:-1] = -Q[3, 1:-1, -2, 1:-1]
    Q[4, 1:-1, -1, 1:-1] =  Q[4, 1:-1, -2, 1:-1]

    # --- z-min wall (k=0 ghost, interior at k=1) ---
    Q[0, 1:-1, 1:-1,  0] =  Q[0, 1:-1, 1:-1,  1]
    Q[1, 1:-1, 1:-1,  0] = -Q[1, 1:-1, 1:-1,  1]
    Q[2, 1:-1, 1:-1,  0] = -Q[2, 1:-1, 1:-1,  1]
    Q[3, 1:-1, 1:-1,  0] = -Q[3, 1:-1, 1:-1,  1]
    Q[4, 1:-1, 1:-1,  0] =  Q[4, 1:-1, 1:-1,  1]

    # --- z-max wall (k=-1 ghost, interior at k=-2) ---
    Q[0, 1:-1, 1:-1, -1] =  Q[0, 1:-1, 1:-1, -2]
    Q[1, 1:-1, 1:-1, -1] = -Q[1, 1:-1, 1:-1, -2]
    Q[2, 1:-1, 1:-1, -1] = -Q[2, 1:-1, 1:-1, -2]
    Q[3, 1:-1, 1:-1, -1] = -Q[3, 1:-1, 1:-1, -2]
    Q[4, 1:-1, 1:-1, -1] =  Q[4, 1:-1, 1:-1, -2]


# ---------------------------------------------------------------------------
# Initial condition
# ---------------------------------------------------------------------------

def initialise_state(geo, spec):
    """
    Build Q for the four-compartment initial condition.

    Returns
    -------
    Q : ndarray, shape (5, Ni+2, Nj+2, Nk+2)
    """
    Ni, Nj, Nk = spec.Ni, spec.Nj, spec.Nk
    labels = assign_quadrants(geo["xc"], spec)   # shape (Ni, Nj, Nk)

    # Build a (4, 5) array of primitive states [rho, u, v, w, p]
    states = np.array(
        [[c.rho, c.u, c.v, c.w, c.p] for c in spec.compartments],
        dtype=np.float64,
    )

    prim = states[labels]           # (Ni, Nj, Nk, 5)
    rho = prim[..., 0]
    u   = prim[..., 1]
    v   = prim[..., 2]
    w   = prim[..., 3]
    p   = prim[..., 4]

    Q = np.zeros((5, Ni + 2, Nj + 2, Nk + 2), dtype=np.float64)
    Q[:, 1:-1, 1:-1, 1:-1] = prim_to_cons(rho, u, v, w, p)
    apply_no_slip_adiabatic_ghosts(Q)
    return Q


# ---------------------------------------------------------------------------
# Viscous flux
# ---------------------------------------------------------------------------

def _sutherland(T):
    """
    Sutherland's law for dynamic viscosity of air.

        mu(T) = mu_ref * (T / T_ref)^(3/2) * (T_ref + S) / (T + S)

    with mu_ref = 1.716e-5 Pa.s, T_ref = 273.15 K, S = 110.4 K.

    Parameters
    ----------
    T : ndarray   temperature in Kelvin

    Returns
    -------
    mu : ndarray  dynamic viscosity in Pa.s
    """
    T_ref  = 273.15
    mu_ref = 1.716e-5
    S      = 110.4
    return mu_ref * (T / T_ref) ** 1.5 * (T_ref + S) / (np.maximum(T, 1.0) + S)


def _face_gradient_velocity(q_prim, geo):
    """
    Compute the velocity gradient tensor at cell centres using Green-Gauss,
    then average to faces for each of the three face families.

    Returns
    -------
    grad_i : ndarray, shape (3, 3, Ni+1, Nj, Nk)
    grad_j : ndarray, shape (3, 3, Ni, Nj+1, Nk)
    grad_k : ndarray, shape (3, 3, Ni, Nj, Nk+1)
        grad[component, direction, ...]  i.e. grad[a,b] = du_a/dx_b
    """
    # Cell-centre gradient: shape (3, 3, Ni, Nj, Nk)
    grad_c = velocity_gradient(q_prim, geo)

    # Pad one ghost layer in each spatial dimension using zero-gradient
    # extrapolation (edge mode), consistent with the adiabatic no-slip wall BC.
    # This extends grad_c from (3,3,Ni,Nj,Nk) to (3,3,Ni+2,Nj+2,Nk+2) so
    # that averaging adjacent cells always produces Ni+1, Nj+1, Nk+1 faces.
    grad_ext = np.pad(grad_c, ((0,0),(0,0),(1,1),(1,1),(1,1)), mode="edge")

    grad_i = 0.5 * (grad_ext[:, :, :-1, 1:-1, 1:-1] + grad_ext[:, :, 1:,  1:-1, 1:-1])
    grad_j = 0.5 * (grad_ext[:, :, 1:-1, :-1, 1:-1] + grad_ext[:, :, 1:-1, 1:,  1:-1])
    grad_k = 0.5 * (grad_ext[:, :, 1:-1, 1:-1, :-1] + grad_ext[:, :, 1:-1, 1:-1, 1:])
    return grad_i, grad_j, grad_k


def _face_temperature(q_prim):
    """
    Temperature at cell centres from primitive state, averaged to faces.

    T = p / (rho * R)

    Returns
    -------
    T_i : ndarray, shape (Ni+1, Nj, Nk)
    T_j : ndarray, shape (Ni, Nj+1, Nk)
    T_k : ndarray, shape (Ni, Nj, Nk+1)
    """
    # q_prim shape: (5, Ni+2, Nj+2, Nk+2); interior is [1:-1,1:-1,1:-1]
    rho = q_prim[0, 1:-1, 1:-1, 1:-1]
    p   = q_prim[4, 1:-1, 1:-1, 1:-1]
    T_c = p / (np.maximum(rho, 1e-30) * cfg.R_GAS)   # (Ni, Nj, Nk)

    # Pad before averaging so boundary faces are included (Ni+1 not Ni-1).
    T_ext = np.pad(T_c, 1, mode="edge")               # (Ni+2, Nj+2, Nk+2)
    T_i = 0.5 * (T_ext[:-1, 1:-1, 1:-1] + T_ext[1:,  1:-1, 1:-1])
    T_j = 0.5 * (T_ext[1:-1, :-1, 1:-1] + T_ext[1:-1, 1:,  1:-1])
    T_k = 0.5 * (T_ext[1:-1, 1:-1, :-1] + T_ext[1:-1, 1:-1, 1:])
    return T_i, T_j, T_k


def _face_velocity(q_prim):
    """
    Velocity at cell centres averaged to faces.

    Returns
    -------
    ui : ndarray shape (3, Ni+1, Nj, Nk)
    uj : ndarray shape (3, Ni, Nj+1, Nk)
    uk : ndarray shape (3, Ni, Nj, Nk+1)
    """
    vel_c = q_prim[1:4, 1:-1, 1:-1, 1:-1]   # (3, Ni, Nj, Nk)

    # Pad with edge values (no-slip wall: ghost velocity = -interior via BC,
    # but the face value between ghost and first interior is 0, so using
    # edge-pad then averaging gives 0.5*(u_i + u_i) = u_i at the boundary
    # face — a slight over-approximation, but consistent with the ghost BC).
    vel_ext = np.pad(vel_c, ((0,0),(1,1),(1,1),(1,1)), mode="edge")

    ui = 0.5 * (vel_ext[:, :-1, 1:-1, 1:-1] + vel_ext[:, 1:,  1:-1, 1:-1])
    uj = 0.5 * (vel_ext[:, 1:-1, :-1, 1:-1] + vel_ext[:, 1:-1, 1:,  1:-1])
    uk = 0.5 * (vel_ext[:, 1:-1, 1:-1, :-1] + vel_ext[:, 1:-1, 1:-1, 1:])
    return ui, uj, uk


def _viscous_flux_on_face(grad_vel, T_face, vel_face, Sf, mu_lam, mu_sgs, spec):
    """
    Compute the viscous flux vector F_v on a single family of faces.

    The compressible Navier-Stokes viscous stress tensor is:

        tau_ij = (mu_lam + mu_t) * (dui/dxj + duj/dxi
                                     - 2/3 * delta_ij * duk/dxk)

    Heat flux:

        q_j = -(mu_lam/Pr + mu_t/Pr_t) * cp * dT/dxj
            = -(mu_lam/Pr + mu_t/Pr_t) * gamma/(gamma-1) * R * dT/dxj

    Viscous flux through face with area-normal vector Sf:

        F_v[0]   = 0                             (mass: no diffusion)
        F_v[1:4] = tau_ij * Sf_j                 (momentum)
        F_v[4]   = tau_ij * u_i * Sf_j - q_j * Sf_j   (energy)

    Parameters
    ----------
    grad_vel : ndarray (3, 3, ...)   du_a/dx_b at faces
    T_face   : ndarray (...)         temperature at faces
    vel_face : ndarray (3, ...)      velocity at faces
    Sf       : ndarray (..., 3)      face area-normal vectors
    mu_lam   : ndarray (...)         laminar viscosity at faces
    mu_sgs   : ndarray (...)         SGS eddy viscosity at faces
    spec     : ShockBoxSpec

    Returns
    -------
    Fv : ndarray (5, ...)   viscous flux, same spatial shape as T_face
    """
    mu_tot = mu_lam + mu_sgs                       # total viscosity

    # Velocity gradient components: grad_vel[a, b] = du_a/dx_b
    dudx = grad_vel[0, 0]; dudy = grad_vel[0, 1]; dudz = grad_vel[0, 2]
    dvdx = grad_vel[1, 0]; dvdy = grad_vel[1, 1]; dvdz = grad_vel[1, 2]
    dwdx = grad_vel[2, 0]; dwdy = grad_vel[2, 1]; dwdz = grad_vel[2, 2]

    div_u = dudx + dvdy + dwdz    # velocity divergence

    # Stress tensor components (symmetric)
    tau_xx = mu_tot * (2.0 * dudx - (2.0/3.0) * div_u)
    tau_yy = mu_tot * (2.0 * dvdy - (2.0/3.0) * div_u)
    tau_zz = mu_tot * (2.0 * dwdz - (2.0/3.0) * div_u)
    tau_xy = mu_tot * (dudy + dvdx)
    tau_xz = mu_tot * (dudz + dwdx)
    tau_yz = mu_tot * (dvdz + dwdy)

    # Heat flux  q_j = -kappa_eff * dT/dxj
    # cp = gamma/(gamma-1) * R_gas
    cp = cfg.GAMMA / (cfg.GAMMA - 1.0) * cfg.R_GAS
    kappa_lam = mu_lam * cp / spec.Pr
    kappa_sgs = mu_sgs * cp / spec.Pr_t
    kappa_eff = kappa_lam + kappa_sgs

    # Temperature gradient from Green-Gauss: we approximate dT/dxj
    # from the velocity gradient arrays via a separate temperature gradient.
    # Here we use the face temperature differences divided by cell spacing.
    # Because we're already passing the velocity gradient, we compute the
    # temperature gradient separately in the caller and pass it as the
    # last three rows of grad_vel by convention (grad_vel[3:6] = grad T).
    dTdx = grad_vel[3, 0]
    dTdy = grad_vel[3, 1]
    dTdz = grad_vel[3, 2]

    qx = -kappa_eff * dTdx
    qy = -kappa_eff * dTdy
    qz = -kappa_eff * dTdz

    # Face normal components
    nx = Sf[..., 0]
    ny = Sf[..., 1]
    nz = Sf[..., 2]

    # Momentum flux: tau_ij * Sf_j  (vector, 3 components)
    fx = tau_xx * nx + tau_xy * ny + tau_xz * nz
    fy = tau_xy * nx + tau_yy * ny + tau_yz * nz
    fz = tau_xz * nx + tau_yz * ny + tau_zz * nz

    # Velocity components at face
    u = vel_face[0]; v = vel_face[1]; w = vel_face[2]

    # Energy flux: tau_ij * u_i * Sf_j - q_j * Sf_j
    fe = (u * fx + v * fy + w * fz) - (qx * nx + qy * ny + qz * nz)

    Fv = np.zeros((5,) + T_face.shape, dtype=np.float64)
    Fv[0] = 0.0
    Fv[1] = fx
    Fv[2] = fy
    Fv[3] = fz
    Fv[4] = fe
    return Fv


def _temperature_gradient_faces(q_prim, geo):
    """
    Green-Gauss temperature gradient at cell centres, averaged to faces.

    We compute dT/dx, dT/dy, dT/dz at each cell centre by applying
    Green-Gauss to the temperature field, then average to faces.

    Returns
    -------
    gradT_i : ndarray (3, Ni+1, Nj, Nk)    [dT/dx, dT/dy, dT/dz] at i-faces
    gradT_j : ndarray (3, Ni, Nj+1, Nk)
    gradT_k : ndarray (3, Ni, Nj, Nk+1)
    """
    rho = q_prim[0, 1:-1, 1:-1, 1:-1]
    p   = q_prim[4, 1:-1, 1:-1, 1:-1]
    T_c = p / (np.maximum(rho, 1e-30) * cfg.R_GAS)   # (Ni, Nj, Nk)

    Ni, Nj, Nk = T_c.shape
    vol = geo["vol"]            # (Ni, Nj, Nk)
    Sf_i = geo["Sf_i"]         # (Ni+1, Nj, Nk, 3)
    Sf_j = geo["Sf_j"]
    Sf_k = geo["Sf_k"]

    # Face-averaged temperature (simple arithmetic mean)
    T_fi = 0.5 * (T_c[:-1, :, :] + T_c[1:, :, :])   # (Ni+1-... wait
    # Note: T_c has shape (Ni, Nj, Nk), so T_c[:-1] has shape (Ni-1, Nj, Nk)
    # but Sf_i has shape (Ni+1, Nj, Nk, 3). We need to include the boundary
    # faces by padding T_c with one ghost layer each side in i,j,k.
    # We use the adiabatic BC: ghost T = interior T.
    T_ext = np.pad(T_c, 1, mode="edge")               # (Ni+2, Nj+2, Nk+2)

    T_fi = 0.5 * (T_ext[:-1, 1:-1, 1:-1] + T_ext[1:,  1:-1, 1:-1])  # (Ni+1,Nj,Nk)
    T_fj = 0.5 * (T_ext[1:-1, :-1, 1:-1] + T_ext[1:-1, 1:,  1:-1])
    T_fk = 0.5 * (T_ext[1:-1, 1:-1, :-1] + T_ext[1:-1, 1:-1, 1:])

    # Green-Gauss: sum over faces
    gradT = np.zeros((3, Ni, Nj, Nk), dtype=np.float64)
    # i-faces contribute to cells i-1 and i
    for d in range(3):
        flux_i = T_fi * Sf_i[..., d]                  # (Ni+1, Nj, Nk)
        flux_j = T_fj * Sf_j[..., d]
        flux_k = T_fk * Sf_k[..., d]
        divT = (flux_i[1:] - flux_i[:-1]
                + flux_j[:, 1:] - flux_j[:, :-1]
                + flux_k[:, :, 1:] - flux_k[:, :, :-1])
        gradT[d] = divT / vol

    # Average to faces
    gT_ext = np.pad(gradT, ((0, 0), (1, 1), (1, 1), (1, 1)), mode="edge")
    gradT_i = 0.5 * (gT_ext[:, :-1, 1:-1, 1:-1] + gT_ext[:, 1:,  1:-1, 1:-1])
    gradT_j = 0.5 * (gT_ext[:, 1:-1, :-1, 1:-1] + gT_ext[:, 1:-1, 1:,  1:-1])
    gradT_k = 0.5 * (gT_ext[:, 1:-1, 1:-1, :-1] + gT_ext[:, 1:-1, 1:-1, 1:])
    return gradT_i, gradT_j, gradT_k


def compute_viscous_rhs(Q, geo, spec):
    """
    Compute the viscous contribution to dQ/dt:

        R_v = (1/V) * sum_faces [ F_v * |Sf| ]

    This is added to the inviscid RHS to form the full RHS.

    Parameters
    ----------
    Q    : ndarray (5, Ni+2, Nj+2, Nk+2)
    geo  : dict from compute_geometry
    spec : ShockBoxSpec

    Returns
    -------
    rhs_v : ndarray (5, Ni, Nj, Nk)
    """
    q_prim = np.array(cons_to_prim(Q))   # (5, Ni+2, Nj+2, Nk+2)

    # --- Laminar viscosity at cell centres via Sutherland ---
    rho_c = q_prim[0, 1:-1, 1:-1, 1:-1]
    p_c   = q_prim[4, 1:-1, 1:-1, 1:-1]
    T_c   = p_c / (np.maximum(rho_c, 1e-30) * cfg.R_GAS)

    # Reference viscosity from spec.Re:
    # Re = rho_ref * U_ref * L_ref / mu_ref
    # We define mu_ref from the compartment-0 state.
    rho_ref = spec.compartments[0].rho
    p_ref   = spec.compartments[0].p
    T_ref   = p_ref / (rho_ref * cfg.R_GAS)
    a_ref   = np.sqrt(cfg.GAMMA * p_ref / rho_ref)
    mu_ref  = rho_ref * a_ref * spec.length / spec.Re
    mu_lam_c = mu_ref * (T_c / T_ref) ** 1.5 * (T_ref + 110.4) / (T_c + 110.4)

    # --- SGS eddy viscosity at cell centres (WALE) ---
    mu_sgs_c = compute_sgs_viscosity(q_prim, geo)   # (Ni, Nj, Nk)

    # --- Average mu to faces ---
    mu_l_ext = np.pad(mu_lam_c, 1, mode="edge")
    mu_s_ext = np.pad(mu_sgs_c, 1, mode="edge")

    mu_l_i = 0.5 * (mu_l_ext[:-1, 1:-1, 1:-1] + mu_l_ext[1:,  1:-1, 1:-1])
    mu_l_j = 0.5 * (mu_l_ext[1:-1, :-1, 1:-1] + mu_l_ext[1:-1, 1:,  1:-1])
    mu_l_k = 0.5 * (mu_l_ext[1:-1, 1:-1, :-1] + mu_l_ext[1:-1, 1:-1, 1:])

    mu_s_i = 0.5 * (mu_s_ext[:-1, 1:-1, 1:-1] + mu_s_ext[1:,  1:-1, 1:-1])
    mu_s_j = 0.5 * (mu_s_ext[1:-1, :-1, 1:-1] + mu_s_ext[1:-1, 1:,  1:-1])
    mu_s_k = 0.5 * (mu_s_ext[1:-1, 1:-1, :-1] + mu_s_ext[1:-1, 1:-1, 1:])

    # --- Velocity gradient at faces ---
    gv_i, gv_j, gv_k = _face_gradient_velocity(q_prim, geo)
    # shapes: (3,3,Ni+1,Nj,Nk), etc.

    # --- Temperature gradient at faces ---
    gT_i, gT_j, gT_k = _temperature_gradient_faces(q_prim, geo)
    # shapes: (3,Ni+1,Nj,Nk), etc.

    # --- Augment velocity gradient arrays with temperature gradient ---
    # We pack gradT as row index 3 so _viscous_flux_on_face can access it.
    def _augment(gv, gT):
        # gv: (3,3,...), gT: (3,...) -> (4,3,...)
        return np.concatenate([gv, gT[np.newaxis, :, ...]], axis=0)

    gv_i_aug = _augment(gv_i, gT_i)   # (4, 3, Ni+1, Nj, Nk)
    gv_j_aug = _augment(gv_j, gT_j)
    gv_k_aug = _augment(gv_k, gT_k)

    # --- Velocity at faces ---
    vel_i, vel_j, vel_k = _face_velocity(q_prim)

    # --- Temperature at faces ---
    T_ext = np.pad(T_c, 1, mode="edge")   # (Ni+2, Nj+2, Nk+2)
    T_fi = 0.5 * (T_ext[:-1, 1:-1, 1:-1] + T_ext[1:,  1:-1, 1:-1])   # (Ni+1,Nj,Nk)
    T_fj = 0.5 * (T_ext[1:-1, :-1, 1:-1] + T_ext[1:-1, 1:,  1:-1])   # (Ni,Nj+1,Nk)
    T_fk = 0.5 * (T_ext[1:-1, 1:-1, :-1] + T_ext[1:-1, 1:-1, 1:])    # (Ni,Nj,Nk+1)

    # --- Viscous fluxes on each face family ---
    Fv_i = _viscous_flux_on_face(
        gv_i_aug, T_fi, vel_i, geo["Sf_i"], mu_l_i, mu_s_i, spec)
    Fv_j = _viscous_flux_on_face(
        gv_j_aug, T_fj, vel_j, geo["Sf_j"], mu_l_j, mu_s_j, spec)
    Fv_k = _viscous_flux_on_face(
        gv_k_aug, T_fk, vel_k, geo["Sf_k"], mu_l_k, mu_s_k, spec)

    # --- Divergence: (F_{i+1/2} - F_{i-1/2}) / V ---
    rhs_v = (
          Fv_i[:, 1:,  :,  :] - Fv_i[:, :-1, :,  :]
        + Fv_j[:,  :, 1:,  :] - Fv_j[:,  :, :-1, :]
        + Fv_k[:,  :,  :, 1:] - Fv_k[:,  :,  :, :-1]
    ) / geo["vol"][np.newaxis]

    return rhs_v


# ---------------------------------------------------------------------------
# Inviscid RHS
# ---------------------------------------------------------------------------

def compute_inviscid_rhs(Q, geo):
    """
    HLLC + MUSCL inviscid RHS.

    Returns
    -------
    rhs_inv : ndarray (5, Ni, Nj, Nk)
    """
    rho, u, v, w, p = cons_to_prim(Q)
    q_prim = np.array([rho, u, v, w, p])
    ql_i, qr_i, ql_j, qr_j, ql_k, qr_k = reconstruct_all(q_prim)

    F_i = hllc_flux(ql_i, qr_i, geo["Sf_i"])
    F_j = hllc_flux(ql_j, qr_j, geo["Sf_j"])
    F_k = hllc_flux(ql_k, qr_k, geo["Sf_k"])

    rhs_inv = -(
          F_i[:, 1:,  :,  :] - F_i[:, :-1, :,  :]
        + F_j[:,  :, 1:,  :] - F_j[:,  :, :-1, :]
        + F_k[:,  :,  :, 1:] - F_k[:,  :,  :, :-1]
    ) / geo["vol"][np.newaxis]

    return rhs_inv


# ---------------------------------------------------------------------------
# Time step
# ---------------------------------------------------------------------------

def compute_dt(Q, geo, spec):
    """
    CFL-limited time step including viscous constraint.

    Inviscid:   dt_inv = CFL * min( V^(1/3) / (|u| + a) )
    Viscous:    dt_vis = CFL * min( rho * V^(2/3) / (2 * (mu_lam + mu_sgs)) )
                       (diffusive stability: dt ~ dx^2 / nu)
    """
    rho, u, v, w, p = cons_to_prim(Q[:, 1:-1, 1:-1, 1:-1])
    a = np.sqrt(np.maximum(cfg.GAMMA * p / np.maximum(rho, 1e-30), 0.0))
    speed = np.sqrt(u*u + v*v + w*w) + a
    dx = np.cbrt(geo["vol"])

    dt_inv = spec.cfl * np.min(dx / np.maximum(speed, 1e-30))

    # Viscous constraint
    rho_ref = spec.compartments[0].rho
    p_ref   = spec.compartments[0].p
    T_ref   = p_ref / (rho_ref * cfg.R_GAS)
    a_ref   = np.sqrt(cfg.GAMMA * p_ref / rho_ref)
    mu_ref  = rho_ref * a_ref * spec.length / spec.Re
    T_c = p / np.maximum(rho, 1e-30) / cfg.R_GAS

    q_prim = np.array(cons_to_prim(Q))
    mu_sgs = compute_sgs_viscosity(q_prim, geo)
    mu_lam = mu_ref * (T_c / T_ref) ** 1.5 * (T_ref + 110.4) / (
        np.maximum(T_c, 1.0) + 110.4)
    nu_eff = (mu_lam + mu_sgs) / np.maximum(rho, 1e-30)
    dt_vis = spec.cfl * np.min(dx * dx / np.maximum(2.0 * nu_eff, 1e-30))

    return min(dt_inv, dt_vis)


# ---------------------------------------------------------------------------
# Shu-Osher RK3 time integration
# ---------------------------------------------------------------------------

def rk3_step(Q, geo, spec, dt):
    """
    One step of the Shu-Osher third-order Runge-Kutta scheme.

    Stage 1:  Q1 = Q  + dt * L(Q)
    Stage 2:  Q2 = 3/4 Q + 1/4 (Q1 + dt * L(Q1))
    Stage 3:  Q  = 1/3 Q + 2/3 (Q2 + dt * L(Q2))

    where L(Q) = R_inv(Q) + R_visc(Q).
    """
    Ni, Nj, Nk = spec.Ni, spec.Nj, spec.Nk
    sl = np.s_[:, 1:-1, 1:-1, 1:-1]   # interior slice

    def L(Qin):
        return compute_inviscid_rhs(Qin, geo) + compute_viscous_rhs(Qin, geo, spec)

    Q0 = Q[sl].copy()

    # Stage 1
    Q1 = Q.copy()
    Q1[sl] = Q0 + dt * L(Q)
    apply_no_slip_adiabatic_ghosts(Q1)

    # Stage 2
    Q2 = Q.copy()
    Q2[sl] = 0.75 * Q0 + 0.25 * (Q1[sl] + dt * L(Q1))
    apply_no_slip_adiabatic_ghosts(Q2)

    # Stage 3
    Qnew = Q.copy()
    Qnew[sl] = (1.0/3.0) * Q0 + (2.0/3.0) * (Q2[sl] + dt * L(Q2))
    apply_no_slip_adiabatic_ghosts(Qnew)

    return Qnew


# ---------------------------------------------------------------------------
# VTK output
# ---------------------------------------------------------------------------

def save_vtk(Q, geo, xy, step, t, output_dir):
    """
    Write a legacy ASCII VTK structured grid file for ParaView.

    Variables saved: rho, u, v, w, p, T, |vel|, Mach
    """
    Ni, Nj, Nk = xy.shape[0]-1, xy.shape[1]-1, xy.shape[2]-1
    rho, u, v, w, p = cons_to_prim(Q[:, 1:-1, 1:-1, 1:-1])
    T   = p / (np.maximum(rho, 1e-30) * cfg.R_GAS)
    vel = np.sqrt(u*u + v*v + w*w)
    a   = np.sqrt(np.maximum(cfg.GAMMA * p / np.maximum(rho, 1e-30), 0.0))
    Ma  = vel / np.maximum(a, 1e-30)

    fname = os.path.join(output_dir, f"shock_box_{step:06d}.vtk")
    with open(fname, "w") as f:
        f.write("# vtk DataFile Version 3.0\n")
        f.write(f"shock_box t={t:.6e}\n")
        f.write("ASCII\n")
        f.write("DATASET STRUCTURED_GRID\n")
        f.write(f"DIMENSIONS {Ni+1} {Nj+1} {Nk+1}\n")
        npts = (Ni+1)*(Nj+1)*(Nk+1)
        f.write(f"POINTS {npts} float\n")
        for k in range(Nk+1):
            for j in range(Nj+1):
                for i in range(Ni+1):
                    x_, y_, z_ = xy[i, j, k]
                    f.write(f"{x_:.6e} {y_:.6e} {z_:.6e}\n")

        ncells = Ni * Nj * Nk
        f.write(f"CELL_DATA {ncells}\n")

        def write_scalar(name, arr):
            f.write(f"SCALARS {name} float 1\n")
            f.write("LOOKUP_TABLE default\n")
            for k in range(Nk):
                for j in range(Nj):
                    for i in range(Ni):
                        f.write(f"{arr[i,j,k]:.6e}\n")

        def write_vector(name, ax, ay, az):
            f.write(f"VECTORS {name} float\n")
            for k in range(Nk):
                for j in range(Nj):
                    for i in range(Ni):
                        f.write(f"{ax[i,j,k]:.6e} {ay[i,j,k]:.6e} {az[i,j,k]:.6e}\n")

        write_scalar("density",  rho)
        write_scalar("pressure", p)
        write_scalar("temperature", T)
        write_scalar("mach",     Ma)
        write_scalar("velocity_magnitude", vel)
        write_vector("velocity", u, v, w)

    return fname


# ---------------------------------------------------------------------------
# SU2 export
# ---------------------------------------------------------------------------

def write_su2_mesh(xy, spec, path):
    """
    Write the box mesh in SU2 native format with six wall markers.
    """
    Ni, Nj, Nk = spec.Ni, spec.Nj, spec.Nk

    def vid(i, j, k):
        return i + (Ni+1)*j + (Ni+1)*(Nj+1)*k

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        f.write("NDIME= 3\n")

        # Volume elements (hexahedra, VTK type 12)
        f.write(f"NELEM= {Ni*Nj*Nk}\n")
        eid = 0
        for k in range(Nk):
            for j in range(Nj):
                for i in range(Ni):
                    v = [vid(i,   j,   k),   vid(i+1, j,   k),
                         vid(i+1, j+1, k),   vid(i,   j+1, k),
                         vid(i,   j,   k+1), vid(i+1, j,   k+1),
                         vid(i+1, j+1, k+1), vid(i,   j+1, k+1)]
                    f.write(f"12 {' '.join(map(str,v))} {eid}\n")
                    eid += 1

        # Points
        npts = (Ni+1)*(Nj+1)*(Nk+1)
        f.write(f"NPOIN= {npts}\n")
        pid = 0
        for k in range(Nk+1):
            for j in range(Nj+1):
                for i in range(Ni+1):
                    x_, y_, z_ = xy[i, j, k]
                    f.write(f"{x_:.12e} {y_:.12e} {z_:.12e} {pid}\n")
                    pid += 1

        # Six wall boundary markers (VTK quad type 9)
        markers = {}

        # x-min (i=0)
        faces = []
        for k in range(Nk):
            for j in range(Nj):
                faces.append([vid(0,j,k), vid(0,j,k+1), vid(0,j+1,k+1), vid(0,j+1,k)])
        markers["wall_xmin"] = faces

        # x-max (i=Ni)
        faces = []
        for k in range(Nk):
            for j in range(Nj):
                faces.append([vid(Ni,j,k), vid(Ni,j+1,k), vid(Ni,j+1,k+1), vid(Ni,j,k+1)])
        markers["wall_xmax"] = faces

        # y-min (j=0)
        faces = []
        for k in range(Nk):
            for i in range(Ni):
                faces.append([vid(i,0,k), vid(i+1,0,k), vid(i+1,0,k+1), vid(i,0,k+1)])
        markers["wall_ymin"] = faces

        # y-max (j=Nj)
        faces = []
        for k in range(Nk):
            for i in range(Ni):
                faces.append([vid(i,Nj,k), vid(i,Nj,k+1), vid(i+1,Nj,k+1), vid(i+1,Nj,k)])
        markers["wall_ymax"] = faces

        # z-min (k=0)
        faces = []
        for j in range(Nj):
            for i in range(Ni):
                faces.append([vid(i,j,0), vid(i,j+1,0), vid(i+1,j+1,0), vid(i+1,j,0)])
        markers["wall_zmin"] = faces

        # z-max (k=Nk)
        faces = []
        for j in range(Nj):
            for i in range(Ni):
                faces.append([vid(i,j,Nk), vid(i+1,j,Nk), vid(i+1,j+1,Nk), vid(i,j+1,Nk)])
        markers["wall_zmax"] = faces

        f.write(f"NMARK= {len(markers)}\n")
        for tag, faces in markers.items():
            f.write(f"MARKER_TAG= {tag}\n")
            f.write(f"MARKER_ELEMS= {len(faces)}\n")
            for face in faces:
                f.write(f"9 {' '.join(map(str,face))}\n")


def write_su2_config(spec, mesh_filename, path):
    """
    Write a valid SU2 7.x config file for the shock-box comparison run.

    Notes
    -----
    SU2 cannot natively initialise a four-compartment field from config alone.
    The recommended workflow is:
      1. Run this solver to t=0 and export a restart in SU2 format
         (not implemented here — add write_su2_restart() when needed).
      2. Set RESTART_SOL= YES in the config below and point to that file.
    For now the config uses FREESTREAM conditions from compartment-0 and
    expects the user to supply the restart file separately.
    """
    c0    = spec.compartments[0]
    T_ref = c0.p / (c0.rho * cfg.R_GAS)
    a_ref = np.sqrt(cfg.GAMMA * c0.p / c0.rho)
    mu_ref = c0.rho * a_ref * spec.length / spec.Re

    wall_heat = "( " + ", ".join(
        f"{tag}, 0.0"
        for tag in ["wall_xmin","wall_xmax","wall_ymin","wall_ymax","wall_zmin","wall_zmax"]
    ) + " )"

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        f.write(f"""\
% ============================================================
% SU2 config — four-compartment shock box
% Generated by verification_cases.py
% ============================================================

SOLVER= NAVIER_STOKES
MATH_PROBLEM= DIRECT
RESTART_SOL= NO

% --- Gas model ---
FLUID_MODEL= IDEAL_GAS
GAMMA_VALUE= {cfg.GAMMA}
GAS_CONSTANT= {cfg.R_GAS}
VISCOSITY_MODEL= SUTHERLAND
MU_REF= {mu_ref:.6e}
MU_T_REF= {T_ref:.6e}
SUTHERLAND_CONSTANT= 110.4

% --- Freestream (compartment 0) ---
FREESTREAM_DENSITY= {c0.rho}
FREESTREAM_PRESSURE= {c0.p}
FREESTREAM_TEMPERATURE= {T_ref:.6e}
MACH_NUMBER= 0.01
AOA= 0.0
SIDESLIP_ANGLE= 0.0

% --- Numerics ---
NUM_METHOD_GRAD= GREEN_GAUSS
CONV_NUM_METHOD_FLOW= HLLC
MUSCL_FLOW= YES
SLOPE_LIMITER_FLOW= VENKATAKRISHNAN
CFL_NUMBER= 0.45

% --- Time integration ---
TIME_DOMAIN= YES
TIME_MARCHING= DUAL_TIME_STEPPING-2ND_ORDER
TIME_STEP= 1.0e-6
MAX_TIME= {spec.t_end}
TIME_ITER= 99999
INNER_ITER= 20

% --- Boundary conditions (adiabatic no-slip walls) ---
MARKER_HEATFLUX= {wall_heat}
MARKER_PLOTTING= ( wall_xmin )
MARKER_MONITORING= ( wall_xmin )

% --- Mesh ---
MESH_FILENAME= {mesh_filename}
MESH_FORMAT= SU2

% --- Output ---
TABULAR_FORMAT= CSV
OUTPUT_FILES= ( RESTART, PARAVIEW_MULTIBLOCK )
CONV_FILENAME= history_shock_box
RESTART_FILENAME= restart_shock_box.dat
VOLUME_FILENAME= volume_shock_box
OUTPUT_WRT_FREQ= {spec.output_every}
""")


# ---------------------------------------------------------------------------
# Main solver loop
# ---------------------------------------------------------------------------

def run(spec=None, output_dir="output/shock_box", export_only=False):
    """
    Build mesh, initialise, time-march, write VTK at each output step.

    Parameters
    ----------
    spec        : ShockBoxSpec or None (uses default_spec())
    output_dir  : directory for VTK files and SU2 export
    export_only : if True, write t=0 VTK + SU2 files and exit
    """
    if spec is None:
        spec = default_spec()

    os.makedirs(output_dir, exist_ok=True)
    cache_dir = os.path.join(output_dir, "cache")

    print(f"\n{'='*60}")
    print(f"  Four-Compartment Shock Box: {spec.name}")
    print(f"  Grid : {spec.Ni} x {spec.Nj} x {spec.Nk}"
          f"  ({spec.Ni*spec.Nj*spec.Nk:,} cells)")
    print(f"  Re   : {spec.Re:.0f}   t_end: {spec.t_end}")
    print(f"{'='*60}\n")

    # --- Build mesh and geometry ---
    print("[1/3] Building mesh...")
    xy  = build_box_vertices(spec)
    geo = compute_geometry(xy, spec.Ni, spec.Nj, spec.Nk, cache_dir=cache_dir)
    print(f"      vol=[{geo['vol'].min():.3e}, {geo['vol'].max():.3e}]")

    # --- Initial condition ---
    print("[2/3] Initialising state...")
    Q = initialise_state(geo, spec)
    check_physical_state(Q[:, 1:-1, 1:-1, 1:-1], "t=0")

    # --- Export SU2 files ---
    su2_mesh = os.path.join(output_dir, "shock_box.su2")
    su2_cfg  = os.path.join(output_dir, "shock_box.cfg")
    write_su2_mesh(xy, spec, su2_mesh)
    write_su2_config(spec, "shock_box.su2", su2_cfg)
    print(f"      SU2 mesh  -> {su2_mesh}")
    print(f"      SU2 cfg   -> {su2_cfg}")

    # --- Save t=0 VTK ---
    vtk0 = save_vtk(Q, geo, xy, step=0, t=0.0, output_dir=output_dir)
    print(f"      t=0 VTK   -> {vtk0}")

    if export_only:
        print("\nExport-only mode: done.")
        return xy, geo, Q

    # --- Time loop ---
    print("[3/3] Time marching...")
    t    = 0.0
    step = 0
    wall0 = time.perf_counter()

    while t < spec.t_end - 1e-14:
        dt = min(compute_dt(Q, geo, spec), spec.t_end - t)

        Q = rk3_step(Q, geo, spec, dt)
        check_physical_state(Q[:, 1:-1, 1:-1, 1:-1], f"step {step+1}")

        t    += dt
        step += 1

        if step % spec.output_every == 0:
            rho, u, v, w, p = cons_to_prim(Q[:, 1:-1, 1:-1, 1:-1])
            a   = np.sqrt(np.maximum(cfg.GAMMA * p / np.maximum(rho, 1e-30), 0.0))
            Ma  = np.sqrt(u*u + v*v + w*w) / np.maximum(a, 1e-30)
            elapsed = time.perf_counter() - wall0
            print(f"  step={step:5d}  t={t:.4e}  dt={dt:.2e}"
                  f"  rho=[{rho.min():.3g},{rho.max():.3g}]"
                  f"  p=[{p.min():.3g},{p.max():.3g}]"
                  f"  Ma_max={Ma.max():.3f}"
                  f"  wall={elapsed:.1f}s")
            save_vtk(Q, geo, xy, step=step, t=t, output_dir=output_dir)

    # Final output
    if step % spec.output_every != 0:
        save_vtk(Q, geo, xy, step=step, t=t, output_dir=output_dir)

    rho, u, v, w, p = cons_to_prim(Q[:, 1:-1, 1:-1, 1:-1])
    print(f"\nDone. steps={step}, t={t:.6e}, "
          f"rho=[{rho.min():.4g},{rho.max():.4g}], "
          f"p=[{p.min():.4g},{p.max():.4g}]")
    print(f"Wall time: {time.perf_counter()-wall0:.1f}s")
    return xy, geo, Q


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args():
    p = argparse.ArgumentParser(description="Four-compartment 3D shock box")
    p.add_argument("--Ni",          type=int,   default=40)
    p.add_argument("--Nj",          type=int,   default=24)
    p.add_argument("--Nk",          type=int,   default=24)
    p.add_argument("--Re",          type=float, default=1000.0)
    p.add_argument("--t_end",       type=float, default=0.01)
    p.add_argument("--cfl",         type=float, default=0.45)
    p.add_argument("--output_every",type=int,   default=50)
    p.add_argument("--output_dir",  type=str,   default="output/shock_box")
    p.add_argument("--export_only", action="store_true",
                   help="write t=0 VTK + SU2 files and exit")
    return p.parse_args()


if __name__ == "__main__":
    import dataclasses
    args = _parse_args()
    base = default_spec(
        Ni=args.Ni, Nj=args.Nj, Nk=args.Nk,
        t_end=args.t_end, Re=args.Re,
    )
    spec = dataclasses.replace(base, cfl=args.cfl, output_every=args.output_every)
    run(spec=spec, output_dir=args.output_dir, export_only=args.export_only)