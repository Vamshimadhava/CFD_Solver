"""
verification_cases.py
---------------------
Scaffolding for 3D shock verification cases.

This file is intentionally mostly stubs.  The goal is to give us a clean
place to build the testcase together without mixing verification-only logic
into the wing/WMLES driver.

Coordinate convention for the planned cases:
    x : tube/box length direction
    y : first transverse direction
    z : second transverse direction

Four compartments are assigned by transverse quadrant, not as a 1D sequence:
    c1 -> lower-left  quadrant  (q_y=0, q_z=0)
    c2 -> upper-left  quadrant  (q_y=0, q_z=1)
    c3 -> lower-right quadrant  (q_y=1, q_z=0)
    c4 -> upper-right quadrant  (q_y=1, q_z=1)

For the cuboidal box, the transverse face is rectangular.
For the cylindrical tube, the transverse face is circular; quadrant assignment
should be based on the signs of the transverse coordinates relative to the
circle centre.
"""

from dataclasses import dataclass

import numpy as np
import config as cfg


from state import prim_to_cons


@dataclass(frozen=True)
class CompartmentState:
    """Primitive state for one initially stationary shock compartment."""

    rho: float
    p: float
    T: float | None = None
    u: float = 0.0
    v: float = 0.0
    w: float = 0.0


@dataclass(frozen=True)
class ShockCaseSpec:
    """Shared inputs for box/tube shock verification cases."""

    name: str
    Ni: int
    Nj: int
    Nk: int
    length: float
    transverse_a: float
    transverse_b: float
    compartments: tuple[CompartmentState, CompartmentState, CompartmentState, CompartmentState]
    geometry_kind: str


def default_four_compartment_states():
    """
    Return placeholder states for c1..c4.

    TODO:
        You choose rho/p/T values that make sense for the verification target.
        Keep velocities at zero for the initial condition.
    """
    # raise NotImplementedError("choose the four initial compartment states")
    return (
        CompartmentState(rho=1.0, p=5.0),
        CompartmentState(rho=0.5, p=0.5),
        CompartmentState(rho=0.8, p=0.8),
        CompartmentState(rho=0.6, p=0.6)
    )


def build_cuboid_vertices(spec):
    """
    Build a Cartesian structured-grid vertex array for the shock box.

    Returns
    -------
    xy : ndarray, shape (Ni+1, Nj+1, Nk+1, 3)

    TODO:
        1. Make uniformly spaced x, y, z vertex arrays.
        2. Use np.meshgrid(..., indexing='ij').
        3. Stack into the solver's vertex layout.
    """
    # raise NotImplementedError("build the cuboidal box mesh")
    x = np.linspace(0, spec.length, spec.Ni + 1)

    y0 = -0.5 * spec.transverse_a
    y1 = 0.5 * spec.transverse_a
    y = np.linspace(y0, y1, spec.Nj + 1)

    z0 = -0.5 * spec.transverse_b
    z1 = 0.5 * spec.transverse_b
    z = np.linspace(z0, z1, spec.Nk + 1)

    X, Y, Z = np.meshgrid(x, y, z, indexing='ij')
    xy = np.stack((X, Y, Z), axis=-1)
    return xy

# def build_cylindrical_vertices(spec):
#     """
#     Build a structured-grid vertex array for a cylindrical shock tube.

#     Returns
#     -------
#     xy : ndarray, shape (Ni+1, Nj+1, Nk+1, 3)

#     TODO:
#         Decide the indexing convention first:
#             Option A: i=x, j=radius, k=theta
#             Option B: i=theta, j=radius, k=x

#         The existing geometry code can consume any structured hexahedral grid,
#         but the boundary-condition helper we write next must use the same
#         convention.
#     """
#     # raise NotImplementedError("build the cylindrical tube mesh")



def assign_four_quadrants(xc, spec):
    """
    Assign each cell centre to compartment index 0..3.

    Parameters
    ----------
    xc : ndarray, shape (Ni, Nj, Nk, 3)
        Cell-centre coordinates from geometry.compute_geometry(...).

    Returns
    -------
    labels : ndarray, shape (Ni, Nj, Nk), dtype int

    TODO:
        For the cuboid, split by y and z midlines.
        For the cylinder, split by signs of y-y0 and z-z0.

        Mapping:
            q_y=0, q_z=0 -> c1 -> label 0
            q_y=0, q_z=1 -> c2 -> label 1
            q_y=1, q_z=0 -> c3 -> label 2
            q_y=1, q_z=1 -> c4 -> label 3
    """
    # raise NotImplementedError("write the quadrant assignment")
    y = xc[..., 1] # y-coordinates of cell centers
    z = xc[..., 2] # z-coordinates of cell centers

    if spec.geometry_kind != 'cuboid':
        raise NotImplementedError("quadrant assignment for non-cuboid geometries not implemented")


    # Determine quadrant indices
    q_y = y >= 0
    q_z = z >= 0 

    # Assign compartment labels
    labels = q_y.astype(np.int64) * 2 + q_z.astype(np.int64)

    return labels


def initialise_four_compartment_state(geo, spec):
    """
    Create Q for the four-compartment initial condition.

    Returns
    -------
    Q : ndarray, shape (5, Ni+2, Nj+2, Nk+2)

    TODO:
        1. Allocate primitive arrays on interior cells only.
        2. Call assign_four_quadrants(geo['xc'], spec).
        3. Fill rho/u/v/w/p from spec.compartments.
        4. Convert interior primitives with prim_to_cons(...).
        5. Insert into Q[:, 1:-1, 1:-1, 1:-1].
        6. Fill ghost cells using fill_no_slip_adiabatic_ghosts(...).
    """
    Ni, Nj, Nk = spec.Ni, spec.Nj, spec.Nk
    if geo["xc"].shape[:3] != (Ni, Nj, Nk):
        raise ValueError(
            f"geo['xc'] shape {geo['xc'].shape[:3]} does not match "
            f"spec shape {(Ni, Nj, Nk)}"
        )

    labels = assign_four_quadrants(geo['xc'], spec)
    if labels.shape != (Ni, Nj, Nk):
        raise ValueError(f"labels shape {labels.shape} does not match {(Ni, Nj, Nk)}")

    states = np.array(
        [
            [c.rho, c.u, c.v, c.w, c.p]
            for c in spec.compartments
        ],
        dtype=np.float64,
    )
    if states.shape != (4, 5):
        raise ValueError("spec.compartments must contain exactly four states")

    prim = states[labels]
    rho = prim[..., 0]
    u = prim[..., 1]
    v = prim[..., 2]
    w = prim[..., 3]
    p = prim[..., 4]

    Q = np.zeros((5, Ni + 2, Nj + 2, Nk + 2), dtype=np.float64)
    Q[:, 1:-1, 1:-1, 1:-1] = prim_to_cons(rho, u, v, w, p)
    return Q


def fill_no_slip_adiabatic_ghosts(Q, geo, spec):
    """
    Fill all six outer boundaries for closed shock-box/tube verification.

    TODO:
        Implement a simple solid-wall ghost state:
            rho_g = rho_i
            p_g   = p_i
            velocity normal component reflected
            velocity tangential components either copied or negated depending
            on whether we want slip or strict no-slip ghosting.

        Since the user requested no-slip walls, start with strict no-slip:
            u_g = -u_i, v_g = -v_i, w_g = -w_i

        Later, if viscous wall fluxes need a face-normal formulation, replace
        this with normal/tangential decomposition using geo['Sf_*'].
    """
    raise NotImplementedError("write closed no-slip wall ghost cells")


def write_su2_mesh_stub(xy, spec, path):
    """
    Export the same verification mesh to SU2 format.

    TODO:
        Reuse the hexahedral element ordering from su2_setup/export_su2_mesh.py.
        Add MARKER_TAGs for all wall patches so SU2 gets the same no-slip walls.
    """
    raise NotImplementedError("export verification mesh to SU2")


def write_su2_config_stub(spec, mesh_path, cfg_path):
    """
    Write an SU2 config for matching the verification testcase.

    TODO:
        Include:
            SOLVER= NAVIER_STOKES or EULER depending on comparison target
            TIME_DOMAIN= YES
            MATH_PROBLEM= DIRECT
            KIND_TURB_MODEL= WALE if running LES in SU2
            MARKER_HEATFLUX or MARKER_ISOTHERMAL no-slip wall settings
            matching gamma, gas constant, CFL/time-step/output cadence

        The initial 4-compartment field will likely need an SU2 restart file
        or a custom initialization hook, not just a static config line.
    """
    raise NotImplementedError("write matching SU2 config")
