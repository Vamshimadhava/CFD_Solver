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
import os

import numpy as np

import config as cfg
from state import cons_to_prim, prim_to_cons


@dataclass(frozen=True)
class CompartmentState:
    """Primitive state for one initially stationary shock compartment."""

    rho: float
    p: float | None = None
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
        CompartmentState(rho=1.20, p=101325.0),
        CompartmentState(rho=0.80, p=60000.0),
        CompartmentState(rho=1.00, p=85000.0),
        CompartmentState(rho=0.60, p=45000.0),
    )


def _state_pressure(compartment):
    if compartment.p is not None:
        return compartment.p
    if compartment.T is None:
        raise ValueError("each compartment needs either p or T")
    return compartment.rho * cfg.R_GAS * compartment.T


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
    if spec.geometry_kind != "cuboid":
        raise ValueError(f"build_cuboid_vertices got {spec.geometry_kind!r}")

    x = np.linspace(0.0, spec.length, spec.Ni + 1)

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
            [c.rho, c.u, c.v, c.w, _state_pressure(c)]
            for c in spec.compartments
        ],
        dtype=np.float64,
    )
    if states.shape != (4, 5):
        raise ValueError("spec.compartments must contain exactly four states")
    if np.any(states[:, 0] <= 0.0) or np.any(states[:, 4] <= 0.0):
        raise ValueError("compartment density and pressure must be positive")

    prim = states[labels]
    rho = prim[..., 0]
    u = prim[..., 1]
    v = prim[..., 2]
    w = prim[..., 3]
    p = prim[..., 4]

    Q = np.zeros((5, Ni + 2, Nj + 2, Nk + 2), dtype=np.float64)
    Q[:, 1:-1, 1:-1, 1:-1] = prim_to_cons(rho, u, v, w, p)
    fill_no_slip_adiabatic_ghosts(Q, geo, spec)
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
    Ni, Nj, Nk = spec.Ni, spec.Nj, spec.Nk
    expected_shape = (5, Ni + 2, Nj + 2, Nk + 2)
    if Q.shape != expected_shape:
        raise ValueError(f"Q shape {Q.shape} does not match {expected_shape}")

    rho, u, v, w, p = cons_to_prim(Q[:, 1:-1, 1:-1, 1:-1])

    rho_g = np.pad(rho, 1, mode="edge")
    p_g = np.pad(p, 1, mode="edge")
    u_g = np.pad(u, 1, mode="edge")
    v_g = np.pad(v, 1, mode="edge")
    w_g = np.pad(w, 1, mode="edge")

    ghost = np.ones((Ni + 2, Nj + 2, Nk + 2), dtype=bool)
    ghost[1:-1, 1:-1, 1:-1] = False
    u_g[ghost] *= -1.0
    v_g[ghost] *= -1.0
    w_g[ghost] *= -1.0

    Q[:, :, :, :] = prim_to_cons(rho_g, u_g, v_g, w_g, p_g)


def default_cuboid_shock_box_spec():
    """Return a small default cuboidal shock-box spec for smoke tests."""
    return ShockCaseSpec(
        name="four_compartment_shock_box",
        Ni=40,
        Nj=24,
        Nk=24,
        length=1.0,
        transverse_a=0.4,
        transverse_b=0.4,
        compartments=default_four_compartment_states(),
        geometry_kind="cuboid",
    )


def build_cuboid_shock_box_case(spec=None, cache_dir=None):
    """
    Build the cuboidal four-compartment shock-box initial condition.

    Returns
    -------
    xy, geo, Q
        Mesh vertices, geometry metrics, and conserved state including ghosts.
    """
    if spec is None:
        spec = default_cuboid_shock_box_spec()

    from geometry import compute_geometry

    xy = build_cuboid_vertices(spec)
    geo = compute_geometry(xy, spec.Ni, spec.Nj, spec.Nk, cache_dir=cache_dir)
    Q = initialise_four_compartment_state(geo, spec)
    return xy, geo, Q


def write_cuboid_shock_box_outputs(output_dir="output/shock_box", spec=None):
    """
    Write t=0 ParaView and SU2 setup files for the cuboidal shock box.

    The SU2 config is not yet a complete matching run because SU2 still needs
    the same four-compartment initial state supplied as a restart/solution file.
    """
    if spec is None:
        spec = default_cuboid_shock_box_spec()

    from cfd_io import save_vtk

    os.makedirs(output_dir, exist_ok=True)
    xy, geo, Q = build_cuboid_shock_box_case(
        spec=spec,
        cache_dir=os.path.join(output_dir, "cache"),
    )
    save_vtk(Q, geo, xy, step=0, t=0.0, output_dir=output_dir)

    mesh_path = os.path.join(output_dir, "shock_box.su2")
    cfg_path = os.path.join(output_dir, "shock_box.cfg")
    write_su2_mesh_stub(xy, spec, mesh_path)
    write_su2_config_stub(spec, "shock_box.su2", cfg_path)
    return xy, geo, Q



def write_su2_mesh_stub(xy, spec, path):
    """
    Export the same verification mesh to SU2 format.

    TODO:
        Reuse the hexahedral element ordering from su2_setup/export_su2_mesh.py.
        Add MARKER_TAGs for all wall patches so SU2 gets the same no-slip walls.
    """
    if spec.geometry_kind != "cuboid":
        raise NotImplementedError("SU2 export is currently implemented for cuboids only")
    if xy.shape != (spec.Ni + 1, spec.Nj + 1, spec.Nk + 1, 3):
        raise ValueError(f"xy shape {xy.shape} does not match spec dimensions")

    Ni, Nj, Nk = spec.Ni, spec.Nj, spec.Nk

    def vertex_id(i, j, k):
        return i + (Ni + 1) * j + (Ni + 1) * (Nj + 1) * k

    def quad_faces_i(i):
        faces = []
        for k in range(Nk):
            for j in range(Nj):
                if i == 0:
                    faces.append([
                        vertex_id(i, j, k),
                        vertex_id(i, j, k + 1),
                        vertex_id(i, j + 1, k + 1),
                        vertex_id(i, j + 1, k),
                    ])
                else:
                    faces.append([
                        vertex_id(i, j, k),
                        vertex_id(i, j + 1, k),
                        vertex_id(i, j + 1, k + 1),
                        vertex_id(i, j, k + 1),
                    ])
        return faces

    def quad_faces_j(j):
        faces = []
        for k in range(Nk):
            for i in range(Ni):
                if j == 0:
                    faces.append([
                        vertex_id(i, j, k),
                        vertex_id(i + 1, j, k),
                        vertex_id(i + 1, j, k + 1),
                        vertex_id(i, j, k + 1),
                    ])
                else:
                    faces.append([
                        vertex_id(i, j, k),
                        vertex_id(i, j, k + 1),
                        vertex_id(i + 1, j, k + 1),
                        vertex_id(i + 1, j, k),
                    ])
        return faces

    def quad_faces_k(k):
        faces = []
        for j in range(Nj):
            for i in range(Ni):
                if k == 0:
                    faces.append([
                        vertex_id(i, j, k),
                        vertex_id(i, j + 1, k),
                        vertex_id(i + 1, j + 1, k),
                        vertex_id(i + 1, j, k),
                    ])
                else:
                    faces.append([
                        vertex_id(i, j, k),
                        vertex_id(i + 1, j, k),
                        vertex_id(i + 1, j + 1, k),
                        vertex_id(i, j + 1, k),
                    ])
        return faces

    markers = {
        "wall_xmin": quad_faces_i(0),
        "wall_xmax": quad_faces_i(Ni),
        "wall_ymin": quad_faces_j(0),
        "wall_ymax": quad_faces_j(Nj),
        "wall_zmin": quad_faces_k(0),
        "wall_zmax": quad_faces_k(Nk),
    }

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("NDIME= 3\n")
        f.write(f"NELEM= {Ni * Nj * Nk}\n")
        elem_id = 0
        for k in range(Nk):
            for j in range(Nj):
                for i in range(Ni):
                    v0 = vertex_id(i, j, k)
                    v1 = vertex_id(i + 1, j, k)
                    v2 = vertex_id(i + 1, j + 1, k)
                    v3 = vertex_id(i, j + 1, k)
                    v4 = vertex_id(i, j, k + 1)
                    v5 = vertex_id(i + 1, j, k + 1)
                    v6 = vertex_id(i + 1, j + 1, k + 1)
                    v7 = vertex_id(i, j + 1, k + 1)
                    f.write(f"12 {v0} {v1} {v2} {v3} {v4} {v5} {v6} {v7} {elem_id}\n")
                    elem_id += 1

        points = np.array(
            [xy[i, j, k] for k in range(Nk + 1)
             for j in range(Nj + 1)
             for i in range(Ni + 1)],
            dtype=np.float64,
        )
        f.write(f"NPOIN= {points.shape[0]}\n")
        for point_id, (x, y, z) in enumerate(points):
            f.write(f"{x:.12e} {y:.12e} {z:.12e} {point_id}\n")

        f.write(f"NMARK= {len(markers)}\n")
        for name, faces in markers.items():
            f.write(f"MARKER_TAG= {name}\n")
            f.write(f"MARKER_ELEMS= {len(faces)}\n")
            for face in faces:
                f.write(f"9 {face[0]} {face[1]} {face[2]} {face[3]}\n")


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
    reference_p = _state_pressure(spec.compartments[0])
    reference_T = reference_p / (spec.compartments[0].rho * cfg.R_GAS)
    wall_markers = "( wall_xmin, 0.0, wall_xmax, 0.0, wall_ymin, 0.0, wall_ymax, 0.0, wall_zmin, 0.0, wall_zmax, 0.0 )"
    text = f"""% Cuboidal four-compartment shock-box verification case.
% NOTE: This config defines the mesh, numerics, and no-slip adiabatic walls.
% The four-compartment initial condition still needs to be supplied to SU2
% through a restart/solution initialization path for a true one-to-one match.

SOLVER= NAVIER_STOKES
MATH_PROBLEM= DIRECT
KIND_TURB_MODEL= WALE

UNSTEADY_SIMULATION= YES
UNSTEADY_TIME_MARCHING= TIME_STEPPING
TIME_STEP= 1e-6
TIME_ITER= 100
INNER_ITER= 1

GAMMA_VALUE= {cfg.GAMMA}
GAS_CONSTANT= {cfg.R_GAS}

MACH_NUMBER= 0.0
AOA= 0.0
SIDESLIP_ANGLE= 0.0
FREESTREAM_DENSITY= {spec.compartments[0].rho}
FREESTREAM_PRESSURE= {reference_p}
FREESTREAM_TEMPERATURE= {reference_T:.12e}

CONV_NUM_METHOD_FLOW= HLLC
MUSCL_FLOW= YES
SLOPE_LIMITER_FLOW= VENKATAKRISHNAN
CFL_NUMBER= 0.5
CFL_ADAPT= NO

MARKER_HEATFLUX= {wall_markers}

MESH_FILENAME= {mesh_path}
MESH_FORMAT= SU2
TABULAR_FORMAT= CSV
OUTPUT_FILES= ( RESTART, PARAVIEW )
CONV_FILENAME= history_shock_box
RESTART_FILENAME= restart_shock_box.dat
VOLUME_FILENAME= volume_shock_box
OUTPUT_WRT_FREQ= 10
"""
    os.makedirs(os.path.dirname(cfg_path) or ".", exist_ok=True)
    with open(cfg_path, "w", encoding="utf-8") as f:
        f.write(text)


if __name__ == "__main__":
    write_cuboid_shock_box_outputs()
