"""
benchmarks.py
-------------
Benchmark cases for the HLLC/MUSCL core, WALE SGS model, and 3D mesh metrics.

The 1D cases are fast inviscid shock/contact checks. The advanced cases add
manufactured 3D fields and configured wing/wake O-grid validation before
attempting the full WMLES wing calculation.

Usage:
    python benchmarks.py sod
    python benchmarks.py lax
    python benchmarks.py shu_osher
    python benchmarks.py blast
    python benchmarks.py contact
    python benchmarks.py gradient_affine_3d
    python benchmarks.py wale_analytic_3d
    python benchmarks.py taylor_green_3d
    python benchmarks.py wing_geometry_real_3d
    python benchmarks.py wing_freestream_gcl_3d
    python benchmarks.py advanced
    python benchmarks.py real_geometry
    python benchmarks.py all
"""

import argparse
import os

import numpy as np

import config as cfg
from airfoils.mesh import build_mesh
from flux import hllc_flux
from geometry import compute_geometry
from reconstruction import reconstruct_all
from sgs import compute_sgs_viscosity, velocity_gradient, wale_viscosity
from state import check_physical_state, cons_to_prim, prim_to_cons


CASES = {
    "sod": {
        "kind": "riemann",
        "left": (1.0, 0.0, 0.0, 0.0, 1.0),
        "right": (0.125, 0.0, 0.0, 0.0, 0.1),
        "x0": 0.5,
        "t_end": 0.2,
        "nx": 400,
        "exact": True,
    },
    "lax": {
        "kind": "riemann",
        "left": (0.445, 0.698, 0.0, 0.0, 3.528),
        "right": (0.5, 0.0, 0.0, 0.0, 0.571),
        "x0": 0.5,
        "t_end": 0.16,
        "nx": 400,
        "exact": True,
    },
    "contact": {
        "kind": "riemann",
        "left": (1.0, 0.0, 0.0, 0.0, 1.0),
        "right": (0.125, 0.0, 0.0, 0.0, 1.0),
        "x0": 0.5,
        "t_end": 0.15,
        "nx": 400,
        "exact": True,
    },
    "blast": {
        "kind": "riemann",
        "left": (1.0, 0.0, 0.0, 0.0, 1000.0),
        "right": (1.0, 0.0, 0.0, 0.0, 0.01),
        "x0": 0.5,
        "t_end": 0.012,
        "nx": 800,
        "exact": False,
    },
    "shu_osher": {
        "kind": "shu_osher",
        "x_min": -5.0,
        "x_max": 5.0,
        "x0": -4.0,
        "left": (3.857143, 2.629369, 0.0, 0.0, 10.333333),
        "right_base": (1.0, 0.0, 0.0, 0.0, 1.0),
        "density_amp": 0.2,
        "density_freq": 5.0,
        "t_end": 1.8,
        "nx": 800,
        "exact": False,
    },
}


ADVANCED_CASES = {
    "gradient_affine_3d": "Green-Gauss gradients on a 3D Cartesian hex mesh",
    "wale_analytic_3d": "WALE viscosity against manufactured analytic gradients",
    "taylor_green_3d": "3D Taylor-Green vortex initial diagnostics",
    "wing_geometry_real_3d": "Configured wing/wake O-grid geometry metrics",
    "wing_freestream_gcl_3d": "Uniform freestream residual on real wing/wake mesh",
}


REAL_GEOMETRY_CASES = {
    "wing_geometry_real_3d",
    "wing_freestream_gcl_3d",
}


def _set_ghosts_1d(Q):
    """Zero-gradient x ghosts; copy the single transverse interior cells."""
    Q[:, 0, :, :] = Q[:, 1, :, :]
    Q[:, -1, :, :] = Q[:, -2, :, :]
    Q[:, :, 0, :] = Q[:, :, 1, :]
    Q[:, :, -1, :] = Q[:, :, -2, :]
    Q[:, :, :, 0] = Q[:, :, :, 1]
    Q[:, :, :, -1] = Q[:, :, :, -2]


def _make_i_faces(nx):
    Sf_i = np.zeros((nx + 1, 1, 1, 3), dtype=np.float64)
    Sf_i[..., 0] = 1.0
    return Sf_i


def _domain(case):
    nx = case["nx"]
    x_min = case.get("x_min", 0.0)
    x_max = case.get("x_max", 1.0)
    dx = (x_max - x_min) / nx
    x = x_min + (np.arange(nx) + 0.5) * dx
    return x, dx


def _init_case(case):
    x, dx = _domain(case)
    nx = case["nx"]

    if case["kind"] == "riemann":
        left = np.array(case["left"], dtype=np.float64)
        right = np.array(case["right"], dtype=np.float64)
        prim = np.where((x < case["x0"])[np.newaxis, :],
                        left[:, np.newaxis], right[:, np.newaxis])
    elif case["kind"] == "shu_osher":
        left = np.array(case["left"], dtype=np.float64)
        rb = np.array(case["right_base"], dtype=np.float64)
        right = np.vstack([
            1.0 + case["density_amp"] * np.sin(case["density_freq"] * x),
            np.full_like(x, rb[1]),
            np.full_like(x, rb[2]),
            np.full_like(x, rb[3]),
            np.full_like(x, rb[4]),
        ])
        prim = np.where((x < case["x0"])[np.newaxis, :],
                        left[:, np.newaxis], right)
    else:
        raise ValueError(f"unknown benchmark kind {case['kind']!r}")

    Q = np.zeros((5, nx + 2, 3, 3), dtype=np.float64)
    Q[:, 1:-1, 1, 1] = prim_to_cons(prim[0], prim[1], prim[2], prim[3], prim[4])
    _set_ghosts_1d(Q)
    return x, dx, Q


def _rhs_euler_1d(Q, Sf_i, dx):
    _set_ghosts_1d(Q)
    rho, u, v, w, p = cons_to_prim(Q)
    Q_prim = np.array([rho, u, v, w, p])
    QL_i, QR_i, _, _, _, _ = reconstruct_all(Q_prim)
    F_i = hllc_flux(QL_i, QR_i, Sf_i)
    return -(F_i[:, 1:, :, :] - F_i[:, :-1, :, :]) / dx


def _compute_dt_1d(Q, dx, cfl):
    rho, u, _, _, p = cons_to_prim(Q[:, 1:-1, 1, 1])
    a = np.sqrt(cfg.GAMMA * p / rho)
    return cfl * dx / np.max(np.abs(u) + a)


def _primitive_exact_riemann(x, t, case):
    """Exact ideal-gas Riemann solution sampled at cell centers."""
    left = case["left"]
    right = case["right"]
    x0 = case["x0"]
    if t <= 0.0:
        prim = np.where((x < x0)[np.newaxis, :],
                        np.array(left)[:, np.newaxis],
                        np.array(right)[:, np.newaxis])
        return prim[0], prim[1], prim[4]

    g = cfg.GAMMA
    rho_l, u_l, _, _, p_l = left
    rho_r, u_r, _, _, p_r = right
    a_l = np.sqrt(g * p_l / rho_l)
    a_r = np.sqrt(g * p_r / rho_r)

    def f_side(p, rho_k, p_k, a_k):
        if p > p_k:
            A = 2.0 / ((g + 1.0) * rho_k)
            B = (g - 1.0) * p_k / (g + 1.0)
            f = (p - p_k) * np.sqrt(A / (p + B))
            df = np.sqrt(A / (p + B)) * (1.0 - 0.5 * (p - p_k) / (p + B))
        else:
            pr = p / p_k
            f = 2.0 * a_k / (g - 1.0) * (pr**((g - 1.0)/(2.0*g)) - 1.0)
            df = (1.0 / (rho_k * a_k)) * pr**(-(g + 1.0)/(2.0*g))
        return f, df

    p = max(1e-12, 0.5 * (p_l + p_r)
            - 0.125 * (u_r - u_l) * (rho_l + rho_r) * (a_l + a_r))
    for _ in range(30):
        f_l, df_l = f_side(p, rho_l, p_l, a_l)
        f_r, df_r = f_side(p, rho_r, p_r, a_r)
        p_new = p - (f_l + f_r + u_r - u_l) / (df_l + df_r)
        p = max(1e-12, p_new)
    f_l, _ = f_side(p, rho_l, p_l, a_l)
    f_r, _ = f_side(p, rho_r, p_r, a_r)
    u_star = 0.5 * (u_l + u_r + f_r - f_l)
    p_star = p

    xi = (x - x0) / t
    rho   = np.where(x < x0, rho_l, rho_r)
    u     = np.where(x < x0, u_l,   u_r)
    p_arr = np.where(x < x0, p_l,   p_r)

    left_of_contact = xi <= u_star

    if p_star > p_l:
        s_l = u_l - a_l * np.sqrt((g + 1.0) * p_star / (2.0*g*p_l)
                                  + (g - 1.0)/(2.0*g))
        rho_star_l = rho_l * ((p_star / p_l + (g - 1.0)/(g + 1.0))
                              / ((g - 1.0)/(g + 1.0) * p_star / p_l + 1.0))
        mask_l = left_of_contact & (xi > s_l)
    else:
        a_star_l = a_l * (p_star / p_l)**((g - 1.0)/(2.0*g))
        sh_l = u_l - a_l
        st_l = u_star - a_star_l
        fan = left_of_contact & (xi > sh_l) & (xi <= st_l)
        rho[fan] = rho_l * (
            2.0/(g + 1.0) + (g - 1.0)/((g + 1.0)*a_l) * (u_l - xi[fan])
        )**(2.0/(g - 1.0))
        u[fan] = 2.0/(g + 1.0) * (a_l + 0.5*(g - 1.0)*u_l + xi[fan])
        p_arr[fan] = p_l * (
            2.0/(g + 1.0) + (g - 1.0)/((g + 1.0)*a_l) * (u_l - xi[fan])
        )**(2.0*g/(g - 1.0))
        mask_l = left_of_contact & (xi > st_l)
        rho_star_l = rho_l * (p_star / p_l)**(1.0/g)
    rho[mask_l] = rho_star_l
    u[mask_l] = u_star
    p_arr[mask_l] = p_star

    if p_star > p_r:
        s_r = u_r + a_r * np.sqrt((g + 1.0) * p_star / (2.0*g*p_r)
                                  + (g - 1.0)/(2.0*g))
        rho_star_r = rho_r * ((p_star / p_r + (g - 1.0)/(g + 1.0))
                              / ((g - 1.0)/(g + 1.0) * p_star / p_r + 1.0))
        mask_r = (~left_of_contact) & (xi < s_r)
    else:
        a_star_r = a_r * (p_star / p_r)**((g - 1.0)/(2.0*g))
        sh_r = u_r + a_r
        st_r = u_star + a_star_r
        fan = (~left_of_contact) & (xi >= st_r) & (xi < sh_r)
        rho[fan] = rho_r * (
            2.0/(g + 1.0) - (g - 1.0)/((g + 1.0)*a_r) * (u_r - xi[fan])
        )**(2.0/(g - 1.0))
        u[fan] = 2.0/(g + 1.0) * (-a_r + 0.5*(g - 1.0)*u_r + xi[fan])
        p_arr[fan] = p_r * (
            2.0/(g + 1.0) - (g - 1.0)/((g + 1.0)*a_r) * (u_r - xi[fan])
        )**(2.0*g/(g - 1.0))
        mask_r = (~left_of_contact) & (xi < st_r)
        rho_star_r = rho_r * (p_star / p_r)**(1.0/g)
    rho[mask_r] = rho_star_r
    u[mask_r] = u_star
    p_arr[mask_r] = p_star
    return rho, u, p_arr


def _conserved_totals(Q, dx):
    return np.sum(Q[:, 1:-1, 1, 1], axis=1) * dx


def run_case(name, output_dir="output/benchmarks", cfl=0.45):
    if name not in CASES:
        raise ValueError(f"unknown benchmark {name!r}; choose from {sorted(CASES)}")

    case = CASES[name]
    nx = case["nx"]
    x, dx, Q = _init_case(case)
    Sf_i = _make_i_faces(nx)
    x_init_Q = Q.copy()   # snapshot of initial conserved state for conservation metric
    totals0 = _conserved_totals(Q, dx)

    t = 0.0
    step = 0
    while t < case["t_end"] - 1e-14:
        check_physical_state(Q[:, 1:-1, 1:2, 1:2], f"{name} step {step}")
        dt = min(_compute_dt_1d(Q, dx, cfl), case["t_end"] - t)

        Qi = Q[:, 1:-1, 1:2, 1:2].copy()
        L1 = _rhs_euler_1d(Q, Sf_i, dx)
        Q1 = Q.copy()
        Q1[:, 1:-1, 1:2, 1:2] = Qi + dt * L1

        L2 = _rhs_euler_1d(Q1, Sf_i, dx)
        Q2 = Q.copy()
        Q2[:, 1:-1, 1:2, 1:2] = 0.75 * Qi + 0.25 * (Q1[:, 1:-1, 1:2, 1:2] + dt * L2)

        L3 = _rhs_euler_1d(Q2, Sf_i, dx)
        Q[:, 1:-1, 1:2, 1:2] = (
            (1.0 / 3.0) * Qi
            + (2.0 / 3.0) * (Q2[:, 1:-1, 1:2, 1:2] + dt * L3)
        )
        _set_ghosts_1d(Q)

        t += dt
        step += 1

    check_physical_state(Q[:, 1:-1, 1:2, 1:2], f"{name} final")
    rho, u, _, _, p = cons_to_prim(Q[:, 1:-1, 1, 1])
    totals = _conserved_totals(Q, dx)
    # Normalise by the domain-integrated scale of the FULL initial field.
    # Using a single global max (rather than per-variable) ensures variables
    # that start at exactly zero (e.g. rho*u in Sod where u=0) don't blow up
    # the denominator.  field_max is always O(rhoE) > 0 for any physical state.
    field_max = np.max(np.abs(x_init_Q[:, 1:-1, 1, 1]))  # global max cell value
    cons_err = np.max(np.abs(totals - totals0)) / np.maximum(field_max * (nx * dx), 1e-30)


    os.makedirs(output_dir, exist_ok=True)
    out = os.path.join(output_dir, f"{name}.npz")
    data = {"x": x, "rho": rho, "u": u, "p": p, "t": t, "step": step,
            "conservation_error": cons_err}

    exact_msg = ""
    if case.get("exact", False):
        rho_e, u_e, p_e = _primitive_exact_riemann(x, t, case)
        rho_l1 = float(np.mean(np.abs(rho - rho_e)))
        u_l1 = float(np.mean(np.abs(u - u_e)))
        p_l1 = float(np.mean(np.abs(p - p_e)))
        data.update({"rho_exact": rho_e, "u_exact": u_e, "p_exact": p_e,
                     "rho_l1": rho_l1, "u_l1": u_l1, "p_l1": p_l1})
        exact_msg = f", L1(rho,u,p)=({rho_l1:.3e}, {u_l1:.3e}, {p_l1:.3e})"

    np.savez(out, **data)

    print(
        f"{name}: ok, steps={step}, t={t:.6f}, "
        f"rho=[{rho.min():.4g}, {rho.max():.4g}], "
        f"p=[{p.min():.4g}, {p.max():.4g}], "
        f"conservation={cons_err:.3e}{exact_msg}, saved={out}"
    )


def _cartesian_vertices(ni, nj, nk, lengths=(1.0, 1.0, 1.0)):
    """Structured Cartesian vertices with shape (ni+1, nj+1, nk+1, 3)."""
    lx, ly, lz = lengths
    x = np.linspace(0.0, lx, ni + 1)
    y = np.linspace(0.0, ly, nj + 1)
    z = np.linspace(0.0, lz, nk + 1)
    xx, yy, zz = np.meshgrid(x, y, z, indexing="ij")
    return np.stack([xx, yy, zz], axis=-1)


def _extended_cartesian_centers(ni, nj, nk, lengths):
    """Cell-center coordinates including one ghost cell in every direction."""
    lx, ly, lz = lengths
    dx, dy, dz = lx / ni, ly / nj, lz / nk
    x = (np.arange(ni + 2) - 0.5) * dx
    y = (np.arange(nj + 2) - 0.5) * dy
    z = (np.arange(nk + 2) - 0.5) * dz
    xx, yy, zz = np.meshgrid(x, y, z, indexing="ij")
    return np.stack([xx, yy, zz], axis=-1)


def _primitive_from_affine_velocity(ni, nj, nk, lengths, grad, offset, rho=1.0, p=1.0):
    xyz = _extended_cartesian_centers(ni, nj, nk, lengths)
    vel = np.einsum("cd,...d->...c", grad, xyz) + np.asarray(offset)
    q_prim = np.empty((5, ni + 2, nj + 2, nk + 2), dtype=np.float64)
    q_prim[0] = rho
    q_prim[1:4] = np.moveaxis(vel, -1, 0)
    q_prim[4] = p
    return q_prim


def _wale_reference_from_gradient(grad, vol, rho):
    """Independent scalar/tensor WALE formula for a constant exact gradient."""
    grad = np.asarray(grad, dtype=np.float64)
    s = 0.5 * (grad + grad.T)
    g2 = grad @ grad
    g2_sym = 0.5 * (g2 + g2.T)
    sd = g2_sym - np.eye(3) * np.trace(g2) / 3.0
    s2 = np.sum(s * s)
    sd2 = np.sum(sd * sd)
    numerator = max(sd2, 0.0)**1.5
    denominator = max(s2, 0.0)**2.5 + max(sd2, 0.0)**1.25
    return rho * (cfg.C_WALE * np.cbrt(vol))**2 * numerator / max(denominator, 1e-30)


def _save_advanced(output_dir, name, **data):
    os.makedirs(output_dir, exist_ok=True)
    out = os.path.join(output_dir, f"{name}.npz")
    np.savez(out, **data)
    return out


def _build_configured_wing_geometry():
    xy, z_all, c_all, nk_wing = build_mesh(
        cfg.DAT_PATH, cfg.NI, cfg.NJ, cfg.NK_WING, cfg.NK_WAKE,
        cfg.C_ROOT, cfg.B, cfg.R_FAR, cfg.WALL_DS,
        cfg.CAP_FRAC, cfg.C_TIP_RATIO, cfg.WAKE_EXTENT,
        cfg.NORMAL_BLEND_FRAC, cfg.WAKE_BLEND_CELLS,
    )
    nk = cfg.NK_WING + cfg.NK_WAKE
    geo = compute_geometry(xy, cfg.NI, cfg.NJ, nk, cache_dir=None)
    return xy, z_all, c_all, nk_wing, nk, geo


def _surface_closure(geo):
    closure = (
        geo["Sf_i"][1:] - geo["Sf_i"][:-1]
        + geo["Sf_j"][:, 1:] - geo["Sf_j"][:, :-1]
        + geo["Sf_k"][:, :, 1:] - geo["Sf_k"][:, :, :-1]
    )
    return np.linalg.norm(closure, axis=-1)


def _uniform_primitive_state(ni, nj, nk):
    shape = (ni + 2, nj + 2, nk + 2)
    rho = np.full(shape, cfg.RHO_INF, dtype=np.float64)
    u = np.full(shape, cfg.U_INF * np.cos(cfg.ALPHA), dtype=np.float64)
    v = np.full(shape, cfg.U_INF * np.sin(cfg.ALPHA), dtype=np.float64)
    w = np.zeros(shape, dtype=np.float64)
    p = np.full(shape, cfg.P_INF, dtype=np.float64)
    return np.array([rho, u, v, w, p])


def run_gradient_affine_3d(output_dir="output/benchmarks"):
    """Manufactured affine velocity field: Green-Gauss should recover grad(u)."""
    name = "gradient_affine_3d"
    ni, nj, nk = 10, 8, 6
    lengths = (1.25, 0.75, 1.5)
    xy = _cartesian_vertices(ni, nj, nk, lengths)
    geo = compute_geometry(xy, ni, nj, nk, cache_dir=None)
    grad_exact = np.array([
        [0.30, -1.20, 0.70],
        [0.45,  0.10, -0.35],
        [-0.20, 0.55, 0.25],
    ])
    q_prim = _primitive_from_affine_velocity(
        ni, nj, nk, lengths, grad_exact, offset=(2.0, -0.5, 0.25)
    )

    grad_num = velocity_gradient(q_prim, geo)
    err = grad_num - grad_exact[:, :, np.newaxis, np.newaxis, np.newaxis]
    max_abs = float(np.max(np.abs(err)))
    rms = float(np.sqrt(np.mean(err * err)))
    tol = 2.0e-12
    ok = max_abs < tol
    out = _save_advanced(
        output_dir, name, max_abs_error=max_abs, rms_error=rms,
        tolerance=tol, grad_exact=grad_exact,
    )
    print(
        f"{name}: {'ok' if ok else 'FAIL'}, max|grad-grad_exact|={max_abs:.3e}, "
        f"rms={rms:.3e}, tol={tol:.1e}, saved={out}"
    )
    if not ok:
        raise AssertionError(f"{name} exceeded tolerance")


def run_wale_analytic_3d(output_dir="output/benchmarks"):
    """WALE model checks for cases with known tensor-invariant answers."""
    name = "wale_analytic_3d"
    ni, nj, nk = 8, 7, 6
    lengths = (1.0, 1.1, 0.9)
    xy = _cartesian_vertices(ni, nj, nk, lengths)
    geo = compute_geometry(xy, ni, nj, nk, cache_dir=None)
    rho = 1.3

    cases = {
        "linear_shear_zero": np.array([
            [0.0, 4.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ]),
        "mixed_strain_rotation": np.array([
            [0.2, -1.1, 0.5],
            [0.7, -0.3, 0.4],
            [-0.2, 0.6, 0.1],
        ]),
    }

    max_rel = 0.0
    max_abs = 0.0
    exact_values = {}
    numeric_means = {}
    for case_name, grad_exact in cases.items():
        q_prim = _primitive_from_affine_velocity(
            ni, nj, nk, lengths, grad_exact, offset=(0.1, -0.2, 0.3),
            rho=rho, p=2.0,
        )
        mu_t = compute_sgs_viscosity(q_prim, geo)
        exact = _wale_reference_from_gradient(grad_exact, geo["vol"], rho)
        abs_err = np.abs(mu_t - exact)
        denom = np.maximum(np.abs(exact), 1e-30)
        rel_err = abs_err / denom
        max_abs = max(max_abs, float(np.max(abs_err)))
        max_rel = max(max_rel, float(np.max(rel_err)))
        exact_values[case_name] = float(np.mean(exact))
        numeric_means[case_name] = float(np.mean(mu_t))
        if np.any(mu_t < -1e-14):
            raise AssertionError(f"{name}: negative mu_t in {case_name}")

    tol_abs = 3.0e-13
    tol_rel = 3.0e-12
    ok = (max_abs < tol_abs) or (max_rel < tol_rel)
    out = _save_advanced(
        output_dir, name, max_abs_error=max_abs, max_rel_error=max_rel,
        abs_tolerance=tol_abs, rel_tolerance=tol_rel,
        exact_values=np.array(list(exact_values.items()), dtype=object),
        numeric_means=np.array(list(numeric_means.items()), dtype=object),
    )
    print(
        f"{name}: {'ok' if ok else 'FAIL'}, max_abs={max_abs:.3e}, "
        f"max_rel={max_rel:.3e}, saved={out}"
    )
    if not ok:
        raise AssertionError(f"{name} exceeded tolerance")


def run_taylor_green_3d(output_dir="output/benchmarks"):
    """Taylor-Green vortex initial-field checks on a periodic 3D box."""
    name = "taylor_green_3d"
    ni = nj = nk = 24
    lengths = (2.0 * np.pi, 2.0 * np.pi, 2.0 * np.pi)
    xy = _cartesian_vertices(ni, nj, nk, lengths)
    geo = compute_geometry(xy, ni, nj, nk, cache_dir=None)
    xyz = _extended_cartesian_centers(ni, nj, nk, lengths)
    x, y, z = xyz[..., 0], xyz[..., 1], xyz[..., 2]
    rho0, u0, p0 = 1.0, 1.0, 100.0

    q_prim = np.empty((5, ni + 2, nj + 2, nk + 2), dtype=np.float64)
    q_prim[0] = rho0
    q_prim[1] = u0 * np.sin(x) * np.cos(y) * np.cos(z)
    q_prim[2] = -u0 * np.cos(x) * np.sin(y) * np.cos(z)
    q_prim[3] = 0.0
    q_prim[4] = p0

    grad = velocity_gradient(q_prim, geo)
    div = grad[0, 0] + grad[1, 1] + grad[2, 2]
    rho, u, v, w, _ = q_prim[:, 1:-1, 1:-1, 1:-1]
    kinetic = 0.5 * rho * (u * u + v * v + w * w)
    total_ke = float(np.sum(kinetic * geo["vol"]))
    exact_ke = rho0 * np.prod(lengths) * u0 * u0 / 8.0
    ke_rel = abs(total_ke - exact_ke) / exact_ke
    div_rms = float(np.sqrt(np.mean(div * div)))
    mu_t = compute_sgs_viscosity(q_prim, geo)
    mu_nonnegative = bool(np.all(mu_t >= -1e-14) and np.isfinite(mu_t).all())

    # For a sine field, the face-averaged Green-Gauss derivative is second-order
    # accurate.  This tolerance is intentionally regression-oriented, not a DNS
    # acceptance criterion.
    tol_ke = 2.0e-14
    tol_div = 2.5e-2
    ok = ke_rel < tol_ke and div_rms < tol_div and mu_nonnegative
    out = _save_advanced(
        output_dir, name, total_kinetic_energy=total_ke,
        exact_kinetic_energy=exact_ke, kinetic_energy_rel_error=ke_rel,
        divergence_rms=div_rms, divergence_tolerance=tol_div,
        mu_t_min=float(np.min(mu_t)), mu_t_max=float(np.max(mu_t)),
    )
    print(
        f"{name}: {'ok' if ok else 'FAIL'}, KE_rel={ke_rel:.3e}, "
        f"div_rms={div_rms:.3e}, mu_t=[{mu_t.min():.3e}, {mu_t.max():.3e}], "
        f"saved={out}"
    )
    if not ok:
        raise AssertionError(f"{name} exceeded tolerance")


def run_wing_geometry_real_3d(output_dir="output/benchmarks"):
    """Validate the configured 3D wing/wake O-grid geometry."""
    name = "wing_geometry_real_3d"
    xy, z_all, c_all, nk_wing, nk, geo = _build_configured_wing_geometry()

    vol = geo["vol"]
    closure = _surface_closure(geo)
    area_i = np.linalg.norm(geo["Sf_i"], axis=-1)
    area_j = np.linalg.norm(geo["Sf_j"], axis=-1)
    area_k = np.linalg.norm(geo["Sf_k"], axis=-1)

    finite = all(np.isfinite(arr).all() for arr in (
        xy, vol, geo["xc"], geo["Sf_i"], geo["Sf_j"], geo["Sf_k"],
        geo["dn_i"], geo["dn_j"], geo["dn_k"],
    ))
    positive = (
        np.all(vol > 0.0)
        and np.all(area_i > 0.0)
        and np.all(area_j > 0.0)
        and np.all(area_k > 0.0)
        and np.all(geo["dn_i"] > 0.0)
        and np.all(geo["dn_j"] > 0.0)
        and np.all(geo["dn_k"] > 0.0)
    )

    total_area = (
        area_i[1:] + area_i[:-1]
        + area_j[:, 1:] + area_j[:, :-1]
        + area_k[:, :, 1:] + area_k[:, :, :-1]
    )
    closure_rel = closure / np.maximum(total_area, 1e-300)
    max_closure = float(np.max(closure))
    max_closure_rel = float(np.max(closure_rel))

    seam_gap = float(np.max(np.linalg.norm(xy[0] - xy[-1], axis=-1)))
    z_line = xy[0, 0, :, 2]
    min_dz = float(np.min(np.diff(z_line)))
    wall_ds_root = np.linalg.norm(xy[:-1, 1, 0, :2] - xy[:-1, 0, 0, :2], axis=-1)
    wall_ds_mean = float(np.mean(wall_ds_root))

    tol_closure_rel = 5.0e-13
    tol_seam = 1.0e-11
    ok = (
        finite and positive
        and max_closure_rel < tol_closure_rel
        and seam_gap < tol_seam
        and min_dz > 0.0
    )

    out = _save_advanced(
        output_dir, name,
        ni=cfg.NI, nj=cfg.NJ, nk=nk, nk_wing=nk_wing,
        total_volume=float(np.sum(vol)),
        min_volume=float(np.min(vol)), max_volume=float(np.max(vol)),
        max_surface_closure=max_closure,
        max_surface_closure_relative=max_closure_rel,
        closure_relative_tolerance=tol_closure_rel,
        seam_gap=seam_gap, seam_gap_tolerance=tol_seam,
        min_dz=min_dz,
        wall_ds_root_mean=wall_ds_mean, wall_ds_target=cfg.WALL_DS,
        finite=finite, positive=positive,
    )
    print(
        f"{name}: {'ok' if ok else 'FAIL'}, cells={cfg.NI*cfg.NJ*nk:,}, "
        f"vol=[{vol.min():.3e}, {vol.max():.3e}], "
        f"closure_rel={max_closure_rel:.3e}, seam_gap={seam_gap:.3e}, "
        f"min_dz={min_dz:.3e}, saved={out}"
    )
    if not ok:
        raise AssertionError(f"{name} exceeded tolerance")


def run_wing_freestream_gcl_3d(output_dir="output/benchmarks"):
    """Uniform-state inviscid residual should vanish on the real curved mesh."""
    name = "wing_freestream_gcl_3d"
    _, _, _, _, nk, geo = _build_configured_wing_geometry()
    q_prim = _uniform_primitive_state(cfg.NI, cfg.NJ, nk)
    ql_i, qr_i, ql_j, qr_j, ql_k, qr_k = reconstruct_all(q_prim)
    f_i = hllc_flux(ql_i, qr_i, geo["Sf_i"])
    f_j = hllc_flux(ql_j, qr_j, geo["Sf_j"])
    f_k = hllc_flux(ql_k, qr_k, geo["Sf_k"])
    rhs_inv = -(
        f_i[:, 1:] - f_i[:, :-1]
        + f_j[:, :, 1:] - f_j[:, :, :-1]
        + f_k[:, :, :, 1:] - f_k[:, :, :, :-1]
    ) / geo["vol"][np.newaxis]

    q_cons = prim_to_cons(
        q_prim[0, 1:-1, 1:-1, 1:-1],
        q_prim[1, 1:-1, 1:-1, 1:-1],
        q_prim[2, 1:-1, 1:-1, 1:-1],
        q_prim[3, 1:-1, 1:-1, 1:-1],
        q_prim[4, 1:-1, 1:-1, 1:-1],
    )
    wave_scale = cfg.U_INF + cfg.A_INF
    dt_ref = np.cbrt(geo["vol"]) / wave_scale
    normalized = np.abs(rhs_inv) * dt_ref[np.newaxis] / np.maximum(
        np.max(np.abs(q_cons), axis=0)[np.newaxis], 1e-300
    )
    max_abs_rhs = float(np.max(np.abs(rhs_inv)))
    max_norm_rhs = float(np.max(normalized))
    rms_norm_rhs = float(np.sqrt(np.mean(normalized * normalized)))
    tol_norm = 1.0e-10
    ok = np.isfinite(rhs_inv).all() and max_norm_rhs < tol_norm

    out = _save_advanced(
        output_dir, name,
        max_abs_rhs=max_abs_rhs,
        max_normalized_rhs=max_norm_rhs,
        rms_normalized_rhs=rms_norm_rhs,
        normalized_tolerance=tol_norm,
    )
    print(
        f"{name}: {'ok' if ok else 'FAIL'}, max_rhs={max_abs_rhs:.3e}, "
        f"max_norm={max_norm_rhs:.3e}, rms_norm={rms_norm_rhs:.3e}, saved={out}"
    )
    if not ok:
        raise AssertionError(f"{name} exceeded tolerance")


def run_advanced_case(name, output_dir="output/benchmarks"):
    runners = {
        "gradient_affine_3d": run_gradient_affine_3d,
        "wale_analytic_3d": run_wale_analytic_3d,
        "taylor_green_3d": run_taylor_green_3d,
        "wing_geometry_real_3d": run_wing_geometry_real_3d,
        "wing_freestream_gcl_3d": run_wing_freestream_gcl_3d,
    }
    if name not in runners:
        raise ValueError(f"unknown advanced benchmark {name!r}")
    runners[name](output_dir=output_dir)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "case",
        choices=sorted(CASES) + sorted(ADVANCED_CASES) + ["all", "advanced", "real_geometry"],
    )
    args = parser.parse_args()

    if args.case in ("all", "advanced"):
        advanced_names = sorted(ADVANCED_CASES)
    elif args.case == "real_geometry":
        advanced_names = sorted(REAL_GEOMETRY_CASES)
    elif args.case in ADVANCED_CASES:
        advanced_names = [args.case]
    else:
        advanced_names = []

    if args.case == "all":
        base_names = sorted(CASES)
    elif args.case in CASES:
        base_names = [args.case]
    else:
        base_names = []

    for name in base_names:
        run_case(name)
    for name in advanced_names:
        run_advanced_case(name)


if __name__ == "__main__":
    main()
