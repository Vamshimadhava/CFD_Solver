"""
aero.py
-------
Aerodynamic force and moment diagnostics for the wing solver.

The first diagnostic level is pressure-only. That is deliberate: it gives a
robust early comparison against Cp and pressure-force trends before viscous
wall-stress accounting is trusted.
"""

import csv
import os

import numpy as np

import config as cfg
from state import cons_to_prim


def reference_area(c_all, z_all, Nk_wing):
    """Approximate semi-wing planform area by integrating chord over span."""
    return float(np.trapezoid(c_all[:Nk_wing + 1], z_all[:Nk_wing + 1]))


def aerodynamic_coefficients(Q, geo, Nk_wing, ref_area=None, ref_length=None,
                             moment_ref=None):
    """
    Compute pressure-only CL, CD, and CM from airfoil wall faces.

    Coordinates use this solver's convention:
    - x: streamwise/chord direction
    - y: lift direction
    - z: span direction

    CL and CD are resolved relative to the freestream direction in the x-y
    plane. CM is the pitching moment coefficient about the z axis through
    `moment_ref`, normalized by q_inf * S_ref * c_ref.
    """
    if ref_area is None:
        ref_area = cfg.C_ROOT * cfg.B
    if ref_length is None:
        ref_length = cfg.C_ROOT
    if moment_ref is None:
        moment_ref = np.array([0.25 * cfg.C_ROOT, 0.0, 0.0], dtype=np.float64)
    else:
        moment_ref = np.asarray(moment_ref, dtype=np.float64)

    if Nk_wing <= 0:
        raise ValueError("Nk_wing must be positive for aerodynamic coefficients")

    rho, u, v, w, p = cons_to_prim(Q[:, 1:-1, 1, 1:Nk_wing + 1])
    p_wall = p

    # geo["Sf_j"] points in +j. At the inner j=0 boundary this is the solid
    # normal pointing from the airfoil surface into the fluid. Pressure-only
    # force on the body is opposite that normal.
    sf_wall = geo["Sf_j"][:, 0, :Nk_wing, :]
    force_faces = -p_wall[..., np.newaxis] * sf_wall
    force = np.sum(force_faces, axis=(0, 1))

    x_face = geo["xf_j"][:, 0, :Nk_wing, :]
    r = x_face - moment_ref[np.newaxis, np.newaxis, :]
    moment = np.sum(np.cross(r, force_faces), axis=(0, 1))

    q_inf = 0.5 * cfg.RHO_INF * cfg.U_INF**2
    alpha = cfg.ALPHA
    drag_dir = np.array([np.cos(alpha), np.sin(alpha), 0.0])
    lift_dir = np.array([-np.sin(alpha), np.cos(alpha), 0.0])

    cd = float(np.dot(force, drag_dir) / (q_inf * ref_area))
    cl = float(np.dot(force, lift_dir) / (q_inf * ref_area))
    cm = float(moment[2] / (q_inf * ref_area * ref_length))

    cp = (p_wall - cfg.P_INF) / q_inf
    return {
        "CL": cl,
        "CD": cd,
        "CM": cm,
        "Fx": float(force[0]),
        "Fy": float(force[1]),
        "Fz": float(force[2]),
        "Mz": float(moment[2]),
        "Cp_min": float(np.min(cp)),
        "Cp_max": float(np.max(cp)),
        "ref_area": float(ref_area),
        "ref_length": float(ref_length),
    }


def append_history_csv(path, step, t, dt, Q, geo, Nk_wing, coeffs=None):
    """Append solver health and aerodynamic diagnostics to a CSV file."""
    rho, u, v, w, p = cons_to_prim(Q[:, 1:-1, 1:-1, 1:-1])
    speed = np.sqrt(u*u + v*v + w*w)
    if coeffs is None:
        coeffs = aerodynamic_coefficients(Q, geo, Nk_wing)

    row = {
        "step": int(step),
        "time": float(t),
        "dt": float(dt),
        "rho_min": float(np.min(rho)),
        "rho_max": float(np.max(rho)),
        "p_min": float(np.min(p)),
        "p_max": float(np.max(p)),
        "speed_max": float(np.max(speed)),
        **coeffs,
    }

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    write_header = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def save_cp_slices(path, Q, geo, z_all, Nk_wing, span_fracs=(0.0, 0.5, 0.9)):
    """Save airfoil-wall Cp at selected span fractions for plotting/comparison."""
    rho, u, v, w, p = cons_to_prim(Q[:, 1:-1, 1, 1:Nk_wing + 1])
    q_inf = 0.5 * cfg.RHO_INF * cfg.U_INF**2
    cp = (p - cfg.P_INF) / q_inf
    x = geo["xf_j"][:, 0, :Nk_wing, 0]
    z = geo["xf_j"][:, 0, :Nk_wing, 2]

    rows = []
    for frac in span_fracs:
        target = z_all[0] + frac * (z_all[Nk_wing] - z_all[0])
        k = int(np.argmin(np.abs(z[0] - target)))
        for i in range(cp.shape[0]):
            rows.append((frac, k, x[i, k], z[i, k], cp[i, k]))

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["span_frac", "k", "x", "z", "Cp"])
        writer.writerows(rows)
