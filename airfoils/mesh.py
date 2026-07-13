"""
mesh.py
-------
Structured O-grid mesh for a tapered wing, with a cylindrical wake
extension past the wingtip to capture wingtip vortices.

Spanwise zones:
    k = 0  ..  Nk_wing  : wing region  (airfoil cross-section, shrinking chord)
    k = Nk_wing+1 .. Nk : wake region  (pure fluid, no airfoil inner boundary)

At wake stations the "inner boundary" collapses to a tiny circle whose
radius shrinks to zero over a few cells and then the domain is just
fluid from j=0 outward — effectively the O-grid becomes a full disk.

Index convention:
    i : circumferential (wraps around, O-grid)
    j : radial          (j=0 = wall/wake-centre, j=Nj = far field)
    k : spanwise        (k=0 = root symmetry plane, k=Nk = wake far field)

Ghost cell layout in Q shape (5, Ni+2, Nj+2, Nk+2):
    Interior          Q[:, 1:-1, 1:-1, 1:-1]
    Airfoil wall      Q[:, 1:-1,  0,   1:Nk_wing+2]   j=0, wing k only
    Wake centre       Q[:, 1:-1,  0,   Nk_wing+2:-1]  j=0, wake k — interior BC
    Far field (r)     Q[:, 1:-1, -1,   1:-1]           j=Nj all k
    Root symmetry     Q[:, 1:-1, 1:-1,  0]             k=0
    Wake far field    Q[:, 1:-1, 1:-1, -1]             k=Nk — outflow
    Seam lo/hi        i=0 / i=Ni ghost — periodic
"""

from math import sqrt
import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import brentq
from scipy.interpolate import interp1d


# ═══════════════════════════════════════════════════════════════
# 1.  Load airfoil coordinate data
# ═══════════════════════════════════════════════════════════════

def load_airfoil_dat(dat_path: str) -> tuple:
    """Load an airfoil coordinate file in either two-block or single-block (Selig) format.

    Two-block format: upper and lower surfaces are separated by a blank line.
    Selig format: a single block listing upper surface TE→LE then lower surface
    LE→TE continuously, with no blank line separator.
    Non-numeric header lines are ignored in both formats.
    """
    if not os.path.exists(dat_path):
        raise FileNotFoundError(f"Not found: {dat_path}")

    with open(dat_path) as f:
        lines = f.readlines()

    blocks, current = [], []
    for line in lines:
        s = line.strip()
        if s == '':
            if current: blocks.append(current); current = []
        else:
            parts = s.split()
            if len(parts) >= 2:
                try: current.append((float(parts[0]), float(parts[1])))
                except ValueError: pass
    if current: blocks.append(current)
    blocks = [block for block in blocks if len(block) >= 4]

    # === ORIGINAL TWO-BLOCK FORMAT HANDLING ===
    # if len(blocks) < 2:
    #     raise ValueError(
    #         f"{dat_path} must contain at least two numeric coordinate blocks "
    #         "(upper and lower surfaces)"
    #     )
    # upper = np.array(blocks[0])
    # lower = np.array(blocks[1])
    # if upper.shape[0] < 4 or lower.shape[0] < 4:
    #     raise ValueError("airfoil upper/lower blocks need at least 4 points each")
    # return upper[:,0], upper[:,1], lower[:,0], lower[:,1]

    # === NEW: Support both two-block and single-block (Selig) formats ===
    if len(blocks) >= 2:
        # Two-block format: upper and lower separated by blank line
        upper = np.array(blocks[0])
        lower = np.array(blocks[1])
        if upper.shape[0] < 4 or lower.shape[0] < 4:
            raise ValueError("airfoil upper/lower blocks need at least 4 points each")
        return upper[:,0], upper[:,1], lower[:,0], lower[:,1]

    elif len(blocks) == 1:
        # Single-block Selig format: one continuous list, upper TE->LE then lower LE->TE.
        # Split at the leading edge (point with minimum x-coordinate).
        pts = np.array(blocks[0])
        le_idx = int(np.argmin(pts[:, 0]))   # index of leading edge (min x)
        upper = pts[:le_idx + 1]             # TE -> LE  (upper surface)
        lower = pts[le_idx:]                 # LE -> TE  (lower surface)
        # Reverse upper so both run LE -> TE (consistent with two-block convention)
        upper = upper[::-1]
        if upper.shape[0] < 4 or lower.shape[0] < 4:
            raise ValueError("airfoil upper/lower blocks need at least 4 points each")
        return upper[:,0], upper[:,1], lower[:,0], lower[:,1]

    else:
        raise ValueError(
            f"{dat_path} must contain at least one numeric coordinate block "
            "(upper and lower surfaces, either two-block or Selig single-block format)"
        )


def load_sc20012(dat_path: str) -> tuple:
    """Backward-compatible wrapper for older scripts."""
    return load_airfoil_dat(dat_path)


def build_closed_loop(xu, yu, xl, yl):
    # Include the full blunt trailing edge panel.
    # xu runs LE→TE, xl runs LE→TE.  xl[-1::-1] reverses lower from TE→LE,
    # so the loop is: upper LE→TE, lower TE→LE.  Both TE points are kept.
    x = np.concatenate([xu, xl[-1::-1]])
    y = np.concatenate([yu, yl[-1::-1]])
    return x, y


def resample_loop(x_loop, y_loop, Ni):
    dx = np.diff(x_loop); dy = np.diff(y_loop)
    s  = np.concatenate([[0.], np.cumsum(np.sqrt(dx**2+dy**2))])
    s /= s[-1]
    t     = np.linspace(0., 1., Ni+1)
    s_cos = 0.5*(1. - np.cos(np.pi*t))
    return interp1d(s, x_loop, 'cubic')(s_cos), \
           interp1d(s, y_loop, 'cubic')(s_cos)


def closed_loop_outward_normals(x_loop, y_loop):
    """Return outward unit normals for a sampled closed airfoil loop."""
    x_unique = np.asarray(x_loop[:-1], dtype=np.float64)
    y_unique = np.asarray(y_loop[:-1], dtype=np.float64)
    if x_unique.size < 4:
        raise ValueError("closed loop needs at least four unique points")

    dx = np.roll(x_unique, -1) - np.roll(x_unique, 1)
    dy = np.roll(y_unique, -1) - np.roll(y_unique, 1)
    ds = np.maximum(np.sqrt(dx*dx + dy*dy), 1e-30)
    tx = dx / ds
    ty = dy / ds

    nx = -ty
    ny = tx
    cx = np.mean(x_unique)
    cy = np.mean(y_unique)
    if np.mean((x_unique - cx) * nx + (y_unique - cy) * ny) < 0.0:
        nx = -nx
        ny = -ny

    return np.r_[nx, nx[0]], np.r_[ny, ny[0]]


# ═══════════════════════════════════════════════════════════════
# 2.  Spanwise stations: wing + wake
# ═══════════════════════════════════════════════════════════════

def elliptical_chord(z, c_root, b):
    return c_root * np.sqrt(np.clip(1. - (z/b)**2, 0., None))


def build_all_stations(Nk_wing: int, Nk_wake: int,
                       c_root: float, b: float,
                       cap_frac: float = 0.95,
                       c_tip_ratio: float = 0.06,
                       wake_extent: float = 10.0) -> tuple:
    """
    Build z and chord arrays for wing + wake zones.

    Wing zone  (Nk_wing+1 stations): elliptical taper + tip blend
    Wake zone  (Nk_wake   stations): z continues past tip, chord=0 (pure fluid)

    Returns
    -------
    z_all  : shape (Nk_wing + Nk_wake + 1,)
    c_all  : shape (Nk_wing + Nk_wake + 1,)  — 0.0 in wake zone
    Nk     : total spanwise cells = Nk_wing + Nk_wake
    """
    # === ORIGINAL TAPERED WING CODE ===
    # z_cap   = cap_frac * b
    # c_cap   = elliptical_chord(z_cap, c_root, b)
    # c_tip   = c_tip_ratio * c_root
    # z_tip   = b * sqrt(max(0.0, 1. - c_tip_ratio**2)) # last wing station (was hardcoded b * 0.999 before)
    # 
    # s       = np.linspace(0., 1., Nk_wing+1)
    # s       = s - 0.18*np.sin(2*np.pi*s)/(2*np.pi)
    # z_wing  = s * z_tip
    # 
    # c_wing  = np.empty(Nk_wing+1)
    # for k, z in enumerate(z_wing):
    #     if z <= z_cap:
    #         c_wing[k] = elliptical_chord(z, c_root, b)
    #     else:
    #         t = np.clip((z-z_cap)/(z_tip-z_cap), 0., 1.)
    #         sm = t*t*(3.-2.*t)
    #         c_wing[k] = c_cap*(1.-sm) + c_tip*sm

    # === NEW NO-TAPER WING CODE ===
    z_tip   = b
    s       = np.linspace(0., 1., Nk_wing+1)
    s       = s - 0.18*np.sin(2*np.pi*s)/(2*np.pi)
    z_wing  = s * z_tip
    c_wing  = np.full(Nk_wing+1, c_root)

    # Wake stations: geometric stretching from z_tip outward
    # First wake cell same size as last wing cell
    dz_last = z_wing[-1] - z_wing[-2]
    z_wake_end = z_tip + wake_extent

    def res(r):
        return dz_last*(r**Nk_wake - 1.)/(r-1.) - wake_extent
    # When Nk_wake is very small or wake_extent is short, the geometric ratio
    # is near 1 and brentq may fail to bracket a root.  Fall back to uniform.
    try:
        if abs(res(1.0 + 1e-10)) * abs(res(3.0)) > 0.0 or res(1.0 + 1e-10) * res(3.0) > 0:
            raise ValueError("no bracket")
        ratio_wake = brentq(res, 1.0+1e-10, 3.0, xtol=1e-12)
    except ValueError:
        ratio_wake = 1.0                      # uniform spacing
    if ratio_wake < 1.0 + 1e-8:
        dz_k = np.full(Nk_wake, wake_extent / Nk_wake)
    else:
        dz_k   = dz_last * ratio_wake**np.arange(Nk_wake)
    z_wake = z_tip + np.cumsum(dz_k)          # (Nk_wake,) — excludes z_tip itself

    z_all = np.concatenate([z_wing, z_wake])   # (Nk_wing+Nk_wake+1,)
    c_all = np.concatenate([c_wing,
                             np.zeros(Nk_wake)])  # wake chord = 0

    Nk = Nk_wing + Nk_wake
    return z_all, c_all, Nk


# ═══════════════════════════════════════════════════════════════
# 3.  Radial stretching
# ═══════════════════════════════════════════════════════════════

def geometric_stretch(Nj, r_far, wall_ds):
    if wall_ds >= r_far/Nj:
        return np.linspace(0., r_far, Nj+1), 1.
    def res(r): return wall_ds*(r**Nj-1.)/(r-1.) - r_far
    ratio = brentq(res, 1.+1e-10, 2., xtol=1e-14, maxiter=200)
    eta   = np.concatenate([[0.], np.cumsum(wall_ds*ratio**np.arange(Nj))])
    eta[-1] = r_far
    return eta, ratio


# ═══════════════════════════════════════════════════════════════
# 4.  Build mesh  (fully vectorised)
# ═══════════════════════════════════════════════════════════════

def build_mesh(dat_path, Ni, Nj, Nk_wing, Nk_wake,
               c_root, b, r_far, wall_ds,
               cap_frac=0.95, c_tip_ratio=0.06,
               wake_extent=10.0, normal_blend_frac=0.02,
               wake_blend_cells=6):
    """
    Returns
    -------
    xy       : (Ni+1, Nj+1, Nk+1, 3)  vertex positions
    z_all    : (Nk+1,)
    c_all    : (Nk+1,)  — 0 in wake zone
    Nk_wing  : int  boundary between wing and wake zone
    """
    print("-" * 60)
    airfoil_name = os.path.splitext(os.path.basename(dat_path))[0]
    print(f"{airfoil_name} Wing + Wake  O-grid Mesh")
    print("-" * 60)

    # Airfoil
    print(f"\n[1/4] Airfoil: {dat_path}")
    xu, yu, xl, yl = load_airfoil_dat(dat_path)
    x_loop, y_loop = build_closed_loop(xu, yu, xl, yl)
    x_base, y_base = resample_loop(x_loop, y_loop, Ni)
    nx_base, ny_base = closed_loop_outward_normals(x_base, y_base)
    print(f"  {len(xu)}+{len(xl)} pts loaded, resampled to {Ni+1}")

    # Spanwise stations
    print(f"\n[2/4] Spanwise stations")
    z_all, c_all, Nk = build_all_stations(
        Nk_wing, Nk_wake, c_root, b,
        cap_frac, c_tip_ratio, wake_extent)
    print(f"  Wing stations : {Nk_wing+1}  (k=0..{Nk_wing})")
    print(f"  Wake stations : {Nk_wake}    (k={Nk_wing+1}..{Nk})")
    print(f"  z range       : [{z_all[0]:.3f}, {z_all[-1]:.3f}]")
    print(f"  Tip at        : z={z_all[Nk_wing]:.3f}  "
          f"(chord={c_all[Nk_wing]:.4f})")
    print(f"  Wake extends  : {wake_extent} chord-lengths past tip")

    # Radial
    print(f"\n[3/4] Radial distribution")
    eta, ratio = geometric_stretch(Nj, r_far, wall_ds)
    blend = eta / r_far
    print(f"  ratio={ratio:.5f},  ds_wall={eta[1]:.3e},  "
          f"ds_far={eta[-1]-eta[-2]:.3f}")

    # ── Vectorised 3D assembly ──────────────────────────────────
    print(f"\n[4/4] Assembling  (Ni+1={Ni+1}, Nj+1={Nj+1}, Nk+1={Nk+1})")

    xy = np.empty((Ni+1, Nj+1, Nk+1, 3), dtype=np.float64)

    t_ff = np.linspace(0., 2.*np.pi, Ni+1)    # (Ni+1,)

    # ── Wing zone: k = 0 .. Nk_wing  (has airfoil inner boundary) ──
    c_w  = c_all[:Nk_wing+1]                   # (Nk_wing+1,)
    z_w  = z_all[:Nk_wing+1]

    # broadcast shapes: i=Ni+1, j=Nj+1, k=Nk_wing+1
    c3   = c_w[np.newaxis, np.newaxis, :]      # (1,1,Nk_wing+1)
    xw   = c3 * x_base[:, np.newaxis, np.newaxis]   # (Ni+1,1,Nk_wing+1)
    yw   = c3 * y_base[:, np.newaxis, np.newaxis]

    xc   = c3 / 2.                             # mid-chord centre shifts with c
    xff  = r_far*np.cos(t_ff)[:,np.newaxis,np.newaxis] + xc   # (Ni+1,1,Nk_wing+1)
    yff  = r_far*np.sin(t_ff)[:,np.newaxis,np.newaxis]

    b3   = blend[np.newaxis, :, np.newaxis]    # (1,Nj+1,1)

    line_x = (1-b3)*xw + b3*xff
    line_y = (1-b3)*yw + b3*yff

    eta3 = eta[np.newaxis, :, np.newaxis]
    normal_x = xw + eta3 * nx_base[:, np.newaxis, np.newaxis]
    normal_y = yw + eta3 * ny_base[:, np.newaxis, np.newaxis]

    normal_blend_frac = float(normal_blend_frac)
    if normal_blend_frac > 0.0:
        near_wall_weight = np.exp(-(blend / normal_blend_frac)**2)
        near_wall_weight[0] = 1.0
        near_wall_weight[-1] = 0.0
    else:
        near_wall_weight = np.zeros_like(blend)
        near_wall_weight[0] = 1.0
    w3 = near_wall_weight[np.newaxis, :, np.newaxis]

    xy[:, :, :Nk_wing+1, 0] = w3*normal_x + (1.0-w3)*line_x
    xy[:, :, :Nk_wing+1, 1] = w3*normal_y + (1.0-w3)*line_y
    xy[:, :, :Nk_wing+1, 2] = z_w[np.newaxis, np.newaxis, :]

    # ── Wake zone: k = Nk_wing+1 .. Nk  (pure fluid, no airfoil) ──
    # Inner boundary collapses: radius shrinks from c_tip/4 to 0
    # over the first few wake cells, then it's just a full disk.
    # We represent this by setting x_wall=xc, y_wall=0 (a point),
    # so j=0 cells converge to the vortex axis. Concretely: the
    # "inner circle" radius tapers from r_inner_tip to ~0.
    c_vt  = c_all[Nk_wing]                    # tip chord at last wing station
    r_tip = c_vt / 4.                          # inner radius at tip (arbitrary small)

    c_wk  = c_all[Nk_wing:]                   # (Nk_wake+1,) includes tip station
    z_wk  = z_all[Nk_wing:]

    # Inner radius decays geometrically in wake
    r_inner = r_tip * (0.1 ** (np.arange(Nk_wake+1) / Nk_wake))  # (Nk_wake+1,)

    # x-centre of wake cross-sections: freeze at tip mid-chord
    xc_wake = c_vt / 2.

    r3w   = r_inner[np.newaxis, np.newaxis, :]        # (1,1,Nk_wake+1)
    xff_w = r_far*np.cos(t_ff)[:,np.newaxis,np.newaxis] + xc_wake
    yff_w = r_far*np.sin(t_ff)[:,np.newaxis,np.newaxis]

    x_circle = xc_wake + r3w*np.cos(t_ff)[:,np.newaxis,np.newaxis]
    y_circle =           r3w*np.sin(t_ff)[:,np.newaxis,np.newaxis]

    tip_x = c_vt * x_base[:, np.newaxis, np.newaxis]
    tip_y = c_vt * y_base[:, np.newaxis, np.newaxis]
    wake_blend_cells = max(1, min(int(wake_blend_cells), Nk_wake))
    m_wake = np.arange(Nk_wake + 1, dtype=np.float64)
    t_morph = np.clip(m_wake / wake_blend_cells, 0.0, 1.0)
    t_morph = t_morph*t_morph*(3.0 - 2.0*t_morph)
    t3 = t_morph[np.newaxis, np.newaxis, :]
    xw_in = (1.0 - t3) * tip_x + t3 * x_circle
    yw_in = (1.0 - t3) * tip_y + t3 * y_circle

    # Wake zone: k = Nk_wing+1 .. Nk  (do NOT overwrite the tip station k=Nk_wing
    # which was already set by the wing zone — overwriting would replace the
    # airfoil shape with a circle, creating a C1 discontinuity and possibly
    # negative cell volumes at the wing-wake interface).
    xy[:, :, Nk_wing+1:, 0] = (1-b3)*xw_in[:, :, 1:] + b3*xff_w
    xy[:, :, Nk_wing+1:, 1] = (1-b3)*yw_in[:, :, 1:] + b3*yff_w
    xy[:, :, Nk_wing+1:, 2] = z_wk[np.newaxis, np.newaxis, 1:]

    mem = xy.nbytes/1e6
    print(f"  Total cells: {Ni*Nj*Nk:,}  |  verts: {(Ni+1)*(Nj+1)*(Nk+1):,}")
    print(f"  Memory: {mem:.1f} MB")

    return xy, z_all, c_all, Nk_wing


# ═══════════════════════════════════════════════════════════════
# 5.  Boundary masks
# ═══════════════════════════════════════════════════════════════

def get_boundary_masks(Ni, Nj, Nk, Nk_wing) -> dict:
    """
    Q shape: (5, Ni+2, Nj+2, Nk+2)

    Key change vs old version:
        - wall_airfoil  only covers k = 1..Nk_wing+1  (wing ghost cells)
        - wake_axis     covers k = Nk_wing+2..-1      (j=0 in wake = vortex axis,
                        use interior-extrapolation or axis BC)
        - tip_farfield  replaces the old wall_tipcap   (k=Nk is now outflow)
    """
    kw = Nk_wing    # ghost index of last wing wall cell (1-based in Q)
    return {
        'wall_airfoil': {
            'Q_ghost':    np.s_[:, 1:-1,  0,   1:kw+1],
            'Q_interior': np.s_[:, 1:-1,  1,   1:kw+1],
            'bc_type':    'no_slip_wall',
            'description': 'Airfoil surface (wing zone only)',
        },
        'wake_axis': {
            'Q_ghost':    np.s_[:, 1:-1,  0,   kw+1:-1],
            'Q_interior': np.s_[:, 1:-1,  1,   kw+1:-1],
            'bc_type':    'axis',
            'description': 'Wake vortex axis — extrapolate from interior',
        },
        'farfield_radial': {
            'Q_ghost':    np.s_[:, 1:-1, -1,   1:-1],
            'Q_interior': np.s_[:, 1:-1, -2,   1:-1],
            'bc_type':    'farfield',
            'description': 'Radial far field (all k) — freestream',
        },
        'root_symmetry': {
            'Q_ghost':    np.s_[:, 1:-1, 1:-1,  0],
            'Q_interior': np.s_[:, 1:-1, 1:-1,  1],
            'bc_type':    'symmetry',
            'description': 'Root symmetry plane',
        },
        'wake_outflow': {
            'Q_ghost':    np.s_[:, 1:-1, 1:-1, -1],
            'Q_interior': np.s_[:, 1:-1, 1:-1, -2],
            'bc_type':    'outflow',
            'description': 'Wake downstream end — zero-gradient outflow',
        },
        'seam_lo': {
            'Q_ghost':    np.s_[:,  0,   1:-1, 1:-1],
            'Q_interior': np.s_[:, -2,   1:-1, 1:-1],
            'bc_type':    'periodic',
            'description': 'O-grid seam i=0',
        },
        'seam_hi': {
            'Q_ghost':    np.s_[:, -1,   1:-1, 1:-1],
            'Q_interior': np.s_[:,  1,   1:-1, 1:-1],
            'bc_type':    'periodic',
            'description': 'O-grid seam i=Ni',
        },
    }


# ═══════════════════════════════════════════════════════════════
# 6.  Sanity checks
# ═══════════════════════════════════════════════════════════════

def run_sanity_checks(xy, z_all, c_all, Nk_wing,
                      Nj, r_far, wall_ds, c_root, c_tip_ratio):
    print("\n-- Sanity checks --------------------------------------")
    ok = True

    # First cell height at wall (root)
    dx = xy[1:-1,1,0,0] - xy[1:-1,0,0,0]
    dy = xy[1:-1,1,0,1] - xy[1:-1,0,0,1]
    ds = np.sqrt(dx**2+dy**2)
    print(f"  First cell height (root): mean={ds.mean():.3e}  "
          f"(target {wall_ds:.3e})")
    if ds.mean() > 3*wall_ds: print("  !! too large"); ok=False

    # Far-field radius at root
    xc  = c_all[0]/2.
    rff = np.sqrt((xy[:,-1,0,0]-xc)**2 + xy[:,-1,0,1]**2)
    print(f"  Far-field radius (root): {rff.min():.4f}..{rff.max():.4f}  "
          f"(target {r_far})")

    # Monotonic z
    dz = np.diff(xy[0,0,:,2])
    print(f"  z monotonic: {np.all(dz>0)}  min dz={dz.min():.3e}")
    if not np.all(dz>0): print("  !! z not monotonic"); ok=False

    # Tip chord
    tc = xy[:,0,Nk_wing,0].max() - xy[:,0,Nk_wing,0].min()
    print(f"  Tip chord: {tc:.4f}  (target ~{c_tip_ratio*c_root:.4f})")

    # Wake end
    print(f"  Wake end z: {xy[0,0,-1,2]:.3f}")

    # No NaN
    fin = np.isfinite(xy).all()
    print(f"  All finite: {fin}")
    if not fin: ok=False

    print(f"\n  {'PASSED' if ok else 'FAILED'}")
    return ok


# ═══════════════════════════════════════════════════════════════
# 7.  Plot
# ═══════════════════════════════════════════════════════════════

def plot_mesh(xy, z_all, c_all, Nk_wing, Ni, Nj, Nk,
              b, cap_frac, c_root, xu, yu, xl, yl, airfoil_name="airfoil"):
    fig = plt.figure(figsize=(18, 11))
    fig.suptitle(
        f"{airfoil_name} Wing + Wake O-grid  |  "
        f"Ni={Ni}, Nj={Nj}, Nk_wing={Nk_wing}, Nk_wake={Nk-Nk_wing}",
        fontsize=12, fontweight='bold')

    # 1: airfoil profile
    ax = fig.add_subplot(2,3,1)
    ax.plot(xu, yu, 'b-o', ms=2, lw=1, label='upper')
    ax.plot(xl, yl, 'r-o', ms=2, lw=1, label='lower')
    ax.set_aspect('equal')
    ax.set_title(f'{airfoil_name} ({len(xu)}+{len(xl)} pts)')
    ax.legend(fontsize=7); ax.grid(alpha=0.3)

    # 2: chord + wake
    ax = fig.add_subplot(2,3,2)
    z_true = np.linspace(0, b, 300)
    ax.plot(z_true, elliptical_chord(z_true, c_root, b),
            '--', color='gray', lw=1, label='true ellipse')
    ax.plot(z_all[:Nk_wing+1], c_all[:Nk_wing+1],
            'b-o', ms=2, lw=1.2, label='wing c(z)')
    ax.axvline(z_all[Nk_wing], color='red', ls=':', lw=1.2,
               label=f'tip z={z_all[Nk_wing]:.2f}')
    ax.axvspan(z_all[Nk_wing], z_all[-1],
               alpha=0.08, color='orange', label='wake zone')
    ax.set_xlabel('z'); ax.set_ylabel('chord')
    ax.set_title('Chord + wake extension')
    ax.legend(fontsize=7); ax.grid(alpha=0.3)

    # 3: root cross-section
    ax = fig.add_subplot(2,3,3)
    ax.set_aspect('equal')
    xr = xy[:,:,0,0]; yr = xy[:,:,0,1]
    for i in range(0, Ni+1, Ni//24):
        ax.plot(xr[i,:], yr[i,:], 'b-', lw=0.25, alpha=0.5)
    for j in range(0, Nj+1, Nj//16):
        ax.plot(xr[:,j], yr[:,j], 'gray', lw=0.25, alpha=0.4)
    ax.plot(xr[:,0], yr[:,0], 'k-', lw=1.8, label='wall')
    ax.plot(xr[:,-1], yr[:,-1], 'g--', lw=1, label='far field')
    ax.set_xlim(-2.5,3.5); ax.set_ylim(-2.5,2.5)
    ax.set_title('Root cross-section (k=0)')
    ax.legend(fontsize=7)

    # 4: tip cross-section (last wing station)
    ax = fig.add_subplot(2,3,4)
    ax.set_aspect('equal')
    xt = xy[:,:,Nk_wing,0]; yt = xy[:,:,Nk_wing,1]
    for i in range(0, Ni+1, Ni//24):
        ax.plot(xt[i,:], yt[i,:], 'b-', lw=0.25, alpha=0.5)
    for j in range(0, Nj+1, Nj//16):
        ax.plot(xt[:,j], yr[:,j], 'gray', lw=0.25, alpha=0.4)
    ax.plot(xt[:,0], yt[:,0], 'k-', lw=1.5, label='tip airfoil wall')
    ax.plot(xt[:,-1], yt[:,-1], 'g--', lw=1)
    ax.set_xlim(-2.5,3.5); ax.set_ylim(-2.5,2.5)
    ax.set_title(f'Tip cross-section (k={Nk_wing})')
    ax.legend(fontsize=7)

    # 5: first wake cross-section
    ax = fig.add_subplot(2,3,5)
    ax.set_aspect('equal')
    kw1 = min(Nk_wing+5, Nk)
    xw = xy[:,:,kw1,0]; yw = xy[:,:,kw1,1]
    for i in range(0, Ni+1, Ni//24):
        ax.plot(xw[i,:], yw[i,:], 'b-', lw=0.25, alpha=0.5)
    for j in range(0, Nj+1, Nj//16):
        ax.plot(xw[:,j], yw[:,j], 'gray', lw=0.25, alpha=0.4)
    ax.plot(xw[:,0], yw[:,0], 'orange', lw=1.5, label='wake axis ring')
    ax.plot(xw[:,-1], yw[:,-1], 'g--', lw=1)
    ax.set_xlim(-2.5,3.5); ax.set_ylim(-2.5,2.5)
    ax.set_title(f'Wake cross-section (k={kw1})')
    ax.legend(fontsize=7)

    # 6: planform + wake top view
    ax = fig.add_subplot(2,3,6)
    z_v  = xy[0,0,:,2]
    x_te = xy[0,       0,:,0]
    x_le = xy[Ni//2,   0,:,0]
    ax.plot(z_v[:Nk_wing+1], x_le[:Nk_wing+1], 'b-', lw=1.5, label='LE')
    ax.plot(z_v[:Nk_wing+1], x_te[:Nk_wing+1], 'r-', lw=1.5, label='TE')
    ax.fill_between(z_v[:Nk_wing+1], x_te[:Nk_wing+1],
                    x_le[:Nk_wing+1], alpha=0.15, color='blue')
    ax.axvspan(z_v[Nk_wing], z_v[-1], alpha=0.08,
               color='orange', label='wake zone')
    ax.set_xlabel('z (span + wake)'); ax.set_ylabel('x')
    ax.set_title('Planform + wake (top view)')
    ax.legend(fontsize=7); ax.grid(alpha=0.3)

    plt.tight_layout()
    out_dir = os.path.join(os.path.dirname(__file__), 'outputs')
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, 'sc20012_wing_wake_mesh.png')
    plt.savefig(out, dpi=150, bbox_inches='tight')
    print(f"\n  Plot saved: {out}")
    plt.close()


# ═══════════════════════════════════════════════════════════════
# 8.  Main
# ═══════════════════════════════════════════════════════════════

if __name__ == '__main__':
    # DAT = os.path.join(os.path.dirname(__file__), 'sc20012.dat')  # OLD hardcoded path
    try:
        import config as _cfg_main
        DAT = _cfg_main.DAT_PATH
    except (ImportError, AttributeError):
        DAT = os.path.join(os.path.dirname(__file__), 'naca4412.dat')

    # Hyperparameters
    try:
        import config as cfg
        NI = cfg.NI
        NJ = cfg.NJ
        NK_WING = cfg.NK_WING
        NK_WAKE = cfg.NK_WAKE
        C_ROOT = cfg.C_ROOT
        B = cfg.B
        R_FAR = cfg.R_FAR
        WALL_DS = cfg.WALL_DS
        CAP_FRAC = cfg.CAP_FRAC
        C_TIP_RATIO = cfg.C_TIP_RATIO
        WAKE_EXTENT = cfg.WAKE_EXTENT
        NORMAL_BLEND_FRAC = cfg.NORMAL_BLEND_FRAC
        WAKE_BLEND_CELLS = cfg.WAKE_BLEND_CELLS
    except ImportError:
        NI          = 256
        NJ          = 96
        NK_WING     = 64    # spanwise cells over the wing
        NK_WAKE     = 24    # extra cells past the tip to capture vortex
        C_ROOT      = 1.0
        B           = 5.0
        R_FAR       = 20.0
        WALL_DS     = 2.4e-4
        CAP_FRAC    = 0.95
        C_TIP_RATIO = 0.06
        WAKE_EXTENT = 10.0  # how far past tip the wake domain extends (chord lengths)
        NORMAL_BLEND_FRAC = 0.02
        WAKE_BLEND_CELLS = 6

    xy, z_all, c_all, Nk_wing = build_mesh(
        DAT, NI, NJ, NK_WING, NK_WAKE,
        C_ROOT, B, R_FAR, WALL_DS,
        CAP_FRAC, C_TIP_RATIO, WAKE_EXTENT,
        NORMAL_BLEND_FRAC, WAKE_BLEND_CELLS,
    )
    Nk = NK_WING + NK_WAKE

    boundaries = get_boundary_masks(NI, NJ, Nk, Nk_wing)
    print("\n-- Boundaries -----------------------------------------")
    for name, info in boundaries.items():
        print(f"  {name:18s}  {info['bc_type']:12s}  {info['description']}")

    xu, yu, xl, yl = load_airfoil_dat(DAT)
    run_sanity_checks(xy, z_all, c_all, Nk_wing,
                      NJ, R_FAR, WALL_DS, C_ROOT, C_TIP_RATIO)

    print("\n-- Plotting -------------------------------------------")
    airfoil_name = os.path.splitext(os.path.basename(DAT))[0]
    plot_mesh(xy, z_all, c_all, Nk_wing, NI, NJ, Nk,
              B, CAP_FRAC, C_ROOT, xu, yu, xl, yl, airfoil_name)
    print(f"\nDone.  xy.shape = {xy.shape}")

