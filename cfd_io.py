"""
io.py
-----
Save and load flow field data.

Two output formats:
1. VTK Structured Grid (.vts)  — for ParaView visualization
2. NumPy (.npy / .npz)         — for checkpointing and Python post-processing

VTK STRUCTURED GRID FORMAT
---------------------------
A .vts file stores:
    - The 3D mesh vertex coordinates (points)
    - Cell-centred or point-centred field data (scalars and vectors)

We write it in ASCII XML format (simpler to implement than binary).
ParaView reads it directly: File → Open → select .vts file.

Variables to save:
    Scalars: rho, p, T, Mach, mu_t
    Vectors: velocity (u, v, w)

CHECKPOINT FORMAT
-----------------
Save the full Q array + simulation time to a .npz file:
    np.savez(path, Q=Q, t=t, step=step)
Load with:
    data = np.load(path)
    Q, t, step = data['Q'], float(data['t']), int(data['step'])
"""

import os
import numpy as np
import config as cfg
from state import cons_to_prim, sutherland, temperature, speed_of_sound


# =====================================================================
# FUNCTION 1 — save VTK structured grid
# =====================================================================

def save_vtk(Q, geo, xy, step, t, output_dir=cfg.OUTPUT_DIR):
    """
    Write a VTK XML structured grid file (.vts) for the current timestep.

    Parameters
    ----------
    Q          : ndarray, shape (5, Ni+2, Nj+2, Nk+2)
    geo        : dict from compute_geometry()
    xy         : ndarray, shape (Ni+1, Nj+1, Nk+1, 3)  vertex positions
    step       : int   current timestep number
    t          : float current simulation time [s]
    output_dir : str

    YOUR TASK
    ---------
    Step 1: Compute derived quantities at interior cells:
        rho, u, v, w, p = cons_to_prim(Q[:, 1:-1, 1:-1, 1:-1])
        T    = temperature(rho, p)
        mu   = sutherland(T)
        a    = speed_of_sound(rho, p)
        mach = np.sqrt(u**2 + v**2 + w**2) / a

        mu_t needs to be passed in or computed here.
        For now just save rho, u, v, w, p, T, mach.

    Step 2: Build the VTK XML string.
    The VTK structured grid format for a mesh of Ni×Nj×Nk cells:
        WholeExtent="0 Ni 0 Nj 0 Nk"
        Nx, Ny, Nz = Ni+1, Nj+1, Nk+1  (vertices, not cells)

    Template:
    ---
    <?xml version="1.0"?>
    <VTKFile type="StructuredGrid" version="0.1" byte_order="LittleEndian">
      <StructuredGrid WholeExtent="0 {Ni} 0 {Nj} 0 {Nk}">
        <Piece Extent="0 {Ni} 0 {Nj} 0 {Nk}">
          <Points>
            <DataArray type="Float64" NumberOfComponents="3" format="ascii">
              x0 y0 z0  x1 y1 z1  ...
            </DataArray>
          </Points>
          <CellData>
            <DataArray type="Float64" Name="density" format="ascii">
              rho_0 rho_1 ...
            </DataArray>
            ... more arrays ...
          </CellData>
        </Piece>
      </StructuredGrid>
    </VTKFile>
    ---

    Points are listed in Fortran order (k-fastest, i-slowest) or C order.
    ParaView expects point data flattened as x y z x y z ...

    Step 3: Write to file:
        fname = os.path.join(output_dir, f"flow_{step:06d}.vts")
        os.makedirs(output_dir, exist_ok=True)
        with open(fname, 'w') as f:
            f.write(vtk_string)
        print(f"  [io] Saved {fname}  (t={t:.5f}s)")

    HINT FOR FLATTENING:
        # Flatten xy to point list (VTK expects i-varying fastest in the XML)
        pts = xy.reshape(-1, 3)
        pt_str = '\n'.join(f"{p[0]:.6e} {p[1]:.6e} {p[2]:.6e}" for p in pts)
        # Flatten cell data (interior cells, shape Ni×Nj×Nk → 1D)
        rho_str = ' '.join(f"{v:.6e}" for v in rho.ravel())
    """
    rho, u, v, w, p = cons_to_prim(Q[:, 1:-1, 1:-1, 1:-1])
    T = temperature(rho, p)
    a = speed_of_sound(rho, p)
    mach = np.sqrt(u*u + v*v + w*w) / np.maximum(a, 1e-30)

    Ni, Nj, Nk = rho.shape

    def scalar_data(arr):
        return " ".join(f"{val:.8e}" for val in arr.ravel(order="C"))

    def vector_data(a0, a1, a2):
        vec = np.stack([a0, a1, a2], axis=-1)
        return " ".join(
            f"{x:.8e} {y:.8e} {z:.8e}"
            for x, y, z in vec.reshape(-1, 3, order="C")
        )

    points = " ".join(
        f"{x:.8e} {y:.8e} {z:.8e}"
        for x, y, z in xy.reshape(-1, 3, order="C")
    )

    vtk_string = f"""<?xml version="1.0"?>
<VTKFile type="StructuredGrid" version="0.1" byte_order="LittleEndian">
  <StructuredGrid WholeExtent="0 {Ni} 0 {Nj} 0 {Nk}">
    <Piece Extent="0 {Ni} 0 {Nj} 0 {Nk}">
      <Points>
        <DataArray type="Float64" NumberOfComponents="3" format="ascii">
          {points}
        </DataArray>
      </Points>
      <CellData>
        <DataArray type="Float64" Name="density" format="ascii">
          {scalar_data(rho)}
        </DataArray>
        <DataArray type="Float64" Name="pressure" format="ascii">
          {scalar_data(p)}
        </DataArray>
        <DataArray type="Float64" Name="temperature" format="ascii">
          {scalar_data(T)}
        </DataArray>
        <DataArray type="Float64" Name="mach" format="ascii">
          {scalar_data(mach)}
        </DataArray>
        <DataArray type="Float64" Name="velocity" NumberOfComponents="3" format="ascii">
          {vector_data(u, v, w)}
        </DataArray>
      </CellData>
      <FieldData>
        <DataArray type="Float64" Name="time" NumberOfTuples="1" format="ascii">{t:.16e}</DataArray>
        <DataArray type="Int32" Name="step" NumberOfTuples="1" format="ascii">{int(step)}</DataArray>
      </FieldData>
    </Piece>
  </StructuredGrid>
</VTKFile>
"""

    os.makedirs(output_dir, exist_ok=True)
    fname = os.path.join(output_dir, f"flow_{step:06d}.vts")
    with open(fname, "w", encoding="utf-8") as f:
        f.write(vtk_string)
    print(f"  [io] Saved {fname}  (t={t:.5e}s)")


# =====================================================================
# FUNCTION 2 — save checkpoint
# =====================================================================

def save_checkpoint(Q, t, step, output_dir=cfg.OUTPUT_DIR):
    """
    Save the full simulation state for restart.

    Parameters
    ----------
    Q    : ndarray, shape (5, Ni+2, Nj+2, Nk+2)
    t    : float   current time [s]
    step : int     current step number

    YOUR TASK
    ---------
    fname = os.path.join(output_dir, f"checkpoint_{step:06d}.npz")
    os.makedirs(output_dir, exist_ok=True)
    np.savez_compressed(fname, Q=Q, t=np.array(t), step=np.array(step))
    print(f"  [io] Checkpoint saved: {fname}")
    """
    os.makedirs(output_dir, exist_ok=True)
    fname = os.path.join(output_dir, f"checkpoint_{step:06d}.npz")
    np.savez_compressed(fname, Q=Q, t=np.array(t), step=np.array(step))
    print(f"  [io] Checkpoint saved: {fname}")


# =====================================================================
# FUNCTION 3 — load checkpoint
# =====================================================================

def load_checkpoint(path):
    """
    Load a checkpoint file and return (Q, t, step).

    Parameters
    ----------
    path : str  Path to .npz file.

    Returns
    -------
    Q    : ndarray
    t    : float
    step : int

    YOUR TASK
    ---------
    data = np.load(path)
    return data['Q'], float(data['t']), int(data['step'])
    """
    data = np.load(path)
    return data["Q"], float(data["t"]), int(data["step"])


# =====================================================================
# FUNCTION 4 — print timestep summary to console
# =====================================================================

def print_step_info(step, t, dt, Q, geo):
    """
    Print a one-line summary of the current timestep state.

    Parameters
    ----------
    step : int
    t    : float  current time
    dt   : float  current timestep
    Q    : ndarray
    geo  : dict

    YOUR TASK
    ---------
    Compute:
        rho, u, v, w, p = cons_to_prim(Q[:, 1:-1, 1:-1, 1:-1])
        a    = speed_of_sound(rho, p)
        mach = sqrt(u^2+v^2+w^2) / a
    Print:
        f"step={step:6d}  t={t:.4e}s  dt={dt:.3e}s  "
        f"p_max={p.max():.3e}  rho_min={rho.min():.4f}  Mach_max={mach.max():.4f}"
    """
    rho, u, v, w, p = cons_to_prim(Q[:, 1:-1, 1:-1, 1:-1])
    a = speed_of_sound(rho, p)
    mach = np.sqrt(u*u + v*v + w*w) / np.maximum(a, 1e-30)
    print(
        f"step={step:6d}  t={t:.4e}s  dt={dt:.3e}s  "
        f"rho_min={rho.min():.6e}  p_min={p.min():.6e}  "
        f"p_max={p.max():.6e}  Mach_max={mach.max():.4f}"
    )
