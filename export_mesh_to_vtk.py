import os
import sys
import numpy as np

import config as cfg
from airfoils.mesh import build_mesh
from geometry import compute_geometry

def export_mesh_to_vtk(xy, geo, filename):
    Ni, Nj, Nk = cfg.NI, cfg.NJ, cfg.NK
    
    # VTK structured grid points ordering: i-varying fastest, then j, then k.
    # Our xy array is shape (Ni+1, Nj+1, Nk+1, 3).
    # To get i-varying fastest, then j, then k in C-contiguous flattening,
    # we transpose axes: (k, j, i, 3)
    xy_transposed = np.transpose(xy, (2, 1, 0, 3))
    points_flat = xy_transposed.reshape(-1, 3)
    
    # Transpose cell volumes similarly: (k, j, i)
    vol = geo['vol'] # shape (Ni, Nj, Nk)
    vol_transposed = np.transpose(vol, (2, 1, 0))
    vol_flat = vol_transposed.ravel()
    
    # Transpose cell centroids: (k, j, i, 3)
    xc = geo['xc'] # shape (Ni, Nj, Nk, 3)
    xc_transposed = np.transpose(xc, (2, 1, 0, 3))
    xc_flat = xc_transposed.reshape(-1, 3)

    print(f"Writing VTK StructuredGrid file to: {filename}...")
    
    with open(filename, 'w') as f:
        f.write('<?xml version="1.0"?>\n')
        f.write('<VTKFile type="StructuredGrid" version="0.1" byte_order="LittleEndian">\n')
        # Extents are 0-based index bounds: 0 to N
        f.write(f'  <StructuredGrid WholeExtent="0 {Ni} 0 {Nj} 0 {Nk}">\n')
        f.write(f'    <Piece Extent="0 {Ni} 0 {Nj} 0 {Nk}">\n')
        
        # Points (Vertices)
        f.write('      <Points>\n')
        f.write('        <DataArray type="Float64" NumberOfComponents="3" format="ascii">\n')
        # Write points x y z
        for pt in points_flat:
            f.write(f"{pt[0]:.6e} {pt[1]:.6e} {pt[2]:.6e} ")
        f.write('\n        </DataArray>\n')
        f.write('      </Points>\n')
        
        # Cell Data
        f.write('      <CellData>\n')
        
        # Cell Volume
        f.write('        <DataArray type="Float64" Name="Cell_Volume" format="ascii">\n')
        for v in vol_flat:
            f.write(f"{v:.6e} ")
        f.write('\n        </DataArray>\n')
        
        # Cell Centroids (as a 3-component vector)
        f.write('        <DataArray type="Float64" Name="Cell_Centroid" NumberOfComponents="3" format="ascii">\n')
        for c in xc_flat:
            f.write(f"{c[0]:.6e} {c[1]:.6e} {c[2]:.6e} ")
        f.write('\n        </DataArray>\n')
        
        f.write('      </CellData>\n')
        f.write('    </Piece>\n')
        f.write('  </StructuredGrid>\n')
        f.write('</VTKFile>\n')

    print("VTK file written successfully.")

if __name__ == '__main__':
    DAT_PATH = os.path.join('airfoils', 'sc20012.dat')
    
    # Generate mesh
    xy, z_all, c_all, Nk_wing = build_mesh(
        DAT_PATH, cfg.NI, cfg.NJ, cfg.NK_WING, cfg.NK_WAKE,
        cfg.C_ROOT, cfg.B, cfg.R_FAR, cfg.WALL_DS,
        cfg.CAP_FRAC, cfg.C_TIP_RATIO, cfg.WAKE_EXTENT,
        cfg.NORMAL_BLEND_FRAC, cfg.WAKE_BLEND_CELLS,
    )
    
    # Compute geometry
    geo = compute_geometry(xy, cfg.NI, cfg.NJ, cfg.NK, cache_dir=None)
    
    # Output to VTK
    output_dir = 'outputs'
    os.makedirs(output_dir, exist_ok=True)
    vtk_filename = os.path.join(output_dir, 'wing_wake_mesh.vts')
    
    export_mesh_to_vtk(xy, geo, vtk_filename)
