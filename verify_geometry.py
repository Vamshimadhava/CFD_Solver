import os
import sys
import numpy as np

import config as cfg
from airfoils.mesh import build_mesh
from geometry import compute_geometry, run_geometry_checks

if __name__ == '__main__':
    # Build the mesh using values from config
    DAT_PATH = os.path.join('airfoils', 'sc20012.dat')
    print("Building mesh from configuration...")
    xy, z_all, c_all, Nk_wing = build_mesh(
        DAT_PATH, cfg.NI, cfg.NJ, cfg.NK_WING, cfg.NK_WAKE,
        cfg.C_ROOT, cfg.B, cfg.R_FAR, cfg.WALL_DS,
        cfg.CAP_FRAC, cfg.C_TIP_RATIO, cfg.WAKE_EXTENT,
        cfg.NORMAL_BLEND_FRAC, cfg.WAKE_BLEND_CELLS,
    )
    
    # Compute geometry
    print("\nComputing cell face vectors, volumes, and centroids...")
    geo = compute_geometry(xy, cfg.NI, cfg.NJ, cfg.NK, cache_dir=None)
    
    # Run sanity checks
    print("\nRunning geometry validation checks...")
    ok = run_geometry_checks(geo, cfg.NI, cfg.NJ, cfg.NK, xy, cfg)
    
    if ok:
        print("\nVerification successful! geometry.py works perfectly.")
    else:
        print("\nVerification failed! Please check geometry.py implementation.")
        sys.exit(1)
