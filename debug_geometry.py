import os
import sys
import numpy as np

import config as cfg
from airfoils.mesh import build_mesh
from geometry import _tet_vol, _cross3

if __name__ == '__main__':
    # DAT_PATH = os.path.join('airfoils', 'sc20012.dat')
    DAT_PATH = cfg.DAT_PATH
    xy, z_all, c_all, Nk_wing = build_mesh(
        DAT_PATH, cfg.NI, cfg.NJ, cfg.NK_WING, cfg.NK_WAKE,
        cfg.C_ROOT, cfg.B, cfg.R_FAR, cfg.WALL_DS,
        cfg.CAP_FRAC, cfg.C_TIP_RATIO, cfg.WAKE_EXTENT,
        cfg.NORMAL_BLEND_FRAC, cfg.WAKE_BLEND_CELLS,
    )
    
    p0 = xy[:-1, :-1, :-1, :]    
    p1 = xy[1:,  :-1, :-1, :]
    p2 = xy[1:,  1:,  :-1, :]
    p3 = xy[:-1, 1:,  :-1, :]
    p4 = xy[:-1, :-1, 1:,  :]
    p5 = xy[1:,  :-1, 1:,  :]
    p6 = xy[1:,  1:,  1:,  :]
    p7 = xy[:-1, 1:,  1:,  :]
    
    t1 = _tet_vol(p0, p1, p3, p4)
    t2 = _tet_vol(p1, p2, p3, p6)
    t3 = _tet_vol(p4, p5, p6, p1)
    t4 = _tet_vol(p4, p7, p6, p3)
    t5 = _tet_vol(p1, p3, p6, p4)
    
    vol = t1 + t2 + t3 + t4 + t5
    
    print("vol min =", np.min(vol))
    print("vol max =", np.max(vol))
    num_neg = np.sum(vol <= 0)
    print("Number of negative volumes:", num_neg)
    if num_neg > 0:
        neg_indices = np.where(vol <= 0)
        print("First few negative volume indices (i, j, k):")
        for idx in range(min(5, num_neg)):
            i, j, k = neg_indices[0][idx], neg_indices[1][idx], neg_indices[2][idx]
            print(f"Index ({i}, {j}, {k}): vol = {vol[i, j, k]:.3e}")
            print(f"  t1={t1[i,j,k]:.3e}, t2={t2[i,j,k]:.3e}, t3={t3[i,j,k]:.3e}, t4={t4[i,j,k]:.3e}, t5={t5[i,j,k]:.3e}")
