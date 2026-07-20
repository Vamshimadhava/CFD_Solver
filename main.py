"""
main.py
-------
The main driver script for the Compressible WALE WMLES Solver.
Manages mesh loading, geometry precomputation, state initialization,
the RK3 time-stepping loop, and periodic output/checkpoints.

HOW TO RUN:
    python main.py
"""

import os
import sys
import numpy as np

import config as cfg
from airfoils.mesh import build_mesh
from geometry import compute_geometry, run_geometry_checks
from state import init_freestream
from boundary import fill_all_ghosts
from timestepper import compute_dt, rk3_step
from jfnk import jfnk_step
from cfd_io import print_step_info, save_vtk, save_checkpoint, load_checkpoint
from aero import (aerodynamic_coefficients, append_history_csv,
                  reference_area, save_cp_slices)


def main():
    print("=====================================================================")
    print("        COMPRESSIBLE WALE WALL-MODELED LES (WMLES) SOLVER            ")
    print("=====================================================================")
    
    # -------------------------------------------------------------------------
    # 1. MESH GENERATION & GEOMETRY PRECOMPUTATION
    # -------------------------------------------------------------------------
    DAT_PATH = os.path.join('airfoils', 'naca4412.dat')
    
    # === ORIGINAL TAPERED WING CONFIGURATION ===
    # xy, z_all, c_all, Nk_wing = build_mesh(
    #     DAT_PATH, cfg.NI, cfg.NJ, cfg.NK_WING, cfg.NK_WAKE,
    #     cfg.C_ROOT, cfg.B, cfg.R_FAR, cfg.WALL_DS,
    #     cfg.CAP_FRAC, cfg.C_TIP_RATIO, cfg.WAKE_EXTENT,
    #     cfg.NORMAL_BLEND_FRAC, cfg.WAKE_BLEND_CELLS,
    # )

    # === NEW NO-TAPER AND SMALL SPANWISE CONFIGURATION (Thin 2.5D Slab) ===
    cfg.B = 0.2           # small spanwise length
    cfg.NK_WING = cfg.NK_WING         
    cfg.NK_WAKE = cfg.NK_WAKE
    cfg.NK = cfg.NK_WING + cfg.NK_WAKE

    xy, z_all, c_all, Nk_wing = build_mesh(
        DAT_PATH, cfg.NI, cfg.NJ, cfg.NK_WING, cfg.NK_WAKE,
        cfg.C_ROOT, cfg.B, cfg.R_FAR, cfg.WALL_DS,
        cfg.CAP_FRAC, cfg.C_TIP_RATIO, cfg.WAKE_EXTENT,
        cfg.NORMAL_BLEND_FRAC, cfg.WAKE_BLEND_CELLS,
    )
    
    # Compute cell face normals, volumes, centroids (cached to disk)
    geo = compute_geometry(xy, cfg.NI, cfg.NJ, cfg.NK, cache_dir=cfg.MESH_CACHE_DIR)
    
    # Run sanity checks to ensure mesh and geometry metrics are valid
    if not run_geometry_checks(geo, cfg.NI, cfg.NJ, cfg.NK, xy, cfg):
        print("\n[ERROR] Geometry checks failed. Aborting solver startup.")
        sys.exit(1)
        
    # Create output directory
    os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)
    ref_area = reference_area(c_all, z_all, Nk_wing)
    history_path = os.path.join(cfg.OUTPUT_DIR, "history.csv")
    
    # -------------------------------------------------------------------------
    # 2. INITIALIZATION OR RESTART
    # -------------------------------------------------------------------------
    # Check if we should restart from a checkpoint
    checkpoint_path = None
    # Example: checkpoint_path = os.path.join(cfg.OUTPUT_DIR, "checkpoint_000500.npz")
    # checkpoint_path = os.path.join(
    # cfg.OUTPUT_DIR,
    # "checkpoint_072427.npz"
    # )
    if checkpoint_path and os.path.exists(checkpoint_path):
        print(f"\n[restart] Loading checkpoint: {checkpoint_path}")
        Q, t, step = load_checkpoint(checkpoint_path)
    else:
        print("\n[init] Initializing flow field with freestream conditions...")
        Q = init_freestream(cfg.NI, cfg.NJ, cfg.NK)
        t = cfg.T_START
        step = 0
        
        # Fill ghost cells for the initial state before running the solver
        print("[init] Filling initial boundary ghost cells...")
        fill_all_ghosts(Q, geo, cfg.NK_WING)
        
        # Save initial t=0 state to VTK for inspection
        print("[init] Saving initial VTK output...")
        save_vtk(Q, geo, xy, step, t)
        coeffs = aerodynamic_coefficients(Q, geo, cfg.NK_WING, ref_area=ref_area)
        append_history_csv(history_path, step, t, 0.0, Q, geo, cfg.NK_WING, coeffs)
        
    # -------------------------------------------------------------------------
    # 3. TIME-STEPPING LOOP
    # -------------------------------------------------------------------------
    print("\nStarting time-stepping loop...")
    print("---------------------------------------------------------------------")
    
    t_last_out = t
    
    try:
        while t < cfg.T_END:
            # 3a. Compute global timestep dt based on CFL stability limit
            dt = compute_dt(Q, geo, Nk_wing=cfg.NK_WING)
            
            # Prevent overshooting the end time
            if t + dt > cfg.T_END:
                dt = cfg.T_END - t
                
            if dt <= 0.0:
                print(f"[warning] dt is non-positive ({dt:.3e}s). Terminating loop.")
                break
                
            # 3b. Advance one full timestep (includes filling ghost cells)
            if cfg.TIME_INTEGRATION_METHOD == "JFNK":
                Q_new = jfnk_step(Q, dt, geo, cfg.NK_WING)
            else:
                Q_new = rk3_step(Q, dt, geo, cfg.NK_WING)
            Q = Q_new
            
            # Update time and step count
            t += dt
            step += 1
            
            # 3c. Console logging
            if step % 100 == 0:
                print_step_info(step, t, dt, Q, geo)
            coeffs = aerodynamic_coefficients(Q, geo, cfg.NK_WING, ref_area=ref_area)
            append_history_csv(history_path, step, t, dt, Q, geo, cfg.NK_WING, coeffs)
            if step % 100 == 0:
                print(
                    f"          CL={coeffs['CL']:+.5e}  CD={coeffs['CD']:+.5e}  "
                    f"CM={coeffs['CM']:+.5e}  Cp=[{coeffs['Cp_min']:+.3e}, {coeffs['Cp_max']:+.3e}]"
                )

            # 3d. Output VTK file at configured time intervals
            if (t - t_last_out) >= cfg.DT_OUT or np.isclose(t, cfg.T_END):
                save_vtk(Q, geo, xy, step, t)
                save_cp_slices(os.path.join(cfg.OUTPUT_DIR, f"cp_{step:06d}.csv"),
                               Q, geo, z_all, cfg.NK_WING)
                t_last_out = t
                
            # 3e. Save checkpoint periodically
            if step % cfg.CHECKPOINT_INT == 0:
                save_checkpoint(Q, t, step)
                
    except KeyboardInterrupt:
        print("\n[solver] Time loop interrupted by user. Saving emergency checkpoint...")
        save_checkpoint(Q, t, step)
        sys.exit(0)
        
    print("---------------------------------------------------------------------")
    print(f"Simulation completed successfully! Final time = {t:.5f} s, Total steps = {step}.")
    print("=====================================================================")


if __name__ == '__main__':
    main()

