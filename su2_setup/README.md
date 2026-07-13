# SU2 Verification and Comparison Setup

This directory contains the files required to run a comparative simulation of the exact same tapered wing geometry in **SU2** (v7.x or later).

## Included Files

1. **`export_su2_mesh.py`**: Python script that reads the airfoil coordinates and generates/exports the structured hex mesh into SU2 native format (`sc20012_wing.su2`), automatically merging duplicate vertices along the O-grid periodic seam.
2. **`wing_rans.cfg`**: SU2 configuration file for a steady-state RANS simulation using the Spalart-Allmaras (SA) turbulence model. This is the recommended baseline comparison (runs in minutes/hours).
3. **`wing_les.cfg`**: SU2 configuration file for an unsteady hybrid RANS-LES simulation using DDES (Delayed Detached Eddy Simulation) or pure WALE model. This represents a detailed transient comparison (requires high computational resources).

## How to Run SU2 Comparison

### Step 1: Export the Mesh
From the project root directory, run the mesh export script:
```bash
python su2_setup/export_su2_mesh.py
```
This will generate the native mesh file: `su2_setup/sc20012_wing.su2`.

### Step 2: Run steady RANS (Recommended baseline)
Run SU2 with the steady RANS configuration file:
```bash
SU2_CFD su2_setup/wing_rans.cfg
```
Or for parallel execution (highly recommended):
```bash
mpirun -n <NUM_CORES> SU2_CFD su2_setup/wing_rans.cfg
```

### Step 3: Run unsteady DES/LES
Run SU2 with the unsteady LES/DES configuration file:
```bash
mpirun -n <NUM_CORES> SU2_CFD su2_setup/wing_les.cfg
```

## How to Compare Results

1. **Lift and Drag Coefficients**:
   - Compare overall lift $C_L$, drag $C_D$, and pitching moment $C_M$ values in the console or output CSV histories (`history.csv` or `history_les.csv` vs. the solver console prints/logs).
2. **Surface Pressure Distribution ($C_p$)**:
   - Compare surface pressure coefficient profiles along chordwise cuts (e.g., at $z = 0.0$ root or $z = 2.5$ mid-span) using ParaView.
3. **Eddy Viscosity and Turbulence**:
   - Compare resolved turbulent structures and eddy viscosity levels in the wake region using the saved VTK outputs.

## Known Issues

### Wingtip CFL Bottleneck
At the highly-tapered wingtip region (cells near `i≈118, j≈16, k≈62`), the O-grid becomes strongly skewed: the face normal is nearly perpendicular to the cell-to-cell vector, producing a projected wall-normal distance `dn_i ≈ 4.4e-9 m`. The diffusive CFL constraint (`σ_diff = ν/dn²`) then forces `dt ~ 10⁻¹⁶ s`.

**Mitigation options** (in order of effort):
1. **Raise the viscous CFL limiter**: In `timestepper.py::compute_dt`, add a floor on `dn` used in the diffusive conductance sum:
   ```python
   dn_i_safe = np.maximum(geo['dn_i'], 1e-5)
   dn_j_safe = np.maximum(geo['dn_j'], 1e-5)
   dn_k_safe = np.maximum(geo['dn_k'], 1e-5)
   ```
   This caps the diffusive CFL at a physically meaningful scale without affecting accuracy elsewhere.
2. **Remesh the wingtip**: Increase `C_TIP_RATIO` in `config.py` (e.g., from 0.06 to 0.10) to blunt the taper and reduce skewness.
3. **Local time-stepping**: Use different `dt` per cell for steady-state convergence; not applicable to time-accurate LES.
