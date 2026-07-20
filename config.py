"""
config.py
---------
Single source of truth for all solver parameters.
Every other module imports from here -- never hardcode numbers elsewhere.

HOW TO USE:
    from config import *          # in solver modules
    import config as cfg          # preferred (explicit namespace)

VERIFICATION MODE  (current)
-----------------------------
This config is tuned for a CPU-feasible verification run against SU2:
  - Thin 2.5D spanwise slab: B=0.2 m, NK_WING=4, NK_WAKE=2  → 24,576 cells
  - Coarser circumferential/radial grid: NI=128, NJ=32
  - Near-rectangular tip (C_TIP_RATIO=0.95) to avoid tip-taper mesh collapse
  - Estimated dt ~ 1e-7 s  (vs ~2e-11 s for full 3D mesh)
  - ~3 flow-through times at ~40k steps each → ~120k steps total
  - Runtime: hours on CPU vs years for the full 3D mesh

To restore the full LES config, change the GEOMETRY/MESH section back to:
  NI=256, NJ=64, NK_WING=64, NK_WAKE=8, B=5.0, C_TIP_RATIO=0.2
"""
import math

# =====================================================================
# 1. FREESTREAM / FLIGHT CONDITIONS
# =====================================================================

MACH_INF    = 0.5                           # Freestream Mach number
ALPHA_DEG   = 2.0                           # Angle of attack [degrees]
ALPHA       = math.radians(ALPHA_DEG)       # Angle of attack [radians]

# Standard sea-level ISA values  (SI units throughout)
T_INF       = 288.15                       # Freestream static temperature [K] (15 C)
P_INF       = 101325.0                     # Freestream static pressure [Pa] (1 atm)
RHO_INF     = 1.225                        # Freestream density [kg/m^3]

# Thermodynamic constants
GAMMA       = 1.4                           # Ratio of specific heats for air
R_GAS       = 287.058                       # Specific gas constant [J/kg.K]

# Derived freestream quantities
A_INF       = math.sqrt(GAMMA * R_GAS * T_INF)   # Speed of sound [m/s]
U_INF       = MACH_INF * A_INF                    # Freestream speed [m/s]
# Sutherland viscosity at freestream temperature
MU_INF      = 1.716e-5 * (T_INF / 273.15)**1.5 * (273.15 + 110.4) / (T_INF + 110.4)

# =====================================================================
# 2. FLUID / THERMODYNAMIC PROPERTIES
# =====================================================================

CP          = GAMMA * R_GAS / (GAMMA - 1)  # Specific heat at const. pressure [J/kg.K]
CV          = R_GAS / (GAMMA - 1)          # Specific heat at const. volume [J/kg.K]
PR          = 0.71                          # Molecular Prandtl number for air
PR_T        = 0.9                           # Turbulent Prandtl number (LES standard)

# Sutherland constants (used in viscous.py to evaluate mu(T) at each cell)
MU_REF      = 1.716e-5                     # Reference viscosity [Pa.s]
T_REF_SUTH  = 273.15                       # Reference temperature [K]
S_SUTH      = 110.4                        # Sutherland constant [K]

# =====================================================================
# 3. GEOMETRY / MESH  — VERIFICATION CONFIG (small slab)
# =====================================================================
# C_ROOT lives here so that RE (below) can reference it without a forward error.

# DAT_PATH    = "airfoils/sc20012.dat"
DAT_PATH = "airfoils/naca4412.dat"

C_ROOT      = 1.0                          # Root chord length [m]
B           = 0.2                         # Semi-span [m]  (2 chord lengths — gives z_tip≈0.62m, wing cells ~0.155m each)
CAP_FRAC    = 0.95                          # Ellipse cap fraction
C_TIP_RATIO = 0.2                         # Tip chord / root chord (was 0.1 — near-rect to avoid tip collapse)

NI          = 128                           # Circumferential cells  
NJ          = 32                           # Radial cells           (was 64)
NK_WING     = 32                           # Spanwise cells over wing  (was 64 — 2.5D slab)
NK_WAKE     = 16                            # Spanwise wake cells       
NK          = NK_WING + NK_WAKE             # Total spanwise cells 

R_FAR       = 10.0                          # Far-field radius [chords]
WAKE_EXTENT = 10.0                           # Wake domain extent past tip [chords]  (was 10.0)
NORMAL_BLEND_FRAC = 0.02                    # Near-wall normal extrusion thickness / R_FAR
WAKE_BLEND_CELLS = 2                        # Wake cells to morph tip to axis ring   (was 12)

# WALL_DS: first-cell height for WMLES (cell centre must sit at y+ ~ 80)
# Auto-derived from RE so it stays correct when flight conditions change.

# Reynolds number -- placed after C_ROOT to avoid a forward-reference NameError
RE          = RHO_INF * U_INF * C_ROOT / MU_INF   

_Cf         = 0.074 / RE**0.2
_u_tau      = U_INF * math.sqrt(_Cf / 2.0)
_nu_inf     = MU_INF / RHO_INF
_delta_v    = _nu_inf / _u_tau
WALL_DS     = 2.0 * 80.0 * _delta_v             # First-cell height [m]  (y+_centre ~ 80)

# =====================================================================
# 4. SGS MODEL (WALE)
# =====================================================================

C_WALE      = 0.325                         # WALE model constant (Nicoud & Ducros 1999)

# =====================================================================
# 5. WALL MODEL (WMLES -- equilibrium log-law)
# =====================================================================

KAPPA_VK     = 0.41                         # von Karman constant
B_LOG        = 5.2                          # Log-law intercept
Y_PLUS_MATCH = 11.25                        # Switch viscous sublayer <-> log-law

# =====================================================================
# 6. TIME INTEGRATION
# =====================================================================

TIME_INTEGRATION_METHOD = "JFNK"             # Options: "RK3", "JFNK"
THETA_IMPLICIT          = 1.0               # Implicit parameter: 1.0 (Backward Euler), 0.5 (Crank-Nicolson)
NEWTON_MAX_ITER         = 10                # Max Newton iterations per timestep
NEWTON_TOL              = 1e-5              # Relative Newton convergence tolerance
GMRES_MAX_ITER          = 30                # Max GMRES (Krylov) iterations per Newton step
GMRES_TOL               = 1e-3              # GMRES convergence tolerance relative to Newton residual
PRECONDITIONER_TYPE     = "diagonal"        # Options: "none", "diagonal", "ilu"

CFL             = 0.5                    # Global CFL for RK3 + LES
T_START         = 0.0                       # Simulation start time [s]
N_FLOW_THROUGH  = 5                         # Flow-through times to run  (was 5)
T_END           = N_FLOW_THROUGH * C_ROOT / U_INF   
DT_OUT          = T_END / 10               # Write 10 VTK snapshots

# =====================================================================
# 7. NUMERICAL SCHEME
# =====================================================================

LIMITER     = "van_leer"                    # Options: "van_leer", "minmod"

# =====================================================================
# 8. I/O
# =====================================================================

MESH_CACHE_DIR  = "cache/"                  # Precomputed geometry .npy files
OUTPUT_DIR      = "output/"                 # VTK and checkpoint files
CHECKPOINT_INT  = 1000                      # Save restart every N timesteps
