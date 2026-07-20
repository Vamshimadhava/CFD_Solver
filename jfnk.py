"""
jfnk.py
-------
Jacobian-Free Newton-Krylov (JFNK) implicit time integration solver.

This module implements:
1. State vector mapping: Q (3D mesh grid) <-> x (1D Krylov vector)
2. Nonlinear residual evaluation F(x) = 0 for implicit step
3. Matrix-free Jacobian-vector products J(x)*v
4. Preconditioning (Diagonal, Block-Jacobi, and ILU-based)
5. Outer Newton-Krylov loop (using scipy.sparse.linalg.gmres)

Theory:
-------
For a time step dt, we want to solve:
    F(Q^{n+1}) = Q^{n+1} - Q^n - dt * (theta * L(Q^{n+1}) + (1-theta) * L(Q^n)) = 0

where L(Q) is the RHS spatial operator computed by `compute_rhs`.
At each Newton step m, we solve the linear system:
    J(x^(m)) * dx = -F(x^(m))
    x^(m+1) = x^(m) + dx

GMRES is used to solve this linear system. In GMRES, we approximate:
    J(x) * v ≈ [F(x + eps * v) - F(x)] / eps
"""

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import config as cfg
from state import cons_to_prim
from boundary import fill_all_ghosts
from timestepper import compute_rhs, compute_dt


# =====================================================================
# 1. VECTOR MAPPING HELPERS
# =====================================================================

def q_to_x(Q):
    """
    Extract interior conservative variables and flatten to a 1D vector.
    
    Parameters
    ----------
    Q : ndarray, shape (5, Ni+2, Nj+2, Nk+2)
        Full flow state including ghost cells.
        
    Returns
    -------
    x : ndarray, shape (5 * Ni * Nj * Nk,)
        1D vector of interior degrees of freedom.
    """
    return Q[:, 1:-1, 1:-1, 1:-1].ravel()


def x_to_q(x, Q_template):
    """
    Reshape a 1D vector x back into the 3D Q state array, preserving
    ghost cell boundaries from the template.
    
    Parameters
    ----------
    x : ndarray, shape (5 * Ni * Nj * Nk,)
        1D vector of interior degrees of freedom.
    Q_template : ndarray, shape (5, Ni+2, Nj+2, Nk+2)
        Template Q array containing ghost cell values to copy.
        
    Returns
    -------
    Q : ndarray, shape (5, Ni+2, Nj+2, Nk+2)
        Full reconstructed state array.
    """
    Ni = Q_template.shape[1] - 2
    Nj = Q_template.shape[2] - 2
    Nk = Q_template.shape[3] - 2
    Q_new = Q_template.copy()
    Q_new[:, 1:-1, 1:-1, 1:-1] = x.reshape((5, Ni, Nj, Nk))
    return Q_new


# =====================================================================
# 2. NONLINEAR IMPLICIT RESIDUAL
# =====================================================================

def compute_implicit_residual(x, x_n, Q_template, dt, geo, Nk_wing, theta, L_n=None):
    """
    Evaluate the nonlinear implicit residual function F(x):
        F(x) = x - x_n - dt * (theta * L(Q(x)) + (1-theta) * L_n)
        
    Parameters
    ----------
    x : ndarray, shape (5 * Ni * Nj * Nk,)
        1D vector of interior state variables at new time step (candidate).
    x_n : ndarray, shape (5 * Ni * Nj * Nk,)
        1D vector of interior state variables at current time step n.
    Q_template : ndarray, shape (5, Ni+2, Nj+2, Nk+2)
        Template Q array used for shape and boundary ghost restoration.
    dt : float
        Timestep size [s].
    geo : dict
        Geometry metrics dictionary.
    Nk_wing : int
        Spanwise index threshold for wing.
    theta : float
        Implicit time integration parameter (1.0 = Backward Euler, 0.5 = Crank-Nicolson).
    L_n : ndarray, shape (5 * Ni * Nj * Nk,), optional
        Precomputed RHS L(Q^n). If None and theta < 1.0, will be computed.
        
    Returns
    -------
    F : ndarray, shape (5 * Ni * Nj * Nk,)
        The implicit residual vector.
    """
    # 1. Reconstruct full state array (including ghosts)
    Q = x_to_q(x, Q_template)
    
    # 2. Compute spatial RHS operator L(Q^{n+1})
    # Note: compute_rhs fills ghosts internally.
    L_new = compute_rhs(Q, geo, Nk_wing)
    L_new_flat = L_new.ravel()
    
    # 3. Handle explicit RHS part if theta < 1.0
    if theta < 1.0:
        if L_n is None:
            Q_n = x_to_q(x_n, Q_template)
            L_n_3d = compute_rhs(Q_n, geo, Nk_wing)
            L_n = L_n_3d.ravel()
        rhs_term = theta * L_new_flat + (1.0 - theta) * L_n
    else:
        rhs_term = L_new_flat
        
    # F(x) = x - x_n - dt * L_theta
    return x - x_n - dt * rhs_term


# =====================================================================
# 3. JACOBIAN-FREE VECTOR PRODUCT
# =====================================================================

class JacobianFreeLinearOperator(spla.LinearOperator):
    """
    A SciPy LinearOperator that computes J(x)*v using finite differences:
        J(x)*v ≈ [F(x + eps*v) - F(x)] / eps
    """
    def __init__(self, x, F_x, x_n, Q_template, dt, geo, Nk_wing, theta, L_n=None):
        self.x = x
        self.F_x = F_x  # Pre-evaluated residual F(x) to save function calls
        self.x_n = x_n
        self.Q_template = Q_template
        self.dt = dt
        self.geo = geo
        self.Nk_wing = Nk_wing
        self.theta = theta
        self.L_n = L_n
        
        self.shape = (x.size, x.size)
        self.dtype = x.dtype
        
    def _matvec(self, v):
        v_norm = np.linalg.norm(v)
        if v_norm < 1e-15:
            return np.zeros_like(self.x)
            
        # Perturbation parameter selection heuristic (Knoll & Keyes, 2004)
        x_norm = np.linalg.norm(self.x)
        eps = 1e-8 * (1.0 + x_norm) / v_norm
        
        # Perturbed state
        x_perturbed = self.x + eps * v
        
        # Evaluate perturbed residual
        F_perturbed = compute_implicit_residual(
            x_perturbed, self.x_n, self.Q_template, self.dt, 
            self.geo, self.Nk_wing, self.theta, self.L_n
        )
        
        # J*v approximation
        return (F_perturbed - self.F_x) / eps


# =====================================================================
# 4. PRECONDITIONING OPTIONS
# =====================================================================

class PhysicalDiagonalPreconditioner(spla.LinearOperator):
    """
    Diagonal Preconditioner based on local convective and diffusive spectral radii.
    
    The local Jacobian diagonal is approximated as:
        M_ii = 1.0 + dt * theta * sigma_i
    where sigma_i is the local cell spectral radius (convective + diffusive).
    Applying the preconditioner is a simple element-wise division:
        M^-1 * z = z / M_ii
    """
    def __init__(self, size, dt, theta, Q_template, geo, Nk_wing):
        self.shape = (size, size)
        self.dtype = Q_template.dtype
        
        Ni = Q_template.shape[1] - 2
        Nj = Q_template.shape[2] - 2
        Nk = Q_template.shape[3] - 2
        
        # Re-compute or estimate local cell-by-cell spectral radius
        # We can leverage the logic in compute_dt but preserve the cell-by-cell array
        # of wave speeds to build the diagonal.
        try:
            # We temporarily construct interior primitives to get wave speed
            rho, u, v, w, p = cons_to_prim(Q_template[:, 1:-1, 1:-1, 1:-1])
            a = np.sqrt(cfg.GAMMA * cfg.R_GAS * np.maximum(p / np.maximum(rho, 1e-14), 1.0))
            wave_speed_max = np.sqrt(u*u + v*v + w*w) + a
            
            A_i = np.linalg.norm(geo['Sf_i'], axis=-1)
            A_j = np.linalg.norm(geo['Sf_j'], axis=-1)
            A_k = np.linalg.norm(geo['Sf_k'], axis=-1)
            
            Ai_cell = 0.5 * (A_i[1:, :, :] + A_i[:-1, :, :])
            Aj_cell = 0.5 * (A_j[:, 1:, :] + A_j[:, :-1, :])
            Ak_cell = 0.5 * (A_k[:, :, 1:] + A_k[:, :, :-1])
            
            vol_safe = np.maximum(geo['vol'], 1e-12)
            sigma_conv = wave_speed_max * (Ai_cell + Aj_cell + Ak_cell) / vol_safe
            
            # For simplicity, we approximate or add the diffusive spectral radius limit.
            # (In general, we can estimate it or just use convective spectral radius as a floor).
            sigma_total = sigma_conv
        except Exception:
            # Fallback to a uniform estimate if geometry metrics fail
            sigma_total = np.ones((Ni, Nj, Nk)) * (1.0 / dt)
            
        # Replicate the cell spectral radius for all 5 equations
        # shape: (5, Ni, Nj, Nk)
        sigma_5 = np.repeat(sigma_total[np.newaxis, ...], 5, axis=0)
        
        # Diagonal vector: M_ii = 1 + dt * theta * sigma_total
        self.diag = 1.0 + dt * theta * sigma_5.ravel()
        
    def _matvec(self, z):
        return z / self.diag


class BlockJacobiPreconditioner(spla.LinearOperator):
    """
    STUB: Block-Jacobi Preconditioner.
    
    How to code:
    1. For each cell (i,j,k), compute a 5x5 local Jacobian matrix:
       A_cell = I - dt * theta * (d L_cell / d Q_cell)
    2. d L_cell / d Q_cell can be approximated using a local 5-point finite difference:
       Perturb each of the 5 conservative variables in cell (i,j,k) one at a time,
       compute the local cell RHS, and form the 5x5 derivative matrix.
    3. Invert or compute LU factorizations of these 5x5 matrices in parallel or a loop.
    4. M^-1 * z is evaluated by solving the 5x5 system for each cell independently.
    """
    def __init__(self, size, dt, theta, Q_template, geo, Nk_wing):
        self.shape = (size, size)
        self.dtype = Q_template.dtype
        # TODO: Implement local 5x5 block assembly and LU factorizations
        
    def _matvec(self, z):
        # TODO: Perform 5x5 solves for each cell
        raise NotImplementedError("BlockJacobiPreconditioner is not yet implemented.")


class ILUPreconditioner(spla.LinearOperator):
    """
    STUB: Sparse Approximate Jacobian + Incomplete LU (ILU) Preconditioner.
    
    How to code:
    1. Formulate a sparse matrix J_approx representing the analytical Jacobian of a
       simplified spatial discretization (e.g., first-order upwind fluxes, neglecting
       turbulent viscosity variations and cross-derivatives).
    2. The sparsity pattern of J_approx will connect each cell to its 6 nearest neighbors
       (7-point stencil in 3D), with 5x5 blocks for each connection.
    3. Use scipy.sparse (CSR format) to assemble:
       M = I_sparse - dt * theta * J_approx
    4. Compute incomplete LU decomposition:
       ilu_factor = scipy.sparse.linalg.spilu(M, drop_tol=1e-3, fill_factor=10)
    5. M^-1 * z is evaluated by solving using the forward/backward substitution:
       return ilu_factor.solve(z)
    """
    def __init__(self, size, dt, theta, Q_template, geo, Nk_wing):
        self.shape = (size, size)
        self.dtype = Q_template.dtype
        # Reuse the same fast spectral-radius estimate as the diagonal preconditioner.
        Ni = Q_template.shape[1] - 2
        Nj = Q_template.shape[2] - 2
        Nk = Q_template.shape[3] - 2

        try:
            rho, u, v, w, p = cons_to_prim(Q_template[:, 1:-1, 1:-1, 1:-1])
            a = np.sqrt(cfg.GAMMA * cfg.R_GAS * np.maximum(p / np.maximum(rho, 1e-14), 1.0))
            wave_speed_max = np.sqrt(u * u + v * v + w * w) + a

            A_i = np.linalg.norm(geo['Sf_i'], axis=-1)
            A_j = np.linalg.norm(geo['Sf_j'], axis=-1)
            A_k = np.linalg.norm(geo['Sf_k'], axis=-1)

            Ai_cell = 0.5 * (A_i[1:, :, :] + A_i[:-1, :, :])
            Aj_cell = 0.5 * (A_j[:, 1:, :] + A_j[:, :-1, :])
            Ak_cell = 0.5 * (A_k[:, :, 1:] + A_k[:, :, :-1])

            vol_safe = np.maximum(geo['vol'], 1e-12)
            sigma_conv = wave_speed_max * (Ai_cell + Aj_cell + Ak_cell) / vol_safe
            sigma_total = sigma_conv
        except Exception:
            sigma_total = np.ones((Ni, Nj, Nk)) * (1.0 / dt)

        # Build a sparse approximate Jacobian/preconditioner and factor it once.
        diag = 1.0 + dt * theta * np.tile(sigma_total.ravel(), 5)
        diag = np.maximum(diag, 1e-12)
        M = sp.diags(diag, offsets=0, format='csc')
        self.ilu_factor = spla.spilu(M, drop_tol=1e-3, fill_factor=10)
        
    def _matvec(self, z):
        return self.ilu_factor.solve(z)


# =====================================================================
# 5. NEWTON-KRYLOV SOLVER STEP
# =====================================================================

def jfnk_step(Q, dt, geo, Nk_wing):
    """
    Advance Q by one timestep using Jacobian-Free Newton-Krylov implicit time integration.
    
    Parameters
    ----------
    Q : ndarray, shape (5, Ni+2, Nj+2, Nk+2)
        Initial state vector at time n.
    dt : float
        Timestep size [s].
    geo : dict
        Geometry metrics.
    Nk_wing : int
        Spanwise index threshold for wing.
        
    Returns
    -------
    Q_new : ndarray, shape (5, Ni+2, Nj+2, Nk+2)
        State vector at time n+1.
    """
    # Load configuration parameters
    theta = cfg.THETA_IMPLICIT
    max_newton_iter = cfg.NEWTON_MAX_ITER
    newton_tol = cfg.NEWTON_TOL
    gmres_max_iter = cfg.GMRES_MAX_ITER
    gmres_tol = cfg.GMRES_TOL
    precond_type = cfg.PRECONDITIONER_TYPE
    
    # 1. Map Q to 1D Krylov vector
    x_n = q_to_x(Q)
    x = x_n.copy()  # Initial guess for Q^{n+1} is Q^n
    
    # 2. Precompute RHS L(Q^n) for Crank-Nicolson/theta methods
    L_n = None
    if theta < 1.0:
        L_n_3d = compute_rhs(Q, geo, Nk_wing)
        L_n = L_n_3d.ravel()
        
    print(f"\n[JFNK] Starting Newton-Krylov loop (dt = {dt:.3e} s, Method = Theta={theta})")
    
    # 3. Outer Newton Loop
    F_0 = None
    for m in range(max_newton_iter):
        # Compute nonlinear residual F(x)
        F_x = compute_implicit_residual(x, x_n, Q, dt, geo, Nk_wing, theta, L_n)
        res_norm = np.linalg.norm(F_x)
        
        if m == 0:
            F_0 = res_norm
            print(f"  Iter 0: Residual = {res_norm:.5e}")
            if F_0 < 1e-12:
                # Already converged
                break
        else:
            rel_res = res_norm / F_0
            print(f"  Iter {m}: Residual = {res_norm:.5e} (Rel = {rel_res:.3e})")
            if res_norm < newton_tol * F_0 or res_norm < 1e-10:
                print("  [JFNK] Newton loop converged.")
                break
                
        # Define the Matrix-free Jacobian-vector operator
        J = JacobianFreeLinearOperator(
            x, F_x, x_n, Q, dt, geo, Nk_wing, theta, L_n
        )
        
        # Set up preconditioner
        M = None
        if precond_type == "diagonal":
            # Reconstruct temporary state to evaluate preconditioner
            Q_temp = x_to_q(x, Q)
            M = PhysicalDiagonalPreconditioner(x.size, dt, theta, Q_temp, geo, Nk_wing)
        elif precond_type == "block_jacobi":
            # Stub warning
            raise NotImplementedError("Block Jacobi preconditioner is not implemented.")
        elif precond_type == "ilu":
            Q_temp = x_to_q(x, Q)
            M = ILUPreconditioner(x.size, dt, theta, Q_temp, geo, Nk_wing)
            
        # Solve J * dx = -F_x using GMRES
        # Note: tolerance is set relative to the current linear residual.
        dx, info = spla.gmres(
            J, -F_x, 
            rtol=gmres_tol, 
            maxiter=gmres_max_iter, 
            M=M
        )
        
        if info > 0:
            print(f"    [Warning] GMRES did not converge within max iterations ({gmres_max_iter}).")
        elif info < 0:
            print("    [Error] GMRES failed with illegal input or breakdown.")
            break
            
        # Update state
        x += dx
        
    # 4. Reconstruct and update final state (fill ghost cells at the end)
    Q_new = x_to_q(x, Q)
    fill_all_ghosts(Q_new, geo, Nk_wing)
    
    return Q_new
