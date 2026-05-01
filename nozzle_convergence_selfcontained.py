"""
Self-contained WENO5/HLLC convergence study for a shocked quasi-1D nozzle.

Solves
    (A U)_t + (A F(U))_x = [0, p A_x, 0]^T
with WENO5 reconstruction of Q=A U, HLLC flux, SSP-RK3 pseudo-time marching,
and fifth-order source quadrature.  The left boundary is prescribed supersonic
inflow; the right boundary is a stable subsonic pressure outflow.  The script
computes smooth-region convergence against the analytic shock-at-x=5 solution.

Run:
    python nozzle_convergence_selfcontained.py --cfl 0.1 --tfinal 300
    python nozzle_convergence_selfcontained.py --save shocked_convergence.png
"""
from __future__ import annotations

# ruff: noqa: E702
# Pyright/Pylance: NumPy and SciPy stubs are incomplete in many environments.
# Keep strict checks for real attribute/type errors, but silence unknown-type noise
# from third-party numerical libraries in this standalone script.
# pyright: reportMissingTypeStubs=false, reportUnknownVariableType=false, reportUnknownParameterType=false
# pyright: reportMissingParameterType=false, reportUnknownMemberType=false, reportUnknownArgumentType=false
# pyright: reportArgumentType=false, reportConstantRedefinition=false, reportUnusedVariable=false
# pyright: reportUnnecessaryCast=false

import argparse
from typing import Callable, cast
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from scipy.optimize import brentq as _scipy_brentq


def brentq_float(f: Callable[[float], float], a: float, b: float) -> float:
    """Typed scalar wrapper around scipy.optimize.brentq.

    SciPy's stubs allow a tuple return when full_output=True.  We never pass
    full_output=True, but this wrapper defensively handles that shape so Pylance
    does not propagate the untyped union through the rest of the code.
    """
    root_obj = _scipy_brentq(f, a, b)
    if isinstance(root_obj, tuple):
        root_obj = root_obj[0]
    return float(root_obj)  # type: ignore[arg-type]

class Quasi1DEulerHLLC:
    """
    Quasi-1D Euler solver for variable-area duct flow:

        d/dt (A U) + d/dx (A F(U)) = S_geom

    where
        U = [rho, rho u, E]^T
        F(U) = [rho u, rho u^2 + p, u(E+p)]^T
        S_geom = [0, p A_x, 0]^T

    For the entropy-wave convergence test used below, A(x)=1 so S_geom=0.

    Spatial discretization options:
        - first_order
        - muscl
        - weno5_prim   : WENO5 on primitive variables
        - weno5_cons   : WENO5 on conserved variables

    Time integration options:
        - euler
        - rk3  (SSP-RK3)

    Boundary-condition options:
        - transmissive
        - periodic
    """

    def __init__(
        self,
        nx=400,
        xlim=(0.0, 1.0),
        gamma=1.4,
        cfl=0.4,
        ng=3,
        reconstruction="weno5_cons",
        limiter="minmod",
        time_integrator="rk3",
        bc_type="periodic",
    ):
        self.nx = nx
        self.xmin, self.xmax = xlim
        self.gamma = gamma
        self.cfl = cfl
        self.ng = ng
        self.reconstruction = reconstruction.lower()
        self.limiter = limiter.lower()
        self.time_integrator = time_integrator.lower()
        self.bc_type = bc_type.lower()

        self.dx = (self.xmax - self.xmin) / nx
        self.x = self.xmin + (np.arange(nx) + 0.5) * self.dx

        i_ext = np.arange(-ng, nx + ng)
        self.x_ext = self.xmin + (i_ext + 0.5) * self.dx

        face_idx = np.arange(-ng, nx + ng + 1)
        self.xf_ext = self.xmin + face_idx * self.dx

        self.A = self.area(self.x)
        self.A_ext = self.area(self.x_ext)
        self.Af_ext = self.area(self.xf_ext)
        self.Ax = self.area_derivative(self.x)
        self.Ax_ext = self.area_derivative(self.x_ext)

        self.Q = np.zeros((3, nx + 2 * ng))
        self.current_time = 0.0

    # ------------------------------------------------------------
    # Geometry
    # ------------------------------------------------------------
    def area(self, x):
        x = np.asarray(x)
        return np.ones_like(x)

    def area_derivative(self, x):
        x = np.asarray(x)
        return np.zeros_like(x)

    # ------------------------------------------------------------
    # Thermodynamics / conversions
    # ------------------------------------------------------------
    def prim_to_cons(self, rho, u, p):
        rho = np.asarray(rho)
        u = np.asarray(u)
        p = np.asarray(p)
        E = p / (self.gamma - 1.0) + 0.5 * rho * u**2
        U = np.empty((3, rho.size), dtype=rho.dtype)
        U[0] = rho
        U[1] = rho * u
        U[2] = E
        return U

    def cons_to_prim(self, U):
        rho = U[0]
        u = U[1] / rho
        E = U[2]
        p = (self.gamma - 1.0) * (E - 0.5 * rho * u**2)
        return rho, u, p, E

    def prim_to_consA(self, rho, u, p, A):
        rho = np.asarray(rho)
        u = np.asarray(u)
        p = np.asarray(p)
        A = np.asarray(A)
        E = p / (self.gamma - 1.0) + 0.5 * rho * u**2
        Q = np.empty((3, rho.size), dtype=rho.dtype)
        Q[0] = rho * A
        Q[1] = rho * u * A
        Q[2] = E * A
        return Q

    def consA_to_prim(self, Q, A):
        rho = Q[0] / A
        u = Q[1] / Q[0]
        E = Q[2] / A
        p = (self.gamma - 1.0) * (E - 0.5 * rho * u**2)
        return rho, u, p, E

    def sound_speed(self, rho, p):
        return np.sqrt(np.maximum(self.gamma * p / rho, 1e-14))

    # ------------------------------------------------------------
    # BCs
    # ------------------------------------------------------------
    def apply_bc(self, Q):
        ng = self.ng
        if self.bc_type == "periodic":
            Q[:, :ng] = Q[:, -2*ng:-ng]
            Q[:, -ng:] = Q[:, ng:2*ng]
        elif self.bc_type == "transmissive":
            Q[:, :ng] = Q[:, ng:ng+1]
            Q[:, -ng:] = Q[:, -ng-1:-ng]
        else:
            raise ValueError(f"Unknown bc_type '{self.bc_type}'")

    # ------------------------------------------------------------
    # Reconstruction helpers
    # ------------------------------------------------------------
    def minmod(self, a, b):
        out = np.zeros_like(a)
        mask = (a * b) > 0.0
        out[mask] = np.sign(a[mask]) * np.minimum(np.abs(a[mask]), np.abs(b[mask]))
        return out

    def mc(self, a, b):
        return self.minmod(0.5 * (a + b), 2.0 * self.minmod(a, b))

    def limited_slope(self, v):
        dvL = v[1:-1] - v[:-2]
        dvR = v[2:] - v[1:-1]
        if self.limiter == "minmod":
            sig = self.minmod(dvL, dvR)
        elif self.limiter == "mc":
            sig = self.mc(dvL, dvR)
        else:
            raise ValueError(f"Unknown limiter '{self.limiter}'")
        slope = np.zeros_like(v)
        slope[1:-1] = sig
        return slope

    def weno5_left_scalar(self, v):
        eps = 1e-12
        n = len(v)
        qL = np.empty(n - 1)
        qL[:] = np.nan

        vm2 = v[:-4]
        vm1 = v[1:-3]
        v0  = v[2:-2]
        vp1 = v[3:-1]
        vp2 = v[4:]

        p0 = (1.0/3.0)*vm2 - (7.0/6.0)*vm1 + (11.0/6.0)*v0
        p1 = -(1.0/6.0)*vm1 + (5.0/6.0)*v0 + (1.0/3.0)*vp1
        p2 = (1.0/3.0)*v0 + (5.0/6.0)*vp1 - (1.0/6.0)*vp2

        b0 = (13.0/12.0)*(vm2 - 2.0*vm1 + v0)**2 + 0.25*(vm2 - 4.0*vm1 + 3.0*v0)**2
        b1 = (13.0/12.0)*(vm1 - 2.0*v0 + vp1)**2 + 0.25*(vm1 - vp1)**2
        b2 = (13.0/12.0)*(v0 - 2.0*vp1 + vp2)**2 + 0.25*(3.0*v0 - 4.0*vp1 + vp2)**2

        d0, d1, d2 = 0.1, 0.6, 0.3
        a0 = d0 / (eps + b0)**2
        a1 = d1 / (eps + b1)**2
        a2 = d2 / (eps + b2)**2
        asum = a0 + a1 + a2

        w0 = a0 / asum
        w1 = a1 / asum
        w2 = a2 / asum

        qL[2:-1] = w0*p0 + w1*p1 + w2*p2
        qL[0] = v[0]
        qL[1] = v[1]
        qL[-1] = v[-2]
        return qL

    def weno5_right_scalar(self, v):
        return self.weno5_left_scalar(v[::-1])[::-1]

    def reconstruct_interface_states(self, Q):
        """
        Returns UL, UR in conserved variables U = [rho, rho*u, E].
        """
        # Since A=1 for the convergence test, Ubar = Q.
        Ubar = Q.copy()

        if self.reconstruction == "first_order":
            return Ubar[:, :-1].copy(), Ubar[:, 1:].copy()

        if self.reconstruction == "muscl":
            U1 = Ubar[0]
            U2 = Ubar[1]
            U3 = Ubar[2]

            s1 = self.limited_slope(U1)
            s2 = self.limited_slope(U2)
            s3 = self.limited_slope(U3)

            UL = np.empty((3, U1.size - 1))
            UR = np.empty((3, U1.size - 1))
            UL[0] = U1[:-1] + 0.5 * s1[:-1]
            UL[1] = U2[:-1] + 0.5 * s2[:-1]
            UL[2] = U3[:-1] + 0.5 * s3[:-1]
            UR[0] = U1[1:] - 0.5 * s1[1:]
            UR[1] = U2[1:] - 0.5 * s2[1:]
            UR[2] = U3[1:] - 0.5 * s3[1:]
            return UL, UR

        if self.reconstruction == "weno5_cons":
            UL = np.empty((3, Ubar.shape[1] - 1))
            UR = np.empty((3, Ubar.shape[1] - 1))
            for m in range(3):
                UL[m] = self.weno5_left_scalar(Ubar[m])
                UR[m] = self.weno5_right_scalar(Ubar[m])
            return UL, UR

        if self.reconstruction == "weno5_prim":
            rho, u, p, _ = self.consA_to_prim(Q, self.A_ext)
            rhoL = np.maximum(self.weno5_left_scalar(rho), 1e-10)
            rhoR = np.maximum(self.weno5_right_scalar(rho), 1e-10)
            uL = self.weno5_left_scalar(u)
            uR = self.weno5_right_scalar(u)
            pL = np.maximum(self.weno5_left_scalar(p), 1e-10)
            pR = np.maximum(self.weno5_right_scalar(p), 1e-10)
            UL = self.prim_to_cons(rhoL, uL, pL)
            UR = self.prim_to_cons(rhoR, uR, pR)
            return UL, UR

        raise ValueError(f"Unknown reconstruction '{self.reconstruction}'")

    # ------------------------------------------------------------
    # HLLC
    # ------------------------------------------------------------
    def safe_denom(self, x, eps=1e-14):
        y = x.copy()
        mask = np.abs(y) < eps
        y[mask] = np.where(y[mask] >= 0.0, eps, -eps)
        return y

    def hllc_flux(self, UL, UR):
        rhoL, uL, pL, EL = self.cons_to_prim(UL)
        rhoR, uR, pR, ER = self.cons_to_prim(UR)

        cL = self.sound_speed(rhoL, pL)
        cR = self.sound_speed(rhoR, pR)

        FL = np.empty_like(UL)
        FR = np.empty_like(UR)
        FL[0] = rhoL * uL
        FL[1] = rhoL * uL**2 + pL
        FL[2] = uL * (EL + pL)
        FR[0] = rhoR * uR
        FR[1] = rhoR * uR**2 + pR
        FR[2] = uR * (ER + pR)

        SL = np.minimum(uL - cL, uR - cR)
        SR = np.maximum(uL + cL, uR + cR)

        denom_SM = self.safe_denom(rhoL * (SL - uL) - rhoR * (SR - uR))
        SM = (pR - pL + rhoL * uL * (SL - uL) - rhoR * uR * (SR - uR)) / denom_SM

        pstarL = pL + rhoL * (SL - uL) * (SM - uL)
        pstarR = pR + rhoR * (SR - uR) * (SM - uR)
        pstar = 0.5 * (pstarL + pstarR)

        denomL = self.safe_denom(SL - SM)
        denomR = self.safe_denom(SR - SM)

        rhoStarL = rhoL * (SL - uL) / denomL
        rhoStarR = rhoR * (SR - uR) / denomR

        EStarL = ((SL - uL) * EL - pL * uL + pstar * SM) / denomL
        EStarR = ((SR - uR) * ER - pR * uR + pstar * SM) / denomR

        UStarL = np.empty_like(UL)
        UStarR = np.empty_like(UR)
        UStarL[0] = rhoStarL
        UStarL[1] = rhoStarL * SM
        UStarL[2] = EStarL
        UStarR[0] = rhoStarR
        UStarR[1] = rhoStarR * SM
        UStarR[2] = EStarR

        F = np.zeros_like(FL)
        maskL = SL >= 0.0
        maskSL = (SL < 0.0) & (SM >= 0.0)
        maskSR = (SM < 0.0) & (SR > 0.0)
        maskR = SR <= 0.0

        if np.any(maskL):
            F[:, maskL] = FL[:, maskL]
        if np.any(maskSL):
            F[:, maskSL] = FL[:, maskSL] + SL[maskSL] * (UStarL[:, maskSL] - UL[:, maskSL])
        if np.any(maskSR):
            F[:, maskSR] = FR[:, maskSR] + SR[maskSR] * (UStarR[:, maskSR] - UR[:, maskSR])
        if np.any(maskR):
            F[:, maskR] = FR[:, maskR]
        return F

    # ------------------------------------------------------------
    # RHS / stepping
    # ------------------------------------------------------------
    def source_term(self, Q):
        rho, u, p, _ = self.consA_to_prim(Q, self.A_ext)
        S = np.zeros_like(Q)
        S[1] = p * self.Ax_ext
        return S

    def max_wave_speed(self):
        Qp = self.Q[:, self.ng:self.ng + self.nx]
        rho, u, p, _ = self.consA_to_prim(Qp, self.A)
        c = self.sound_speed(rho, p)
        return np.max(np.abs(u) + c)

    def rhs(self, Q):
        self.apply_bc(Q)
        UL, UR = self.reconstruct_interface_states(Q)
        Fhat = self.hllc_flux(UL, UR)
        Ghat = self.Af_ext[1:-1] * Fhat

        R = np.zeros_like(Q)
        S = self.source_term(Q)
        i0 = self.ng
        i1 = self.ng + self.nx
        R[:, i0:i1] = -(Ghat[:, i0:i1] - Ghat[:, i0-1:i1-1]) / self.dx + S[:, i0:i1]
        return R

    def enforce_positivity(self):
        rho, u, p, _ = self.consA_to_prim(self.Q, self.A_ext)
        bad = (~np.isfinite(rho)) | (~np.isfinite(u)) | (~np.isfinite(p)) | (rho <= 1e-12) | (p <= 1e-12)
        if np.any(bad):
            good = ~bad
            if np.any(good):
                rho_ref = np.median(rho[good])
                u_ref = np.median(u[good])
                p_ref = np.median(p[good])
            else:
                rho_ref, u_ref, p_ref = 1.0, 0.0, 1.0
            rho[bad] = max(rho_ref, 1e-10)
            u[bad] = u_ref
            p[bad] = max(p_ref, 1e-10)

        rho = np.maximum(rho, 1e-10)
        p = np.maximum(p, 1e-10)
        self.Q = self.prim_to_consA(rho, u, p, self.A_ext)
        self.apply_bc(self.Q)

    def step_euler(self, dt):
        Q0 = self.Q.copy()
        self.Q = Q0 + dt * self.rhs(Q0)
        self.enforce_positivity()

    def step_rk3(self, dt):
        Q0 = self.Q.copy()

        k1 = self.rhs(Q0)
        self.Q = Q0 + dt * k1
        self.enforce_positivity()
        Q1 = self.Q.copy()

        k2 = self.rhs(Q1)
        self.Q = 0.75 * Q0 + 0.25 * (Q1 + dt * k2)
        self.enforce_positivity()
        Q2 = self.Q.copy()

        k3 = self.rhs(Q2)
        self.Q = (1.0 / 3.0) * Q0 + (2.0 / 3.0) * (Q2 + dt * k3)
        self.enforce_positivity()

    def step(self, dt):
        if self.time_integrator == "euler":
            self.step_euler(dt)
        elif self.time_integrator in ("rk3", "ssprk3"):
            self.step_rk3(dt)
        else:
            raise ValueError(f"Unknown time_integrator '{self.time_integrator}'")

    def set_sod(self, x0=0.5, rhoL=1.0, uL=0.0, pL=1.0, rhoR=0.125, uR=0.0, pR=0.1):
        rho = np.where(self.x_ext < x0, rhoL, rhoR)
        u = np.where(self.x_ext < x0, uL, uR)
        p = np.where(self.x_ext < x0, pL, pR)
        self.Q = self.prim_to_consA(rho, u, p, self.A_ext)
        self.apply_bc(self.Q)
        self.current_time = 0.0

    def check_state(self, step, t):
        Qp = self.Q[:, self.ng:self.ng + self.nx]
        rho, u, p, E = self.consA_to_prim(Qp, self.A)

        if not np.all(np.isfinite(rho)):
            raise RuntimeError(f"Non-finite density detected at step={step}, t={t}")
        if not np.all(np.isfinite(u)):
            raise RuntimeError(f"Non-finite velocity detected at step={step}, t={t}")
        if not np.all(np.isfinite(p)):
            raise RuntimeError(f"Non-finite pressure detected at step={step}, t={t}")

        if np.min(rho) <= 0.0:
            i = np.argmin(rho)
            raise RuntimeError(
            f"Negative density at step={step}, t={t}, i={i}, x={self.x[i]}, rho={rho[i]}"
            )
        if np.min(p) <= 0.0:
            i = np.argmin(p)
            raise RuntimeError(
                f"Negative pressure at step={step}, t={t}, i={i}, x={self.x[i]}, p={p[i]}"
            )

    def print_diagnostics(self, step, t, dt):
        Qp = self.Q[:, self.ng:self.ng + self.nx]
        rho, u, p, E = self.consA_to_prim(Qp, self.A)

        c = self.sound_speed(rho, p)
        wavespeed = np.abs(u) + c
        imax = np.argmax(wavespeed)

        print(
            f"step={step:7d}  "
            f"t={t:12.6e}  "
            f"dt={dt:12.6e}  "
            f"amax={wavespeed[imax]:12.6e}  "
            f"x_maxwave={self.x[imax]:10.6f}"
        )
        print(
            f"   rho:[{np.min(rho):12.4e}, {np.max(rho):12.4e}]   "
            f"u:[{np.min(u):12.4e}, {np.max(u):12.4e}]   "
            f"p:[{np.min(p):12.4e}, {np.max(p):12.4e}]"
        )

    def solution_change_norm(self, Qold):
        Qnew = self.Q[:, self.ng:self.ng + self.nx]
        Qref = Qold[:, self.ng:self.ng + self.nx]

        diff = Qnew - Qref
        denom = np.linalg.norm(Qref.ravel()) + 1e-14
        return np.linalg.norm(diff.ravel()) / denom


    def run(self, tfinal, max_steps=200000, output_every=20):
        t = 0.0
        step = 0

        while t < tfinal and step < max_steps:
            self.check_state(step, t)

            amax = self.max_wave_speed()
            if (not np.isfinite(amax)) or amax > 1e6:
                raise RuntimeError(f"Wave speed blow-up at step={step}, t={t}, amax={amax}")

            dt = self.cfl * self.dx / max(amax, 1e-14)
            if t + dt > tfinal:
                dt = tfinal - t

            Qold = self.Q.copy()

            self.step(dt)

            t += dt
            step += 1
            self.current_time = t

            if output_every and step % output_every == 0:
                self.print_diagnostics(step, t, dt)
                dQ = self.solution_change_norm(Qold)
                print(f"   rel_change={dQ:12.4e}")

        return t,step


    # ------------------------------------------------------------
    # Diagnostics / plotting
    # ------------------------------------------------------------
    def get_primitives(self):
        Qp = self.Q[:, self.ng:self.ng + self.nx]
        rho, u, p, E = self.consA_to_prim(Qp, self.A)
        c = self.sound_speed(rho, p)
        M = u / c
        e = p / ((self.gamma - 1.0) * rho)
        return {"x": self.x.copy(), "A": self.A.copy(), "rho": rho.copy(),
                "u": u.copy(), "p": p.copy(), "E": E.copy(), "e": e.copy(),
                "c": c.copy(), "M": M.copy()}


class NozzleSolver(Quasi1DEulerHLLC):
    """
    Quasi-1D nozzle flow solver.

    Inherits Quasi1DEulerHLLC and overrides only:
        area(x)            tanh nozzle geometry
        area_derivative(x) analytic dA/dx
        apply_bc(Q)        supersonic inlet + characteristic exit

    Parameters
    ----------
    nx              : interior cell count
    gamma           : ratio of specific heats
    cfl             : CFL number (0.4 is safe for WENO5 + SSP-RK3)
    reconstruction  : 'weno5_cons' | 'weno5_prim' | 'muscl' | 'first_order'
    time_integrator : 'rk3' | 'euler'
    p_exit          : back-pressure imposed at the subsonic exit (0.7224).
                      This is the only physical input needed; rho and u at
                      the exit are recovered from the interior solution via
                      the two outgoing Riemann invariants (R+ and entropy).
    """

    # Inlet primitive state (supersonic, M ~ 1.26)
    RHO_IN = 0.502
    U_IN   = 1.299
    P_IN   = 0.3809

    # Pre-computed isentropic constants for ghost cell extrapolation
    _S_IN  = P_IN / RHO_IN**1.4          # inlet entropy (pre-shock, conserved)
    _H_IN  = 1.4/0.4*P_IN/RHO_IN + 0.5*U_IN**2  # total enthalpy (conserved everywhere)

    def _isentropic_rho(self, x: float) -> float:
        """
        Compute rho at position x on the isentropic (pre-shock) branch.
        Solves: gamma/(gamma-1)*p/rho + u^2/2 = H_in  with  p = s_in*rho^gamma
        and     rho*u*A = mf  (mass flux conservation).
        Uses Newton's method starting from the inlet density.
        """
        mf   = self.RHO_IN * self.U_IN * self.area(np.array([0.0]))[0]
        A_x  = float(self.area(np.array([x]))[0])
        g    = self.gamma; gm1 = g - 1.0

        def eq(rho: float) -> float:
            u = mf / (rho * A_x)
            p = self._S_IN * rho**g
            return g/gm1 * p/rho + 0.5*u**2 - self._H_IN

        # Newton's method from inlet density
        rho = self.RHO_IN
        for _ in range(50):
            f  = eq(rho)
            if abs(f) < 1e-13:
                break
            dr = 1e-8 * rho
            df = (eq(rho + dr) - eq(rho - dr)) / (2.0 * dr)
            if abs(df) < 1e-300:
                break
            rho = max(rho - f/df, 1e-10)
        return rho

    def __init__(
        self,
        nx=200,
        gamma=1.4,
        cfl=0.4,
        reconstruction="weno5_cons",
        time_integrator="rk3",
        p_exit=0.7224,
        right_bc_type="subsonic_pressure_constant",
    ):
        self.p_exit = p_exit
        self.right_bc_type = str(right_bc_type).lower()

        # bc_type passed to base __init__ is irrelevant because apply_bc
        # is fully overridden below.
        super().__init__(
            nx=nx,
            xlim=(0.0, 10.0),
            gamma=gamma,
            cfl=cfl,
            ng=3,
            reconstruction=reconstruction,
            time_integrator=time_integrator,
            bc_type="transmissive",
        )

        # Time-independent data used at every RK stage. These are safe to
        # precompute because the grid, geometry, and inlet ghost-cell positions
        # do not change during a run.
        self._refresh_static_cache()

    @staticmethod
    def _cellavg5_point_weights(xi_phys: float) -> np.ndarray:
        """
        Conservative 5-point finite-volume reconstruction weights.

        Given cell averages qbar_{i-2},...,qbar_{i+2} over uniform cells,
        return coefficients c such that

            q(x_i + xi_phys*dx) = sum_{k=-2}^2 c_k qbar_{i+k}

        is exact for polynomials through degree 4.  This is not ordinary
        Lagrange interpolation of point values at cell centers.
        """
        x = float(xi_phys)
        offsets = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
        M = np.empty((5, 5), dtype=float)
        rhs = np.empty(5, dtype=float)
        left = offsets - 0.5
        right = offsets + 0.5
        for m in range(5):
            rhs[m] = x**m
            mp1 = m + 1
            M[m, :] = (right**mp1 - left**mp1) / mp1
        return np.linalg.solve(M, rhs)

    def _compute_left_ghost_Q(self) -> np.ndarray:
        """Precompute the left ghost-cell averages Q=A*U."""
        xi_g, w_g = np.polynomial.legendre.leggauss(3)
        Qg = np.empty((3, self.ng))
        mf = self.RHO_IN * self.U_IN * self.area(np.array([0.0]))[0]

        for k in range(self.ng):
            x_gc = self.x_ext[k]
            xq = x_gc + 0.5 * self.dx * xi_g
            rho_q = np.array([self._isentropic_rho(float(xqk)) for xqk in xq])
            A_q = self.area(xq)
            u_q = mf / (rho_q * A_q)
            p_q = self._S_IN * rho_q**self.gamma
            E_q = p_q / (self.gamma - 1.0) + 0.5 * rho_q * u_q**2

            Qg[:, k] = 0.5 * np.array([
                np.dot(w_g, A_q * rho_q),
                np.dot(w_g, A_q * rho_q * u_q),
                np.dot(w_g, A_q * E_q),
            ])

        return Qg

    def _refresh_static_cache(self) -> None:
        """Precompute geometry and interpolation data reused every stage."""
        self.A_avg_ext = self._area_avg_ext()
        self._P_GL_COEFFS = np.array([
            self._cellavg5_point_weights(0.5 * xi) for xi in self._GL_XI
        ])
        self._left_ghost_Q = self._compute_left_ghost_Q()

    # =========================================================================
    # Geometry  (override base class stubs)
    # =========================================================================

    def area(self, x):
        """A(x) = 1.398 + 0.347 * tanh(0.8*x - 4)"""
        x = np.asarray(x, dtype=float)
        return 1.398 + 0.347 * np.tanh(0.8 * x - 4.0)

    def area_derivative(self, x):
        """dA/dx = 0.347 * 0.8 / cosh^2(0.8*x - 4)"""
        x = np.asarray(x, dtype=float)
        return 0.347 * 0.8 / np.cosh(0.8 * x - 4.0) ** 2

    # =========================================================================
    # Boundary conditions  (override base class)
    # =========================================================================

    @staticmethod
    def _right_extrapolation_coeffs() -> np.ndarray:
        """
        Fifth-order finite-volume extrapolation coefficients for the three
        right ghost-cell averages from the last five interior cell averages.

        If the last five interior cell averages are

            q_{N-5}, q_{N-4}, q_{N-3}, q_{N-2}, q_{N-1},

        then the ghost averages q_N, q_{N+1}, q_{N+2} are obtained from
        the rows below.  These are cell-average extrapolation weights, not
        point-value extrapolation weights.  They preserve constants exactly
        and are fourth-degree exact, hence fifth-order for smooth data.
        """
        return np.array([
            [ 1.0,  -5.0,  10.0, -10.0,  5.0],
            [ 5.0, -24.0,  45.0, -40.0, 15.0],
            [15.0, -70.0, 126.0,-105.0, 35.0],
        ])

    def _fill_right_supersonic_outflow(self, Q: np.ndarray) -> None:
        """
        Supersonic outflow: impose no physical data.

        Fill the right ghost cells by high-order extrapolation of the evolved
        finite-volume variable Q=A*U.  This is the appropriate WENO5 boundary
        closure when all characteristics leave the computational domain.
        """
        ng = self.ng
        if ng != 3:
            raise ValueError("This fifth-order right outflow extrapolation assumes ng=3.")
        C = self._right_extrapolation_coeffs()  # shape (3 ghosts, 5 interior cells)
        q_stencil = Q[:, ng + self.nx - 5 : ng + self.nx]  # (3 vars, 5 cells)
        Q[:, ng + self.nx : ng + self.nx + ng] = q_stencil @ C.T


    @staticmethod
    def _cellavg_point_weights_general(x_eval: float, offsets: np.ndarray) -> np.ndarray:
        """
        Conservative finite-volume weights for evaluating q(x_eval) from
        cell averages on a shifted stencil.  Coordinates are measured in
        units of dx relative to the last interior cell center.
        """
        offsets = np.asarray(offsets, dtype=float)
        n = offsets.size
        M = np.empty((n, n), dtype=float)
        rhs = np.empty(n, dtype=float)
        left = offsets - 0.5
        right = offsets + 0.5
        x = float(x_eval)
        for m in range(n):
            rhs[m] = x**m
            mp1 = m + 1
            M[m, :] = (right**mp1 - left**mp1) / mp1
        return np.linalg.solve(M, rhs)

    @staticmethod
    def _point_lagrange_weights(x_eval: float, offsets: np.ndarray) -> np.ndarray:
        """Point-value Lagrange interpolation/extrapolation weights."""
        offsets = np.asarray(offsets, dtype=float)
        x = float(x_eval)
        n = offsets.size
        w = np.ones(n, dtype=float)
        for j in range(n):
            for k in range(n):
                if k != j:
                    w[j] *= (x - offsets[k]) / (offsets[j] - offsets[k])
        return w

    def _fill_right_subsonic_pressure_high_order(self, Q: np.ndarray) -> None:
        """
        High-order subsonic pressure outflow.

        For u>0 subsonic outflow, one characteristic enters from the right.
        We impose p_exit at the outlet face, while extrapolating outgoing
        invariants R+ = u + 2c/(gamma-1) and entropy s = p/rho^gamma from
        the last five interior cells.  Ghost values are stored as FV averages
        of Q=A*U via Gauss quadrature.
        """
        ng = self.ng
        if ng != 3:
            raise ValueError("This high-order subsonic outflow assumes ng=3.")

        i_last = ng + self.nx - 1
        offsets = np.array([-4.0, -3.0, -2.0, -1.0, 0.0])
        idx = np.arange(i_last - 4, i_last + 1)
        Qbar_st = Q[:, idx]

        # Reconstruct point values of Q at the five interior cell centers from
        # the same five FV cell averages.  This avoids Qbar/A point-value errors.
        Qpt = np.empty((3, 5), dtype=Q.dtype)
        for j, xj in enumerate(offsets):
            w = self._cellavg_point_weights_general(float(xj), offsets)
            Qpt[:, j] = Qbar_st @ w

        x_nodes = self.x_ext[i_last] + offsets * self.dx
        A_nodes = self.area(x_nodes)
        rho = np.maximum(Qpt[0] / A_nodes, 1.0e-14)
        mom = Qpt[1] / A_nodes
        E   = Qpt[2] / A_nodes
        u = mom / rho
        p_nodes = (self.gamma - 1.0) * (E - 0.5 * rho * u**2)
        p_nodes = np.maximum(p_nodes, 1.0e-14)
        c = self.sound_speed(rho, p_nodes)
        Rplus_nodes = u + 2.0 * c / (self.gamma - 1.0)
        s_nodes = p_nodes / rho**self.gamma

        # Pressure polynomial is shifted so that p at the outlet face is p_exit.
        w_face = self._point_lagrange_weights(0.5, offsets)
        p_shift = self.p_exit - float(np.dot(w_face, p_nodes))

        xi_g, w_g = np.polynomial.legendre.leggauss(5)
        for k in range(ng):
            xi_q = (1.0 + k) + 0.5 * xi_g
            xq = self.x_ext[i_last] + xi_q * self.dx
            A_q = self.area(xq)

            Rq = np.empty_like(xi_q)
            sq = np.empty_like(xi_q)
            pq = np.empty_like(xi_q)
            for m, xirel in enumerate(xi_q):
                w = self._point_lagrange_weights(float(xirel), offsets)
                Rq[m] = np.dot(w, Rplus_nodes)
                sq[m] = max(np.dot(w, s_nodes), 1.0e-14)
                pq[m] = max(np.dot(w, p_nodes) + p_shift, 1.0e-14)

            rho_q = (pq / sq) ** (1.0 / self.gamma)
            c_q = self.sound_speed(rho_q, pq)
            u_q = Rq - 2.0 * c_q / (self.gamma - 1.0)
            E_q = pq / (self.gamma - 1.0) + 0.5 * rho_q * u_q**2

            Q[:, i_last + 1 + k] = 0.5 * np.array([
                np.dot(w_g, A_q * rho_q),
                np.dot(w_g, A_q * rho_q * u_q),
                np.dot(w_g, A_q * E_q),
            ])

    def apply_bc(self, Q):
        """
        Left ghosts  (inlet) : supersonic inflow.
            All three characteristics enter from the left, so all three
            conserved variables are fixed to the inlet primitive state.

        Right ghosts (exit)  : subsonic outflow, back-pressure specified.
            For a subsonic exit exactly one characteristic enters from the
            right.  We impose p_exit (the back-pressure) and recover rho
            and u from the two outgoing characteristics:

              R+  = u + 2c/(gamma-1)   extrapolated from last interior cell
              s   = p / rho^gamma       extrapolated from last interior cell

            Given p_exit and s, rho_e = (p_exit/s)^(1/gamma).
            Given rho_e and R+, c_e = sqrt(gamma*p_exit/rho_e),
              then u_e = R+ - 2*c_e/(gamma-1).

            This way rho and u at the exit emerge entirely from the interior
            solution; only the back-pressure p_exit is an external input.

        Q is the full extended array of shape (3, nx + 2*ng),
        stored as Q = A * U where U = [rho, rho*u, E].
        """
        ng = self.ng

        # ── left ghosts: precomputed exact isentropic ghost-cell averages ─────
        # These depend only on the fixed grid and inlet state, not on the evolving
        # solution. Avoid repeated GL quadrature and Newton solves at every RK
        # stage by copying the cached values.
        if not hasattr(self, "_left_ghost_Q"):
            self._refresh_static_cache()
        Q[:, :ng] = self._left_ghost_Q

        # ── right ghosts ─────────────────────────────────────────────────────
        # For supersonic outflow all characteristics leave the domain, so no
        # thermodynamic quantity should be imposed.  Use high-order FV
        # extrapolation of Q=A*U into the ghost cells.
        if self.right_bc_type in ("supersonic_outflow", "supersonic", "extrapolate"):
            self._fill_right_supersonic_outflow(Q)
            return

        # For a normal-shock nozzle whose exit is subsonic, impose one scalar
        # condition: the back pressure p_exit.  The default path now uses a
        # high-order characteristic ghost fill; the old constant-state fill is
        # retained as an explicit diagnostic option.
        if self.right_bc_type in ("subsonic_pressure", "pressure", "back_pressure", "subsonic_pressure_ho"):
            self._fill_right_subsonic_pressure_high_order(Q)
            return

        if self.right_bc_type in ("subsonic_pressure_constant", "constant_pressure"):
            # Old low-order constant ghost-state fill retained for comparison.
            i_last = ng + self.nx - 1
            A_i    = self.A_ext[i_last]
            rho_i, u_i, p_i, _ = self.consA_to_prim(
                Q[:, i_last : i_last + 1], np.array([A_i])
            )
            rho_i = float(rho_i[0]); u_i = float(u_i[0]); p_i = float(p_i[0])
            c_i = float(self.sound_speed(np.array([rho_i]), np.array([p_i]))[0])
            R_plus = u_i + 2.0 * c_i / (self.gamma - 1.0)
            s_i = p_i / max(rho_i, 1e-14) ** self.gamma
            rho_e = max((self.p_exit / max(s_i, 1e-14)) ** (1.0 / self.gamma), 1e-12)
            c_e = float(self.sound_speed(np.array([rho_e]), np.array([self.p_exit]))[0])
            u_e = R_plus - 2.0 * c_e / (self.gamma - 1.0)
            A_right = self.A_ext[ng + self.nx :]
            Q[:, ng + self.nx :] = self.prim_to_consA(
                np.full(ng, rho_e), np.full(ng, u_e), np.full(ng, self.p_exit), A_right
            )
            return

        raise ValueError(f"Unknown right_bc_type '{self.right_bc_type}'")

    # =========================================================================
    # Initial condition
    # =========================================================================

    def set_uniform_ic(self):
        """
        Fill the entire extended domain (including ghost cells) with the
        inlet supersonic state.  The characteristic exit BC will then drive
        the solution toward the shocked steady state.
        """
        n = self.x_ext.size
        self.Q = self.prim_to_consA(
            np.full(n, self.RHO_IN),
            np.full(n, self.U_IN),
            np.full(n, self.P_IN),
            self.A_ext,
        )
        self.apply_bc(self.Q)
        self.current_time = 0.0


    # =========================================================================
    # Geometry helpers
    # =========================================================================

    def _area_avg_ext(self) -> np.ndarray:
        """
        Cell-average of A(x) over each extended cell [x-dx/2, x+dx/2].

        For the tanh profile A(x) = 1.398 + 0.347*tanh(0.8x-4), the
        antiderivative is (1/0.8)*log(cosh(0.8x-4)), giving:

            A_avg_i = 1.398 + 0.347/(0.8*dx) * [log(cosh(0.8*xR-4))
                                                - log(cosh(0.8*xL-4))]

        Subclasses with a different geometry must override this method.
        """
        xL = self.x_ext - 0.5 * self.dx
        xR = self.x_ext + 0.5 * self.dx
        return (1.398
                + (0.347 / (0.8 * self.dx))
                * (np.log(np.cosh(0.8 * xR - 4.0))
                   - np.log(np.cosh(0.8 * xL - 4.0))))

    # =========================================================================
    # Reconstruction  (override base class to handle varying A)
    # =========================================================================

    def reconstruct_interface_states(self, Q):
        """
        Reconstruct interface states for the variable-area finite-volume state.

        The evolved unknown is the cell average of Q = A(x) U.  The previous
        version first formed Ubar = Qbar / Abar and then reconstructed Ubar.
        That is only second-order accurate because

            <A U> != <A> <U>

        for varying A(x).  Here we instead reconstruct the evolved conservative
        quantity Q = A U directly to the interface, then divide by the exact
        face area A_{i+1/2}.  The Riemann solver still receives the usual
        per-unit-area conserved variables U = [rho, rho*u, E].
        """
        # ── weno5_prim: keep the existing primitive option unchanged.
        # It is mainly a diagnostic option; the production high-order path is
        # weno5_cons below, which reconstructs Q=A*U directly.
        if self.reconstruction == "weno5_prim":
            rho, u, p, _ = self.consA_to_prim(Q, self.A_ext)
            rhoL = np.maximum(self.weno5_left_scalar(rho),  1e-10)
            rhoR = np.maximum(self.weno5_right_scalar(rho), 1e-10)
            uL   = self.weno5_left_scalar(u)
            uR   = self.weno5_right_scalar(u)
            pL   = np.maximum(self.weno5_left_scalar(p),    1e-10)
            pR   = np.maximum(self.weno5_right_scalar(p),   1e-10)
            UL   = self.prim_to_cons(rhoL, uL, pL)
            UR   = self.prim_to_cons(rhoR, uR, pR)
            return UL, UR

        # Face areas corresponding to the interfaces returned by the scalar
        # reconstructors.  If Q has n cell values, there are n-1 cell-to-cell
        # interfaces, indexed by self.Af_ext[1:-1] in rhs().
        Aface = self.Af_ext[1:-1]

        if self.reconstruction == "first_order":
            QL = Q[:, :-1].copy()
            QR = Q[:, 1:].copy()
            return QL / Aface[None, :], QR / Aface[None, :]

        if self.reconstruction == "muscl":
            s0 = self.limited_slope(Q[0])
            s1 = self.limited_slope(Q[1])
            s2 = self.limited_slope(Q[2])
            QL = np.empty((3, Q.shape[1] - 1))
            QR = np.empty((3, Q.shape[1] - 1))
            QL[0] = Q[0, :-1] + 0.5 * s0[:-1]
            QL[1] = Q[1, :-1] + 0.5 * s1[:-1]
            QL[2] = Q[2, :-1] + 0.5 * s2[:-1]
            QR[0] = Q[0, 1:]  - 0.5 * s0[1:]
            QR[1] = Q[1, 1:]  - 0.5 * s1[1:]
            QR[2] = Q[2, 1:]  - 0.5 * s2[1:]
            return QL / Aface[None, :], QR / Aface[None, :]

        if self.reconstruction == "weno5_cons":
            QL = np.empty((3, Q.shape[1] - 1))
            QR = np.empty((3, Q.shape[1] - 1))
            for m in range(3):
                QL[m] = self.weno5_left_scalar(Q[m])
                QR[m] = self.weno5_right_scalar(Q[m])
            return QL / Aface[None, :], QR / Aface[None, :]

        raise ValueError(f"Unknown reconstruction '{self.reconstruction}'")

    # =========================================================================
    # Source term  (override base class to use high-order quadrature)
    # =========================================================================

    # 3-point Gauss-Legendre nodes and weights on [-1, 1]
    # Exact for polynomials up to degree 5 -- matches WENO5 spatial order.
    _GL_XI = np.array([-np.sqrt(3.0/5.0), 0.0, np.sqrt(3.0/5.0)])
    _GL_W  = np.array([5.0/9.0, 8.0/9.0, 5.0/9.0])

    def source_term(self, Q):
        """
        Source term  S = [0, p*dA/dx, 0]  integrated over each cell using
        3-point Gauss-Legendre quadrature.

        The base-class implementation uses the rectangle rule:
            S[1,i] = p(x_i) * dA/dx(x_i)
        which is 2nd-order accurate and limits the global order to O(dx^2)
        even when WENO5 reconstruction is used.

        Here we integrate:
            S[1,i] = (1/dx) * integral_{x_{i-1/2}}^{x_{i+1/2}} p(x) * dA/dx(x) dx
                   ≈ sum_q  w_q * p(x_{i,q}) * dA/dx(x_{i,q})

        where x_{i,q} = x_i + (dx/2) * xi_q  are the quadrature points.

        p at quadrature points is obtained by reconstructing the evolved
        finite-volume variable Q=A*U to the same points, dividing by A(x_q),
        and applying the EOS. This keeps the source reconstruction consistent
        with the Q-reconstruction used by the flux operator.

        For the momentum equation only -- mass and energy source terms are zero.
        """
        ng  = self.ng
        S   = np.zeros_like(Q)

        # Interior slice indices
        i0 = ng
        i1 = ng + self.nx

        # Quadrature points for each interior cell: shape (nx, 3), with
        # x_iq = x_i + (dx/2)*xi_q.
        xi_q = self._GL_XI
        xq = self.x_ext[i0:i1, None] + 0.5 * self.dx * xi_q[None, :]

        # dA/dx and A at quadrature points are evaluated analytically.
        dAdx_q = self.area_derivative(xq)
        A_q = self.area(xq)

        if self.reconstruction in ("weno5_cons", "weno5_prim"):
            # Reconstruct the evolved finite-volume quantity Q=A*U itself
            # from cell averages to each source quadrature point.  This avoids
            # the second-order operation Qbar/A(x_i), and also avoids building
            # pressure from cell-centered primitive values.
            if not hasattr(self, "_P_GL_COEFFS"):
                self._refresh_static_cache()
            C = self._P_GL_COEFFS   # shape (3,5): quadrature node, stencil index

            Qq = np.empty((3, self.nx, 3), dtype=Q.dtype)
            for m in range(3):
                qm2 = Q[m, i0-2:i0-2+self.nx]
                qm1 = Q[m, i0-1:i0-1+self.nx]
                q0  = Q[m, i0  :i0  +self.nx]
                qp1 = Q[m, i0+1:i0+1+self.nx]
                qp2 = Q[m, i0+2:i0+2+self.nx]
                Qq[m] = (
                    C[:, 0][None, :] * qm2[:, None]
                    + C[:, 1][None, :] * qm1[:, None]
                    + C[:, 2][None, :] * q0[:, None]
                    + C[:, 3][None, :] * qp1[:, None]
                    + C[:, 4][None, :] * qp2[:, None]
                )

            # Convert reconstructed Q=A*U to per-unit-area U at the same
            # quadrature points, then compute p from the EOS.
            rho_q = Qq[0] / A_q
            mom_q = Qq[1] / A_q
            E_q   = Qq[2] / A_q
            u_q   = mom_q / np.maximum(rho_q, 1.0e-14)
            pq    = (self.gamma - 1.0) * (E_q - 0.5 * rho_q * u_q**2)
            pq    = np.maximum(pq, 1.0e-14)

        else:
            # Lower-order diagnostic paths.
            rho_ext, u_ext, p_ext, _ = self.consA_to_prim(Q, self.A_ext)
            pq = p_ext[i0:i1, None] * np.ones((1, 3))

        # Gauss-Legendre sum:
        #   integral_{-1}^{1} f(xi) dxi ≈ sum_q w_q * f(xi_q)
        # Mapped to physical cell [x-dx/2, x+dx/2]:
        #   integral = (dx/2) * sum_q w_q * f_q
        # Source term = cell average = integral / dx = 0.5 * sum_q w_q * f_q
        S[1, i0:i1] = 0.5 * np.einsum('iq,q->i', pq * dAdx_q, self._GL_W)

        return S

    # =========================================================================
    # Run loop with nozzle-specific output
    # =========================================================================

    def run_nozzle(
        self,
        tfinal=300.0,
        max_steps=500_000,
        output_every=2000,
        steady_tol=1e-8,
    ):
        """
        March in time until tfinal or until the relative solution change
        per step drops below steady_tol.

        Prints a one-line summary every output_every steps showing shock
        position, exit density, exit Mach, mass-flux variation, and the
        relative change norm used for the steady-state test.

        Returns
        -------
        t       : final time reached
        nsteps  : number of steps taken
        """
        t    = 0.0
        step = 0

        print(
            f"\n{'step':>8}  {'t':>9}  {'dt':>10}  "
            f"{'shock_x':>8}  {'rho_exit':>9}  {'M_exit':>7}  "
            f"{'mf_var%':>8}  {'rel_dQ':>10}"
        )
        print("-" * 85)

        while t < tfinal and step < max_steps:

            self.check_state(step, t)

            amax = self.max_wave_speed()
            if not np.isfinite(amax) or amax > 1e8:
                raise RuntimeError(
                    f"Wave-speed blow-up: step={step}  t={t:.3f}  amax={amax:.3e}"
                )

            dt = self.cfl * self.dx / max(amax, 1e-14)
            dt = min(dt, tfinal - t)

            Qold = self.Q.copy()
            self.step(dt)
            t    += dt
            step += 1
            self.current_time = t

            if output_every and step % output_every == 0:
                dQ = self.solution_change_norm(Qold)
                self._print_row(step, t, dt, dQ)

                if dQ < steady_tol:
                    print(
                        f"\n  Steady state reached  "
                        f"(rel_dQ = {dQ:.3e} < tol = {steady_tol:.0e})"
                    )
                    break

        return t, step

    def _print_row(self, step, t, dt, dQ):
        """One diagnostic line per output interval."""
        V   = self.get_primitives()
        rho = V["rho"]; u = V["u"]; p = V["p"]; M = V["M"]
        mf  = rho * u * self.A

        dp   = np.abs(np.diff(p))
        i_sh = int(np.argmax(dp))
        x_sh = 0.5 * (self.x[i_sh] + self.x[min(i_sh + 1, self.nx - 1)])
        mf_var = 100.0 * (mf.max() - mf.min()) / (mf.mean() + 1e-14)

        print(
            f"{step:>8d}  {t:>9.2f}  {dt:>10.3e}  "
            f"{x_sh:>8.3f}  {rho[-1]:>9.4f}  {M[-1]:>7.4f}  "
            f"{mf_var:>8.2f}  {dQ:>10.3e}"
        )

    def print_final_summary(self):
        """Print a concise summary of the converged solution."""
        V   = self.get_primitives()
        rho = V["rho"]; u = V["u"]; p = V["p"]; M = V["M"]
        mf  = rho * u * self.A

        dp   = np.abs(np.diff(p))
        i_sh = int(np.argmax(dp))
        x_sh = 0.5 * (self.x[i_sh] + self.x[min(i_sh + 1, self.nx - 1)])
        mf_var = 100.0 * (mf.max() - mf.min()) / (mf.mean() + 1e-14)

        print("\n── Converged solution ───────────────────────────────────────")
        print(f"  Shock location   x = {x_sh:.3f}      (exact: 5.000)")
        print(f"  Exit density       = {rho[-1]:.4f}    (exact: 0.752, not imposed)")
        print(f"  Exit pressure      = {p[-1]:.4f}    (imposed back-pressure)")
        print(f"  Exit Mach          = {M[-1]:.4f}     (expect subsonic < 1)")
        print(f"  Mass flux inlet    = {mf[0]:.5f}")
        print(f"  Mass flux exit     = {mf[-1]:.5f}")
        print(f"  Mass flux var.     = {mf_var:.2f}%")


GAMMA = 1.4
GM1 = GAMMA - 1.0
GP1 = GAMMA + 1.0

# Shocked nozzle setup: shock at x=5 when p_exit=0.7224
RHO_IN = 0.502
U_IN = 1.299
P_IN = 0.3809
P_EXIT = 0.7224

XMIN, XMAX = 0.0, 10.0
X_SHOCK = 5.0
X_PRE = 2.0
X_POST = 7.0


def area(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return 1.398 + 0.347 * np.tanh(0.8 * x - 4.0)


_mf = RHO_IN * U_IN * float(area(np.array([0.0]))[0])
_s_in = P_IN / RHO_IN**GAMMA
_H_in = GAMMA / GM1 * P_IN / RHO_IN + 0.5 * U_IN**2


def _isentropic_supersonic_rho(x: float) -> float:
    Ax = float(area(np.array([x]))[0])

    def f(rho: float) -> float:
        u = _mf / (rho * Ax)
        p = _s_in * rho**GAMMA
        return GAMMA / GM1 * p / rho + 0.5 * u**2 - _H_in

    rs = np.linspace(0.01, RHO_IN + 0.05, 600)
    vals = np.array([f(float(r)) for r in rs])
    idx = np.where(vals[:-1] * vals[1:] < 0.0)[0]
    if idx.size == 0:
        raise RuntimeError(f"No supersonic root at x={x:.6g}")
    return brentq_float(f, float(rs[idx[0]]), float(rs[idx[0] + 1]))


# Post-shock constants for a normal shock at x=5.
_rho1 = _isentropic_supersonic_rho(X_SHOCK)
_Ash = float(area(np.array([X_SHOCK]))[0])
_u1 = _mf / (_rho1 * _Ash)
_p1 = _s_in * _rho1**GAMMA
_M1 = _u1 / np.sqrt(GAMMA * _p1 / _rho1)
_p2 = _p1 * (2.0 * GAMMA * _M1**2 - GM1) / GP1
_rho2 = _rho1 * GP1 * _M1**2 / (GM1 * _M1**2 + 2.0)
_u2 = _mf / (_rho2 * _Ash)
_s2 = _p2 / _rho2**GAMMA
_H2 = GAMMA / GM1 * _p2 / _rho2 + 0.5 * _u2**2


def _isentropic_subsonic_postshock_rho(x: float) -> float:
    Ax = float(area(np.array([x]))[0])

    def f(rho: float) -> float:
        u = _mf / (rho * Ax)
        p = _s2 * rho**GAMMA
        return GAMMA / GM1 * p / rho + 0.5 * u**2 - _H2

    return brentq_float(f, 0.35, 2.5)


def exact_solution_shocked(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x = np.asarray(x, dtype=float)
    rho = np.empty_like(x)
    p = np.empty_like(x)
    A = area(x)
    flat = x.ravel()
    rho_flat = rho.ravel()
    p_flat = p.ravel()
    for i, xi in enumerate(flat):
        if xi <= X_SHOCK:
            r = _isentropic_supersonic_rho(float(xi))
            rho_flat[i] = r
            p_flat[i] = _s_in * r**GAMMA
        else:
            r = _isentropic_subsonic_postshock_rho(float(xi))
            rho_flat[i] = r
            p_flat[i] = _s2 * r**GAMMA
    rho = rho_flat.reshape(x.shape)
    p = p_flat.reshape(x.shape)
    u = _mf / (rho * A)
    M = u / np.sqrt(GAMMA * p / rho)
    return rho, u, p, M


# ----- FV average to cell-center point reconstruction -----
def cellavg5_point_weights(xi_phys: float = 0.0) -> np.ndarray:
    x = float(xi_phys)
    offsets = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    left = offsets - 0.5
    right = offsets + 0.5
    M = np.empty((5, 5), dtype=float)
    rhs = np.empty(5, dtype=float)
    for m in range(5):
        rhs[m] = x**m
        M[m, :] = (right ** (m + 1) - left ** (m + 1)) / (m + 1)
    return np.linalg.solve(M, rhs)


def primitives_cell_average(solver: NozzleSolver) -> dict[str, np.ndarray]:
    Qp = solver.Q[:, solver.ng : solver.ng + solver.nx]
    rho, u, p, E = solver.consA_to_prim(Qp, solver.A)
    c = solver.sound_speed(rho, p)
    return {"x": solver.x.copy(), "rho": rho.copy(), "u": u.copy(), "p": p.copy(), "M": (u / c).copy()}


def primitives_pointwise_fv5(solver: NozzleSolver) -> dict[str, np.ndarray]:
    """Fifth-order point values at x_i from FV averages of Q=A U."""
    Q = solver.Q
    ng, nx = solver.ng, solver.nx
    i0, i1 = ng, ng + nx
    c = cellavg5_point_weights(0.0)
    Qc = (
        c[0] * Q[:, i0 - 2 : i1 - 2]
        + c[1] * Q[:, i0 - 1 : i1 - 1]
        + c[2] * Q[:, i0 : i1]
        + c[3] * Q[:, i0 + 1 : i1 + 1]
        + c[4] * Q[:, i0 + 2 : i1 + 2]
    )
    Uc = Qc / solver.A[None, :]
    rho, u, p, E = solver.cons_to_prim(Uc)
    c_sound = solver.sound_speed(rho, p)
    return {"x": solver.x.copy(), "rho": rho.copy(), "u": u.copy(), "p": p.copy(), "M": (u / c_sound).copy()}


def rhs_smooth_norm(solver: NozzleSolver) -> float:
    """RHS Linf excluding boundaries and the shock neighborhood."""
    R = solver.rhs(solver.Q.copy())
    ng = solver.ng
    Rint = R[:, ng : ng + solver.nx]
    mask = (solver.x < X_PRE) | (solver.x > X_POST)
    return float(np.max(np.abs(Rint[:, mask])))


def shock_diagnostics(solver: NozzleSolver) -> tuple[float, float, float]:
    V = primitives_cell_average(solver)
    p = V["p"]
    M = V["M"]
    dp = np.abs(np.diff(p))
    ish = int(np.argmax(dp))
    xsh = 0.5 * (solver.x[ish] + solver.x[min(ish + 1, solver.nx - 1)])
    return float(xsh), float(M[-1]), float(p[-1])


def run_grid(nx: int, tfinal: float, cfl: float, progress_every: int, steady_tol: float) -> dict[str, np.ndarray | float | int]:
    print(f"  N={nx:4d}  dx={(XMAX-XMIN)/nx:.5f}  running to t={tfinal:g}...", flush=True)
    solver = NozzleSolver(
        nx=nx,
        cfl=cfl,
        reconstruction="weno5_cons",
        time_integrator="rk3",
        p_exit=P_EXIT,
        right_bc_type="subsonic_pressure_constant",  # stable characteristic pressure outflow
    )
    solver.set_uniform_ic()

    t = 0.0
    step = 0
    last_r = np.nan
    while t < tfinal:
        amax = solver.max_wave_speed()
        dt = min(solver.cfl * solver.dx / max(amax, 1.0e-14), tfinal - t)
        Qold = solver.Q.copy()
        solver.step(dt)
        t += dt
        step += 1

        if progress_every and (step % progress_every == 0 or t >= tfinal):
            rel = solver.solution_change_norm(Qold)
            last_r = rhs_smooth_norm(solver)
            xsh, Mexit, pexit = shock_diagnostics(solver)
            print(
                f"    step={step:7d} t={t:10.4e} dt={dt:10.3e} "
                f"rel_dQ={rel:10.3e} Rsmooth={last_r:10.3e} "
                f"xshock={xsh:7.4f} Mexit={Mexit:7.4f} pexit={pexit:9.5f}",
                flush=True,
            )
            # In shocked flow, do not require the shock-local residual to vanish.
            if steady_tol > 0.0 and last_r < steady_tol:
                break

    Vpt = primitives_pointwise_fv5(solver)
    Vcell = primitives_cell_average(solver)
    rho_ex, u_ex, p_ex, M_ex = exact_solution_shocked(Vpt["x"])
    return {
        "nx": nx,
        "dx": solver.dx,
        "x": Vpt["x"],
        "rho": Vpt["rho"],
        "p": Vpt["p"],
        "M": Vpt["M"],
        "rho_cell": Vcell["rho"],
        "p_cell": Vcell["p"],
        "rho_ex": rho_ex,
        "p_ex": p_ex,
        "M_ex": M_ex,
        "steps": step,
        "Rsmooth": last_r,
    }


def l1(num: np.ndarray, exact: np.ndarray, mask: np.ndarray) -> float:
    return float(np.mean(np.abs(num[mask] - exact[mask])))


def rate(ec: float, ef: float, dxc: float, dxf: float) -> float:
    return float(np.log(ec / ef) / np.log(dxc / dxf))


def print_error_table(data: list[dict[str, np.ndarray | float | int]]) -> None:
    print("\n── L1 density errors ────────────────────────────────────────────────")
    print("    N       dx       pre x<2   rate      post x>7   rate       global   rate")
    print("────────────────────────────────────────────────────────────────────────────")
    prev = None
    for d in data:
        x = d["x"]  # type: ignore[assignment]
        assert isinstance(x, np.ndarray)
        rho = d["rho"]  # type: ignore[assignment]
        rho_ex = d["rho_ex"]  # type: ignore[assignment]
        assert isinstance(rho, np.ndarray) and isinstance(rho_ex, np.ndarray)
        masks = [x < X_PRE, x > X_POST, np.ones_like(x, dtype=bool)]
        errs = [l1(rho, rho_ex, m) for m in masks]
        if prev is None:
            rates = ["—", "—", "—"]
        else:
            rates = [f"{rate(prev['errs'][j], errs[j], prev['dx'], float(d['dx'])):5.2f}" for j in range(3)]  # type: ignore[index]
        print(f"{int(d['nx']):5d} {float(d['dx']):8.4f}  {errs[0]:12.3e} {rates[0]:>6}  {errs[1]:12.3e} {rates[1]:>6}  {errs[2]:12.3e} {rates[2]:>6}")
        prev = {"errs": errs, "dx": float(d["dx"])}


def add_reference_line(ax: Axes, dxs: np.ndarray, errs: np.ndarray, order: float, label: str, style: str) -> None:
    ref = errs[0] * (dxs / dxs[0]) ** order
    ax.loglog(dxs, ref, style, lw=1.2, label=label)


def plot_study(data: list[dict[str, np.ndarray | float | int]], save: str | None) -> None:
    dxs = np.array([float(d["dx"]) for d in data])
    finest = data[-1]
    xfine = finest["x"]  # type: ignore[assignment]
    assert isinstance(xfine, np.ndarray)
    rho_ex_f, _, p_ex_f, _ = exact_solution_shocked(xfine)

    fig_raw, axes = plt.subplots(2, 2, figsize=(13, 10))
    fig = cast(Figure, fig_raw)
    fig.suptitle("WENO5 grid refinement — quasi-1D nozzle  (shock at x = 5)", fontsize=14)

    region_defs: list[tuple[str, str, Callable[[np.ndarray], np.ndarray], str]] = [
        ("pre", "Pre-shock  (x < 2.0)", lambda x: x < X_PRE, "bo-"),
        ("post", "Post-shock (x > 7.0)", lambda x: x > X_POST, "rs-"),
        ("glob", "Global", lambda x: np.ones_like(x, dtype=bool), "g^-"),
    ]

    errors: dict[str, dict[str, list[float]]] = {v: {r[0]: [] for r in region_defs} for v in ("rho", "p")}
    for d in data:
        x = d["x"]  # type: ignore[assignment]
        assert isinstance(x, np.ndarray)
        for var in ("rho", "p"):
            q = d[var]  # type: ignore[index]
            qex = d[f"{var}_ex"]  # type: ignore[index]
            assert isinstance(q, np.ndarray) and isinstance(qex, np.ndarray)
            for key, _, maskfun, _ in region_defs:
                errors[var][key].append(l1(q, qex, maskfun(x)))

    for j, (var, ylabel) in enumerate([("rho", r"L1 error — density $\rho$"), ("p", r"L1 error — pressure $p$")]):
        ax = axes[0, j]
        for key, label, _, style in region_defs:
            errs = np.array(errors[var][key])
            ax.loglog(dxs, errs, style, lw=2, ms=7, label=label)
            for k in range(1, len(dxs)):
                rr = rate(float(errs[k - 1]), float(errs[k]), float(dxs[k - 1]), float(dxs[k]))
                ax.text(np.sqrt(dxs[k - 1] * dxs[k]), np.sqrt(errs[k - 1] * errs[k]), f"{rr:.1f}", fontsize=8)
        add_reference_line(ax, dxs, np.array(errors[var]["glob"]), 1.0, r"$O(\Delta x)$", "--")
        add_reference_line(ax, dxs, np.array(errors[var]["glob"]), 3.0, r"$O(\Delta x^3)$", ":")
        add_reference_line(ax, dxs, np.array(errors[var]["pre"]), 5.0, r"$O(\Delta x^5)$", "-.")
        ax.set_xlabel(r"$\Delta x$")
        ax.set_ylabel(ylabel)
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=8)

    ax = axes[1, 0]
    xx = np.linspace(XMIN, XMAX, 1200)
    rho_ex_plot, _, _, _ = exact_solution_shocked(xx)
    ax.plot(xx, rho_ex_plot, "k-", lw=2.5, label="Exact")
    for d in data:
        x = d["x"]; rho_cell = d["rho_cell"]
        assert isinstance(x, np.ndarray) and isinstance(rho_cell, np.ndarray)
        ax.plot(x, rho_cell, lw=1.0, label=f"N={int(d['nx'])}")
    ax.set_xlabel("x")
    ax.set_ylabel(r"Density $\rho$")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    rho = finest["rho"]; p = finest["p"]
    assert isinstance(rho, np.ndarray) and isinstance(p, np.ndarray)
    ax.semilogy(xfine, np.abs(rho - rho_ex_f) + 1e-300, "b-", label=r"$|\rho_{num}-\rho_{ex}|$")
    ax.semilogy(xfine, np.abs(p - p_ex_f) + 1e-300, "r--", label=r"$|p_{num}-p_{ex}|$")
    ax.axvspan(XMIN, X_PRE, color="blue", alpha=0.08, label="pre-shock (x<2.0)")
    ax.axvspan(X_POST, XMAX, color="red", alpha=0.08, label="post-shock (x>7.0)")
    ax.axvline(X_SHOCK, color="k", ls=":", lw=1)
    ax.set_title(f"Error profile  (N={int(finest['nx'])})")
    ax.set_xlabel("x")
    ax.set_ylabel("Pointwise |error|")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)

    plt.tight_layout()
    if save:
        fig.savefig(save, dpi=200)
        print(f"Saved figure to {save}")
    else:
        plt.show()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--grids", nargs="+", type=int, default=[50, 100, 200, 400])
    ap.add_argument("--tfinal", type=float, default=300.0)
    ap.add_argument("--cfl", type=float, default=0.1)
    ap.add_argument("--progress-every", type=int, default=1000)
    ap.add_argument("--steady-tol", type=float, default=0.0)
    ap.add_argument("--save", type=str, default=None)
    args = ap.parse_args()

    data = [run_grid(n, args.tfinal, args.cfl, args.progress_every, args.steady_tol) for n in args.grids]
    print_error_table(data)
    plot_study(data, args.save)


if __name__ == "__main__":
    main()
