#!/usr/bin/env python3
"""
Parametric Stix cold plasma physics for multi-simulation PINN training.

Extends stix_physics.py to handle batched simulation parameters
(n_lim, lambda_SOL, d_m) for the parametric surrogate model.

Key differences from single-sim StixPhysics:
  - AnalyticalDensityProfile: exact formula from COMSOL MATLAB script,
    parameterised by (n_lim, lambda_SOL) as continuous inputs.
  - pde_residual accepts a params tensor alongside coords.
  - d_m does NOT affect the PDE — it is an antenna-phasing parameter
    that conditions the network output but leaves the wave equation unchanged.
"""

import torch
import torch.nn as nn
import numpy as np
import math as _math
from typing import Optional, Tuple
from pathlib import Path

from prepare import DEVICE, DTYPE
from stix_physics import StixDielectric, C, EPSILON0, MU0, E_CHARGE, ME, MP, MD
from geometry import (
    PHYSICAL_X_MIN, PHYSICAL_X_MAX,
    PHYSICAL_Y_MIN, PHYSICAL_Y_MAX,
    ANT_X_MIN, ANT_X_MAX, ANT_Y_MAX,
    metal_rectangles,
    evaluate_materials_torch,
    MATERIAL_PLASMA,
    MATERIAL_VACUUM,
)


# =====================================================================
# Parameter normalisation ranges (from COMSOL database)
# =====================================================================

D_M_MIN, D_M_MAX = -1.0, 1.0
LAMBDA_SOL_MIN, LAMBDA_SOL_MAX = 0.04, 0.18          # metres
N_LIM_LOG_MIN, N_LIM_LOG_MAX = 17.0, 18.4            # log10(m^-3)
I0_LOG_MIN, I0_LOG_MAX = 0.0, 4.0                   # log10(A), 1A to 10000A


def normalize_params(d_m, lambda_SOL, n_lim, I0):
    """Normalise physical simulation parameters to [-1, 1]."""
    d_m_norm = d_m  # already in [-1, 1]
    lam_norm = 2 * (lambda_SOL - LAMBDA_SOL_MIN) / (LAMBDA_SOL_MAX - LAMBDA_SOL_MIN) - 1
    nlim_norm = 2 * (np.log10(n_lim) - N_LIM_LOG_MIN) / (N_LIM_LOG_MAX - N_LIM_LOG_MIN) - 1
    i0_norm = 2 * (np.log10(I0) - I0_LOG_MIN) / (I0_LOG_MAX - I0_LOG_MIN) - 1
    return np.array([d_m_norm, lam_norm, nlim_norm, i0_norm])


def denormalize_params_torch(params: torch.Tensor):
    """
    Denormalise a [batch, 4] tensor of (d_m, lambda_SOL, n_lim, I0) from [-1,1].

    Returns:
        d_m        [batch, 1]  (unchanged — already physical)
        lambda_SOL [batch, 1]  in metres
        n_lim      [batch, 1]  in m^-3
        I0_phys    [batch, 1]  in Amperes
    """
    d_m = params[:, 0:1]
    lam = LAMBDA_SOL_MIN + (params[:, 1:2] + 1) / 2 * (LAMBDA_SOL_MAX - LAMBDA_SOL_MIN)
    nlim_log = N_LIM_LOG_MIN + (params[:, 2:3] + 1) / 2 * (N_LIM_LOG_MAX - N_LIM_LOG_MIN)
    n_lim = 10.0 ** nlim_log
    i0_log = I0_LOG_MIN + (params[:, 3:4] + 1) / 2 * (I0_LOG_MAX - I0_LOG_MIN)
    I0_phys = 10.0 ** i0_log
    return d_m, lam, n_lim, I0_phys


# =====================================================================
# Analytical density profile  (matches COMSOL MATLAB exactly)
# =====================================================================

class AnalyticalDensityProfile:
    """
    Exact density profile ne(y; n_lim, lambda_SOL) reproduced from the
    COMSOL MATLAB generation script (generate_density_profiles.m).

    Physics (Cao & Li paper):
      Within the antenna box (y <= 0.21), a uniform low density is imposed.
      Outside the antenna box (y > 0.21), the realistic exponential profile is used.
      y increases from 0 (edge) to 1 (core).
      At y = y_lim (0.224 m): ne = n_lim.
      y >= y_lim: ne = n_lim * exp((y - y_lim) / lambda_SOL), capped at n_max.
      y <  y_lim: ne = n_lim * exp(-(y_lim - y) / (lambda_SOL / 2)).
      Everywhere: ne >= n_min = 9e16 m^-3.
    """

    Y_LIM = 0.224       # limiter position [m]
    ANTENNA_BOX_TOP = 0.21  # antenna box top [m]
    N_MAX = 1e20        # saturation density [m^-3]
    N_MIN = 9e16        # floor density [m^-3]
    N_UNIFORM = 1e17    # uniform density inside antenna box [m^-3]

    def __call__(
        self,
        coords_phys: torch.Tensor,
        n_lim: torch.Tensor,
        lambda_SOL: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            coords_phys: [batch, 2]  physical (x, y) in metres
            n_lim:       [batch, 1]  limiter density (m^-3)
            lambda_SOL:  [batch, 1]  SOL decay length (m)
        Returns:
            ne: [batch, 1]  electron density (m^-3)
        """
        y = coords_phys[:, 1:2]                        # [batch, 1]
        lambda_priv = lambda_SOL / 2.0                  # private-SOL decay

        # SOL region (y >= y_lim)
        ne_sol = n_lim * torch.exp((y - self.Y_LIM) / lambda_SOL)
        ne_sol = torch.clamp(ne_sol, max=self.N_MAX)

        # Private-SOL region (y < y_lim)
        ne_priv = n_lim * torch.exp(-(self.Y_LIM - y) / lambda_priv)

        # Combine via hard mask (detached, no gradient needed through mask)
        mask = (y >= self.Y_LIM).float()
        ne = mask * ne_sol + (1.0 - mask) * ne_priv

        # Apply density floor
        ne = torch.clamp(ne, min=self.N_MIN)

        # --- UNIFORM DENSITY BASELINE INSIDE ANTENNA BOX ---
        # Within the antenna box (y <= 0.21), impose uniform low density
        # as stated in Cao & Li paper
        is_inside_box = (y <= self.ANTENNA_BOX_TOP).float()
        ne_uniform = torch.full_like(ne, self.N_UNIFORM)
        ne = is_inside_box * ne_uniform + (1.0 - is_inside_box) * ne

        return ne


# =====================================================================
# Parametric Stix physics
# =====================================================================

class StixPhysicsParametric:
    """
    Parametric Stix physics for multi-simulation PINN training.

    Accepts batched parameters and computes PDE residuals for
    multiple (n_lim, lambda_SOL) configurations simultaneously.

    d_m is an antenna-phasing parameter — it does NOT enter the PDE.
    It only conditions the network output via the 5D input.
    """

    # Updated weights for NORMALIZED residuals (V/m^2)
    # Weighted weights for Ex, Ey residuals
    DEFAULT_RESIDUAL_WEIGHTS = [1.0, 1.0, 1.0]

    def __init__(
        self,
        frequency: float = 48e6,
        B0: float = 2.5,
        pitch_angle: float = 7.0,
        include_collisions: bool = False,
        nu_e: float = 0.0,
        residual_weights=None,
        field_scales: Optional[torch.Tensor] = None,
        x_range: Tuple[float, float] = (PHYSICAL_X_MIN, PHYSICAL_X_MAX),
        y_range: Tuple[float, float] = (PHYSICAL_Y_MIN, PHYSICAL_Y_MAX),
        ez_corridor_weight: float = 1.0,
        ez_corridor_halfwidth: float = 0.05,
        ez_corridor_y_min: float = 0.18,
        ez_corridor_y_max: float = 0.35,
        source_mode: str = "smooth",
        source_strength: float = 1.0,
        source_sigma_x: float = 0.018,
        source_sigma_y: float = 0.012,
        source_y_offset: float = 0.012,
    ):
        self.frequency = frequency
        self.omega = 2 * np.pi * frequency
        self.B0 = B0
        self.pitch_angle = pitch_angle
        self.density_profile = AnalyticalDensityProfile()
        self.include_collisions = include_collisions
        self.nu_e = nu_e
        self.field_scales = field_scales # [6] tensor
        self.x_range = x_range
        self.y_range = y_range
        self.ez_corridor_weight = ez_corridor_weight
        self.ez_corridor_halfwidth = ez_corridor_halfwidth
        self.ez_corridor_y_min = ez_corridor_y_min
        self.ez_corridor_y_max = ez_corridor_y_max
        self.source_mode = source_mode
        self.source_strength = source_strength
        self.source_sigma_x = source_sigma_x
        self.source_sigma_y = source_sigma_y
        self.source_y_offset = source_y_offset

        if residual_weights is None:
            residual_weights = self.DEFAULT_RESIDUAL_WEIGHTS
        self.residual_weights = torch.tensor(
            residual_weights, dtype=torch.float32
        ).reshape(1, 3)

        self.stix = StixDielectric(
            frequency=frequency, B0=B0, pitch_angle=pitch_angle,
            include_collisions=include_collisions, nu_e=nu_e,
        )

        self.k0 = self.omega / C

        print(f"StixPhysicsParametric initialized:")
        print(f"  k0 (vacuum): {self.k0:.4f} rad/m")
        print(f"  Pitch angle: {pitch_angle:.2f} deg")
        print(f"  Residual weights [x,y,z]: {list(self.residual_weights.squeeze().numpy())}")
        if ez_corridor_weight > 1.0:
            print(
                "  Ez corridor weighting:"
                f" weight={ez_corridor_weight:.2f}"
                f" x_centers=[-0.11, 0.11]"
                f" halfwidth={ez_corridor_halfwidth:.3f} m"
                f" y=[{ez_corridor_y_min:.3f}, {ez_corridor_y_max:.3f}] m"
            )
        print(f"  Density: AnalyticalDensityProfile (COMSOL-matched)")

    def source_current_density(
        self,
        coords_phys: torch.Tensor,
        params: torch.Tensor,
        like: torch.Tensor,
    ) -> torch.Tensor:
        if self.source_mode == "none" or self.source_strength == 0.0:
            return torch.zeros_like(like)

        d_m_phys = params[:, 0:1]
        eta0 = 376.73
        source_scale = -1j * self.k0 * eta0 * self.source_strength

        x = coords_phys[:, 0:1]
        y = coords_phys[:, 1:2]
        left_center_x = -0.5 * (ANT_X_MIN + ANT_X_MAX)
        right_center_x = 0.5 * (ANT_X_MIN + ANT_X_MAX)
        center_y = ANT_Y_MAX + self.source_y_offset

        if self.source_mode == "hard":
            strap_area = (ANT_X_MAX - ANT_X_MIN) * max(self.source_y_offset, 1e-6)
            hard_scale = source_scale / strap_area
            left = (x >= -ANT_X_MAX) & (x <= -ANT_X_MIN) & (y >= ANT_Y_MAX) & (y <= center_y)
            right = (x >= ANT_X_MIN) & (x <= ANT_X_MAX) & (y >= ANT_Y_MAX) & (y <= center_y)
            jz = torch.zeros_like(like)
            jz = torch.where(left, hard_scale * torch.ones_like(jz), jz)
            jz = torch.where(right, hard_scale * d_m_phys, jz)
            return jz

        sx2 = 2.0 * self.source_sigma_x * self.source_sigma_x
        sy2 = 2.0 * self.source_sigma_y * self.source_sigma_y
        left_profile = torch.exp(-((x - left_center_x) ** 2) / sx2 - ((y - center_y) ** 2) / sy2)
        right_profile = torch.exp(-((x - right_center_x) ** 2) / sx2 - ((y - center_y) ** 2) / sy2)
        norm = 2.0 * np.pi * self.source_sigma_x * self.source_sigma_y
        return (source_scale / norm) * (left_profile + d_m_phys * right_profile)

    # ── coordinate helpers ────────────────────────────────────────────

    def denormalize_coords(self, coords_norm: torch.Tensor) -> torch.Tensor:
        """[-1,1] normalised coords -> physical metres."""
        x_min, x_max = self.x_range
        y_min, y_max = self.y_range
        x = (coords_norm[:, 0:1] + 1) / 2 * (x_max - x_min) + x_min
        y = (coords_norm[:, 1:2] + 1) / 2 * (y_max - y_min) + y_min
        return torch.cat([x, y], dim=1)

    # ── PDE residual ──────────────────────────────────────────────────

    def pde_residual(
        self,
        model: nn.Module,
        coords_norm: torch.Tensor,
        params: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute cold-plasma wave-equation residual.

        Args:
            model:       ParametricSIREN  (input: [x, y, d_m, lam, nlim])
            coords_norm: [batch, 2]  normalised spatial coords in [-1,1]
            params:      [batch, 3]  normalised (d_m, lambda_SOL, n_lim)

        Returns:
            Complex PDE residual [batch, 3]  (res_x, res_y, res_z)
        """
        coords_norm = coords_norm.clone().requires_grad_(True)

        # Physical coords for density lookup
        coords_phys = self.denormalize_coords(coords_norm)

        # Denormalise physics-relevant params (d_m not used in PDE)
        d_m_phys, lambda_SOL, n_lim, I0_phys = denormalize_params_torch(params)

        # Electron density at each collocation point
        ne = self.density_profile(coords_phys, n_lim, lambda_SOL)  # [B, 1]

        # Stix dielectric tensor [batch, 3, 3]
        # Newer stix_physics.py returns a dict with Stix components (S, D, P, ...),
        # while older code expected a full [B,3,3] tensor. Adapt both forms here.
        eps_raw = self.stix.compute_dielectric_tensor(ne.squeeze(-1))
        if isinstance(eps_raw, dict):
            S = eps_raw["S"]
            D = eps_raw["D"]
            P_comp = eps_raw["P"]
            z = torch.zeros_like(S)
            j = torch.complex(torch.zeros_like(S), torch.ones_like(S))
            eps = torch.stack(
                [
                    torch.stack([S, -j * D, z], dim=1),
                    torch.stack([j * D, S, z], dim=1),
                    torch.stack([z, z, P_comp], dim=1),
                ],
                dim=1,
            )  # [B, 3, 3]
        else:
            eps = eps_raw

        # Network forward pass (5D input)
        net_input = torch.cat([coords_norm, params.detach()], dim=1)
        output = model(net_input)  # [B, 6]

        # Denormalize to PHYSICAL fields if scales are available
        if self.field_scales is not None:
            output = output * self.field_scales.to(output.device)

        Ex = torch.complex(output[:, 0:1], output[:, 1:2])
        Ey = torch.complex(output[:, 2:3], output[:, 3:4])
        Ez = torch.complex(output[:, 4:5], output[:, 5:6])

        # Chain-rule scale factors (normalised -> physical)
        x_min, x_max = self.x_range
        y_min, y_max = self.y_range
        sx = 2.0 / (x_max - x_min)
        sy = 2.0 / (y_max - y_min)

        def grad_of(f):
            # Complex gradient by parts: grad(u + iv) = grad(u) + i*grad(v)
            # This ensures both real and imaginary parts contribute to the PDE residual.
            real_grad = torch.autograd.grad(
                f.real, coords_norm, grad_outputs=torch.ones_like(f.real),
                create_graph=True, retain_graph=True,
            )[0]
            imag_grad = torch.autograd.grad(
                f.imag, coords_norm, grad_outputs=torch.ones_like(f.imag),
                create_graph=True, retain_graph=True,
            )[0]
            return torch.complex(real_grad, imag_grad)

        gEx = grad_of(Ex)
        gEy = grad_of(Ey)
        gEz = grad_of(Ez)

        dEx_dy = gEx[:, 1:2] * sy
        dEy_dx = gEy[:, 0:1] * sx
        dEz_dx = gEz[:, 0:1] * sx
        dEz_dy = gEz[:, 1:2] * sy

        d2Ex_dy2  = grad_of(dEx_dy)[:, 1:2] * sy
        d2Ey_dx2  = grad_of(dEy_dx)[:, 0:1] * sx
        d2Ey_dxdy = grad_of(dEy_dx)[:, 1:2] * sy
        d2Ex_dxdy = grad_of(dEx_dy)[:, 0:1] * sx
        d2Ez_dx2  = grad_of(dEz_dx)[:, 0:1] * sx
        d2Ez_dy2  = grad_of(dEz_dy)[:, 1:2] * sy

        k02 = self.k0 ** 2

        # --- GAUSSIAN ANTENNA SOURCE TERM ---
        # Normalized 2D Gaussian current density Jz at antenna straps
        sigma_x = 0.027
        sigma_y = 0.008
        x0_left = -0.112
        x0_right = 0.112
        y0 = 0.180

        xp = coords_phys[:, 0:1]
        yp = coords_phys[:, 1:2]

        G_left = torch.exp(-((xp - x0_left)**2 / (2*sigma_x**2) + (yp - y0)**2 / (2*sigma_y**2)))
        G_right = torch.exp(-((xp - x0_right)**2 / (2*sigma_x**2) + (yp - y0)**2 / (2*sigma_y**2)))

        gauss_norm = 2.0 * _math.pi * sigma_x * sigma_y
        J0 = I0_phys / gauss_norm

        jz_real = torch.zeros_like(J0)
        jz_imag = -self.omega * MU0 * J0 * (G_left + d_m_phys * G_right)
        jz = torch.complex(jz_real, jz_imag)

        # Homogeneous Maxwell curl-curl equation with volumetric source
        res_x = (-d2Ex_dy2 + d2Ey_dxdy
                 - k02 * (eps[:, 0, 0:1]*Ex + eps[:, 0, 1:2]*Ey + eps[:, 0, 2:3]*Ez))
        res_y = (-d2Ey_dx2 + d2Ex_dxdy
                 - k02 * (eps[:, 1, 0:1]*Ex + eps[:, 1, 1:2]*Ey + eps[:, 1, 2:3]*Ez))

        P = eps[:, 2, 2:3]
        scale_x = torch.sqrt(1.0 + (k02 * torch.abs(eps[:, 0, 0:1])) ** 2).detach()
        scale_y = torch.sqrt(1.0 + (k02 * torch.abs(eps[:, 1, 1:2])) ** 2).detach()
        scale_z = torch.sqrt(1.0 + (k02 * torch.abs(P)) ** 2).detach()

        res_z = (-(d2Ez_dx2 + d2Ez_dy2)
                 - k02 * (eps[:, 2, 0:1]*Ex + eps[:, 2, 1:2]*Ey + P*Ez)
                 - jz) 
        
        res_x = res_x / scale_x
        res_y = res_y / scale_y
        res_z = res_z / scale_z
        
        # --- Physics Domain Masking (Option A: Include Vacuum Region) ---
        # Evaluate physics in both plasma and vacuum regions to couple antenna excitation
        # Vacuum: use identity dielectric tensor (Helmholtz equation)
        # Plasma: use Stix dielectric tensor
        
        # 1. Material mask: include both MATERIAL_PLASMA and MATERIAL_VACUUM
        material_ids = evaluate_materials_torch(coords_phys[:, 0:1], coords_phys[:, 1:2])
        is_vacuum = (material_ids == MATERIAL_VACUUM)
        is_plasma = (material_ids == MATERIAL_PLASMA)
        physics_mask = is_vacuum | is_plasma
        
        # 3. Vacuum Curl-Curl equation for vacuum points
        # In vacuum: ε = I (identity), so the PDE simplifies to curl-curl(E) - k₀²E = 0
        # Override residuals for vacuum points
        if torch.any(is_vacuum):
            scale_vac = math.sqrt(1.0 + k02 ** 2)
            res_x_vac = ((-d2Ex_dy2 + d2Ey_dxdy) - k02 * Ex) / scale_vac
            res_y_vac = ((-d2Ey_dx2 + d2Ex_dxdy) - k02 * Ey) / scale_vac
            res_z_vac = (-(d2Ez_dx2 + d2Ez_dy2) - k02 * Ez) / scale_vac

            # Replace residuals for vacuum points
            res_x = torch.where(is_vacuum, res_x_vac, res_x)
            res_y = torch.where(is_vacuum, res_y_vac, res_y)
            res_z = torch.where(is_vacuum, res_z_vac, res_z)
        
        valid_mask = physics_mask
        
        # Apply mask to residuals (force to 0 outside valid physics region)
        res_x = res_x * valid_mask
        res_y = res_y * valid_mask
        res_z = res_z * valid_mask

        # Normalize residuals by field scales to bring PDE loss to O(1)
        # This prevents amplitude collapse by ensuring gradients are on reasonable scale
        if self.field_scales is not None:
            scales = self.field_scales.to(res_x.device)
            # Use real part scales for normalization (indices 0, 2, 4 for Ex, Ey, Ez)
            E0_scale_x = scales[0]  # Ex scale
            E0_scale_y = scales[2]  # Ey scale
            E0_scale_z = scales[4]  # Ez scale
            res_x_normalized = res_x / E0_scale_x
            res_y_normalized = res_y / E0_scale_y
            res_z_normalized = res_z / E0_scale_z
        else:
            # Fallback to characteristic scale if field_scales not available
            E0 = 1000.0
            res_x_normalized = res_x / E0
            res_y_normalized = res_y / E0
            res_z_normalized = res_z / E0

        return torch.cat([res_x_normalized, res_y_normalized, res_z_normalized], dim=1)

    def compute_physics_loss(
        self,
        model: nn.Module,
        coords_norm: torch.Tensor,
        params: torch.Tensor,
    ) -> dict:
        """
        Compute component-wise mean-squared PDE residual.
        
        Returns:
            dict with keys 'loss_x', 'loss_y', 'loss_z', 'loss_total'
        """
        residual = self.pde_residual(model, coords_norm, params)  # [B, 3]
        w = self.residual_weights.to(residual.device)
        
        # Separate components
        res_x = residual[:, 0:1]
        res_y = residual[:, 1:2]
        res_z = residual[:, 2:3]

        # Optionally upweight Ez residual inside two narrow vertical corridors
        # above the strap centers to encourage source-to-bulk channel formation.
        if self.ez_corridor_weight > 1.0:
            x_phys = ((coords_norm[:, 0:1] + 1.0) / 2.0) * (self.x_range[1] - self.x_range[0]) + self.x_range[0]
            y_phys = ((coords_norm[:, 1:2] + 1.0) / 2.0) * (self.y_range[1] - self.y_range[0]) + self.y_range[0]

            in_y_band = (y_phys >= self.ez_corridor_y_min) & (y_phys <= self.ez_corridor_y_max)
            in_left = torch.abs(x_phys + 0.11) <= self.ez_corridor_halfwidth
            in_right = torch.abs(x_phys - 0.11) <= self.ez_corridor_halfwidth
            in_corridor = in_y_band & (in_left | in_right)

            z_point_weight = torch.where(
                in_corridor,
                torch.full_like(res_z.real, self.ez_corridor_weight),
                torch.ones_like(res_z.real),
            )
        else:
            z_point_weight = torch.ones_like(res_z.real)
        
        # Apply weights and compute MSE for each component
        raw_loss_x = torch.mean((res_x * w[:, 0:1]).abs() ** 2)
        raw_loss_y = torch.mean((res_y * w[:, 1:2]).abs() ** 2)
        raw_loss_z = torch.mean(((res_z * w[:, 2:3]).abs() ** 2) * z_point_weight)

        # Component-wise dynamic balancing to prevent Ez from dominating
        # Scale each component by the inverse of its initial magnitude
        if not hasattr(self, 'component_scales'):
            # Initialize component scales on first call
            self.component_scales = torch.tensor([
                torch.sqrt(raw_loss_x.detach() + 1e-12),
                torch.sqrt(raw_loss_y.detach() + 1e-12),
                torch.sqrt(raw_loss_z.detach() + 1e-12)
            ], device=residual.device)

        # Normalize losses by component scales
        loss_x = raw_loss_x / (self.component_scales[0] ** 2)
        loss_y = raw_loss_y / (self.component_scales[1] ** 2)
        loss_z = raw_loss_z / (self.component_scales[2] ** 2)

        # Total weighted loss (for backward compatibility)
        loss_total = loss_x + loss_y + loss_z

        return {
            'loss_x': loss_x,
            'loss_y': loss_y,
            'loss_z': loss_z,
            'loss_total': loss_total
        }
