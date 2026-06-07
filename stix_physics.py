#!/usr/bin/env python3
"""
Stix cold plasma dielectric tensor physics for PINN.

Implements the full wave equation in a cold magnetized plasma using
the Stix dielectric tensor formulation.

Reference: T.H. Stix, "Waves in Plasmas", 1992
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, Optional, Tuple
from pathlib import Path

from prepare import DEVICE, DTYPE


# Physical constants
C = 2.99792458e8       # Speed of light (m/s)
EPSILON0 = 8.854187817e-12  # Vacuum permittivity (F/m)
MU0 = 4 * np.pi * 1e-7  # Vacuum permeability (H/m)
E_CHARGE = 1.602176634e-19  # Elementary charge (C)
ME = 9.1093837015e-31  # Electron mass (kg)
MP = 1.67262192369e-27  # Proton mass (kg)
MD = 3.3435837724e-27  # Deuterium mass (kg)


class StixDielectric:
    """
    Stix cold plasma dielectric tensor.
    
    The dielectric tensor for a cold magnetized plasma is:
    
    ε = | S   -iD   0 |
        | iD   S    0 |
        | 0    0    P |
    
    Where:
    - S = (R + L)/2  (Sum)
    - D = (R - L)/2  (Difference)  
    - P = 1 - Σ omega_ps²/omega²  (Plasma)
    - R = 1 - Σ omega_ps²/(omega(omega + omega_cs))  (Right-handed)
    - L = 1 - Σ omega_ps²/(omega(omega - omega_cs))  (Left-handed)
    
    For a tilted magnetic field (pitch angle), the tensor is rotated.
    For E_z component in 2D, the effective dielectric becomes:
    ε_eff = sin²(θ) * S + cos²(θ) * P
    """
    
    def __init__(
        self,
        frequency: float = 48e6,  # RF frequency (Hz)
        B0: float = 2.5,  # Magnetic field magnitude (T)
        pitch_angle: float = 7.0,  # Pitch angle in degrees
        include_collisions: bool = False,
        nu_e: float = 0.0,  # Electron collision frequency (Hz)
        nu_H: float = 0.0,  # Hydrogen collision frequency (Hz)
        nu_D: float = 0.0,  # Deuterium collision frequency (Hz)
        debug_dtype: bool = False,  # Whether to print dtype debug info once
    ):
        """
        Initialize Stix dielectric tensor calculator.

        Args:
            frequency: RF wave frequency (Hz)
            B0: Magnetic field magnitude (T)
            pitch_angle: Magnetic field pitch angle (degrees)
            include_collisions: Whether to include collisional damping
            nu_e: Electron collision frequency (Hz)
            nu_H: Hydrogen ion collision frequency (Hz)
            nu_D: Deuterium ion collision frequency (Hz)
            debug_dtype: Whether to print dtype debug info once
        """
        self.frequency = frequency
        self.omega = 2 * np.pi * frequency  # Angular frequency
        self.B0 = B0
        self.pitch_angle = pitch_angle
        self.pitch_rad = np.deg2rad(pitch_angle)
        self.include_collisions = include_collisions
        self.nu_e = nu_e
        self.nu_H = nu_H
        self.nu_D = nu_D
        self.debug_dtype = debug_dtype
        self._debug_dtype_printed = False
        
        # Cyclotron frequencies
        self.omega_ce = E_CHARGE * B0 / ME  # Electron cyclotron
        self.omega_cH = E_CHARGE * B0 / MP  # Hydrogen cyclotron
        self.omega_cD = E_CHARGE * B0 / MD  # Deuterium cyclotron
        
        # Precompute trig functions
        self.sinp = np.sin(self.pitch_rad)
        self.cosp = np.cos(self.pitch_rad)
        self.sin2p = self.sinp ** 2
        self.cos2p = self.cosp ** 2
        
        print(f"Stix Dielectric Tensor initialized:")
        print(f"  Frequency: {frequency/1e6:.2f} MHz")
        print(f"  B0: {B0:.2f} T")
        print(f"  Pitch angle: {pitch_angle:.2f}°")
        print(f"  omega_ce: {self.omega_ce/1e9:.2f} GHz")
        print(f"  omega_cH: {self.omega_cH/1e6:.2f} MHz")
        print(f"  omega_cD: {self.omega_cD/1e6:.2f} MHz")
    
    def compute_plasma_frequencies(
        self,
        ne: torch.Tensor,
        nH: Optional[torch.Tensor] = None,
        nD: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Compute plasma frequencies from densities.
        
        omega_p = sqrt(n * e² / (ε₀ * m))
        
        Args:
            ne: Electron density (m^-3)
            nH: Hydrogen ion density (m^-3)
            nD: Deuterium ion density (m^-3)
        
        Returns:
            Dictionary with plasma frequencies squared
        """
        # Electron plasma frequency squared
        omega_pe2 = ne * E_CHARGE**2 / (EPSILON0 * ME)
        
        # Ion plasma frequencies (if provided)
        omega_pH2 = torch.zeros_like(ne) if nH is None else nH * E_CHARGE**2 / (EPSILON0 * MP)
        omega_pD2 = torch.zeros_like(ne) if nD is None else nD * E_CHARGE**2 / (EPSILON0 * MD)
        
        return {
            'omega_pe2': omega_pe2,
            'omega_pH2': omega_pH2,
            'omega_pD2': omega_pD2
        }
    
    def compute_dielectric_tensor(
        self, ne: torch.Tensor, nH: Optional[torch.Tensor] = None, nD: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Compute Stix dielectric tensor components from density profiles.

        Uses FP64 internally to avoid catastrophic cancellation when
        subtracting large cyclotron frequencies from small RF frequencies.

        Args:
            ne: Electron density (m^-3)
            nH: Hydrogen ion density (m^-3)
            nD: Deuterium ion density (m^-3)

        Returns:
            Dictionary with S, D, P, R, L components (in input dtype)
        """
        # Debug: check dtype entering tensor computation (only once)
        if self.debug_dtype and not self._debug_dtype_printed:
            print(f"DEBUG: ne dtype entering tensor computation: {ne.dtype}")
            print(f"DEBUG: self.omega type: {type(self.omega)}, value: {self.omega}")
            print(f"DEBUG: self.omega_ce type: {type(self.omega_ce)}, value: {self.omega_ce}")

        # Cast to float64 for numerically stable Stix computation
        # This prevents catastrophic cancellation when omega_ce >> omega
        ne64 = ne.double()
        nH64 = nH.double() if nH is not None else None
        nD64 = nD.double() if nD is not None else None

        omega = torch.tensor(self.omega, dtype=torch.float64, device=ne.device)
        omega_ce = torch.tensor(self.omega_ce, dtype=torch.float64, device=ne.device)
        omega_cH = torch.tensor(self.omega_cH, dtype=torch.float64, device=ne.device)
        omega_cD = torch.tensor(self.omega_cD, dtype=torch.float64, device=ne.device)

        if self.debug_dtype and not self._debug_dtype_printed:
            print(f"DEBUG: omega dtype after cast: {omega.dtype}")
            print(f"DEBUG: omega_ce dtype after cast: {omega_ce.dtype}")
            self._debug_dtype_printed = True
        
        # Get plasma frequencies in float64
        pf = self.compute_plasma_frequencies(ne64, nH64, nD64)
        omega_pe2 = pf['omega_pe2']
        omega_pH2 = pf['omega_pH2']
        omega_pD2 = pf['omega_pD2']
        
        if self.include_collisions:
            # With collisions
            nu_e = torch.tensor(self.nu_e, dtype=torch.float64, device=ne.device)
            nu_H = torch.tensor(self.nu_H, dtype=torch.float64, device=ne.device)
            nu_D = torch.tensor(self.nu_D, dtype=torch.float64, device=ne.device)
            
            # R and L with damping
            R = 1 - omega_pe2/(omega * (omega + omega_ce - 1j*nu_e)) \
                  - omega_pH2/(omega * (omega + omega_cH - 1j*nu_H)) \
                  - omega_pD2/(omega * (omega + omega_cD - 1j*nu_D))
            
            L = 1 - omega_pe2/(omega * (omega - omega_ce - 1j*nu_e)) \
                  - omega_pH2/(omega * (omega - omega_cH - 1j*nu_H)) \
                  - omega_pD2/(omega * (omega - omega_cD - 1j*nu_D))
        else:
            # Without collisions (lossless)
            R = 1 - omega_pe2/(omega * (omega + omega_ce)) \
                  - omega_pH2/(omega * (omega + omega_cH)) \
                  - omega_pD2/(omega * (omega + omega_cD))
            
            L = 1 - omega_pe2/(omega * (omega - omega_ce)) \
                  - omega_pH2/(omega * (omega - omega_cH)) \
                  - omega_pD2/(omega * (omega - omega_cD))
        
        # S and D
        S = (R + L) / 2
        D = (R - L) / 2
        
        # P (parallel component)
        P = 1 - (omega_pe2 + omega_pH2 + omega_pD2) / omega**2
        
        # Cast back to input dtype for network compatibility
        S = S.to(ne.dtype)
        D = D.to(ne.dtype)
        P = P.to(ne.dtype)
        R = R.to(ne.dtype)
        L = L.to(ne.dtype)
        
        return {
            'S': S,
            'D': D,
            'P': P,
            'R': R,
            'L': L,
            'epsilon_eff': self.sin2p * S + self.cos2p * P  # Effective for E_z
        }


class StixPhysics:
    """
    Physics equations for cold plasma waves using Stix dielectric tensor.
    
    Full wave equation:
    ∇ × (∇ × E) - omega²μ₀ε · E = 0
    
    For 2D problem with E_z only and tilted B-field:
    ∇²E + k₀² * ε_eff * E = 0
    
    where ε_eff = sin²(θ) * S + cos²(θ) * P
    """
    
    # Default component weights for PDE residual [x, y, z].
    # The z-component is scaled down because the Stix P-factor (~10^6)
    # amplifies tiny interpolation errors in E_z, causing the z-residual
    # to dominate the loss by ~600x.  Applying 1e-4 on the z-residual
    # (before squaring) brings it into balance with x and y.
    DEFAULT_RESIDUAL_WEIGHTS = [1e-2, 1e-2, 1e-4]

    def __init__(
        self,
        frequency: float = 48e6,
        B0: float = 2.5,
        pitch_angle: float = 7.0,
        density_profile=None,
        include_collisions: bool = False,
        nu_e: float = 0.0,
        residual_weights=None,
    ):
        """
        Initialize Stix physics.
        
        Args:
            frequency: RF frequency (Hz)
            B0: Magnetic field (T)
            pitch_angle: Magnetic field pitch angle (degrees)
            density_profile: Function that returns ne(x, y)
            include_collisions: Include collisional damping
            nu_e: Electron collision frequency (Hz)
            residual_weights: Per-component weights [w_x, w_y, w_z] applied
                to PDE residuals before squaring in compute_physics_loss.
                Defaults to DEFAULT_RESIDUAL_WEIGHTS.
        """
        self.frequency = frequency
        self.omega = 2 * np.pi * frequency
        self.B0 = B0
        self.pitch_angle = pitch_angle
        self.density_profile = density_profile
        self.include_collisions = include_collisions
        self.nu_e = nu_e

        # Component-wise residual weights (see class docstring)
        if residual_weights is None:
            residual_weights = self.DEFAULT_RESIDUAL_WEIGHTS
        self.residual_weights = torch.tensor(
            residual_weights, dtype=torch.float32
        ).reshape(1, 3)
        
        # Stix dielectric calculator
        self.stix = StixDielectric(
            frequency=frequency,
            B0=B0,
            pitch_angle=pitch_angle,
            include_collisions=include_collisions,
            nu_e=nu_e
        )
        
        # Wave number in vacuum
        self.k0 = self.omega / C
        
        print(f"Stix Physics initialized:")
        print(f"  k0 (vacuum): {self.k0:.4f} rad/m")
        print(f"  Pitch angle: {pitch_angle:.2f}°")
        print(f"  Residual weights [x,y,z]: {list(self.residual_weights.squeeze().numpy())}")
    
    def get_density_at_coords(
        self,
        coords: torch.Tensor
    ) -> torch.Tensor:
        """
        Get electron density at coordinates.
        
        Args:
            coords: Coordinates [batch, 2] (x, y) in meters
        
        Returns:
            Electron density [batch, 1] in m^-3
        """
        if self.density_profile is not None:
            # Use provided density profile
            ne = self.density_profile(coords)
        else:
            # Default: uniform density (can be replaced with COMSOL profiles)
            # Using typical tokamak edge density
            ne = torch.ones(coords.shape[0], 1, dtype=DTYPE, device=coords.device) * 1e17
        
        return ne
    
    def pde_residual(
        self,
        model: nn.Module,
        coords_norm: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute PDE residual for cold plasma wave equation using normalized coords.
        
        Args:
            model: Neural network predicting E components
            coords_norm: Normalized coordinates [batch, 2] in [-1, 1]
        
        Returns:
            PDE residuals [batch, 3] (complex)
        """
        coords_norm.requires_grad_(True)
        
        # Scaling factors for chain rule (d/dx_phys = d/dx_norm * dx_norm/dx_phys)
        # x_norm = 2 * (x_phys - x_min) / (x_max - x_min) - 1
        # dx_norm/dx_phys = 2 / (x_max - x_min)
        from geometry import PHYSICAL_X_MIN, PHYSICAL_X_MAX, PHYSICAL_Y_MIN, PHYSICAL_Y_MAX
        sx = 2.0 / (PHYSICAL_X_MAX - PHYSICAL_X_MIN)
        sy = 2.0 / (PHYSICAL_Y_MAX - PHYSICAL_Y_MIN)
        
        # Denormalize for density lookup
        x_phys = (coords_norm[:, 0:1] + 1) / 2 * (PHYSICAL_X_MAX - PHYSICAL_X_MIN) + PHYSICAL_X_MIN
        y_phys = (coords_norm[:, 1:2] + 1) / 2 * (PHYSICAL_Y_MAX - PHYSICAL_Y_MIN) + PHYSICAL_Y_MIN
        coords_phys = torch.cat([x_phys, y_phys], dim=1)
        
        # Predict fields [batch, 6] (Ex_r, Ex_i, Ey_r, Ey_i, Ez_r, Ez_i)
        output = model(coords_norm)
        Ex = torch.complex(output[:, 0:1], output[:, 1:2])
        Ey = torch.complex(output[:, 2:3], output[:, 3:4])
        Ez = torch.complex(output[:, 4:5], output[:, 5:6])
        
        # Get local density and dielectric tensor
        ne = self.get_density_at_coords(coords_phys)
        
        # Compute local dielectric tensor [batch, 3, 3]
        eps = self.stix.compute_dielectric_tensor(ne.squeeze(-1))
        
        # Derivatives w.r.t normalized coords
        def get_grad_norm(f):
            return torch.autograd.grad(f, coords_norm, grad_outputs=torch.ones_like(f), 
                                     create_graph=True, retain_graph=True)[0]

        grad_Ex_n = get_grad_norm(Ex)
        grad_Ey_n = get_grad_norm(Ey)
        grad_Ez_n = get_grad_norm(Ez)

        # Apply chain rule for first derivatives
        # d/dx = sx * d/dx_n, d/dy = sy * d/dy_n
        dEx_dy = grad_Ex_n[:, 1:2] * sy
        dEy_dx = grad_Ey_n[:, 0:1] * sx
        dEz_dx = grad_Ez_n[:, 0:1] * sx
        dEz_dy = grad_Ez_n[:, 1:2] * sy

        # Second derivatives with chain rule
        # d2/dy2 = sy^2 * d2/dn_y^2
        d2Ex_dy2 = torch.autograd.grad(dEx_dy, coords_norm, grad_outputs=torch.ones_like(dEx_dy), 
                                     create_graph=True)[0][:, 1:2] * sy
        d2Ey_dx2 = torch.autograd.grad(dEy_dx, coords_norm, grad_outputs=torch.ones_like(dEy_dx), 
                                     create_graph=True)[0][:, 0:1] * sx
        
        # Mixed derivatives: d2/dxdy = sx * sy * d2/dn_x dn_y
        d2Ey_dxdy = torch.autograd.grad(dEy_dx, coords_norm, grad_outputs=torch.ones_like(dEy_dx), 
                                      create_graph=True)[0][:, 1:2] * sy
        d2Ex_dxdy = torch.autograd.grad(dEx_dy, coords_norm, grad_outputs=torch.ones_like(dEx_dy), 
                                      create_graph=True)[0][:, 0:1] * sx

        d2Ez_dx2 = torch.autograd.grad(dEz_dx, coords_norm, grad_outputs=torch.ones_like(dEz_dx), 
                                     create_graph=True)[0][:, 0:1] * sx
        d2Ez_dy2 = torch.autograd.grad(dEz_dy, coords_norm, grad_outputs=torch.ones_like(dEz_dy), 
                                     create_graph=True)[0][:, 1:2] * sy

        # Full Wave Equation: ∇ × (∇ × E) - k0² ε E = 0
        res_x = -d2Ex_dy2 + d2Ey_dxdy - (self.k0 ** 2) * (eps[:,0,0:1]*Ex + eps[:,0,1:2]*Ey + eps[:,0,2:3]*Ez)
        res_y = -d2Ey_dx2 + d2Ex_dxdy - (self.k0 ** 2) * (eps[:,1,0:1]*Ex + eps[:,1,1:2]*Ey + eps[:,1,2:3]*Ez)
        res_z = -(d2Ez_dx2 + d2Ez_dy2) - (self.k0 ** 2) * (eps[:,2,0:1]*Ex + eps[:,2,1:2]*Ey + eps[:,2,2:3]*Ez)

        return torch.cat([res_x, res_y, res_z], dim=1)
    
    def compute_physics_loss(
        self,
        model: nn.Module,
        coords: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute physics loss as mean squared PDE residual with
        component-wise weighting.
        
        The raw residual [batch, 3] is multiplied element-wise by
        self.residual_weights before squaring, so that the z-component
        (amplified by the large P factor) does not dominate the loss.
        
        Args:
            model: Neural network
            coords: Collocation points
        
        Returns:
            Weighted mean squared residual
        """
        residual = self.pde_residual(model, coords)  # [batch, 3] complex
        w = self.residual_weights.to(residual.device)
        weighted = residual * w  # broadcast [1,3] over [batch,3]
        return torch.mean(weighted.abs() ** 2)
    
    def boundary_condition_open(
        self,
        model: nn.Module,
        coords: torch.Tensor,
        normals: torch.Tensor
    ) -> torch.Tensor:
        """
        Sommerfeld radiation boundary condition.
        
        ∂E/∂n - ik₀√P * E = 0
        
        Args:
            model: Neural network
            coords: Boundary coordinates
            normals: Outward normal vectors [batch, 2]
        
        Returns:
            Boundary residual [batch, 1]
        """
        coords.requires_grad_(True)
        E = model(coords)
        
        # Get density and P
        ne = self.get_density_at_coords(coords)
        components = self.stix.compute_stix_components(ne.squeeze(-1))
        P = components['P']
        
        # Compute gradient
        grad_E = torch.autograd.grad(
            outputs=E,
            inputs=coords,
            grad_outputs=torch.ones_like(E),
            create_graph=True,
            retain_graph=True
        )[0]
        
        # Normal derivative
        normal_grad = torch.sum(grad_E * normals, dim=1, keepdim=True)
        
        # Sommerfeld BC
        k_eff = self.k0 * torch.sqrt(P).unsqueeze(-1)
        bc_residual = normal_grad - 1j * k_eff * E
        
        return bc_residual


def load_density_profile(profile_number: int) -> Tuple[np.ndarray, np.ndarray]:
    """Load density profile from text file."""
    path = Path(f"/Users/felix_dingwell/Downloads/pinn-work-2026-03-30/Database_build_and_visu/density_profiles/ne_profile_{profile_number:03d}.txt")
    data = np.loadtxt(path)
    return data[:, 0], data[:, 1] # y, ne

class InterpolatedDensityProfile:
    """Spatially varying density profile ne(y) from COMSOL data."""
    def __init__(self, profile_number: int):
        y_data, ne_data = load_density_profile(profile_number)
        self.y_data = torch.tensor(y_data, dtype=DTYPE).to(DEVICE)
        self.ne_data = torch.tensor(ne_data, dtype=DTYPE).to(DEVICE)
        
    def __call__(self, coords: torch.Tensor) -> torch.Tensor:
        """
        Compute density at coordinates.
        Coords are [batch, 2] (x, y) in physical meters.
        """
        y = coords[:, 1] # [batch]
        # Simple linear interpolation for 1D profile ne(y)
        # Search for indices
        idx = torch.searchsorted(self.y_data, y.contiguous())
        idx = torch.clamp(idx, 1, len(self.y_data) - 1)
        
        y0 = self.y_data[idx-1] # [batch]
        y1 = self.y_data[idx]   # [batch]
        n0 = self.ne_data[idx-1] # [batch]
        n1 = self.ne_data[idx]   # [batch]
        
        # Linear interpolation
        ne = n0 + (n1 - n0) * (y - y0) / (y1 - y0)
        return ne.unsqueeze(-1) # [batch, 1]

def create_density_profile_from_comsol(
    profile_number: int = 1,
    n_lim: float = 1e17,
    lambda_SOL: float = 0.04
):
    """
    Create a density profile function matching COMSOL data.
    """
    return InterpolatedDensityProfile(profile_number)


# Test function
def test_stix():
    """Test Stix dielectric tensor computation."""
    print("=" * 60)
    print("TESTING STIX DIELECTRIC TENSOR")
    print("=" * 60)
    
    # Initialize Stix physics
    physics = StixPhysics(
        frequency=48e6,
        B0=2.5,
        density_profile=create_density_profile_from_comsol(n_lim=1e17)
    )
    
    # Test at a few densities
    ne_test = torch.tensor([1e16, 1e17, 1e18], dtype=DTYPE, device=DEVICE)
    
    components = physics.stix.compute_stix_components(ne_test)
    
    print("\nStix components at different densities:")
    for i, ne in enumerate(ne_test):
        print(f"\n  ne = {ne.item():.1e} m⁻³:")
        print(f"    S = {components['S'][i].item():.4f}")
        print(f"    D = {components['D'][i].item():.4f}")
        print(f"    P = {components['P'][i].item():.4f}")
        print(f"    R = {components['R'][i].item():.4f}")
        print(f"    L = {components['L'][i].item():.4f}")
    
    print("\n" + "=" * 60)
    print("TEST COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    test_stix()
