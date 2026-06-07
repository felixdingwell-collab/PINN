"""
PINN Auto Research - Data Preparation and Evaluation

This file contains:
1. Data loading from COMSOL simulation results
2. Physics equation definitions (PDEs, boundary conditions)
3. Evaluation metrics (data MSE, physics MSE, total loss)
4. Fixed constants and training budget

DO NOT MODIFY THIS FILE during experimentation.
"""

import os
import numpy as np
import torch
import json
from pathlib import Path
from typing import Tuple, Dict, Optional, List
import warnings
warnings.filterwarnings('ignore')

# Import geometry definitions
from geometry import (
    metal_rectangles,
    side_void_rectangles,
    pec_segments,
    open_segments,
    strap_source_segments,
    get_material_batch,
    get_material_torch,
    sample_plasma_points,
    sample_boundary_points,
    PHYSICAL_X_MIN,
    PHYSICAL_X_MAX,
    PHYSICAL_Y_MIN,
    PHYSICAL_Y_MAX,
    MATERIAL_METAL,
    MATERIAL_VACUUM,
    MATERIAL_PLASMA,
)

# ---------------------------------------------------------------------------
# Constants (fixed, do not modify)
# ---------------------------------------------------------------------------

TIME_BUDGET = 300        # training time budget in seconds (5 minutes)
BATCH_SIZE = 1000        # batch size for training

# PINN-specific parameters
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
DTYPE = torch.float32

# ---------------------------------------------------------------------------
# Data Loading
# ---------------------------------------------------------------------------

class COMSOLDataLoader:
    """Load and preprocess COMSOL simulation data."""

    def __init__(self, data_path: str, val_split: float = 0.1):
        self.data_path = Path(data_path)
        self.val_split = val_split
        self.train_data = None
        self.val_data = None
        self.metadata = {}

    def load(self) -> None:
        """Load COMSOL data from various formats."""

        # Try different data formats
        if (self.data_path / "data.csv").exists():
            self._load_csv()
        elif (self.data_path / "data.npy").exists():
            self._load_numpy()
        elif (self.data_path / "data.pkl").exists():
            self._load_pickle()
        else:
            # Look for any data files in the directory
            files = list(self.data_path.glob("*.csv")) + list(self.data_path.glob("*.npy")) + \
                    list(self.data_path.glob("*.pkl")) + list(self.data_path.glob("*.json"))
            if files:
                print(f"Found data files: {files}")
                if str(files[0]).endswith('.csv'):
                    self.data_path = files[0]
                    self._load_csv()
                elif str(files[0]).endswith('.npy'):
                    self.data_path = files[0]
                    self._load_numpy()
                else:
                    raise ValueError(f"Unknown data format: {files[0]}")
            else:
                raise ValueError(f"No data files found in {self.data_path}")

        self._train_val_split()
        self._normalize_data()

    def _load_csv(self) -> None:
        """Load CSV format data."""
        import pandas as pd
        df = pd.read_csv(self.data_path)

        # Assume columns: x, y, z, [other coords], target_value
        coords = [col for col in df.columns if col in ['x', 'y', 'z', 'r', 'theta', 't']]
        target = [col for col in df.columns if col not in coords][0]

        self.metadata['coords'] = coords
        self.metadata['target'] = target
        self.metadata['input_dim'] = len(coords)

        self.all_data = {
            'coords': torch.tensor(df[coords].values, dtype=DTYPE, device=DEVICE),
            'target': torch.tensor(df[target].values, dtype=DTYPE, device=DEVICE).unsqueeze(-1)
        }

    def _load_numpy(self) -> None:
        """Load numpy format data."""
        data = np.load(self.data_path, allow_pickle=True).item()

        # Expected format: {'coords': ..., 'target': ...}
        self.all_data = {
            'coords': torch.tensor(data['coords'], dtype=DTYPE, device=DEVICE),
            'target': torch.tensor(data['target'], dtype=DTYPE, device=DEVICE)
        }

        if 'coords' in data and len(data['coords'].shape) == 1:
            self.all_data['coords'] = self.all_data['coords'].unsqueeze(-1)

        if 'target' in data and len(data['target'].shape) == 1:
            self.all_data['target'] = self.all_data['target'].unsqueeze(-1)

    def _load_pickle(self) -> None:
        """Load pickle format data."""
        import pickle
        with open(self.data_path, 'rb') as f:
            data = pickle.load(f)

        self.all_data = {
            'coords': torch.tensor(data['coords'], dtype=DTYPE, device=DEVICE),
            'target': torch.tensor(data['target'], dtype=DTYPE, device=DEVICE)
        }

    def _train_val_split(self) -> None:
        """Split data into training and validation sets."""
        n_samples = len(self.all_data['coords'])
        n_val = int(n_samples * self.val_split)
        n_train = n_samples - n_val

        indices = torch.randperm(n_samples)

        self.train_data = {
            'coords': self.all_data['coords'][indices[:n_train]],
            'target': self.all_data['target'][indices[:n_train]]
        }

        self.val_data = {
            'coords': self.all_data['coords'][indices[n_train:]],
            'target': self.all_data['target'][indices[n_train:]]
        }

        self.metadata['n_train'] = n_train
        self.metadata['n_val'] = n_val

    def _normalize_data(self) -> None:
        """Normalize coordinates and target values for SIREN networks.
        
        Maps data to [-2π, 2π] range as recommended by Sitzmann et al.
        This preserves sign (positive/negative) while being optimal for
        sinusoidal activation functions.
        """
        # Compute statistics from training data only
        self.stats = {}

        for key in ['coords', 'target']:
            # Find the absolute range (preserves sign)
            data_min = self.train_data[key].min(dim=0, keepdim=True).values
            data_max = self.train_data[key].max(dim=0, keepdim=True).values
            
            # Store for denormalization
            self.stats[f'{key}_min'] = data_min
            self.stats[f'{key}_max'] = data_max
            
            # Map to [-2π, 2π] range
            # normalized = 4π * (original - min) / (max - min) - 2π
            # This preserves sign and maps to the optimal range for SIREN
            range_val = data_max - data_min + 1e-8
            
            self.train_data[key] = 4 * np.pi * (self.train_data[key] - data_min) / range_val - 2 * np.pi
            self.val_data[key] = 4 * np.pi * (self.val_data[key] - data_min) / range_val - 2 * np.pi
            
            # Also store mean/std for backward compatibility
            self.stats[f'{key}_mean'] = self.train_data[key].mean(dim=0, keepdim=True)
            self.stats[f'{key}_std'] = self.train_data[key].std(dim=0, keepdim=True) + 1e-8

    def get_batch(self, batch_size: int, split: str = 'train') -> Dict[str, torch.Tensor]:
        """Get a batch of data."""
        data = self.train_data if split == 'train' else self.val_data
        n_samples = len(data['coords'])

        indices = torch.randint(0, n_samples, (batch_size,), device=DEVICE)

        return {
            'coords': data['coords'][indices],
            'target': data['target'][indices]
        }

    def denormalize_target(self, normalized_target: torch.Tensor) -> torch.Tensor:
        """Convert normalized target back to original scale.
        
        Reverses the [-2π, 2π] mapping.
        """
        # Reverse: original = (normalized + 2π) * (max - min) / (4π) + min
        range_val = self.stats['target_max'] - self.stats['target_min']
        return (normalized_target + 2 * np.pi) * range_val / (4 * np.pi) + self.stats['target_min']


# ---------------------------------------------------------------------------
# Physics Equations (to be customized for your specific problem)
# ---------------------------------------------------------------------------

class PhysicsEquations:
    """Define PDEs, boundary conditions, and initial conditions for SSWICH."""

    def __init__(self, equation_type: str = 'sswich', k0: float = 1.0):
        """
        Initialize physics equations.
        
        Args:
            equation_type: Type of equation ('sswich' for Helmholtz in plasma)
            k0: Wave number (normalized)
        """
        self.equation_type = equation_type
        self.k0 = k0
        
        # Cache boundary points for efficiency
        self._boundary_cache = None

    def pde_residual(self, model, coords: torch.Tensor) -> torch.Tensor:
        """
        Compute PDE residual for Helmholtz equation in plasma.
        
        For SSWICH: ∇²E + k²E = 0 in plasma regions
        
        Args:
            model: Neural network that takes coords and outputs E_z field
            coords: Input coordinates [batch, 2] (x, y)

        Returns:
            Residual of the PDE [batch, 1]
        """
        coords.requires_grad_(True)

        # Forward pass - output is E_z (electric field z-component)
        E = model(coords)

        # Compute first derivatives
        grad_E = torch.autograd.grad(
            outputs=E,
            inputs=coords,
            grad_outputs=torch.ones_like(E),
            create_graph=True,
            retain_graph=True
        )[0]

        # Compute Laplacian: ∂²E/∂x² + ∂²E/∂y²
        laplacian = torch.zeros_like(E)
        for i in range(coords.shape[1]):
            grad2 = torch.autograd.grad(
                outputs=grad_E[:, i:i+1],
                inputs=coords,
                grad_outputs=torch.ones_like(grad_E[:, i:i+1]),
                create_graph=True,
                retain_graph=True
            )[0]
            laplacian += grad2[:, i:i+1]

        # Helmholtz equation: ∇²E + k₀²E = 0
        # For plasma regions with varying dielectric, k would vary spatially
        # For now, use constant k₀
        residual = laplacian + (self.k0 ** 2) * E

        return residual

    def boundary_condition_pec(self, model, coords: torch.Tensor) -> torch.Tensor:
        """
        Compute PEC boundary condition residual.
        
        PEC: E_tangential = 0 (Dirichlet BC for E_z)
        
        Args:
            model: Neural network
            coords: Boundary coordinates on PEC surfaces

        Returns:
            Boundary residual [batch, 1]
        """
        E_pred = model(coords)
        return E_pred  # Should be zero on PEC

    def boundary_condition_open(self, model, coords: torch.Tensor, 
                                 normals: torch.Tensor) -> torch.Tensor:
        """
        Compute open (Sommerfeld) boundary condition residual.
        
        Sommerfeld BC: ∂E/∂n - ikE = 0 (outgoing waves)
        
        Args:
            model: Neural network
            coords: Boundary coordinates on open boundaries
            normals: Outward normal vectors [batch, 2]

        Returns:
            Boundary residual [batch, 1]
        """
        coords.requires_grad_(True)
        E = model(coords)
        
        # Compute gradient
        grad_E = torch.autograd.grad(
            outputs=E,
            inputs=coords,
            grad_outputs=torch.ones_like(E),
            create_graph=True,
            retain_graph=True
        )[0]
        
        # Normal derivative: ∂E/∂n = ∇E · n
        dE_dn = (grad_E * normals).sum(dim=1, keepdim=True)
        
        # Sommerfeld BC: ∂E/∂n - ik₀E = 0
        residual = dE_dn - 1j * self.k0 * E
        
        # For real-valued networks, use real part
        return torch.real(residual)

    def boundary_condition_source(self, model, coords: torch.Tensor,
                                    source_values: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Compute source boundary condition residual.
        
        Source: Prescribed E field on antenna straps (Dirichlet BC)
        
        Args:
            model: Neural network
            coords: Boundary coordinates on source surfaces
            source_values: Prescribed E field values

        Returns:
            Boundary residual [batch, 1]
        """
        E_pred = model(coords)
        
        if source_values is not None:
            return E_pred - source_values
        else:
            # Default: unit excitation
            return E_pred - 1.0

    def compute_physics_loss(self, model, coords: torch.Tensor,
                            boundary_coords: Optional[torch.Tensor] = None,
                            boundary_values: Optional[torch.Tensor] = None,
                            weights: Dict[str, float] = None) -> torch.Tensor:
        """
        Compute total physics loss including PDE and BCs.

        Args:
            model: Neural network
            coords: Interior coordinates for PDE (plasma region)
            boundary_coords: Boundary coordinates (optional)
            boundary_values: Boundary values (optional)
            weights: Weights for different components

        Returns:
            Total physics loss
        """
        if weights is None:
            weights = {'pde': 1.0, 'pec': 1.0, 'open': 1.0, 'source': 1.0}

        # PDE residual loss (in plasma region)
        pde_residual = self.pde_residual(model, coords)
        pde_loss = torch.mean(pde_residual ** 2)

        # Boundary condition losses
        total_loss = weights['pde'] * pde_loss

        # If boundary data provided, use it
        if boundary_coords is not None:
            bc_residual = self.boundary_condition_pec(model, boundary_coords)
            bc_loss = torch.mean(bc_residual ** 2)
            total_loss = total_loss + weights.get('pec', 1.0) * bc_loss

        return total_loss

    def compute_full_boundary_loss(self, model, n_points_per_segment: int = 50,
                                    source_values: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """
        Compute boundary losses using geometry-defined boundaries.
        
        Args:
            model: Neural network
            n_points_per_segment: Points per boundary segment
            source_values: Prescribed E field on source boundaries
        
        Returns:
            Dict with individual boundary losses
        """
        losses = {}
        
        # Sample boundary points from geometry
        boundary_data = sample_boundary_points(n_points_per_segment)
        
        # PEC boundaries
        pec = boundary_data['pec']
        pec_coords = torch.tensor(
            np.stack([pec['x'], pec['y']], axis=1),
            dtype=DTYPE, device=DEVICE
        )
        pec_residual = self.boundary_condition_pec(model, pec_coords)
        losses['pec'] = torch.mean(pec_residual ** 2)
        
        # Open boundaries
        open_bc = boundary_data['open']
        open_coords = torch.tensor(
            np.stack([open_bc['x'], open_bc['y']], axis=1),
            dtype=DTYPE, device=DEVICE
        )
        open_normals = torch.tensor(
            np.stack([open_bc['normal_x'], open_bc['normal_y']], axis=1),
            dtype=DTYPE, device=DEVICE
        )
        open_residual = self.boundary_condition_open(model, open_coords, open_normals)
        losses['open'] = torch.mean(open_residual ** 2)
        
        # Source boundaries
        source = boundary_data['source']
        source_coords = torch.tensor(
            np.stack([source['x'], source['y']], axis=1),
            dtype=DTYPE, device=DEVICE
        )
        source_residual = self.boundary_condition_source(model, source_coords, source_values)
        losses['source'] = torch.mean(source_residual ** 2)
        
        return losses


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate_model(model, dataloader: Optional[COMSOLDataLoader],
                   physics: PhysicsEquations,
                   batch_size: int = 1000,
                   n_physics_points: int = 5000) -> Dict[str, float]:
    """
    Evaluate PINN model on validation data.

    Args:
        model: Neural network model
        dataloader: Data loader (can be None for physics-only evaluation)
        physics: Physics equations object
        batch_size: Batch size for data evaluation
        n_physics_points: Number of plasma collocation points for physics loss
    
    Returns:
        Dictionary with metrics: data_mse, physics_mse, total_loss
    """
    model.eval()

    # Data MSE (if dataloader provided)
    data_mse = 0.0
    if dataloader is not None:
        n_batches = 0

        with torch.no_grad():
            for _ in range(10):  # Evaluate on 10 batches
                batch = dataloader.get_batch(batch_size, split='val')
                coords, target = batch['coords'], batch['target']

                pred = model(coords)
                mse = torch.mean((pred - target) ** 2).item()

                data_mse += mse
                n_batches += 1

        data_mse /= n_batches

    # Physics MSE - sample from plasma region using geometry
    x_plasma, y_plasma = sample_plasma_points(n_physics_points)
    coords_physics = torch.tensor(
        np.stack([x_plasma, y_plasma], axis=1),
        dtype=DTYPE, device=DEVICE
    )

    with torch.no_grad():
        physics_mse = physics.compute_physics_loss(model, coords_physics).item()

    total_loss = data_mse + physics_mse

    return {
        'data_mse': data_mse,
        'physics_mse': physics_mse,
        'total_loss': total_loss
    }


def get_plasma_collocation_points(n_points: int) -> torch.Tensor:
    """
    Get collocation points in plasma region for physics loss.
    
    Args:
        n_points: Number of points to sample
    
    Returns:
        Tensor of coordinates [n_points, 2] in plasma region
    """
    x, y = sample_plasma_points(n_points)
    return torch.tensor(
        np.stack([x, y], axis=1),
        dtype=DTYPE, device=DEVICE
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("PINN Data Preparation Module - SSWICH Geometry")
    print("=" * 50)
    print(f"Time Budget: {TIME_BUDGET}s (5 minutes)")
    print(f"Device: {DEVICE}")
    print(f"Batch Size: {BATCH_SIZE}")
    print(f"\nDomain: x ∈ [{PHYSICAL_X_MIN}, {PHYSICAL_X_MAX}] m")
    print(f"        y ∈ [{PHYSICAL_Y_MIN}, {PHYSICAL_Y_MAX}] m")
    print("\nThis module provides:")
    print("  - COMSOLDataLoader: Load and preprocess simulation data")
    print("  - PhysicsEquations: SSWICH Helmholtz equation with BCs")
    print("  - evaluate_model: Compute evaluation metrics")
    print("  - get_plasma_collocation_points: Sample plasma region")
    print("\nGeometry features:")
    print("  - Plasma as default state (no gaps)")
    print("  - Metal structures: septum, walls, straps, bumpers")
    print("  - Side voids: no-plasma regions")
    print("  - Boundary segments: PEC, open, source")
