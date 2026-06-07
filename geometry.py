"""
SSWICH Geometry Definitions for PINN

This module defines the spatial geometry and material masks for the SSWICH 
(Strap-Septum Waveguide for Ion Cyclotron Heating) antenna simulation.

Material Logic Priorities:
    1. Outside core plasma limits (|x| > 0.6 or y > 0.56) -> PML (Masked from training)
    2. Inside metal structures / walls -> METAL (PEC Boundary conditions)
    3. Below outer wings (y < 0.155 and 0.38 <= |x| <= 0.6) -> VACUUM
    4. Otherwise -> PLASMA (Active computational core domain)
"""

from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict
import numpy as np
import torch

# ---------------------------------------------------------------------------
# Global Geometric Configuration Bounds
# These bounds match the actual COMSOL data coordinate ranges
# COMSOL data: X ∈ [-0.600, 0.600], Y ∈ [0.000, 0.557]
# ---------------------------------------------------------------------------
PHYSICAL_X_MIN = -0.60
PHYSICAL_X_MAX = 0.60
PHYSICAL_Y_MIN = 0.00
PHYSICAL_Y_MAX = 0.56  # Slight margin above 0.557 for safety

# Core boundaries separating Physical Domains from absorbing layers
PLASMA_CORE_X_MAX = 0.60
PLASMA_CORE_Y_MAX = 0.55  # Just below PHYSICAL_Y_MAX for PML region

# Antenna strap / box geometry.
# Shifted down by one box height so the emitting top surface aligns with the
# height indicated by the authoritative visualization.
ANT_X_MIN = 0.06
ANT_X_MAX = 0.16
ANT_BOX_HEIGHT = 0.03
ANT_Y_MIN = 0.12
ANT_Y_MAX = ANT_Y_MIN + ANT_BOX_HEIGHT

# Material Type Integer Codes
MATERIAL_METAL = 0
MATERIAL_VACUUM = 1
MATERIAL_PLASMA = 2
MATERIAL_PML = 3


@dataclass
class BoundarySegment:
    """A vectorized line segment representing an exact boundary tracking condition."""
    x_min: float
    x_max: float
    y_min: float
    y_max: float
    normal_x: float  # Outward unit vector x-component
    normal_y: float  # Outward unit vector y-component
    bc_type: str     # 'pec', 'open', or 'source'
    name: str
    
    @property
    def is_vertical(self) -> bool:
        return abs(self.x_max - self.x_min) < 1e-10
    
    @property
    def is_horizontal(self) -> bool:
        return abs(self.y_max - self.y_min) < 1e-10


# ---------------------------------------------------------------------------
# Vectorized Material Evaluation Core Engine (NumPy)
# ---------------------------------------------------------------------------
def evaluate_materials_np(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """
    Evaluates materials using vectorized NumPy logical arrays.
    """
    abs_x = np.abs(x)
    materials = np.full_like(x, MATERIAL_PLASMA, dtype=np.int32)
    
    # 1. PML Masks (Boundary zones outside the core plasma limits)
    pml_mask = (abs_x > PLASMA_CORE_X_MAX) | (y > PLASMA_CORE_Y_MAX)
    materials[pml_mask] = MATERIAL_PML
    
    # 2. Vacuum Pockets Underneath Outer Wings
    vacuum_wing_mask = (abs_x >= 0.38) & (abs_x <= PLASMA_CORE_X_MAX) & (y < 0.155)
    materials[vacuum_wing_mask] = MATERIAL_VACUUM

    # 3. Solid Metal Structures (Highest priority overrides)
    # Central Septum Divider Block
    septum_mask = (abs_x <= 0.01) & (y >= 0.00) & (y <= 0.21)
    materials[septum_mask] = MATERIAL_METAL
    
    # Separation Rib Walls
    rib_mask = (abs_x >= 0.22) & (abs_x <= 0.25) & (y >= 0.00) & (y <= 0.21)
    materials[rib_mask] = MATERIAL_METAL
    
    # Protruding Metallic Bumper Blocks (Colloquial cutouts)
    bumper_mask = (abs_x >= 0.28) & (abs_x <= 0.38) & (y >= 0.00) & (y <= 0.22)
    materials[bumper_mask] = MATERIAL_METAL
    
    # RF Antenna Box Casings (Excluding the active top running strip itself)
    antenna_box_mask = (abs_x >= ANT_X_MIN) & (abs_x <= ANT_X_MAX) & (y >= ANT_Y_MIN) & (y <= ANT_Y_MAX)
    materials[antenna_box_mask] = MATERIAL_METAL
    
    return materials


# ---------------------------------------------------------------------------
# Vectorized Material Evaluation Core Engine (PyTorch)
# ---------------------------------------------------------------------------
def evaluate_materials_torch(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """
    Evaluates materials using vectorized PyTorch tensor masks for GPU compatibility.
    """
    abs_x = torch.abs(x)
    materials = torch.full_like(x, MATERIAL_PLASMA, dtype=torch.int32)
    
    # 1. PML Masks
    pml_mask = (abs_x > PLASMA_CORE_X_MAX) | (y > PLASMA_CORE_Y_MAX)
    materials[pml_mask] = MATERIAL_PML
    
    # 2. Vacuum Pockets Underneath Outer Wings
    vacuum_wing_mask = (abs_x >= 0.38) & (abs_x <= PLASMA_CORE_X_MAX) & (y < 0.155)
    materials[vacuum_wing_mask] = MATERIAL_VACUUM

    # 3. Solid Metallic Components
    septum_mask = (abs_x <= 0.01) & (y >= 0.00) & (y <= 0.21)
    materials[septum_mask] = MATERIAL_METAL
    
    rib_mask = (abs_x >= 0.22) & (abs_x <= 0.25) & (y >= 0.00) & (y <= 0.21)
    materials[rib_mask] = MATERIAL_METAL
    
    bumper_mask = (abs_x >= 0.28) & (abs_x <= 0.38) & (y >= 0.00) & (y <= 0.22)
    materials[bumper_mask] = MATERIAL_METAL
    
    antenna_box_mask = (abs_x >= ANT_X_MIN) & (abs_x <= ANT_X_MAX) & (y >= ANT_Y_MIN) & (y <= ANT_Y_MAX)
    materials[antenna_box_mask] = MATERIAL_METAL
    
    return materials


# ---------------------------------------------------------------------------
# Explicit Boundary Segment Specification
# ---------------------------------------------------------------------------
def get_boundary_segments() -> List[BoundarySegment]:
    """
    Generates a structured list of discrete boundary surface profiles 
    to sample exact boundary conditions for PINN constraints.
    """
    segments = []

    # --- ACTIVE EXCITATION STRAP SOURCE BOUNDARIES ---
    segments.append(BoundarySegment(-ANT_X_MAX, -ANT_X_MIN, ANT_Y_MAX, ANT_Y_MAX, 0.0, 1.0, 'source', 'left_strap_active'))
    segments.append(BoundarySegment(ANT_X_MIN, ANT_X_MAX, ANT_Y_MAX, ANT_Y_MAX, 0.0, 1.0, 'source', 'right_strap_active'))

    # --- ANTENNA BOX METAL PEC SURFACES ---
    segments.append(BoundarySegment(-ANT_X_MAX, -ANT_X_MIN, ANT_Y_MIN, ANT_Y_MIN, 0.0, -1.0, 'pec', 'left_strap_bottom'))
    segments.append(BoundarySegment(ANT_X_MIN, ANT_X_MAX, ANT_Y_MIN, ANT_Y_MIN, 0.0, -1.0, 'pec', 'right_strap_bottom'))
    segments.append(BoundarySegment(-ANT_X_MAX, -ANT_X_MAX, ANT_Y_MIN, ANT_Y_MAX, -1.0, 0.0, 'pec', 'left_strap_outer_wall'))
    segments.append(BoundarySegment(-ANT_X_MIN, -ANT_X_MIN, ANT_Y_MIN, ANT_Y_MAX, 1.0, 0.0, 'pec', 'left_strap_inner_wall'))
    segments.append(BoundarySegment(ANT_X_MIN, ANT_X_MIN, ANT_Y_MIN, ANT_Y_MAX, -1.0, 0.0, 'pec', 'right_strap_inner_wall'))
    segments.append(BoundarySegment(ANT_X_MAX, ANT_X_MAX, ANT_Y_MIN, ANT_Y_MAX, 1.0, 0.0, 'pec', 'right_strap_outer_wall'))

    # --- CENTRAL SEPTUM PEC BOUNDARIES ---
    segments.append(BoundarySegment(-0.01, -0.01, 0.00, 0.21, -1.0, 0.0, 'pec', 'septum_left_face'))
    segments.append(BoundarySegment(0.01, 0.01, 0.00, 0.21, 1.0, 0.0, 'pec', 'septum_right_face'))
    segments.append(BoundarySegment(-0.01, 0.01, 0.21, 0.21, 0.0, 1.0, 'pec', 'septum_top_cap'))

    # --- SEPARATION RIBS PEC BOUNDARIES ---
    segments.append(BoundarySegment(-0.25, -0.22, 0.21, 0.21, 0.0, 1.0, 'pec', 'left_rib_top_cap'))
    segments.append(BoundarySegment(-0.25, -0.25, 0.00, 0.21, -1.0, 0.0, 'pec', 'left_rib_outer_face'))
    segments.append(BoundarySegment(-0.22, -0.22, 0.00, 0.21, 1.0, 0.0, 'pec', 'left_rib_inner_face'))
    
    segments.append(BoundarySegment(0.22, 0.25, 0.21, 0.21, 0.0, 1.0, 'pec', 'right_rib_top_cap'))
    segments.append(BoundarySegment(0.22, 0.22, 0.00, 0.21, -1.0, 0.0, 'pec', 'right_rib_inner_face'))
    segments.append(BoundarySegment(0.25, 0.25, 0.00, 0.21, 1.0, 0.0, 'pec', 'right_rib_outer_face'))

    # --- PROTRUDING BUMPER BLOCKS PEC BOUNDARIES ---
    segments.append(BoundarySegment(-0.38, -0.28, 0.22, 0.22, 0.0, 1.0, 'pec', 'left_bumper_top_cap'))
    segments.append(BoundarySegment(-0.38, -0.38, 0.00, 0.22, -1.0, 0.0, 'pec', 'left_bumper_outer_face'))
    segments.append(BoundarySegment(-0.28, -0.28, 0.00, 0.22, 1.0, 0.0, 'pec', 'left_bumper_inner_face'))

    segments.append(BoundarySegment(0.28, 0.38, 0.22, 0.22, 0.0, 1.0, 'pec', 'right_bumper_top_cap'))
    segments.append(BoundarySegment(0.28, 0.28, 0.00, 0.22, -1.0, 0.0, 'pec', 'right_bumper_inner_face'))
    segments.append(BoundarySegment(0.38, 0.38, 0.00, 0.22, 1.0, 0.0, 'pec', 'right_bumper_outer_face'))

    # --- SOLID ENCLOSURE BASE FLOOR BELOW VACUUM WINGS (y = 0.0) ---
    segments.append(BoundarySegment(-0.60, -0.38, 0.00, 0.00, 0.0, -1.0, 'pec', 'left_vacuum_floor'))
    segments.append(BoundarySegment(0.38, 0.60, 0.00, 0.00, 0.0, -1.0, 'pec', 'right_vacuum_floor'))

    # --- OUTER ENCLOSURE WALLS OF VACUUM + PLASMA WING ---
    segments.append(BoundarySegment(-0.60, -0.60, 0.00, 0.21, -1.0, 0.0, 'pec', 'left_outer_chamber_wall'))
    segments.append(BoundarySegment(0.60, 0.60, 0.00, 0.21, 1.0, 0.0, 'pec', 'right_outer_chamber_wall'))

    # --- OPEN CORE AT CORE/PML INTERFACES ---
    segments.append(BoundarySegment(-0.60, -0.60, 0.21, 0.56, -1.0, 0.0, 'open', 'left_core_open_boundary'))
    segments.append(BoundarySegment(0.60, 0.60, 0.21, 0.56, 1.0, 0.0, 'open', 'right_core_open_boundary'))
    segments.append(BoundarySegment(-0.60, 0.60, 0.56, 0.56, 0.0, 1.0, 'open', 'top_core_open_boundary'))

    # --- CHANNEL SYSTEM BASELINE FLOORS (y = 0) ---
    segments.append(BoundarySegment(-0.22, -0.01, 0.00, 0.00, 0.0, -1.0, 'pec', 'left_antenna_chamber_floor'))
    segments.append(BoundarySegment(0.01, 0.22, 0.00, 0.00, 0.0, -1.0, 'pec', 'right_antenna_chamber_floor'))
    segments.append(BoundarySegment(-0.28, -0.25, 0.00, 0.00, 0.0, -1.0, 'pec', 'left_slim_slot_floor'))
    segments.append(BoundarySegment(0.25, 0.28, 0.00, 0.00, 0.0, -1.0, 'pec', 'right_slim_slot_floor'))

    # --- SEAL FLOOR UNDER RIBS AND BUMPERS (prevent signal leakage) ---
    segments.append(BoundarySegment(-0.25, -0.22, 0.00, 0.00, 0.0, -1.0, 'pec', 'left_rib_bottom_boundary'))
    segments.append(BoundarySegment(0.22, 0.25, 0.00, 0.00, 0.0, -1.0, 'pec', 'right_rib_bottom_boundary'))
    segments.append(BoundarySegment(-0.38, -0.28, 0.00, 0.00, 0.0, -1.0, 'pec', 'left_bumper_bottom_boundary'))
    segments.append(BoundarySegment(0.28, 0.38, 0.00, 0.00, 0.0, -1.0, 'pec', 'right_bumper_bottom_boundary'))

    return segments


def sample_plasma_points(n_points: int, seed: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Samples coordinates uniformly from the active PLASMA regions."""
    if seed is not None:
        np.random.seed(seed)
        
    x_sampled, y_sampled = [], []
    chunk_factor = 2.5
    
    while len(x_sampled) < n_points:
        required = int((n_points - len(x_sampled)) * chunk_factor)
        xs = np.random.uniform(PHYSICAL_X_MIN, PHYSICAL_X_MAX, max(required, 1000))
        ys = np.random.uniform(PHYSICAL_Y_MIN, PHYSICAL_Y_MAX, max(required, 1000))
        
        m_ids = evaluate_materials_np(xs, ys)
        valid_plasma = (m_ids == MATERIAL_PLASMA)
        
        x_sampled.extend(xs[valid_plasma])
        y_sampled.extend(ys[valid_plasma])
        
    return np.array(x_sampled[:n_points], dtype=np.float32), np.array(y_sampled[:n_points], dtype=np.float32)


def sample_boundary_points(n_points_per_segment: int, seed: Optional[int] = None) -> Dict[str, Dict[str, np.ndarray]]:
    """Samples uniform coordinate distributions across discrete geometric paths."""
    if seed is not None:
        np.random.seed(seed)
        
    all_segments = get_boundary_segments()
    grouped_data = {
        'pec': {'x': [], 'y': [], 'normal_x': [], 'normal_y': []},
        'open': {'x': [], 'y': [], 'normal_x': [], 'normal_y': []},
        'source': {'x': [], 'y': [], 'normal_x': [], 'normal_y': []}
    }
    
    for seg in all_segments:
        if seg.is_vertical:
            y_pts = np.random.uniform(seg.y_min, seg.y_max, n_points_per_segment)
            x_pts = np.full(n_points_per_segment, seg.x_min)
        else:
            x_pts = np.random.uniform(seg.x_min, seg.x_max, n_points_per_segment)
            y_pts = np.full(n_points_per_segment, seg.y_min)
            
        grouped_data[seg.bc_type]['x'].extend(x_pts)
        grouped_data[seg.bc_type]['y'].extend(y_pts)
        grouped_data[seg.bc_type]['normal_x'].extend([seg.normal_x] * n_points_per_segment)
        grouped_data[seg.bc_type]['normal_y'].extend([seg.normal_y] * n_points_per_segment)
        
    result = {}
    for bc_key in grouped_data.keys():
        result[bc_key] = {k: np.array(v, dtype=np.float32) for k, v in grouped_data[bc_key].items()}
    return result


# ---------------------------------------------------------------------------
# Backward Compatibility Functions (for existing code)
# ---------------------------------------------------------------------------
def get_material_batch(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Backward compatibility wrapper for evaluate_materials_np."""
    return evaluate_materials_np(x, y)


def get_material_torch(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Backward compatibility wrapper for evaluate_materials_torch."""
    return evaluate_materials_torch(x, y)


def get_material(x: float, y: float) -> int:
    """Backward compatibility for single point material query."""
    x_arr = np.array([x])
    y_arr = np.array([y])
    return int(evaluate_materials_np(x_arr, y_arr)[0])


def get_domain_bounds() -> Tuple[float, float, float, float]:
    """Return (x_min, x_max, y_min, y_max) of physical domain."""
    return (PHYSICAL_X_MIN, PHYSICAL_X_MAX, PHYSICAL_Y_MIN, PHYSICAL_Y_MAX)


def pec_segments() -> List[BoundarySegment]:
    """Return PEC boundary segments (backward compatibility)."""
    return [seg for seg in get_boundary_segments() if seg.bc_type == 'pec']


def open_segments() -> List[BoundarySegment]:
    """Return open boundary segments (backward compatibility)."""
    return [seg for seg in get_boundary_segments() if seg.bc_type == 'open']


def strap_source_segments() -> List[BoundarySegment]:
    """Return source boundary segments (backward compatibility)."""
    return [seg for seg in get_boundary_segments() if seg.bc_type == 'source']


def sample_points_from_segments(segments: List[BoundarySegment], n_points_per_segment: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sample points from a given list of boundary segments (backward compatibility)."""
    x_list, y_list, nx_list, ny_list = [], [], [], []
    
    for seg in segments:
        # Sample points along segment
        if seg.is_vertical:
            y_pts = np.random.uniform(seg.y_min, seg.y_max, n_points_per_segment)
            x_pts = np.full(n_points_per_segment, seg.x_min)
        else:  # Horizontal
            x_pts = np.random.uniform(seg.x_min, seg.x_max, n_points_per_segment)
            y_pts = np.full(n_points_per_segment, seg.y_min)
        
        x_list.extend(x_pts)
        y_list.extend(y_pts)
        nx_list.extend([seg.normal_x] * n_points_per_segment)
        ny_list.extend([seg.normal_y] * n_points_per_segment)
        
    return np.array(x_list), np.array(y_list), np.array(nx_list), np.array(ny_list)


def sample_guard_ring_points(n_points_per_edge: int, seed: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Sample dense points on metal-plasma boundaries for guard ring strategy.
    
    This creates a "mathematical firewall" by sampling points exactly on the
    perimeter of metal structures where they contact plasma/vacuum, enforcing
    hard PEC condition (n × E = 0) to prevent field bleeding across the gap.
    
    Args:
        n_points_per_edge: Number of points to sample per edge of each metal structure
        seed: Random seed for reproducibility
        
    Returns:
        x, y, normal_x, normal_y arrays for guard ring points
    """
    if seed is not None:
        np.random.seed(seed)
    
    x_list, y_list, nx_list, ny_list = [], [], [], []
    
    # Central Septum Divider Block: (abs_x <= 0.01) & (y >= 0.00) & (y <= 0.21)
    # Left edge (x = -0.01, y from 0 to 0.21)
    y_septum = np.linspace(0.00, 0.21, n_points_per_edge)
    x_septum_left = np.full_like(y_septum, -0.01)
    x_list.extend(x_septum_left)
    y_list.extend(y_septum)
    nx_list.extend(np.ones_like(y_septum))  # Normal points left (negative x direction)
    ny_list.extend(np.zeros_like(y_septum))
    
    # Right edge (x = 0.01, y from 0 to 0.21)
    x_septum_right = np.full_like(y_septum, 0.01)
    x_list.extend(x_septum_right)
    y_list.extend(y_septum)
    nx_list.extend(-np.ones_like(y_septum))  # Normal points right (positive x direction)
    ny_list.extend(np.zeros_like(y_septum))
    
    # Separation Rib Walls: (abs_x >= 0.22) & (abs_x <= 0.25) & (y >= 0.00) & (y <= 0.21)
    # Left rib inner edge (x = 0.22, y from 0 to 0.21)
    y_rib = np.linspace(0.00, 0.21, n_points_per_edge)
    x_rib_left_inner = np.full_like(y_rib, 0.22)
    x_list.extend(x_rib_left_inner)
    y_list.extend(y_rib)
    nx_list.extend(-np.ones_like(y_rib))  # Normal points left
    ny_list.extend(np.zeros_like(y_rib))
    
    # Left rib outer edge (x = 0.25, y from 0 to 0.21)
    x_rib_left_outer = np.full_like(y_rib, 0.25)
    x_list.extend(x_rib_left_outer)
    y_list.extend(y_rib)
    nx_list.extend(np.ones_like(y_rib))  # Normal points right
    ny_list.extend(np.zeros_like(y_rib))
    
    # Right rib inner edge (x = -0.25, y from 0 to 0.21)
    x_rib_right_inner = np.full_like(y_rib, -0.25)
    x_list.extend(x_rib_right_inner)
    y_list.extend(y_rib)
    nx_list.extend(np.ones_like(y_rib))  # Normal points right
    ny_list.extend(np.zeros_like(y_rib))
    
    # Right rib outer edge (x = -0.22, y from 0 to 0.21)
    x_rib_right_outer = np.full_like(y_rib, -0.22)
    x_list.extend(x_rib_right_outer)
    y_list.extend(y_rib)
    nx_list.extend(-np.ones_like(y_rib))  # Normal points left
    ny_list.extend(np.zeros_like(y_rib))
    
    # Protruding Metallic Bumper Blocks: (abs_x >= 0.28) & (abs_x <= 0.38) & (y >= 0.00) & (y <= 0.22)
    y_bumper = np.linspace(0.00, 0.22, n_points_per_edge)
    # Left bumper inner edge (x = 0.28)
    x_bumper_left_inner = np.full_like(y_bumper, 0.28)
    x_list.extend(x_bumper_left_inner)
    y_list.extend(y_bumper)
    nx_list.extend(-np.ones_like(y_bumper))
    ny_list.extend(np.zeros_like(y_bumper))
    
    # Left bumper outer edge (x = 0.38)
    x_bumper_left_outer = np.full_like(y_bumper, 0.38)
    x_list.extend(x_bumper_left_outer)
    y_list.extend(y_bumper)
    nx_list.extend(np.ones_like(y_bumper))
    ny_list.extend(np.zeros_like(y_bumper))
    
    # Right bumper inner edge (x = -0.38)
    x_bumper_right_inner = np.full_like(y_bumper, -0.38)
    x_list.extend(x_bumper_right_inner)
    y_list.extend(y_bumper)
    nx_list.extend(np.ones_like(y_bumper))
    ny_list.extend(np.zeros_like(y_bumper))
    
    # Right bumper outer edge (x = -0.28)
    x_bumper_right_outer = np.full_like(y_bumper, -0.28)
    x_list.extend(x_bumper_right_outer)
    y_list.extend(y_bumper)
    nx_list.extend(-np.ones_like(y_bumper))
    ny_list.extend(np.zeros_like(y_bumper))
    
    # Antenna Box Casings: (abs_x >= ANT_X_MIN) & (abs_x <= ANT_X_MAX) & (y >= ANT_Y_MIN) & (y <= ANT_Y_MAX)
    y_antenna = np.linspace(ANT_Y_MIN, ANT_Y_MAX, n_points_per_edge)
    # Left antenna inner edge (x = ANT_X_MIN = 0.06)
    x_antenna_left_inner = np.full_like(y_antenna, ANT_X_MIN)
    x_list.extend(x_antenna_left_inner)
    y_list.extend(y_antenna)
    nx_list.extend(-np.ones_like(y_antenna))
    ny_list.extend(np.zeros_like(y_antenna))
    
    # Left antenna outer edge (x = ANT_X_MAX = 0.16)
    x_antenna_left_outer = np.full_like(y_antenna, ANT_X_MAX)
    x_list.extend(x_antenna_left_outer)
    y_list.extend(y_antenna)
    nx_list.extend(np.ones_like(y_antenna))
    ny_list.extend(np.zeros_like(y_antenna))
    
    # Right antenna inner edge (x = -ANT_X_MAX = -0.16)
    x_antenna_right_inner = np.full_like(y_antenna, -ANT_X_MAX)
    x_list.extend(x_antenna_right_inner)
    y_list.extend(y_antenna)
    nx_list.extend(np.ones_like(y_antenna))
    ny_list.extend(np.zeros_like(y_antenna))
    
    # Right antenna outer edge (x = -ANT_X_MIN = -0.06)
    x_antenna_right_outer = np.full_like(y_antenna, -ANT_X_MIN)
    x_list.extend(x_antenna_right_outer)
    y_list.extend(y_antenna)
    nx_list.extend(-np.ones_like(y_antenna))
    ny_list.extend(np.zeros_like(y_antenna))
    
    return np.array(x_list, dtype=np.float32), np.array(y_list, dtype=np.float32), np.array(nx_list, dtype=np.float32), np.array(ny_list, dtype=np.float32)


# Legacy Rectangle class for compatibility
@dataclass
class Rectangle:
    """Axis-aligned rectangle defined by min/max coordinates (legacy compatibility)."""
    x_min: float
    x_max: float
    y_min: float
    y_max: float
    name: str
    
    def contains(self, x: float, y: float) -> bool:
        """Check if point (x, y) is inside this rectangle."""
        return (self.x_min <= x <= self.x_max) and (self.y_min <= y <= self.y_max)
    
    def contains_batch(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Check if multiple points are inside this rectangle."""
        return ((x >= self.x_min) & (x <= self.x_max) & 
                (y >= self.y_min) & (y <= self.y_max))


def metal_rectangles() -> List[Rectangle]:
    """Legacy compatibility: return approximate metal rectangles."""
    return [
        Rectangle(-0.01, 0.01, 0.00, 0.21, 'septum'),
        Rectangle(-0.25, -0.22, 0.00, 0.21, 'left_rib'),
        Rectangle(0.22, 0.25, 0.00, 0.21, 'right_rib'),
        Rectangle(-0.38, -0.28, 0.00, 0.22, 'left_bumper'),
        Rectangle(0.28, 0.38, 0.00, 0.22, 'right_bumper'),
        Rectangle(-ANT_X_MAX, -ANT_X_MIN, ANT_Y_MIN, ANT_Y_MAX, 'left_antenna_box'),
        Rectangle(ANT_X_MIN, ANT_X_MAX, ANT_Y_MIN, ANT_Y_MAX, 'right_antenna_box'),
    ]


def side_void_rectangles() -> List[Rectangle]:
    """Legacy compatibility: return approximate side void rectangles."""
    # Maps the new vacuum pockets under the wings to the legacy data objects
    return [
        Rectangle(-0.60, -0.38, 0.00, 0.155, 'left_wing_vacuum'),
        Rectangle(0.38, 0.60, 0.00, 0.155, 'right_wing_vacuum'),
    ]


def sample_pde_points(n_points: int, seed: Optional[int] = None, strap_fraction: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
    """Legacy compatibility: sample PDE points excluding straps by default."""
    if seed is not None:
        np.random.seed(seed)
    
    n_strap = int(n_points * strap_fraction)
    n_plasma = n_points - n_strap
    
    x_pde = []
    y_pde = []
    
    # Sample strap points
    while len(x_pde) < n_strap:
        x = np.random.uniform(-ANT_X_MAX, ANT_X_MAX, n_strap * 2)
        y = np.random.uniform(ANT_Y_MIN, ANT_Y_MAX, n_strap * 2)
        is_strap = ((x >= -ANT_X_MAX) & (x <= -ANT_X_MIN)) | ((x >= ANT_X_MIN) & (x <= ANT_X_MAX))
        x_pde.extend(x[is_strap].tolist())
        y_pde.extend(y[is_strap].tolist())
    
    x_pde = x_pde[:n_strap]
    y_pde = y_pde[:n_strap]
    
    # Sample plasma points
    while len(x_pde) < n_points:
        x = np.random.uniform(PHYSICAL_X_MIN, PHYSICAL_X_MAX, n_plasma * 2)
        y = np.random.uniform(PHYSICAL_Y_MIN, PHYSICAL_Y_MAX, n_plasma * 2)
        materials = evaluate_materials_np(x, y)
        is_plasma = (materials == MATERIAL_PLASMA)
        x_pde.extend(x[is_plasma].tolist())
        y_pde.extend(y[is_plasma].tolist())
    
    return np.array(x_pde[:n_points]), np.array(y_pde[:n_points])


def print_geometry_summary():
    """Print a summary of the geometry configuration."""
    print("SSWICH Geometry Summary (Vectorized Boolean Mask Implementation)")
    print("=" * 70)
    print(f"Domain: x ∈ [{PHYSICAL_X_MIN}, {PHYSICAL_X_MAX}] m")
    print(f"        y ∈ [{PHYSICAL_Y_MIN}, {PHYSICAL_Y_MAX}] m")
    print(f"Plasma Core: x ∈ [-{PLASMA_CORE_X_MAX}, {PLASMA_CORE_X_MAX}] m")
    print(f"            y ∈ [{PHYSICAL_Y_MIN}, {PLASMA_CORE_Y_MAX}] m")
    print()
    print("Material Types:")
    print(f"  MATERIAL_METAL = {MATERIAL_METAL}")
    print(f"  MATERIAL_VACUUM = {MATERIAL_VACUUM}")
    print(f"  MATERIAL_PLASMA = {MATERIAL_PLASMA}")
    print(f"  MATERIAL_PML = {MATERIAL_PML}")
    print()
    print("Boundary Segments:")
    all_segs = get_boundary_segments()
    pec_count = sum(1 for s in all_segs if s.bc_type == 'pec')
    open_count = sum(1 for s in all_segs if s.bc_type == 'open')
    source_count = sum(1 for s in all_segs if s.bc_type == 'source')
    print(f"  PEC segments: {pec_count}")
    print(f"  Open segments: {open_count}")
    print(f"  Source segments: {source_count}")


if __name__ == "__main__":
    print_geometry_summary()
