"""
SSWICH Geometry Definitions for PINN  (COMSOL-calibrated, physical-core domain)

Calibrated from the COMSOL export 000001_output.txt (model 2D-SSWICH.mph,
COMSOL 6.3) and Cao & Li, Plasma Sci. Technol. 27 (2025) 115101.

WHY WE STOP AT THE CORE, NOT THE MESH EDGE
------------------------------------------
The raw COMSOL mesh extends to x = +/-1.0, y = 0.964, but the outer frame
beyond |x| = 0.60 / y = 0.564 is a PERFECTLY MATCHED LAYER (PML). The PML is a
purely numerical absorber: its interior fields solve a complex-stretched
Maxwell operator and are NOT physical. COMSOL uses it to avoid both reflecting
PEC walls (back-reflections into the bulk) and an impractically large
natural-dissipation domain. It stands in for "the core plasma swallows the
outgoing fast wave with no reflection."

The PINN must therefore NOT reproduce the PML. We model only the physical core
and impose an OUTGOING RADIATION ('open') condition at the core/PML interface
(|x| = 0.60 and y = 0.564). There is no PML material and no PEC wall at +/-1.0.

Calibrated coordinates (metres):
    * Physical (core) domain:   x in [-0.60, 0.60],  y in [0.0, 0.564]
    * Radiation boundary:       x = +/-0.60 (y in [0.155, 0.564]),
                                y = 0.564   (x in [-0.60, 0.60])
    * Antenna aperture (OPEN):  y = 0.214   (septum + rib tops; NOT PEC,
                                             NOT a Faraday screen)
    * Limiter (bumper) top:     y = 0.224
    * Current straps (PEC):     |x| in [0.06, 0.17], y in [0.155, 0.175]
                                (centres x = +/-0.11; emitting top y = 0.175)
    * Out-of-domain corners:    y < 0.155 and |x| > 0.38  -> masked (METAL)
    * No vacuum region exists; the chambers are plasma-filled.

Material priority (low -> high):
    1. PLASMA (default, active computational core)
    2. OUT-OF-DOMAIN  (y < 0.155 and |x| > 0.38)  -> tagged METAL (masked)
    3. Solid metal: septum, ribs, bumpers/limiters, current straps
"""

from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict
import numpy as np
import torch

# ---------------------------------------------------------------------------
# Domain = physical plasma core only (PML deliberately excluded)
# ---------------------------------------------------------------------------
PHYSICAL_X_MIN = -0.60
PHYSICAL_X_MAX = 0.60
PHYSICAL_Y_MIN = 0.00
PHYSICAL_Y_MAX = 0.564

# Radiation-boundary locations (== core/PML interface edges)
PLASMA_CORE_X_MAX = 0.60
PLASMA_CORE_Y_MAX = 0.564

# Antenna mouth / structure heights
APERTURE_Y     = 0.214   # septum + rib tops; OPEN aperture, not PEC
LIMITER_TOP_Y  = 0.224   # bumper / limiter tops
BLOCK_BOTTOM_Y = 0.155   # plasma block bottom outside the antenna box
BOX_HALF_WIDTH = 0.38    # outer extent of the antenna-box footprint (|x|)

# Current-strap PEC conductors (floating in chamber plasma)
ANT_X_MIN = 0.06
ANT_X_MAX = 0.17
ANT_Y_MIN = 0.155
ANT_Y_MAX = 0.175        # emitting top surface

# Metal x-extents (|x|), from mesh-void detection
SEPTUM_HALF = 0.01
RIB_X_MIN, RIB_X_MAX   = 0.22, 0.25
BUMP_X_MIN, BUMP_X_MAX = 0.28, 0.38

# Material type integer codes (unchanged API)
MATERIAL_METAL = 0
MATERIAL_VACUUM = 1      # retained for API compatibility; never produced
MATERIAL_PLASMA = 2
MATERIAL_PML = 3         # retained for API compatibility; never produced


@dataclass
class BoundarySegment:
    x_min: float
    x_max: float
    y_min: float
    y_max: float
    normal_x: float
    normal_y: float
    bc_type: str     # 'pec', 'open' (radiation), or 'source'
    name: str

    @property
    def is_vertical(self) -> bool:
        return abs(self.x_max - self.x_min) < 1e-10

    @property
    def is_horizontal(self) -> bool:
        return abs(self.y_max - self.y_min) < 1e-10


# ---------------------------------------------------------------------------
# Material evaluation
# ---------------------------------------------------------------------------
def evaluate_materials_np(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    abs_x = np.abs(x)
    m = np.full_like(x, MATERIAL_PLASMA, dtype=np.int32)

    # Out-of-domain corners (below the plasma block, outside the antenna box)
    m[(y < BLOCK_BOTTOM_Y) & (abs_x > BOX_HALF_WIDTH)] = MATERIAL_METAL

    # Solid metal structures
    m[(abs_x <= SEPTUM_HALF) & (y >= 0.0) & (y <= APERTURE_Y)] = MATERIAL_METAL
    m[(abs_x >= RIB_X_MIN) & (abs_x <= RIB_X_MAX) & (y >= 0.0) & (y <= APERTURE_Y)] = MATERIAL_METAL
    m[(abs_x >= BUMP_X_MIN) & (abs_x <= BUMP_X_MAX) & (y >= 0.0) & (y <= LIMITER_TOP_Y)] = MATERIAL_METAL
    m[(abs_x >= ANT_X_MIN) & (abs_x <= ANT_X_MAX) & (y >= ANT_Y_MIN) & (y <= ANT_Y_MAX)] = MATERIAL_METAL
    return m


def evaluate_materials_torch(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    abs_x = torch.abs(x)
    m = torch.full_like(x, MATERIAL_PLASMA, dtype=torch.int32)

    m[(y < BLOCK_BOTTOM_Y) & (abs_x > BOX_HALF_WIDTH)] = MATERIAL_METAL

    m[(abs_x <= SEPTUM_HALF) & (y >= 0.0) & (y <= APERTURE_Y)] = MATERIAL_METAL
    m[(abs_x >= RIB_X_MIN) & (abs_x <= RIB_X_MAX) & (y >= 0.0) & (y <= APERTURE_Y)] = MATERIAL_METAL
    m[(abs_x >= BUMP_X_MIN) & (abs_x <= BUMP_X_MAX) & (y >= 0.0) & (y <= LIMITER_TOP_Y)] = MATERIAL_METAL
    m[(abs_x >= ANT_X_MIN) & (abs_x <= ANT_X_MAX) & (y >= ANT_Y_MIN) & (y <= ANT_Y_MAX)] = MATERIAL_METAL
    return m


# ---------------------------------------------------------------------------
# Boundary segments
# ---------------------------------------------------------------------------
def get_boundary_segments() -> List[BoundarySegment]:
    """
    PEC on real metal faces, 'source' on strap tops, 'open' (outgoing
    radiation) on the three core/PML interface edges. The aperture openings
    above the strap chambers are intentionally NOT constrained.
    Normals point out of metal / out of the domain.
    """
    s: List[BoundarySegment] = []

    # --- CURRENT-STRAP SOURCE (emitting top surface) ---
    s.append(BoundarySegment(-ANT_X_MAX, -ANT_X_MIN, ANT_Y_MAX, ANT_Y_MAX, 0.0, 1.0, 'source', 'left_strap_top'))
    s.append(BoundarySegment(ANT_X_MIN, ANT_X_MAX, ANT_Y_MAX, ANT_Y_MAX, 0.0, 1.0, 'source', 'right_strap_top'))

    # --- STRAP PEC SURFACES ---
    for sgn, tag in ((-1.0, 'left'), (1.0, 'right')):
        xi, xo = sgn * ANT_X_MIN, sgn * ANT_X_MAX
        lo, hi = min(xi, xo), max(xi, xo)
        s.append(BoundarySegment(lo, hi, ANT_Y_MIN, ANT_Y_MIN, 0.0, -1.0, 'pec', f'{tag}_strap_bottom'))
        s.append(BoundarySegment(xi, xi, ANT_Y_MIN, ANT_Y_MAX, -sgn, 0.0, 'pec', f'{tag}_strap_inner_wall'))
        s.append(BoundarySegment(xo, xo, ANT_Y_MIN, ANT_Y_MAX, sgn, 0.0, 'pec', f'{tag}_strap_outer_wall'))

    # --- SEPTUM ---
    s.append(BoundarySegment(-SEPTUM_HALF, -SEPTUM_HALF, 0.0, APERTURE_Y, -1.0, 0.0, 'pec', 'septum_left_face'))
    s.append(BoundarySegment(SEPTUM_HALF, SEPTUM_HALF, 0.0, APERTURE_Y, 1.0, 0.0, 'pec', 'septum_right_face'))
    s.append(BoundarySegment(-SEPTUM_HALF, SEPTUM_HALF, APERTURE_Y, APERTURE_Y, 0.0, 1.0, 'pec', 'septum_top_cap'))

    # --- RIBS and BUMPERS (mirror pair) ---
    for sgn, tag in ((-1.0, 'left'), (1.0, 'right')):
        xin, xout = sgn * RIB_X_MIN, sgn * RIB_X_MAX
        lo, hi = min(xin, xout), max(xin, xout)
        s.append(BoundarySegment(lo, hi, APERTURE_Y, APERTURE_Y, 0.0, 1.0, 'pec', f'{tag}_rib_top_cap'))
        s.append(BoundarySegment(xin, xin, 0.0, APERTURE_Y, -sgn, 0.0, 'pec', f'{tag}_rib_inner_face'))
        s.append(BoundarySegment(xout, xout, 0.0, APERTURE_Y, sgn, 0.0, 'pec', f'{tag}_rib_outer_face'))
        bin_, bout = sgn * BUMP_X_MIN, sgn * BUMP_X_MAX
        lo, hi = min(bin_, bout), max(bin_, bout)
        s.append(BoundarySegment(lo, hi, LIMITER_TOP_Y, LIMITER_TOP_Y, 0.0, 1.0, 'pec', f'{tag}_bumper_top_cap'))
        s.append(BoundarySegment(bin_, bin_, 0.0, LIMITER_TOP_Y, -sgn, 0.0, 'pec', f'{tag}_bumper_inner_face'))
        s.append(BoundarySegment(bout, bout, 0.0, LIMITER_TOP_Y, sgn, 0.0, 'pec', f'{tag}_bumper_outer_face'))

    # --- ANTENNA-BOX FLOOR (PEC at y = 0) ---
    s.append(BoundarySegment(-BOX_HALF_WIDTH, BOX_HALF_WIDTH, 0.0, 0.0, 0.0, -1.0, 'pec', 'box_floor'))

    # --- OUTGOING RADIATION BOUNDARY at the core/PML interface ---
    s.append(BoundarySegment(PHYSICAL_X_MIN, PHYSICAL_X_MIN, BLOCK_BOTTOM_Y, PLASMA_CORE_Y_MAX, -1.0, 0.0, 'open', 'left_radiation'))
    s.append(BoundarySegment(PHYSICAL_X_MAX, PHYSICAL_X_MAX, BLOCK_BOTTOM_Y, PLASMA_CORE_Y_MAX, 1.0, 0.0, 'open', 'right_radiation'))
    s.append(BoundarySegment(PHYSICAL_X_MIN, PHYSICAL_X_MAX, PLASMA_CORE_Y_MAX, PLASMA_CORE_Y_MAX, 0.0, 1.0, 'open', 'top_radiation'))

    return s


# ---------------------------------------------------------------------------
# Sampling helpers
# ---------------------------------------------------------------------------
def sample_plasma_points(n_points: int, seed: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
    if seed is not None:
        np.random.seed(seed)
    x_s, y_s = [], []
    while len(x_s) < n_points:
        need = int((n_points - len(x_s)) * 2.5)
        xs = np.random.uniform(PHYSICAL_X_MIN, PHYSICAL_X_MAX, max(need, 1000))
        ys = np.random.uniform(PHYSICAL_Y_MIN, PHYSICAL_Y_MAX, max(need, 1000))
        keep = evaluate_materials_np(xs, ys) == MATERIAL_PLASMA
        x_s.extend(xs[keep]); y_s.extend(ys[keep])
    return (np.array(x_s[:n_points], dtype=np.float32),
            np.array(y_s[:n_points], dtype=np.float32))


def sample_boundary_points(n_points_per_segment: int, seed: Optional[int] = None) -> Dict[str, Dict[str, np.ndarray]]:
    if seed is not None:
        np.random.seed(seed)
    grouped = {k: {'x': [], 'y': [], 'normal_x': [], 'normal_y': []} for k in ('pec', 'open', 'source')}
    for seg in get_boundary_segments():
        if seg.is_vertical:
            yp = np.random.uniform(seg.y_min, seg.y_max, n_points_per_segment)
            xp = np.full(n_points_per_segment, seg.x_min)
        else:
            xp = np.random.uniform(seg.x_min, seg.x_max, n_points_per_segment)
            yp = np.full(n_points_per_segment, seg.y_min)
        g = grouped[seg.bc_type]
        g['x'].extend(xp); g['y'].extend(yp)
        g['normal_x'].extend([seg.normal_x] * n_points_per_segment)
        g['normal_y'].extend([seg.normal_y] * n_points_per_segment)
    return {k: {kk: np.array(vv, dtype=np.float32) for kk, vv in v.items()} for k, v in grouped.items()}


def sample_guard_ring_points(n_points_per_edge: int, seed: Optional[int] = None
                             ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Dense PEC points on every metal->plasma vertical face, with correct
    symmetric normals for both +x and -x structures."""
    if seed is not None:
        np.random.seed(seed)
    x_l, y_l, nx_l, ny_l = [], [], [], []

    def add(x_face, y0, y1, nx):
        yy = np.linspace(y0, y1, n_points_per_edge)
        x_l.extend(np.full_like(yy, x_face)); y_l.extend(yy)
        nx_l.extend(np.full_like(yy, nx)); ny_l.extend(np.zeros_like(yy))

    add(-SEPTUM_HALF, 0.0, APERTURE_Y, -1.0)
    add(+SEPTUM_HALF, 0.0, APERTURE_Y, +1.0)
    for sgn in (-1.0, 1.0):
        add(sgn * RIB_X_MIN, 0.0, APERTURE_Y, -sgn)
        add(sgn * RIB_X_MAX, 0.0, APERTURE_Y, +sgn)
        add(sgn * BUMP_X_MIN, 0.0, LIMITER_TOP_Y, -sgn)
        add(sgn * BUMP_X_MAX, 0.0, LIMITER_TOP_Y, +sgn)
        add(sgn * ANT_X_MIN, ANT_Y_MIN, ANT_Y_MAX, -sgn)
        add(sgn * ANT_X_MAX, ANT_Y_MIN, ANT_Y_MAX, +sgn)
    return (np.array(x_l, dtype=np.float32), np.array(y_l, dtype=np.float32),
            np.array(nx_l, dtype=np.float32), np.array(ny_l, dtype=np.float32))


# ---------------------------------------------------------------------------
# Backward-compatibility API
# ---------------------------------------------------------------------------
def get_material_batch(x, y): return evaluate_materials_np(x, y)
def get_material_torch(x, y): return evaluate_materials_torch(x, y)
def get_material(x: float, y: float) -> int:
    return int(evaluate_materials_np(np.array([x]), np.array([y]))[0])
def get_domain_bounds() -> Tuple[float, float, float, float]:
    return (PHYSICAL_X_MIN, PHYSICAL_X_MAX, PHYSICAL_Y_MIN, PHYSICAL_Y_MAX)
def pec_segments() -> List[BoundarySegment]:
    return [s for s in get_boundary_segments() if s.bc_type == 'pec']
def open_segments() -> List[BoundarySegment]:
    return [s for s in get_boundary_segments() if s.bc_type == 'open']
def strap_source_segments() -> List[BoundarySegment]:
    return [s for s in get_boundary_segments() if s.bc_type == 'source']


def sample_points_from_segments(segments: List[BoundarySegment], n_points_per_segment: int
                                ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x_l, y_l, nx_l, ny_l = [], [], [], []
    for seg in segments:
        if seg.is_vertical:
            yp = np.random.uniform(seg.y_min, seg.y_max, n_points_per_segment)
            xp = np.full(n_points_per_segment, seg.x_min)
        else:
            xp = np.random.uniform(seg.x_min, seg.x_max, n_points_per_segment)
            yp = np.full(n_points_per_segment, seg.y_min)
        x_l.extend(xp); y_l.extend(yp)
        nx_l.extend([seg.normal_x] * n_points_per_segment)
        ny_l.extend([seg.normal_y] * n_points_per_segment)
    return np.array(x_l), np.array(y_l), np.array(nx_l), np.array(ny_l)


@dataclass
class Rectangle:
    x_min: float; x_max: float; y_min: float; y_max: float; name: str
    def contains(self, x, y):
        return (self.x_min <= x <= self.x_max) and (self.y_min <= y <= self.y_max)
    def contains_batch(self, x, y):
        return (x >= self.x_min) & (x <= self.x_max) & (y >= self.y_min) & (y <= self.y_max)


def metal_rectangles() -> List[Rectangle]:
    """Single source of truth for solid-metal boxes (import this in trainer)."""
    return [
        Rectangle(-SEPTUM_HALF, SEPTUM_HALF, 0.0, APERTURE_Y, 'septum'),
        Rectangle(-RIB_X_MAX, -RIB_X_MIN, 0.0, APERTURE_Y, 'left_rib'),
        Rectangle(RIB_X_MIN, RIB_X_MAX, 0.0, APERTURE_Y, 'right_rib'),
        Rectangle(-BUMP_X_MAX, -BUMP_X_MIN, 0.0, LIMITER_TOP_Y, 'left_bumper'),
        Rectangle(BUMP_X_MIN, BUMP_X_MAX, 0.0, LIMITER_TOP_Y, 'right_bumper'),
        Rectangle(-ANT_X_MAX, -ANT_X_MIN, ANT_Y_MIN, ANT_Y_MAX, 'left_strap'),
        Rectangle(ANT_X_MIN, ANT_X_MAX, ANT_Y_MIN, ANT_Y_MAX, 'right_strap'),
    ]


def side_void_rectangles() -> List[Rectangle]:
    return []  # no vacuum in the corrected model


def sample_pde_points(n_points: int, seed: Optional[int] = None, strap_fraction: float = 0.0
                      ) -> Tuple[np.ndarray, np.ndarray]:
    return sample_plasma_points(n_points, seed=seed)


def print_geometry_summary():
    print("SSWICH Geometry Summary (COMSOL-calibrated, physical core, no PML)")
    print("=" * 70)
    print(f"Domain (core): x in [{PHYSICAL_X_MIN}, {PHYSICAL_X_MAX}], y in [{PHYSICAL_Y_MIN}, {PHYSICAL_Y_MAX}]")
    print(f"Radiation boundary at |x|={PLASMA_CORE_X_MAX} and y={PLASMA_CORE_Y_MAX}")
    print(f"Aperture (open) y={APERTURE_Y}; limiter top y={LIMITER_TOP_Y}")
    print(f"Straps |x| in [{ANT_X_MIN}, {ANT_X_MAX}], y in [{ANT_Y_MIN}, {ANT_Y_MAX}]")
    segs = get_boundary_segments()
    for bc in ('pec', 'open', 'source'):
        print(f"  {bc} segments: {sum(1 for s in segs if s.bc_type == bc)}")


if __name__ == "__main__":
    print_geometry_summary()
