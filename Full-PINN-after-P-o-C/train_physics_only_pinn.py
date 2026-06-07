#!/usr/bin/env python3
import argparse
import math
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import matplotlib.tri as tri

from prepare import DEVICE
from multi_sim_dataloader import MultiSimulationDataset
from geometry import (
    PHYSICAL_X_MIN, PHYSICAL_X_MAX,
    PHYSICAL_Y_MIN, PHYSICAL_Y_MAX,
    PLASMA_CORE_X_MAX, PLASMA_CORE_Y_MAX,
    sample_boundary_points,
    sample_pde_points,
    evaluate_materials_np,
    MATERIAL_METAL,
    MATERIAL_PLASMA,
    MATERIAL_VACUUM,
    MATERIAL_PML,
    get_boundary_segments,
    metal_rectangles,
    side_void_rectangles,
    sample_guard_ring_points,
)
from stix_physics_parametric import StixPhysicsParametric, normalize_params

try:
    import geometry_expanded
except ImportError:
    geometry_expanded = None

DTYPE = torch.float64
OUT_DIR = Path(__file__).resolve().parent


class FourierEmbedding(nn.Module):
    def __init__(self, scales=[0.5, 1.0], mapping_size: int = 64):
        super().__init__()
        self.B_list = nn.ParameterList()
        self.scale_atten = []
        for scale in scales:
            # 2 input dimensions (x, y)
            B = torch.randn(2, mapping_size, dtype=DTYPE) * float(scale)
            self.B_list.append(nn.Parameter(B, requires_grad=False))
            self.scale_atten.append(1.0 / math.sqrt(1.0 + float(scale) ** 2))

    def forward(self, x):
        features = []
        for i, B in enumerate(self.B_list):
            atten = self.scale_atten[i]
            x_proj = 2 * math.pi * (x @ B)
            features.append(atten * torch.sin(x_proj))
            features.append(atten * torch.cos(x_proj))
        return torch.cat(features, dim=-1)


class PhysicsOnlySIREN(nn.Module):
    def __init__(self, hidden_dim: int = 256, num_layers: int = 6, w0: float = 1.0, use_fourier: bool = True, fourier_scales=[0.5, 1.0], fourier_mapping_size: int = 64, activation: str = "siren"):
        super().__init__()
        self.w0 = w0
        self.use_fourier = use_fourier
        self.activation = activation
        
        if use_fourier:
            self.fourier = FourierEmbedding(fourier_scales, fourier_mapping_size)
            in_features = len(fourier_scales) * fourier_mapping_size * 2 + 4  # 4 params: d_m, lambda_SOL, n_lim, I0
        else:
            in_features = 6  # 2 coords + 4 params

        layers = [nn.Linear(in_features, hidden_dim)]
        for _ in range(num_layers - 1):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
        layers.append(nn.Linear(hidden_dim, 6))
        self.layers = nn.ModuleList(layers)
        self.reset_parameters()

    def reset_parameters(self):
        with torch.no_grad():
            for i, layer in enumerate(self.layers):
                n_in = layer.weight.shape[1]
                if self.activation == "siren":
                    bound = 1.0 / n_in if i == 0 else np.sqrt(6.0 / n_in) / self.w0
                else:
                    bound = np.sqrt(6.0 / n_in)
                nn.init.uniform_(layer.weight, -bound, bound)
                nn.init.zeros_(layer.bias)

    def forward(self, x):
        if self.use_fourier:
            coords = x[:, :2]
            params = x[:, 2:]
            coords_emb = self.fourier(coords)
            y = torch.cat([coords_emb, params], dim=1)
        else:
            y = x
            
        for layer in self.layers[:-1]:
            if self.activation == "siren":
                y = torch.sin(self.w0 * layer(y))
            elif self.activation == "swish":
                y = torch.nn.functional.silu(layer(y))
            elif self.activation == "tanh":
                y = torch.tanh(layer(y))
            elif self.activation == "gelu":
                y = torch.nn.functional.gelu(layer(y))
            else:
                raise ValueError(f"Unknown activation: {self.activation}")
        
        raw_output = self.layers[-1](y)
        return raw_output


class MaskedModel(nn.Module):
    """Wraps the field network with a hard PEC mask: u = phi(x,y) * NN(input).

    phi is a smooth function that is 0 on every metal rectangle (from
    geometry.metal_rectangles()) and ~1 elsewhere, so the field is
    STRUCTURALLY zero on metal for all 6 components -- no soft penalty, and
    signal cannot bleed across a barrier. This is the mechanism validated in
    the Helmholtz POC, applied to the full vector field.

    Input layout matches every call site: net_input = [coords_norm(2), params].
    The mask is differentiable in coords_norm, so PDE second derivatives of
    (phi * NN) are correct under autograd.
    """
    def __init__(self, base, x_range, y_range, rects, sharp=600.0):
        super().__init__()
        self.base = base
        self.x_range = x_range
        self.y_range = y_range
        self.rects = [(r.x_min, r.x_max, r.y_min, r.y_max) for r in rects]
        self.sharp = sharp

    def forward(self, net_input):
        out = self.base(net_input)                 # [B, 6]
        cn = net_input[:, :2]
        x = (cn[:, 0:1] + 1.0) / 2.0 * (self.x_range[1] - self.x_range[0]) + self.x_range[0]
        y = (cn[:, 1:2] + 1.0) / 2.0 * (self.y_range[1] - self.y_range[0]) + self.y_range[0]
        phi = torch.ones_like(x)
        s = self.sharp
        for (xm, xM, ym, yM) in self.rects:
            inside = (torch.sigmoid(s * (x - xm)) * torch.sigmoid(s * (xM - x)) *
                      torch.sigmoid(s * (y - ym)) * torch.sigmoid(s * (yM - y)))
            phi = phi * (1.0 - inside)
        return out * phi                            # broadcast over 6 channels

def phys_to_norm(coords_phys: np.ndarray, x_range, y_range) -> np.ndarray:
    out = np.empty_like(coords_phys)
    out[:, 0] = 2 * (coords_phys[:, 0] - x_range[0]) / (x_range[1] - x_range[0]) - 1
    out[:, 1] = 2 * (coords_phys[:, 1] - y_range[0]) / (y_range[1] - y_range[0]) - 1
    return out


def norm_to_phys(coords_norm: np.ndarray, x_range, y_range) -> np.ndarray:
    out = np.empty_like(coords_norm)
    out[:, 0] = (coords_norm[:, 0] + 1) * (x_range[1] - x_range[0]) / 2 + x_range[0]
    out[:, 1] = (coords_norm[:, 1] + 1) * (y_range[1] - y_range[0]) / 2 + y_range[0]
    return out


def parse_field_scales(value: str) -> torch.Tensor:
    parts = [float(x.strip()) for x in value.split(",")]
    if len(parts) != 6:
        raise ValueError("--field_scales must contain 6 comma-separated values")
    return torch.tensor(parts, dtype=DTYPE, device=DEVICE)


def scale_output(output: torch.Tensor, field_scales: torch.Tensor) -> torch.Tensor:
    return output * field_scales.to(device=output.device, dtype=output.dtype).unsqueeze(0)


def robust_vmax(values: np.ndarray, percentile: float = 98.0) -> float:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return 1.0
    vmax = np.percentile(np.abs(finite), percentile)
    return float(vmax) if np.isfinite(vmax) and vmax > 0 else 1.0


def phase_align_fields(pred: np.ndarray, gt: np.ndarray):
    pred_c = np.stack(
        [
            pred[:, 0] + 1j * pred[:, 1],
            pred[:, 2] + 1j * pred[:, 3],
            pred[:, 4] + 1j * pred[:, 5],
        ],
        axis=1,
    )
    gt_c = np.stack(
        [
            gt[:, 0] + 1j * gt[:, 1],
            gt[:, 2] + 1j * gt[:, 3],
            gt[:, 4] + 1j * gt[:, 5],
        ],
        axis=1,
    )
    inner = np.sum(gt_c * np.conj(pred_c))
    phase = np.angle(inner) if np.isfinite(inner) and np.abs(inner) > 0 else 0.0
    aligned_c = pred_c * np.exp(1j * phase)
    aligned = np.empty_like(pred)
    aligned[:, 0] = aligned_c[:, 0].real
    aligned[:, 1] = aligned_c[:, 0].imag
    aligned[:, 2] = aligned_c[:, 1].real
    aligned[:, 3] = aligned_c[:, 1].imag
    aligned[:, 4] = aligned_c[:, 2].real
    aligned[:, 5] = aligned_c[:, 2].imag
    return aligned, phase


def check_competing_gradients(model, loss_pde, loss_bc):
    """Check gradient pull of PDE vs BC losses to diagnose blotchy fields."""
    # 1. Clear existing gradients
    model.zero_grad()
    
    # 2. Calculate the backward pass for JUST the PDE
    loss_pde.backward(retain_graph=True)
    pde_grad_norm = torch.norm(torch.stack([p.grad.norm() for p in model.parameters() if p.grad is not None]))
    
    # 3. Clear and calculate the backward pass for JUST the BCs
    model.zero_grad()
    loss_bc.backward(retain_graph=True)
    bc_grad_norm = torch.norm(torch.stack([p.grad.norm() for p in model.parameters() if p.grad is not None]))
    
    # 4. Print to terminal
    print(f"PDE Grad Pull: {pde_grad_norm.item():.4e} | BC Grad Pull: {bc_grad_norm.item():.4e}")
    
    # Clear again before the real optimizer step
    model.zero_grad()
    return pde_grad_norm.item(), bc_grad_norm.item()


def sample_random_params(n: int, boundary_fraction: float = 0.25, I0_dummy: float = 1.0) -> torch.Tensor:
    """Sample random normalized parameters (d_m, lambda_SOL, n_lim, I0)."""
    from stix_physics_parametric import normalize_params
    n_uniform = int(n * (1.0 - boundary_fraction))
    n_boundary = n - n_uniform
    
    # Sample physical parameters
    d_m_uniform = np.random.uniform(-1.0, 1.0, n_uniform)
    lam_uniform = np.random.uniform(0.04, 0.18, n_uniform)
    nlim_uniform = 10.0 ** np.random.uniform(17.0, 18.4, n_uniform)
    i0_uniform = 10.0 ** np.random.uniform(0.0, 4.0, n_uniform)
    
    d_m_boundary = np.random.uniform(-1.0, 1.0, n_boundary)
    lam_boundary = np.random.uniform(0.04, 0.18, n_boundary)
    nlim_boundary = 10.0 ** np.random.uniform(17.0, 18.4, n_boundary)
    i0_boundary = np.full(n_boundary, I0_dummy)  # Dummy I0 for boundary points
    
    # Normalize and convert to tensor
    params_norm = []
    for i in range(n_uniform):
        params_norm.append(normalize_params(d_m_uniform[i], lam_uniform[i], nlim_uniform[i], i0_uniform[i]))
    for i in range(n_boundary):
        params_norm.append(normalize_params(d_m_boundary[i], lam_boundary[i], nlim_boundary[i], i0_boundary[i]))
    
    return torch.tensor(np.array(params_norm), dtype=DTYPE, device=DEVICE)


def sample_points_from_segments(segments, n_points: int, seed: int = None):
    rng = np.random.default_rng(seed)
    n_per = max(1, math.ceil(n_points / len(segments)))
    xs, ys, nxs, nys = [], [], [], []
    for seg in segments:
        t = rng.random(n_per)
        xs.append(seg.x_min + (seg.x_max - seg.x_min) * t)
        ys.append(seg.y_min + (seg.y_max - seg.y_min) * t)
        nxs.append(np.full(n_per, seg.normal_x))
        nys.append(np.full(n_per, seg.normal_y))
    x = np.concatenate(xs)[:n_points]
    y = np.concatenate(ys)[:n_points]
    nx = np.concatenate(nxs)[:n_points]
    ny = np.concatenate(nys)[:n_points]
    return x, y, nx, ny


def sample_region_pde_points(n_points: int, expanded: bool, epoch: int, seed: int = None):
    """Sample PDE collocation points with 80% in launch zone (antenna mouth & SOL gradient)."""
    rng = np.random.default_rng(seed)
    n_launch = int(0.80 * n_points)  # 80% to launch zone
    n_bulk = n_points - n_launch     # 20% to bulk

    # Sample bulk points (20%)
    if expanded and geometry_expanded is not None:
        xb, yb = geometry_expanded.sample_pde_points_expanded(n_bulk, seed=None if seed is None else seed + 1)
    else:
        xb, yb = sample_pde_points(n_bulk, seed=None if seed is None else seed + 1)

    # Sample launch zone points (80%) in y ∈ [0.155, 0.30], x ∈ [-0.35, 0.35]
    xl, yl = [], []
    while len(xl) < n_launch:
        xs = rng.uniform(-0.35, 0.35, max(1000, 3 * (n_launch - len(xl))))
        ys = rng.uniform(0.155, 0.30, max(1000, 3 * (n_launch - len(xl))))
        
        # Filter by material mask (plasma or vacuum only, not metal)
        mats = evaluate_materials_np(xs, ys)
        valid_mask = (mats == MATERIAL_PLASMA) | (mats == MATERIAL_VACUUM)
        
        xs_valid = xs[valid_mask]
        ys_valid = ys[valid_mask]
        
        xl.extend(xs_valid.tolist())
        yl.extend(ys_valid.tolist())

    x = np.concatenate([xb, np.array(xl[:n_launch], dtype=np.float32)])
    y = np.concatenate([yb, np.array(yl[:n_launch], dtype=np.float32)])
    
    # Create launch zone mask
    is_launch = np.concatenate([
        np.zeros(len(xb), dtype=bool),
        np.ones(n_launch, dtype=bool),
    ])
    
    labels = np.concatenate([
        np.zeros(len(xb), dtype=np.int64),
        np.ones(n_launch, dtype=np.int64),
    ])
    perm = rng.permutation(len(x))
    return x[perm], y[perm], labels[perm], is_launch[perm]


def sample_metal_interior_points(n_points: int, seed: int = None):
    """Sample inside the solid-metal rectangles defined in geometry.py
    (single source of truth) so these coordinates can never drift."""
    rng = np.random.default_rng(seed)
    boxes = [(r.x_min, r.x_max, r.y_min, r.y_max) for r in metal_rectangles()]

    xs_out, ys_out = [], []
    points_per_box = max(1, n_points // len(boxes))

    for (x_min, x_max, y_min, y_max) in boxes:
        xs_out.extend(rng.uniform(x_min, x_max, points_per_box).tolist())
        ys_out.extend(rng.uniform(y_min, y_max, points_per_box).tolist())

    coords = np.stack([np.array(xs_out[:n_points], dtype=np.float32),
                       np.array(ys_out[:n_points], dtype=np.float32)], axis=1)
    return coords


def sample_pml_points(n_points: int, x_range, y_range, seed: int = None):
    rng = np.random.default_rng(seed)
    xs_out, ys_out, weights_out = [], [], []
    x_abs_max = max(abs(x_range[0]), abs(x_range[1]))
    x_width = max(x_abs_max - PLASMA_CORE_X_MAX, 1e-6)
    y_width = max(y_range[1] - PLASMA_CORE_Y_MAX, 1e-6)
    while len(xs_out) < n_points:
        required = max(1000, 4 * (n_points - len(xs_out)))
        xs = rng.uniform(x_range[0], x_range[1], required)
        ys = rng.uniform(y_range[0], y_range[1], required)
        mats = evaluate_materials_np(xs, ys)
        mask = mats == MATERIAL_PML
        if np.any(mask):
            x_sel = xs[mask]
            y_sel = ys[mask]
            x_ramp = np.maximum(np.abs(x_sel) - PLASMA_CORE_X_MAX, 0.0) / x_width
            y_ramp = np.maximum(y_sel - PLASMA_CORE_Y_MAX, 0.0) / y_width
            weights = np.maximum(x_ramp, y_ramp) ** 2
            xs_out.extend(x_sel.tolist())
            ys_out.extend(y_sel.tolist())
            weights_out.extend(weights.tolist())
    coords = np.stack([np.array(xs_out[:n_points], dtype=np.float32), np.array(ys_out[:n_points], dtype=np.float32)], axis=1)
    weights = np.array(weights_out[:n_points], dtype=np.float32)
    return coords, weights


def tensor_coords(coords_phys: np.ndarray, x_range, y_range) -> torch.Tensor:
    coords_norm = phys_to_norm(coords_phys, x_range, y_range)
    return torch.tensor(coords_norm, dtype=DTYPE, device=DEVICE)


def complex_fields(output: torch.Tensor):
    ex = torch.complex(output[:, 0:1], output[:, 1:2])
    ey = torch.complex(output[:, 2:3], output[:, 3:4])
    ez = torch.complex(output[:, 4:5], output[:, 5:6])
    return ex, ey, ez


def pec_tangential_loss(model, coords_norm, normals, params, field_scales):
    output = scale_output(model(torch.cat([coords_norm, params], dim=1)), field_scales)
    ex, ey, ez = complex_fields(output)
    nx = normals[:, 0:1]
    ny = normals[:, 1:2]
    e_dot_n = ex * nx + ey * ny
    et_x = ex - e_dot_n * nx
    et_y = ey - e_dot_n * ny
    sxr, sxi, syr, syi, szr, szi = field_scales.to(output.device)
    return (
        (et_x.real / sxr).pow(2) + (et_x.imag / sxi).pow(2)
        + (et_y.real / syr).pow(2) + (et_y.imag / syi).pow(2)
        + (ez.real / szr).pow(2) + (ez.imag / szi).pow(2)
    ).mean()


def source_anchor_loss(model, coords_norm, params, x_range, amplitude: float, phase_deg: float, field_scales):
    output = model(torch.cat([coords_norm, params], dim=1))
    x_phys = (coords_norm[:, 0:1] + 1.0) * (x_range[1] - x_range[0]) / 2.0 + x_range[0]
    d_m = params[:, 0:1]
    phase = math.radians(phase_deg)
    left_target_r = torch.full_like(d_m, amplitude * math.cos(phase))
    left_target_i = torch.full_like(d_m, amplitude * math.sin(phase))
    right_target_r = amplitude * math.cos(phase) * d_m
    right_target_i = amplitude * math.sin(phase) * d_m
    target_ez_r = torch.where(x_phys < 0.0, left_target_r, right_target_r)
    target_ez_i = torch.where(x_phys < 0.0, left_target_i, right_target_i)
    ez_r_scale = field_scales[4].to(output.device)
    ez_i_scale = field_scales[5].to(output.device)
    return torch.mean((output[:, 4:5] - target_ez_r / ez_r_scale) ** 2 + (output[:, 5:6] - target_ez_i / ez_i_scale) ** 2)


def metal_interior_loss(model, coords_norm, params, field_scales):
    """Force fields to zero inside metal regions."""
    output = scale_output(model(torch.cat([coords_norm, params], dim=1)), field_scales)
    return output.pow(2).mean()


def sommerfeld_loss(model, coords_norm, normals, params, k0, x_range, y_range, field_scales):
    coords = coords_norm.clone().requires_grad_(True)
    output = scale_output(model(torch.cat([coords, params.detach()], dim=1)), field_scales)
    ex, ey, ez = complex_fields(output)
    sx = 2.0 / (x_range[1] - x_range[0])
    sy = 2.0 / (y_range[1] - y_range[0])

    def grad_of(f):
        gu = torch.autograd.grad(f.real.sum(), coords, create_graph=True, retain_graph=True)[0]
        gv = torch.autograd.grad(f.imag.sum(), coords, create_graph=True, retain_graph=True)[0]
        return torch.complex(gu[:, 0:1], gv[:, 0:1]) * sx, torch.complex(gu[:, 1:2], gv[:, 1:2]) * sy

    dex_dx, dex_dy = grad_of(ex)
    dey_dx, dey_dy = grad_of(ey)
    dez_dx, dez_dy = grad_of(ez)
    nx = normals[:, 0:1]
    ny = normals[:, 1:2]
    curl_z = dey_dx - dex_dy
    comp_x = ny * curl_z
    comp_y = -nx * curl_z
    comp_z = -nx * dez_dx - ny * dez_dy
    e_dot_n = ex * nx + ey * ny
    et_x = ex - e_dot_n * nx
    et_y = ey - e_dot_n * ny
    res_x = comp_x - 1j * k0 * et_x
    res_y = comp_y - 1j * k0 * et_y
    res_z = comp_z - 1j * k0 * ez
    sxr, sxi, syr, syi, szr, szi = field_scales.to(output.device)
    return (
        (res_x.real / sxr).pow(2) + (res_x.imag / sxi).pow(2)
        + (res_y.real / syr).pow(2) + (res_y.imag / syi).pow(2)
        + (res_z.real / szr).pow(2) + (res_z.imag / szi).pow(2)
    ).mean()


def pml_absorption_loss(model, coords_norm, weights, params):
    output = model(torch.cat([coords_norm, params], dim=1))
    point_loss = output.pow(2).mean(dim=1)
    return (weights * point_loss).mean()


def prepare_boundaries(x_range, y_range, n_per_segment: int, near_wall_distance: float, expanded: bool, open_boundary_location: str, keep_outer_chamber_pec: bool):
    segments = get_boundary_segments()
    moved_outer = []
    pec_segments = []
    for seg in segments:
        is_outer_side = seg.name in {"left_outer_chamber_wall", "right_outer_chamber_wall"}
        if seg.bc_type == "pec" and is_outer_side and not keep_outer_chamber_pec:
            moved_outer.append(seg)
        elif seg.bc_type == "pec":
            pec_segments.append(seg)
    source_segments = [seg for seg in segments if seg.bc_type == "source"]
    core_open_segments = [seg for seg in segments if seg.bc_type == "open"] + moved_outer

    xp, yp, nxp, nyp = sample_points_from_segments(pec_segments, n_per_segment * len(pec_segments), seed=0)
    pec_phys = np.stack([xp, yp], axis=1)
    pec_normals_np = np.stack([nxp, nyp], axis=1)
    plus = pec_phys + near_wall_distance * pec_normals_np
    minus = pec_phys - near_wall_distance * pec_normals_np
    plus_mat = evaluate_materials_np(plus[:, 0], plus[:, 1])
    minus_mat = evaluate_materials_np(minus[:, 0], minus[:, 1])
    use_plus = plus_mat != MATERIAL_METAL
    use_minus = (plus_mat == MATERIAL_METAL) & (minus_mat != MATERIAL_METAL)
    near_phys = np.where(use_plus[:, None], plus, pec_phys)
    near_phys = np.where(use_minus[:, None], minus, near_phys)

    xs, ys, _, _ = sample_points_from_segments(source_segments, n_per_segment * len(source_segments), seed=2)
    source_phys = np.stack([xs, ys], axis=1)

    pec_norm = tensor_coords(pec_phys, x_range, y_range)
    near_norm = tensor_coords(near_phys, x_range, y_range)
    source_norm = tensor_coords(source_phys, x_range, y_range)
    pec_normals = torch.tensor(pec_normals_np, dtype=DTYPE, device=DEVICE)

    open_segments = []
    if open_boundary_location in {"core", "both"}:
        open_segments.extend(core_open_segments)
    if expanded and geometry_expanded is not None and open_boundary_location in {"expanded", "both"}:
        open_segments.extend(geometry_expanded.expanded_open_segments())
    if expanded and geometry_expanded is not None and open_boundary_location == "expanded":
        open_points = max(3 * n_per_segment, 600)
    else:
        open_points = max(n_per_segment * max(1, len(open_segments)), 600)

    if open_segments:
        xo, yo, nxo, nyo = sample_points_from_segments(open_segments, open_points, seed=1)
        open_phys = np.stack([xo, yo], axis=1)
        open_normals_np = np.stack([nxo, nyo], axis=1)
    else:
        open_phys = np.empty((0, 2), dtype=np.float32)
        open_normals_np = np.empty((0, 2), dtype=np.float32)

    open_norm = tensor_coords(open_phys, x_range, y_range)
    open_normals = torch.tensor(open_normals_np, dtype=DTYPE, device=DEVICE)
    return pec_norm, near_norm, pec_normals, open_norm, open_normals, source_norm


def plot_prediction_only_fields(model, x_range, y_range, output_path: Path, field_scales):
    model.eval()
    nx, ny = 260, 200
    x = np.linspace(PHYSICAL_X_MIN, PHYSICAL_X_MAX, nx)
    y = np.linspace(PHYSICAL_Y_MIN, PHYSICAL_Y_MAX, ny)
    X, Y = np.meshgrid(x, y)
    coords_phys = np.stack([X.ravel(), Y.ravel()], axis=1)
    coords_norm = torch.tensor(phys_to_norm(coords_phys, x_range, y_range), dtype=DTYPE, device=DEVICE)
    params = torch.zeros(len(coords_norm), 4, dtype=DTYPE, device=DEVICE)
    params[:, 0] = -1.0  # d_m = -1 (dipole)
    params[:, 3] = 0.0   # I0 = 1 A (log10(1) = 0)
    with torch.no_grad():
        pred = scale_output(model(torch.cat([coords_norm, params], dim=1)), field_scales).cpu().numpy()
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    names = ["Re(Ex)", "Im(Ex)", "Re(Ey)", "Im(Ey)", "Re(Ez)", "Im(Ez)"]
    for ax, idx, name in zip(axes.ravel(), range(6), names):
        z = pred[:, idx].reshape(ny, nx)
        vmax = np.percentile(np.abs(z), 98) or 1.0
        im = ax.pcolormesh(X, Y, z, shading="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        for rect in metal_rectangles():
            ax.add_patch(plt.Rectangle((rect.x_min, rect.y_min), rect.x_max - rect.x_min, rect.y_max - rect.y_min, color="gray", alpha=0.55))
        for rect in side_void_rectangles():
            ax.add_patch(plt.Rectangle((rect.x_min, rect.y_min), rect.x_max - rect.x_min, rect.y_max - rect.y_min, fill=False, edgecolor="cyan", linestyle="--"))
        ax.set_aspect("equal")
        ax.set_title(name)
        fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def get_masked_triangulation(coords_phys: np.ndarray) -> tri.Triangulation:
    triang = tri.Triangulation(coords_phys[:, 0], coords_phys[:, 1])
    x_tri = coords_phys[triang.triangles, 0].mean(axis=1)
    y_tri = coords_phys[triang.triangles, 1].mean(axis=1)
    mats = evaluate_materials_np(x_tri, y_tri)
    # Mask any triangles that lie in metal, vacuum pockets, or PML
    triang.set_mask(mats != MATERIAL_PLASMA)
    return triang


def plot_dataset_comparison(model, x_range, y_range, output_path: Path, args, field_scales):
    default_db = OUT_DIR / "Synthetic_Database"
    default_meta = OUT_DIR / "simu_outputs.filtered.csv"
    db_base = Path(args.db_dir) if args.db_dir else (default_db if default_db.exists() else None)
    meta_csv = Path(args.meta_csv) if args.meta_csv else (default_meta if default_meta.exists() else None)
    dataset = MultiSimulationDataset(
        simu_ids=[args.plot_simu_id],
        max_points_per_sim=args.plot_max_points,
        db_base=db_base,
        meta_csv=meta_csv,
    )
    if args.plot_simu_id not in dataset.sim_data:
        raise ValueError(f"Simulation {args.plot_simu_id} was not loaded")

    sim = dataset.sim_data[args.plot_simu_id]
    coords_default_norm = sim["coords"].detach().cpu().numpy()
    coords_phys = norm_to_phys(
        coords_default_norm,
        (PHYSICAL_X_MIN, PHYSICAL_X_MAX),
        (PHYSICAL_Y_MIN, PHYSICAL_Y_MAX),
    )
    coords_model_norm = torch.tensor(phys_to_norm(coords_phys, x_range, y_range), dtype=DTYPE, device=DEVICE)
    params = sim["params"].to(device=DEVICE, dtype=DTYPE).unsqueeze(0).expand(len(coords_model_norm), -1)
    gt = (sim["fields"] * dataset.field_scales.to(sim["fields"].device).unsqueeze(0)).detach().cpu().numpy()

    # --- GLOBAL UNIFIED MODEL EVALUATION ---
    model.eval()
    
    with torch.no_grad():
        t_coords = torch.cat([coords_model_norm, params], dim=1)
        pred = scale_output(model(t_coords), field_scales).detach().cpu().numpy()

    triang = get_masked_triangulation(coords_phys)
    names = ["Re(Ex)", "Im(Ex)", "Re(Ey)", "Im(Ey)", "Re(Ez)", "Im(Ez)"]
    fig, axes = plt.subplots(2, 6, figsize=(30, 9), sharex=True, sharey=True)

    for idx, name in enumerate(names):
        gt_vals = gt[:, idx]
        pred_vals = pred[:, idx]
        print(
            f"{name:7s} GT[min,max]=[{gt_vals.min(): .3e},{gt_vals.max(): .3e}] "
            f"PINN[min,max]=[{pred_vals.min(): .3e},{pred_vals.max(): .3e}]"
        )
        gt_vmax = robust_vmax(gt_vals, args.plot_percentile)
        pred_vmax = robust_vmax(pred_vals, args.plot_percentile)
        ratio = pred_vmax / gt_vmax if gt_vmax > 0 else 0.0

        gt_levels = np.linspace(-gt_vmax, gt_vmax, 81)
        pred_levels = np.linspace(-pred_vmax, pred_vmax, 81)

        im0 = axes[0, idx].tricontourf(triang, gt_vals, levels=gt_levels, cmap="RdBu_r", extend="both")
        axes[0, idx].set_title(f"GT {name}\n±{gt_vmax:.2e}")
        axes[0, idx].set_aspect("equal")
        fig.colorbar(im0, ax=axes[0, idx], shrink=0.75)

        im1 = axes[1, idx].tricontourf(triang, pred_vals, levels=pred_levels, cmap="RdBu_r", extend="both")
        axes[1, idx].set_title(f"PINN {name}\n±{pred_vmax:.2e}, {ratio:.2e}×GT")
        axes[1, idx].set_aspect("equal")
        axes[1, idx].set_xlabel("x (m)")
        fig.colorbar(im1, ax=axes[1, idx], shrink=0.75)

    axes[0, 0].set_ylabel("GT y (m)")
    axes[1, 0].set_ylabel("PINN y (m)")
    fig.suptitle(f"Physics-only PINN vs COMSOL fields: simu_{args.plot_simu_id:06d}", fontsize=16)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Saved dataset comparison plot -> {output_path}")

    pred_aligned, phase = phase_align_fields(pred, gt)
    aligned_path = output_path.with_name(output_path.stem + "_phase_aligned" + output_path.suffix)
    fig2, axes2 = plt.subplots(2, 6, figsize=(30, 9), sharex=True, sharey=True)
    for idx, name in enumerate(names):
        gt_vals = gt[:, idx]
        pred_vals = pred_aligned[:, idx]
        gt_vmax = robust_vmax(gt_vals, args.plot_percentile)
        pred_vmax = robust_vmax(pred_vals, args.plot_percentile)
        ratio = pred_vmax / gt_vmax if gt_vmax > 0 else 0.0
        gt_levels = np.linspace(-gt_vmax, gt_vmax, 81)
        pred_levels = np.linspace(-pred_vmax, pred_vmax, 81)
        im0 = axes2[0, idx].tricontourf(triang, gt_vals, levels=gt_levels, cmap="RdBu_r", extend="both")
        axes2[0, idx].set_title(f"GT {name}\n±{gt_vmax:.2e}")
        axes2[0, idx].set_aspect("equal")
        fig2.colorbar(im0, ax=axes2[0, idx], shrink=0.75)
        im1 = axes2[1, idx].tricontourf(triang, pred_vals, levels=pred_levels, cmap="RdBu_r", extend="both")
        axes2[1, idx].set_title(f"PINN aligned {name}\n±{pred_vmax:.2e}, {ratio:.2e}×GT")
        axes2[1, idx].set_aspect("equal")
        axes2[1, idx].set_xlabel("x (m)")
        fig2.colorbar(im1, ax=axes2[1, idx], shrink=0.75)
    axes2[0, 0].set_ylabel("GT y (m)")
    axes2[1, 0].set_ylabel("PINN y (m)")
    fig2.suptitle(f"Phase-aligned PINN vs COMSOL: simu_{args.plot_simu_id:06d}, phase={math.degrees(phase):.1f}°", fontsize=16)
    fig2.tight_layout()
    fig2.savefig(aligned_path, dpi=150)
    plt.close(fig2)
    print(f"Saved phase-aligned dataset comparison plot -> {aligned_path}")


def plot_loss_curves(history, output_path: Path):
    fig2, ax = plt.subplots(figsize=(8, 5))
    for key, values in history.items():
        if values:
            ax.semilogy(values, label=key)
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    fig2.tight_layout()
    fig2.savefig(output_path, dpi=150)
    plt.close(fig2)
    print(f"Saved loss curves -> {output_path}")


def train(args):
    torch.set_default_dtype(DTYPE)
    if args.threads is not None:
        torch.set_num_threads(args.threads)
    if DEVICE == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    if args.expanded_geom and geometry_expanded is not None:
        x_range = (geometry_expanded.EXPANDED_X_MIN, geometry_expanded.EXPANDED_X_MAX)
        y_range = (PHYSICAL_Y_MIN, geometry_expanded.EXPANDED_Y_MAX)
    else:
        x_range = (PHYSICAL_X_MIN, PHYSICAL_X_MAX)
        y_range = (PHYSICAL_Y_MIN, PHYSICAL_Y_MAX)

    field_scales = parse_field_scales(args.field_scales)
    print(f"Physics field scales [Exr, Exi, Eyr, Eyi, Ezr, Ezi]: {field_scales.detach().cpu().numpy()}")

    fourier_scales = [float(x.strip()) for x in args.fourier_scales.split(",")]
    print(f"Fourier embedding: use_fourier={args.use_fourier}, scales={fourier_scales}, mapping_size={args.fourier_mapping_size}")

    rng = np.random.default_rng(args.seed)

    # --- INSTANTIATE SINGLE GLOBAL UNIFIED MODEL ---
    # Single network across entire domain for automatic continuity at y=0.21
    model = PhysicsOnlySIREN(
        args.hidden, args.layers, args.w0,
        use_fourier=args.use_fourier,
        fourier_scales=fourier_scales,
        fourier_mapping_size=args.fourier_mapping_size,
        activation=args.activation
    ).to(device=DEVICE, dtype=DTYPE)

    # Hard PEC mask: u = phi(x,y) * NN. Structurally zeroes the field on every
    # metal rectangle for all 6 components (replaces the soft guard-ring /
    # metal-interior penalties; prevents cross-barrier bleeding). Validated in
    # the Helmholtz POC.
    if args.hard_mask:
        model = MaskedModel(model, x_range, y_range, metal_rectangles(),
                            sharp=args.mask_sharpness).to(device=DEVICE, dtype=DTYPE)
        print(f"Hard PEC mask ENABLED over {len(metal_rectangles())} metal rectangles "
              f"(sharpness={args.mask_sharpness})")

    # Single centralized optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs), eta_min=args.lr_min)

    physics = StixPhysicsParametric(
        frequency=args.frequency,
        B0=args.B0,
        pitch_angle=args.pitch_angle,
        field_scales=field_scales,
        x_range=x_range,
        y_range=y_range,
        source_mode=args.source_mode,
        source_strength=args.source_strength,
        source_sigma_x=args.source_sigma_x,
        source_sigma_y=args.source_sigma_y,
        source_y_offset=args.source_y_offset,
        ez_corridor_weight=args.ez_corridor_weight,
        ez_corridor_halfwidth=args.ez_corridor_halfwidth,
        ez_corridor_y_min=args.ez_corridor_y_min,
        ez_corridor_y_max=args.ez_corridor_y_max,
    )

    pec_norm, near_norm, pec_normals, open_norm, open_normals, source_norm = prepare_boundaries(
        x_range,
        y_range,
        args.bc_points_per_segment,
        args.near_wall_distance,
        args.expanded_geom,
        args.open_boundary_location,
        args.keep_outer_chamber_pec,
    )

    history = {"total": [], "pde": [], "pde_norm": [], "pde_bulk": [], "pde_launch": [], "bc": [], "near": [], "open": [], "pml": [], "metal": [], "source": [], "anchor": [], "guard_ring": [], "pde_x": [], "pde_y": [], "pde_z": []}
    start = time.time()
    pde_loss_scale = None if args.pde_loss_scale <= 0.0 else torch.tensor(args.pde_loss_scale, dtype=DTYPE, device=DEVICE)

    # Load database once before epoch loop
    import pandas as pd
    df_sims = pd.read_csv(args.meta_csv)
    df_sims = df_sims[df_sims['Status'] == 'SUCCESS'].reset_index(drop=True)
    print(f"Loaded {len(df_sims)} successful simulations from database")

    # Dynamic gradient normalization parameters (Wang's Method: scale BC down, not PDE up)
    w_bc_dynamic = 1.0  # Start at 1.0, not a massive multiplier
    alpha_ema = 0.1  # Exponential moving average to prevent chaotic jumps

    for epoch in range(args.epochs):
        optimizer.zero_grad()
        xp, yp, labels_np, is_launch_np = sample_region_pde_points(args.phys_batch, args.expanded_geom, epoch=epoch, seed=None)
        coords_phys = np.stack([xp, yp], axis=1)
        coords_norm = tensor_coords(coords_phys, x_range, y_range)
        
        # Sample parameters from database
        active_row = df_sims.sample(n=1, random_state=None).iloc[0]
        params_norm_vec = normalize_params(
            d_m=float(active_row['d_m']),
            lambda_SOL=float(active_row['lambda_SOL_m']),
            n_lim=float(active_row['n_lim_m3']),
            I0=float(active_row['I0r_A']),
        )
        pc_params = torch.tensor(params_norm_vec, dtype=DTYPE, device=DEVICE) \
                         .unsqueeze(0).expand(args.phys_batch, -1).contiguous()
        
        residual = physics.pde_residual(model, coords_norm, pc_params)
        labels = torch.tensor(labels_np, dtype=torch.long, device=DEVICE)
        is_launch = torch.tensor(is_launch_np, dtype=torch.bool, device=DEVICE)
        bulk_mask = labels == 0
        launch_mask = labels == 1

        # Component-wise loss balancing to prevent amplitude collapse
        res_x_sq = residual[:, 0].abs().pow(2)
        res_y_sq = residual[:, 1].abs().pow(2)
        res_z_sq = residual[:, 2].abs().pow(2)

        # Apply 4× weight multiplier for launch zone points
        if torch.any(is_launch):
            res_x_sq[is_launch] *= 4.0
            res_y_sq[is_launch] *= 4.0
            res_z_sq[is_launch] *= 4.0

        if torch.any(bulk_mask):
            loss_bulk_x = res_x_sq[bulk_mask].mean()
            loss_bulk_y = res_y_sq[bulk_mask].mean()
            loss_bulk_z = res_z_sq[bulk_mask].mean()
            loss_pde_bulk = loss_bulk_x + loss_bulk_y + loss_bulk_z
        else:
            loss_pde_bulk = torch.zeros((), dtype=DTYPE, device=DEVICE)

        if torch.any(launch_mask):
            loss_launch_x = res_x_sq[launch_mask].mean()
            loss_launch_y = res_y_sq[launch_mask].mean()
            loss_launch_z = res_z_sq[launch_mask].mean()
            loss_pde_launch = loss_launch_x + loss_launch_y + loss_launch_z
        else:
            loss_pde_launch = torch.zeros((), dtype=DTYPE, device=DEVICE)

        loss_pde = args.pde_bulk_weight * loss_pde_bulk + args.pde_launch_weight * loss_pde_launch
        if pde_loss_scale is None:
            if args.pde_manual_scale > 0:
                pde_loss_scale = torch.tensor(args.pde_manual_scale, dtype=DTYPE, device=DEVICE)
                print(f"Using manual PDE loss scale: {pde_loss_scale.item():.3e}")
            else:
                pde_loss_scale = torch.clamp(loss_pde.detach(), min=torch.tensor(1.0, dtype=DTYPE, device=DEVICE))
                print(f"Using adaptive PDE loss scale: {pde_loss_scale.item():.3e}")
        loss_pde_norm = loss_pde / pde_loss_scale

        bc_params = sample_random_params(len(pec_norm), boundary_fraction=0.0, I0_dummy=1.0)
        loss_bc_raw = pec_tangential_loss(model, pec_norm, pec_normals, bc_params, field_scales)
        near_params = sample_random_params(len(near_norm), boundary_fraction=0.0, I0_dummy=1.0)
        loss_near_raw = pec_tangential_loss(model, near_norm, pec_normals, near_params, field_scales)

        ramp = min(1.0, float(epoch + 1) / max(1, args.bc_ramp_epochs))
        target_bc = args.bc_target_pde_ratio * ramp * loss_pde_norm.detach()
        bc_adaptive = target_bc / (loss_bc_raw.detach() + args.near_weight * loss_near_raw.detach() + 1e-12)
        bc_weight = torch.clamp(bc_adaptive, min=args.bc_weight, max=args.bc_weight_max)
        loss_bc = bc_weight * (loss_bc_raw + args.near_weight * loss_near_raw)

        if args.open_weight > 0.0 and len(open_norm) > 0:
            open_params = sample_random_params(len(open_norm), boundary_fraction=0.0, I0_dummy=1.0)
            loss_open = sommerfeld_loss(model, open_norm, open_normals, open_params, physics.k0, x_range, y_range, field_scales)
        else:
            loss_open = torch.zeros((), dtype=DTYPE, device=DEVICE)

        if args.pml_weight > 0.0:
            pml_phys, pml_weights_np = sample_pml_points(args.pml_batch, x_range, y_range)
            pml_norm = tensor_coords(pml_phys, x_range, y_range)
            pml_weights = torch.tensor(pml_weights_np, dtype=DTYPE, device=DEVICE)
            pml_params = sample_random_params(len(pml_norm), boundary_fraction=0.0, I0_dummy=1.0)
            loss_pml = pml_absorption_loss(model, pml_norm, pml_weights, pml_params)
        else:
            loss_pml = torch.zeros((), dtype=DTYPE, device=DEVICE)

        if args.metal_weight > 0.0:
            metal_phys = sample_metal_interior_points(args.metal_batch)
            metal_norm = tensor_coords(metal_phys, x_range, y_range)
            metal_params = sample_random_params(len(metal_norm), boundary_fraction=0.0, I0_dummy=1.0)
            loss_metal = metal_interior_loss(model, metal_norm, metal_params, field_scales)
        else:
            loss_metal = torch.zeros((), dtype=DTYPE, device=DEVICE)

        # Guard ring loss: dense PEC boundary on metal-plasma interfaces
        if args.guard_ring_weight > 0.0:
            guard_phys_x, guard_phys_y, guard_nx, guard_ny = sample_guard_ring_points(args.guard_ring_points_per_edge, seed=None)
            guard_norm = tensor_coords(np.stack([guard_phys_x, guard_phys_y], axis=1), x_range, y_range)
            guard_normals = torch.tensor(np.stack([guard_nx, guard_ny], axis=1), dtype=DTYPE, device=DEVICE)
            guard_params = sample_random_params(len(guard_norm), boundary_fraction=0.0, I0_dummy=1.0)
            loss_guard_ring = pec_tangential_loss(model, guard_norm, guard_normals, guard_params, field_scales)
        else:
            loss_guard_ring = torch.zeros((), dtype=DTYPE, device=DEVICE)

        # --- (REMOVED) FARADAY SHIELD ---
        # The y~=0.214 line is the antenna APERTURE, not a Faraday screen: it
        # is an OPEN radiating mouth where Ez is maximal (Cao & Li Fig 6).
        # Forcing Ez=0 there was unphysical. PEC is enforced only on the real
        # metal (septum/rib/bumper caps) via the guard ring / pec losses.
        loss_faraday_shield = torch.zeros((), dtype=DTYPE, device=DEVICE)

        # Hard Dirichlet BC on antenna surface (replaces volumetric source)
        if args.source_anchor_weight > 0.0:
            source_params = sample_random_params(len(source_norm), boundary_fraction=0.0, I0_dummy=1.0)
            loss_source = source_anchor_loss(model, source_norm, source_params, x_range, args.source_anchor_amplitude, args.source_anchor_phase_deg, field_scales)
        else:
            loss_source = torch.zeros((), dtype=DTYPE, device=DEVICE)

        # --- SOFT DIPOLE RATIO ANCHOR ---
        # Enforces d_m phasing without hardcoding amplitude.
        # Sampled just above the corrected strap tops (|x| in [0.06,0.17], y~0.18).
        s_xl = rng.uniform(-0.170, -0.060, 100)
        s_xr = rng.uniform(0.060, 0.170, 100)
        s_y = np.full(100, 0.180)

        strap_l_norm = torch.tensor(
            tensor_coords(np.stack([s_xl, s_y], axis=1), x_range, y_range),
            dtype=DTYPE, device=DEVICE)
        strap_r_norm = torch.tensor(
            tensor_coords(np.stack([s_xr, s_y], axis=1), x_range, y_range),
            dtype=DTYPE, device=DEVICE)

        strap_params = pc_params[0:1].expand(100, -1).contiguous()

        pred_l = model(torch.cat([strap_l_norm, strap_params], dim=1)) * field_scales
        pred_r = model(torch.cat([strap_r_norm, strap_params], dim=1)) * field_scales

        d_m_active = float(active_row['d_m'])

        # Anchor: enforce Ey_left / Ey_right ≈ d_m_active (ratio only, no hardcoded amplitude)
        # Use cross-multiplication form for numerical stability
        Ey_l = pred_l[:, 2]
        Ey_r = pred_r[:, 2]
        loss_anchor = (Ey_l - d_m_active * Ey_r).pow(2).mean()

        # Exponential decay with residual floor — soft anchor that never fully disappears
        anchor_weight = args.anchor_weight * (
            np.exp(-epoch / args.anchor_decay_epochs) + 1e-3
        )

        # Bundle rigid boundary losses
        total_bc_loss = loss_bc + args.metal_weight * loss_metal + loss_faraday_shield + args.source_anchor_weight * loss_source

        # Dynamic gradient normalization (Wang's Method: scale BC down, not PDE up)
        pde_grad_norm, bc_grad_norm = check_competing_gradients(model, loss_pde_norm, total_bc_loss)
        
        # INVERT THE TARGET (Wang's Method): scale dominant BC gradients DOWN to match PDE
        target_w_bc = pde_grad_norm / (bc_grad_norm + 1e-8)
        
        # Smooth update using EMA to prevent chaotic jumps
        w_bc_dynamic = (1 - alpha_ema) * w_bc_dynamic + alpha_ema * target_w_bc
        
        # Apply dynamic weight to BOUNDARIES, keep PDE weight fixed
        total_loss = (args.pde_weight * loss_pde_norm) + (w_bc_dynamic * total_bc_loss) + args.open_weight * loss_open + args.pml_weight * loss_pml + args.guard_ring_weight * loss_guard_ring + anchor_weight * loss_anchor
        
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()
        scheduler.step()

        history["total"].append(total_loss.item())
        history["pde"].append(loss_pde.item())
        history["pde_norm"].append(loss_pde_norm.item())
        history["pde_bulk"].append(loss_pde_bulk.item() if torch.any(bulk_mask) else 0.0)
        history["pde_launch"].append(loss_pde_launch.item() if torch.any(launch_mask) else 0.0)
        history["bc"].append(loss_bc.item())
        history["near"].append(loss_near_raw.item())
        history["open"].append(loss_open.item())
        history["pml"].append(loss_pml.item())
        history["metal"].append(loss_metal.item())
        history["source"].append(loss_source.item())
        history["anchor"].append(loss_anchor.item())
        history["guard_ring"].append(loss_guard_ring.item())
        history["pde_x"].append(res_x_sq.mean().item())
        history["pde_y"].append(res_y_sq.mean().item())
        history["pde_z"].append(res_z_sq.mean().item())

        # Print epoch counter every epoch for progress monitoring
        print(f"Epoch {epoch+1}/{args.epochs} - Progress: {(epoch+1)/args.epochs*100:.1f}%", flush=True)

        if epoch % args.log_every == 0 or epoch == args.epochs - 1:
            print(
                f"Ep {epoch:05d}/{args.epochs} total={total_loss.item():.3e} "
                f"pde={loss_pde.item():.3e} pde_n={loss_pde_norm.item():.3e} "
                f"bc={loss_bc.item():.3e} near={loss_near_raw.item():.3e} "
                f"open={loss_open.item():.3e} pml={loss_pml.item():.3e} metal={loss_metal.item():.3e} source={loss_source.item():.3e} "
                f"anchor={loss_anchor.item():.3e} guard_ring={loss_guard_ring.item():.3e} "
                f"lr={scheduler.get_last_lr()[0]:.1e} t={time.time() - start:.0f}s",
                flush=True,
            )

        if not args.no_plot and (epoch % args.plot_interval == 0 or epoch == args.epochs - 1):
            if args.plot_dir:
                plot_dir = Path(args.plot_dir)
            else:
                plot_dir_name = "Training-Plots-With-Fourier" if args.use_fourier else "Training-Plots-No-Fourier"
                plot_dir = OUT_DIR / plot_dir_name
            plot_dir.mkdir(parents=True, exist_ok=True)
            plot_path = plot_dir / f"epoch_{epoch:05d}.png"
            try:
                plot_dataset_comparison(model, x_range, y_range, plot_path, args, field_scales)
            except Exception as exc:
                print(f"Dataset comparison plot skipped at epoch {epoch}: {exc}")
                plot_prediction_only_fields(model, x_range, y_range, plot_path, field_scales)
            print(f"Saved epoch {epoch} plot -> {plot_path}")

        if not torch.isfinite(total_loss):
            print(f"Non-finite combined loss ({total_loss.item():.3e}) detected; stopping.")
            break

    save_path = OUT_DIR / args.output
    torch.save({"model_state_dict": model.state_dict(), "history": history, "x_range": x_range, "y_range": y_range, "field_scales": field_scales, "pde_loss_scale": pde_loss_scale}, save_path)
    print(f"Saved model -> {save_path}")
    if not args.no_plot:
        plot_path = save_path.with_suffix(".png")
        try:
            plot_dataset_comparison(model, x_range, y_range, plot_path, args, field_scales)
        except Exception as exc:
            print(f"Dataset comparison plot skipped: {exc}")
            plot_prediction_only_fields(model, x_range, y_range, plot_path, field_scales)
            print(f"Saved prediction-only field plot -> {plot_path}")
        plot_loss_curves(history, plot_path.with_name(plot_path.stem + "_loss.png"))
    return model, history


def parse_args():
    p = argparse.ArgumentParser(description="Physics-only SSWICH Stix PINN trainer")
    p.add_argument("--epochs", type=int, default=2000)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--layers", type=int, default=6)
    p.add_argument("--w0", type=float, default=1.0)
    p.add_argument("--activation", choices=["siren", "swish", "tanh", "gelu"], default="siren")
    p.add_argument("--use_fourier", action="store_true", default=True)
    p.add_argument("--no_fourier", dest="use_fourier", action="store_false")
    p.add_argument("--fourier_scales", type=str, default="0.5,1.0")
    p.add_argument("--fourier_mapping_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--lr_min", type=float, default=1e-5)
    p.add_argument("--phys_batch", type=int, default=6000) # INCREASE POINT DENSITY HERE!!
    p.add_argument("--bc_points_per_segment", type=int, default=96)
    p.add_argument("--pde_weight", type=float, default=1.0)
    p.add_argument("--pde_loss_scale", type=float, default=0.0)
    # Residual is already non-dimensional (scale_z~=k0^2|P| in the physics
    # module + per-component field_scales). 0.0 => adaptive normalization to
    # O(1); the old 1e7 was a stale band-aid for an un-normalized residual.
    p.add_argument("--pde_manual_scale", type=float, default=0.0)
    p.add_argument("--pde_bulk_weight", type=float, default=1.0)
    p.add_argument("--pde_launch_weight", type=float, default=8.0)
    p.add_argument("--bc_weight", type=float, default=2.0)
    p.add_argument("--bc_weight_max", type=float, default=80.0)
    p.add_argument("--bc_target_pde_ratio", type=float, default=0.10)
    p.add_argument("--bc_ramp_epochs", type=int, default=300)
    p.add_argument("--near_weight", type=float, default=2.0)
    p.add_argument("--near_wall_distance", type=float, default=0.006)
    p.add_argument("--open_weight", type=float, default=1.0)
    p.add_argument("--open_boundary_location", choices=["core", "expanded", "both", "none"], default="core")
    p.add_argument("--keep_outer_chamber_pec", action="store_true")
    p.add_argument("--pml_weight", type=float, default=0.0)  # no PML in core domain
    p.add_argument("--pml_batch", type=int, default=512)
    # Hard PEC mask replaces soft metal penalties -> default metal_weight 0.
    p.add_argument("--metal_weight", type=float, default=0.0)
    p.add_argument("--hard_mask", action="store_true", default=True,
                   help="enforce E=0 on metal structurally via u=phi*NN (recommended)")
    p.add_argument("--no_hard_mask", dest="hard_mask", action="store_false")
    p.add_argument("--mask_sharpness", type=float, default=600.0,
                   help="need sharpness*thinnest_half_width >~6; 600 clears the 2cm septum/strap")
    p.add_argument("--metal_batch", type=int, default=512)
    p.add_argument("--guard_ring_weight", type=float, default=0.0)  # replaced by hard mask
    p.add_argument("--guard_ring_points_per_edge", type=int, default=50)
    # 0.0: the physical excitation is the Gaussian Jz current already inside
    # pde_residual. The Ez-Dirichlet anchor below double-drives Ez and is left
    # off by default; raise only if you deliberately want a hard surface BC.
    p.add_argument("--source_anchor_weight", type=float, default=0.0)
    p.add_argument("--source_anchor_amplitude", type=float, default=1.0)
    p.add_argument("--source_anchor_phase_deg", type=float, default=-90.0)
    p.add_argument("--source_mode", choices=["smooth", "hard", "none"], default="smooth")
    p.add_argument("--source_strength", type=float, default=1.0)
    p.add_argument("--source_sigma_x", type=float, default=0.018)
    p.add_argument("--source_sigma_y", type=float, default=0.012)
    p.add_argument("--source_y_offset", type=float, default=0.0)
    p.add_argument("--anchor_weight", type=float, default=5.0)
    p.add_argument("--anchor_decay_epochs", type=int, default=50)
    p.add_argument("--ez_corridor_weight", type=float, default=1.0)
    p.add_argument("--ez_corridor_halfwidth", type=float, default=0.05)
    p.add_argument("--ez_corridor_y_min", type=float, default=0.18)
    p.add_argument("--ez_corridor_y_max", type=float, default=0.35)
    p.add_argument("--plot_dir", type=str, default=None)
    p.add_argument("--param_boundary_fraction", type=float, default=0.25)
    p.add_argument("--frequency", type=float, default=48e6)
    p.add_argument("--B0", type=float, default=2.5)
    p.add_argument("--pitch_angle", type=float, default=7.0)
    p.add_argument("--field_scales", type=str, default="25,1.5,500,120,80,500")
    p.add_argument("--expanded_geom", action="store_true")
    p.add_argument("--grad_clip", type=float, default=5.0)
    p.add_argument("--log_every", type=int, default=50)
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no_plot", action="store_true")
    p.add_argument("--plot_interval", type=int, default=50)
    p.add_argument("--plot_simu_id", type=int, default=34)
    p.add_argument("--plot_max_points", type=int, default=8000)
    p.add_argument("--plot_percentile", type=float, default=98.0)
    p.add_argument("--db_dir", type=str, default=None)
    p.add_argument("--meta_csv", type=str, default="simu_outputs.filtered.csv")
    p.add_argument("--output", type=str, default="physics_only_pinn.pt")
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
