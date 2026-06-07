#!/usr/bin/env python3
"""
Multi-simulation dataloader for parametric PINN training.

Loads COMSOL data from multiple simulations, normalises fields by
I0r_A (antenna current) so the network learns unit-current fields,
and yields batches of format:

    {'coords': [B,2], 'params': [B,3], 'fields': [B,6]}

I0r_A factoring:
    Maxwell's equations are linear => E proportional to I0r_A.
    We divide all fields by I0r_A at load time, so the network
    predicts E / I0r_A.  At inference, multiply output by I0r_A.

    This collapses all I0r_A repeats into identical training targets,
    so by default we only load I0r_A = 1 per configuration.
"""

import numpy as np
import torch
from pathlib import Path
import pandas as pd
from typing import Dict, List, Optional

from prepare import DEVICE, DTYPE
from geometry import (
    PHYSICAL_X_MIN, PHYSICAL_X_MAX,
    PHYSICAL_Y_MIN, PHYSICAL_Y_MAX,
    get_material_batch, MATERIAL_PLASMA,
)
from stix_physics_parametric import normalize_params


# ── Default paths (overridable via constructor) ───────────────────────

_HERE = Path(__file__).resolve().parent
_PROJECT_ROOT = _HERE.parent

# These are defaults that will be used if None is passed to __init__
_DEFAULT_DB_BASE_REL = "Database_build_and_visu/Synthetic_Database"
_DEFAULT_META_CSV_REL = "Database_build_and_visu/simu_outputs.csv"
_DEFAULT_META_CSV_FILTERED_REL = "Database_build_and_visu/simu_outputs.filtered.csv"


# ── Helpers ───────────────────────────────────────────────────────────

def phys_to_norm(coords_phys: np.ndarray) -> np.ndarray:
    """Convert physical (x, y) coordinates to normalised [-1, 1]."""
    out = np.empty_like(coords_phys)
    # Linear scaling to [-1, 1] for SIREN network compatibility
    out[:, 0] = 2 * (coords_phys[:, 0] - PHYSICAL_X_MIN) / (PHYSICAL_X_MAX - PHYSICAL_X_MIN) - 1
    out[:, 1] = 2 * (coords_phys[:, 1] - PHYSICAL_Y_MIN) / (PHYSICAL_Y_MAX - PHYSICAL_Y_MIN) - 1
    return out


def norm_to_phys(coords_norm: np.ndarray) -> np.ndarray:
    """Convert normalised [-1, 1] coordinates back to physical (x, y)."""
    out = np.empty_like(coords_norm)
    # Inverse linear scaling from [-1, 1] to physical
    out[:, 0] = (coords_norm[:, 0] + 1) * (PHYSICAL_X_MAX - PHYSICAL_X_MIN) / 2 + PHYSICAL_X_MIN
    out[:, 1] = (coords_norm[:, 1] + 1) * (PHYSICAL_Y_MAX - PHYSICAL_Y_MIN) / 2 + PHYSICAL_Y_MIN
    return out


def _resolve_existing_path(path_like, expect_dir: bool, label: str) -> Path:
    p = Path(path_like)
    candidates = []
    if p.is_absolute():
        candidates.append(p)
    else:
        here = Path(__file__).resolve().parent
        candidates.extend([Path.cwd() / p, here / p, here.parent / p])

    for c in candidates:
        r = c.resolve()
        if expect_dir and r.is_dir():
            return r
        if (not expect_dir) and r.is_file():
            return r

    checked = "\n  - ".join(str(c) for c in candidates)
    kind = "directory" if expect_dir else "file"
    raise FileNotFoundError(f"{label} {kind} not found. Checked:\n  - {checked}")


def load_comsol_fields(simu_id: int, db_base: Path) -> np.ndarray:
    """Return [N, 8]: x, y, Ex_r, Ex_i, Ey_r, Ey_i, Ez_r, Ez_i."""
    for pattern in [f"{simu_id:06d}_output.txt", "000001_output.txt"]:
        fp = db_base / f"simu_{simu_id:06d}" / pattern
        if fp.exists():
            break
    else:
        raise FileNotFoundError(f"COMSOL data not found for simu {simu_id}")

    rows = []
    with open(fp) as f:
        for line in f:
            if line.startswith("%"):
                continue
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            try:
                x, y = float(parts[0]), float(parts[1])
                ex = complex(parts[2].replace("i", "j"))
                ey = complex(parts[3].replace("i", "j"))
                ez = complex(parts[4].replace("i", "j"))
                rows.append([x, y, ex.real, ex.imag, ey.real, ey.imag,
                             ez.real, ez.imag])
            except (ValueError, IndexError):
                continue
    return np.array(rows)


def filter_plasma(data: np.ndarray) -> np.ndarray:
    """Keep only points inside the plasma region."""
    x, y = data[:, 0], data[:, 1]
    dom = ((x >= PHYSICAL_X_MIN) & (x <= PHYSICAL_X_MAX) &
           (y >= PHYSICAL_Y_MIN) & (y <= PHYSICAL_Y_MAX))
    sub = data[dom]
    mat = get_material_batch(sub[:, 0], sub[:, 1])
    return sub[mat == MATERIAL_PLASMA]


# ── Dataset class ─────────────────────────────────────────────────────

class MultiSimulationDataset:
    """
    Dataset spanning multiple COMSOL simulations.

    Fields are normalised by I0r_A so the network learns unit-current
    response.  By default only I0r_A = 1 simulations are loaded (since
    all other I0r_A variants are trivially identical after scaling).
    """

    def __init__(
        self,
        simu_ids: Optional[List[int]] = None,
        I0r_filter: Optional[float] = 1.0,
        max_points_per_sim: int = 5000,
        seed: int = 42,
        db_base: Optional[Path] = None,
        meta_csv: Optional[Path] = None,
    ):
        """
        Args:
            simu_ids:            restrict to these sim IDs (default: all)
            I0r_filter:          only load this I0r_A value (default 1.0,
                                 set None to load all)
            max_points_per_sim:  subsample if simulation has more points
            seed:                random seed for reproducibility
            db_base:             path to Synthetic_Database directory
            meta_csv:            path to simu_outputs.csv
        """
        np.random.seed(seed)

        self.db_base = (
            _resolve_existing_path(db_base, expect_dir=True, label="db_base")
            if db_base else _resolve_existing_path(_PROJECT_ROOT / _DEFAULT_DB_BASE_REL, expect_dir=True, label="db_base")
        )
        if meta_csv:
            meta_path = _resolve_existing_path(meta_csv, expect_dir=False, label="meta_csv")
        else:
            filtered_default = _PROJECT_ROOT / _DEFAULT_META_CSV_FILTERED_REL
            if filtered_default.exists():
                meta_path = filtered_default.resolve()
                print(f"MultiSimulationDataset: using filtered metadata CSV -> {meta_path}")
            else:
                meta_path = _resolve_existing_path(
                    _PROJECT_ROOT / _DEFAULT_META_CSV_REL, expect_dir=False, label="meta_csv"
                )

        meta = pd.read_csv(meta_path)
        meta = meta[meta["Status"] == "SUCCESS"]

        if I0r_filter is not None:
            meta = meta[meta["I0r_A"] == I0r_filter]

        if simu_ids is not None:
            meta = meta[meta["Simu_ID"].isin(simu_ids)]

        self.meta = meta.reset_index(drop=True)
        self.simu_ids = sorted(self.meta["Simu_ID"].tolist())
        print(f"MultiSimulationDataset: loading {len(self.simu_ids)} simulations "
              f"(I0r_A={I0r_filter}) ...")

        self.sim_data = {}  # simu_id -> dict

        for i, simu_id in enumerate(self.simu_ids):
            row = self.meta[self.meta["Simu_ID"] == simu_id].iloc[0]
            I0r = row["I0r_A"]

            raw = load_comsol_fields(simu_id, self.db_base)
            plasma = filter_plasma(raw)

            if len(plasma) > max_points_per_sim:
                idx = np.random.choice(len(plasma), max_points_per_sim, replace=False)
                plasma = plasma[idx]

            coords_norm = phys_to_norm(plasma[:, :2])
            fields = plasma[:, 2:] / I0r       # unit-current normalisation

            params = normalize_params(
                d_m=row["d_m"],
                lambda_SOL=row["lambda_SOL_m"],
                n_lim=row["n_lim_m3"],
                I0=row["I0r_A"],
            )

            self.sim_data[simu_id] = {
                "coords": torch.tensor(coords_norm, dtype=DTYPE, device=DEVICE),
                "fields": torch.tensor(fields, dtype=DTYPE, device=DEVICE),
                "params": torch.tensor(params, dtype=DTYPE, device=DEVICE),
            }

            if (i + 1) % 50 == 0 or (i + 1) == len(self.simu_ids):
                print(f"  {i + 1}/{len(self.simu_ids)} loaded")

        # ── Per-component field normalisation ─────────────────────────
        # this is done so that each component of the E-field is on a similar scale
        # Compute RMS per column across ALL loaded data so each output
        # channel is O(1).  Store scale factors for denorm at inference.
        all_fields = torch.cat([d["fields"] for d in self.sim_data.values()], dim=0)
        self.field_scales = all_fields.pow(2).mean(dim=0).sqrt()           # [6]
        self.field_scales = torch.clamp(self.field_scales, min=1e-8)       # safety

        for sid in self.simu_ids:
            # RMS normalization of field outputs for training stability
            self.sim_data[sid]["fields"] = (
                self.sim_data[sid]["fields"] / self.field_scales
            )

        total = sum(len(d["coords"]) for d in self.sim_data.values())
        print(f"  Done. {len(self.sim_data)} sims, {total:,} total points.")
        print(f"  Field RMS scales: "
              f"Ex_r={self.field_scales[0]:.3f}  Ex_i={self.field_scales[1]:.3f}  "
              f"Ey_r={self.field_scales[2]:.3f}  Ey_i={self.field_scales[3]:.3f}  "
              f"Ez_r={self.field_scales[4]:.3f}  Ez_i={self.field_scales[5]:.3f}")

    def __len__(self):
        return len(self.simu_ids)

    def total_points(self):
        return sum(len(d["coords"]) for d in self.sim_data.values())

    def sample_batch(
        self,
        batch_size: int,
        n_sims: Optional[int] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Sample a mixed batch from multiple simulations.

        Args:
            batch_size:  total number of points in batch
            n_sims:      how many sims to draw from (default: min(8, total))

        Returns:
            {'coords': [B,2], 'params': [B,3], 'fields': [B,6]}
        """
        if n_sims is None:
            n_sims = min(8, len(self.simu_ids))

        chosen = np.random.choice(self.simu_ids, min(n_sims, len(self.simu_ids)),
                                  replace=False)
        pts_per = batch_size // len(chosen)

        coords_list, fields_list, params_list = [], [], []
        for sid in chosen:
            d = self.sim_data[sid]
            n = len(d["coords"])
            k = min(pts_per, n)
            idx = np.random.choice(n, k, replace=False)
            coords_list.append(d["coords"][idx])
            fields_list.append(d["fields"][idx])
            params_list.append(d["params"].unsqueeze(0).expand(k, -1))

        return {
            "coords": torch.cat(coords_list, dim=0),
            "fields": torch.cat(fields_list, dim=0),
            "params": torch.cat(params_list, dim=0),
        }
