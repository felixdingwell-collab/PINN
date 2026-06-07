# Physics-Only PINN Training - CUDA Deployment Package

## Overview

This package contains the physics-only PINN trainer for SSWICH antenna wave propagation simulation. The model uses SIREN activation with Fourier features and implements:

- **Physics-informed training** with Maxwell wave equation residual
- **Metal masking** to prevent PDE evaluation inside metal structures (Fix A)
- **Guard ring strategy** with dense PEC boundary sampling on metal-plasma interfaces (Fix B)
- **Wang's Method** dynamic gradient normalization to balance PDE and BC gradients
- **Gaussian source** replacing rectangular source for better physical accuracy
- **Structured parametric batching** by sampling from database
- **Antenna launch zone oversampling** (80% points in launch zone, 20% in bulk)

## Installation

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Verify CUDA availability
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
```

## Files

- `train_physics_only_pinn.py` - Main training script
- `geometry.py` - Geometry definitions and boundary sampling (includes guard ring)
- `stix_physics_parametric.py` - Physics equations and PDE residual computation
- `prepare.py` - Device configuration and utilities
- `simu_outputs.filtered.csv` - Parameter database for sampling
- `requirements.txt` - Python dependencies

## Training Commands

### Basic Training (Recommended Starting Point)

```bash
python train_physics_only_pinn.py \
    --phys_batch 10000 \
    --epochs 2000 \
    --activation siren \
    --w0 1.0 \
    --use_fourier \
    --fourier_scales 0.5,1.0 \
    --fourier_mapping_size 64 \
    --hidden 256 \
    --layers 6 \
    --lr 1e-3 \
    --lr_min 1e-5 \
    --pde_weight 10.0 \
    --bc_weight 2.0 \
    --metal_weight 5.0 \
    --guard_ring_weight 5.0 \
    --guard_ring_points_per_edge 50 \
    --open_weight 1.0 \
    --pml_weight 0.5 \
    --source_anchor_weight 10.0 \
    --anchor_weight 5.0 \
    --anchor_decay_epochs 50 \
    --frequency 48e6 \
    --B0 2.5 \
    --pitch_angle 7.0 \
    --field_scales 25,1.5,500,120,80,500 \
    --output physics_only_pinn.pt \
    --no_plot
```

### Key Parameters Explained

**Point Density & Sampling:**
- `--phys_batch 10000` - Total PDE collocation points (increase for better spatial resolution)
- `--pde_bulk_weight 1.0` - Weight for bulk plasma PDE loss
- `--pde_launch_weight 8.0` - Weight for launch zone PDE loss (higher for difficult physics)

**Guard Ring (Septum Smoothing Fix):**
- `--guard_ring_weight 5.0` - Weight for guard ring PEC boundary loss
- `--guard_ring_points_per_edge 50` - Points per metal edge (increase for sharper boundaries)

**Metal Masking:**
- `--metal_weight 5.0` - Weight for metal interior PEC loss
- `--metal_batch 512` - Points sampled inside metal structures

**Dynamic Gradient Normalization (Wang's Method):**
- Automatically enabled - scales BC gradients down to match PDE gradients
- Prevents gradient explosions while maintaining training stability

**Source & Anchor:**
- `--source_mode smooth` - Gaussian source (default)
- `--source_strength 1.0` - Source amplitude
- `--source_sigma_x 0.018` - Gaussian width in x
- `--source_sigma_y 0.012` - Gaussian width in y
- `--anchor_weight 5.0` - Antenna ratio anchor loss weight
- `--anchor_decay_epochs 50` - Exponential decay timescale

**Network Architecture:**
- `--activation siren` - SIREN activation (recommended for high-frequency fields)
- `--w0 1.0` - SIREN frequency parameter
- `--use_fourier` - Enable Fourier feature mapping
- `--hidden 256` - Hidden layer width
- `--layers 6` - Number of hidden layers

**Training Settings:**
- `--epochs 2000` - Total training epochs
- `--lr 1e-3` - Initial learning rate
- `--lr_min 1e-5` - Minimum learning rate (cosine annealing)
- `--grad_clip 5.0` - Gradient clipping threshold

## Output

The training script saves:
- `physics_only_pinn.pt` - Model checkpoint with history and field scales
- Loss curves (if plotting enabled, remove `--no_plot`)

## Notes

1. **CUDA Memory:** Increase `--phys_batch` may require more GPU memory. If OOM occurs, reduce batch size or use gradient accumulation.

2. **Guard Ring Density:** If field bleeding across septum persists, increase `--guard_ring_points_per_edge` to 100 or 200.

3. **Point Density:** For bulk plasma blotchiness, increase `--phys_batch` to 20000 or higher.

4. **Database:** The script samples parameters from `simu_outputs.filtered.csv`. Ensure this file contains successful simulations with Status = 'SUCCESS'.

5. **No Plotting:** The `--no_plot` flag is set to avoid matplotlib dependencies on headless CUDA machines. Remove it if you want field plots.

## Monitoring

Training logs every 50 epochs (configurable with `--log_every`):
```
Ep 00000/2000 total=... pde=... pde_n=... bc=... near=... open=... pml=... metal=... source=... anchor=... guard_ring=...
```

Watch for:
- `pde_n` (normalized PDE loss) should decrease steadily
- `guard_ring` should be low (PEC condition enforced)
- `metal` should be low (fields zero inside metal)
- Gradient norms printed every 50 epochs (Wang's Method diagnostic)


pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}'); print(f'CUDA version: {torch.version.cuda}')"

nvidia-smi

python -c "import torch; print(torch.version.cuda)"


Traceback (most recent call last):
  File "C:\Users\Alexa\Desktop\CUDA_DEPLOYMENT\train_physics_only_pinn.py", line 14, in <module>
    from multi_sim_dataloader import MultiSimulationDataset
  File "C:\Users\Alexa\Desktop\CUDA_DEPLOYMENT\multi_sim_dataloader.py", line 32, in <module>
    from stix_physics_parametric import normalize_params
  File "C:\Users\Alexa\Desktop\CUDA_DEPLOYMENT\stix_physics_parametric.py", line 24, in <module>
    from stix_physics import StixDielectric, C, EPSILON0, MU0, E_CHARGE, ME, MP, MD
ModuleNotFoundError: No module named 'stix_physics'
PS C:\Users\Alexa\Desktop\CUDA_DEPLOYMENT> 





python train_physics_only_pinn.py \
    --phys_batch 10000 \
    --epochs 1000 \
    --activation siren \
    --w0 1.0 \
    --use_fourier \
    --fourier_scales 0.5,1.0 \
    --fourier_mapping_size 64 \
    --hidden 256 \
    --layers 6 \
    --lr 1e-3 \
    --lr_min 1e-5 \
    --pde_weight 10.0 \
    --bc_weight 2.0 \
    --metal_weight 5.0 \
    --guard_ring_weight 5.0 \
    --guard_ring_points_per_edge 50 \
    --open_weight 1.0 \
    --pml_weight 0.5 \
    --source_anchor_weight 10.0 \
    --anchor_weight 5.0 \
    --anchor_decay_epochs 50 \
    --frequency 48e6 \
    --B0 2.5 \
    --pitch_angle 7.0 \
    --field_scales 25,1.5,500,120,80,500 \
    --output physics_only_pinn.pt \
    --no_plot