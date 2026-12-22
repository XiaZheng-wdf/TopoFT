<div align="center">

# Taming TRELLIS.2: Topology-Aware Online Post-Training for 3D Mesh Generation

**ICLR 2027**

[Download TopoFT](https://github.com/XiaZheng-wdf/TopoFT/raw/refs/heads/main/checkpoints/topoft_seed123_step3500.safetensors) · [Quick Start](#quick-start) · [Training](#training) · [Citation](#citation)

</div>

![TRELLIS.2 (top) and TopoFT (bottom). Red boxes highlight gaps and other local mesh defects.](comparison.png)

## Overview

**TopoFT** helps [TRELLIS.2](https://github.com/microsoft/TRELLIS.2) generate meshes that are easier to simplify and slice for 3D printing. Across four benchmarks, it reduces non-manifold edges, non-manifold vertices, and boundary edges while preserving geometric fidelity.

During online training, TopoFT compares several meshes generated from the same image. It assigns each shape token a share of the mesh-level score, so the Stage-2 generator learns which local decisions to reinforce and which to suppress.

| Downstream metric across four benchmarks | TRELLIS.2 | TopoFT |
|---|---:|---:|
| Meshes simplified to 10% of the original face count ↑ | 52.7–91.0% | **95.8–99.4%** |
| Open-wall path ratio after slicing ↓ | 15.7–22.9% | **8.0–14.5%** |

## Installation

Start on Linux with an NVIDIA GPU, CUDA Toolkit and Conda. If you already have a working [TRELLIS.2 environment](https://github.com/microsoft/TRELLIS.2#installation), skip to `conda activate trellis2`.

```bash
git clone --recursive https://github.com/microsoft/TRELLIS.2.git
cd TRELLIS.2
. ./setup.sh --new-env --basic --flash-attn --nvdiffrast --nvdiffrec --cumesh --o-voxel --flexgemm
cd ..

conda activate trellis2
git clone https://github.com/XiaZheng-wdf/TopoFT.git
cd TopoFT
python -m pip install pandas Pillow numpy safetensors 'transformers>=4.56' open3d trimesh huggingface_hub
```

If O-Voxel was built in place, add its parent directory to the import path with `export PYTHONPATH="/path/to/TRELLIS.2/o-voxel:${PYTHONPATH:-}"`. Verify the extension with `python -c "import torch, o_voxel._C"`.

Optional CPU acceleration for topology scoring during training requires a C++17 compiler with OpenMP.

```bash
g++ -O3 -std=c++17 -fopenmp -shared -fPIC trellis2/rlft/rewards/topoft_native.cpp \
  -o trellis2/rlft/rewards/_topoft_native.so
```

## Pretrained Models

| Model | Resolution used | LoRA rank | Download |
|---|---|---:|---|
| TRELLIS.2-4B | 512³ | — | [Hugging Face](https://huggingface.co/microsoft/TRELLIS.2-4B) |
| TopoFT Stage-2 adapter | 512³ | 64 | [Download](https://github.com/XiaZheng-wdf/TopoFT/raw/refs/heads/main/checkpoints/topoft_seed123_step3500.safetensors) |

The pipeline downloads the base model on first use. Obtain access to [DINOv3](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m) and [RMBG-2.0](https://huggingface.co/briaai/RMBG-2.0), then sign in with `hf auth login`.

The pretrained TopoFT adapter is included in the repository at
`checkpoints/topoft_seed123_step3500.safetensors`.
No additional adapter download is required after cloning.

## Quick Start

Place a single-object image at `input.png` in the repository root. Run this block to load the adapter and export the mesh geometry to `outputs/mesh.obj`.

```bash
ATTN_BACKEND=sdpa SPARSE_ATTN_BACKEND=sdpa python - <<'PY'
from pathlib import Path
import trimesh
from PIL import Image
from safetensors.torch import load_file
from trellis2.pipelines import Trellis2ImageTo3DPipeline
from scripts.rlft.common.models import apply_lora_to_linear_modules

pipe = Trellis2ImageTo3DPipeline.from_pretrained("microsoft/TRELLIS.2-4B")
model = pipe.models["shape_slat_flow_model_512"]
apply_lora_to_linear_modules(model, 64, 128, 0.0, ["to_q", "to_kv", "to_out", "to_qkv"])
weights = load_file("checkpoints/topoft_seed123_step3500.safetensors")
assert set(weights) == {k for k, p in model.named_parameters() if p.requires_grad}
model.load_state_dict(weights, strict=False)
model.eval()
pipe.cuda()

mesh = pipe.run(Image.open("input.png"), pipeline_type="512", seed=123)[0]
Path("outputs").mkdir(exist_ok=True)
trimesh.Trimesh(mesh.vertices.cpu().numpy(), mesh.faces.cpu().numpy(),
                process=False).export("outputs/mesh.obj")
PY
```

## Training

### Data preparation

The repository includes a [sample index](inputs/package_samples.csv) and [training schedule](inputs/data/schedules/seed_123.csv). Prepare the Objaverse-XL views and caches separately. Resolve each index path relative to `inputs/`.

| Index column | Required file |
|---|---|
| `processed_image_path` | 512 × 512 RGBA PNG |
| `stage1_path` | PyTorch dictionary with integer `coords` of shape [N, 4] in batch, x, y, z order |
| `reference_path` | PyTorch dictionary with matching `coords`, a positive edge count `E_ref` and N per-token counts `E_ref_per_token` that sum to it |

Download the frozen models to the paths used by the trainer.

```bash
hf download microsoft/TRELLIS.2-4B --revision af44b45f2e35a493886929c6d786e563ec68364d \
  --include 'pipeline.json' 'ckpts/slat_flow_img2shape_dit_1_3B_512_bf16.*' 'ckpts/shape_dec_next_dc_f16c32_fp16.*' \
  --local-dir inputs/data/models/trellis2
hf download facebook/dinov3-vitl16-pretrain-lvd1689m --local-dir inputs/data/models/dinov3
```

### Train on two GPUs

The original run used Python 3.10, PyTorch 2.11.0+cu128 and two RTX PRO 6000 GPUs. The command below validates and saves a checkpoint every 100 updates.

```bash
bash run_training.sh --method topoft --seed 123 --gpu-ids 0,1 \
  --micro-batch-size 4 --rollout-batch-size 4 --num-workers 12 \
  --max-updates 3500 --eval-interval 100 --eval-batch-size 2 \
  --data-root inputs/data --output-root runs/seed123
```

For a one-update smoke test, set `--max-updates 1 --eval-interval 0` and use `--output-root runs/smoke`.

### Resume training

To resume at step 2,400, replace the final line of the training command with the following. Use an empty output directory for each new segment.

```bash
  --data-root inputs/data --resume runs/seed123/checkpoint_002400.pt --output-root runs/seed123_resume
```

**Reproducibility.** The public trainer applies the [complexity penalty](metadata/objective_transition.json) and [low-variance mask](metadata/low_variance_policy.json) from step one and samples noise per candidate. These changes affect the training trajectory. See the [original run configuration](metadata/run_config_seed123_step3500.json).

## Citation

```bibtex
@inproceedings{topoft2027,
  title     = {Taming {TRELLIS.2}: Topology-Aware Online Post-Training for {3D} Mesh Generation},
  booktitle = {International Conference on Learning Representations},
  year      = {2027}
}
```

## Acknowledgments and License

We thank the [TRELLIS.2](https://github.com/microsoft/TRELLIS.2) team for sharing their code and models. The bundled TRELLIS.2 code is covered by the [upstream MIT license](LICENSE-TRELLIS.2).
