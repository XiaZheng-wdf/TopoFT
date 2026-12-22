"""Frozen TRELLIS.2 components used for Stage-2 training."""

import json
from pathlib import Path


def load_reference_pipeline(data_root: Path, device: str):
    import torch
    from trellis2 import models
    from trellis2.modules.image_feature_extractor import DinoV3FeatureExtractor
    from trellis2.pipelines import samplers
    from trellis2.pipelines.trellis2_image_to_3d import Trellis2ImageTo3DPipeline

    model_root = data_root / "models" / "trellis2"
    args = json.loads((model_root / "pipeline.json").read_text(encoding="utf-8"))["args"]
    loaded = {
        "shape_slat_flow_model_512": models.from_pretrained(
            str(model_root / args["models"]["shape_slat_flow_model_512"])
        ),
        "shape_slat_decoder": models.from_pretrained(str(model_root / args["models"]["shape_slat_decoder"])),
    }
    pipeline = Trellis2ImageTo3DPipeline(loaded)
    sampler = args["shape_slat_sampler"]
    pipeline.shape_slat_sampler = getattr(samplers, sampler["name"])(**sampler["args"])
    pipeline.shape_slat_sampler_params = dict(sampler["params"])
    pipeline.shape_slat_normalization = dict(args["shape_slat_normalization"])
    pipeline.image_cond_model = DinoV3FeatureExtractor(str(data_root / "models" / "dinov3"), image_size=512)
    pipeline.rembg_model = None
    pipeline.low_vram = False
    pipeline._device = torch.device(device)
    pipeline.to(torch.device(device))
    for model in pipeline.models.values():
        model.eval().requires_grad_(False)
    pipeline.image_cond_model.model.eval().requires_grad_(False)
    return pipeline
