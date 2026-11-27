"""Compare the LocalMesh occupancy sampler with ZML and FP32 PyTorch CUDA."""

import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from localmesh_engine import zml_backend as zml


def metrics(actual, expected, threshold):
    delta = actual.double() - expected.double()
    rmse = delta.square().mean().sqrt().item()
    if not np.isfinite(rmse) or rmse > threshold:
        raise RuntimeError(f"Latent RMSE {rmse:.8g} exceeds {threshold:.8g}")
    return {"rmse": rmse, "max_abs": delta.abs().max().item()}


def run(args):
    os.environ[zml.CONFIG_ENV] = str(args.config.resolve(strict=True))
    sys.path.insert(0, str(args.zml_source.resolve(strict=True) / "libraries/trellis2"))
    from validate_flow import reference
    from localmesh_engine import config
    from localmesh_engine.multivue import structure

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(args.seed)
    native = zml.SparseStructureFlow
    recipe = json.loads((ROOT / "localmesh_engine/multivue/recette.json").read_text(encoding="utf-8"))
    settings = dict(recipe["structure"], steps=args.steps)
    sampler_type = config.trellis("pipelines.samplers.flow_euler").FlowEulerGuidanceIntervalSampler
    coords = np.indices((16, 16, 16), dtype=np.float32).reshape(3, -1).T.copy()

    class ReferenceFlow:
        def __init__(self, _runtime, *, multiview=False):
            self.multiview = multiview
            self.checkpoint = args.pixal if multiview else args.trellis2

        def sampling(self):
            return nullcontext()

        def __call__(self, latent, timestep, cond):
            def array(value):
                return value.detach().float().cpu().contiguous().numpy()

            context = cond["global"] if self.multiview else cond
            projection = array(cond["proj"][0]) if self.multiview else np.zeros((4096, 1), dtype=np.float32)
            inputs = array(latent.permute(0, 2, 3, 4, 1).reshape(4096, 8))
            output = reference(self.checkpoint, inputs, coords, array(timestep), array(context[0]),
                               projection, "cuda:0", self.multiview)
            return torch.from_numpy(output.reshape(1, 16, 16, 16, 8)).permute(0, 4, 1, 2, 3).to(latent.device)

    extractor = zml.DinoExtractor(zml.configured("dinov3"))
    traits = {}
    for role in structure.ROLES:
        with Image.open(args.photos / f"{role}.png") as image:
            traits[role] = extractor([image]).numpy()

    mono = torch.from_numpy(traits["front"]).cuda()
    noise = torch.randn(1, 8, 16, 16, 16).cuda()

    def single_flow(flow):
        with torch.inference_mode(), flow.sampling():
            return sampler_type(sigma_min=1e-5).sample(
                flow, noise, cond=mono, neg_cond=torch.zeros_like(mono),
                **settings, dino_lock=0, verbose=False,
            ).samples.cpu()

    runtime = zml.configured("structure_flow")
    mono_native = single_flow(native(runtime))
    mono_reference = single_flow(ReferenceFlow(runtime))

    def multiview_flow(flow):
        latents = []
        create_decoder = zml.structure_decoder

        def capture_decoder(runtime):
            decoder = create_decoder(runtime)

            def decode(latent):
                latents.append(latent.detach().cpu())
                return decoder(latent)

            return decode

        with patch.object(zml, "SparseStructureFlow", flow), patch.object(zml, "structure_decoder", capture_decoder):
            cells = structure.volume(config, traits, None, args.seed, {"swap_sides": False}, recipe, pas=args.steps)
        return latents[0], cells

    multi_native, native_cells = multiview_flow(native)
    multi_reference, reference_cells = multiview_flow(ReferenceFlow)
    native_set = set(map(tuple, native_cells))
    reference_set = set(map(tuple, reference_cells))
    iou = len(native_set & reference_set) / len(native_set | reference_set)
    if iou < 0.99:
        raise RuntimeError(f"Multiview occupied-cell IoU {iou:.8g} is below 0.99")
    if list(runtime.scratch.glob("localmesh-*")):
        raise RuntimeError("The specified scratch folder still contains LocalMesh session directories")

    return {
        "steps": args.steps,
        "seed": args.seed,
        "torch_version": torch.__version__,
        "torch_device": "cuda:0",
        "gpu": torch.cuda.get_device_name(0),
        "zml": {"backend": runtime.backend, "pjrt": runtime.pjrt, "device": runtime.device},
        "threshold": args.rmse,
        "single_photo": metrics(mono_native, mono_reference, args.rmse),
        "four_photos": {
            **metrics(multi_native, multi_reference, args.rmse),
            "zml_cells": len(native_cells),
            "reference_cells": len(reference_cells),
            "iou": iou,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "zml-source", "trellis2", "pixal", "report"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--photos", type=Path, default=ROOT / "examples/samurai")
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rmse", type=float, default=0.001)
    args = parser.parse_args()
    report = run(args)
    with args.report.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
        file.write("\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
