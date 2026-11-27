"""Compare two LocalMesh shape and texture sampler steps in ZML and PyTorch CUDA."""

import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from localmesh_engine import zml_backend as zml


CHECKPOINTS = {
    **{f"shape_{n}": f"slat_flow_img2shape_dit_1_3B_{n}_fp8" for n in (512, 1024)},
    **{f"shape_multiview_{n}": f"forme_{n}_mv_fp8" for n in (512, 1024)},
    **{f"texture_{n}": f"slat_flow_imgshape2tex_dit_1_3B_{n}_fp8" for n in (512, 1024)},
}


def run(args):
    os.environ[zml.CONFIG_ENV] = str(args.config.resolve(strict=True))
    sys.path.insert(0, str(args.zml_source.resolve(strict=True) / "libraries/trellis2"))
    from validate_flow import reference
    from localmesh_engine import config

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.manual_seed(417)
    rng = np.random.default_rng(417)
    sampler_type = config.trellis("pipelines.samplers.flow_euler").FlowEulerGuidanceIntervalSampler
    sparse = config.trellis("modules.sparse").SparseTensor
    reports = {}

    def tensor(*shape):
        return torch.randn(*shape, device="cuda:0")

    def array(value):
        return value.detach().float().cpu().contiguous().numpy()

    for stage, checkpoint in CHECKPOINTS.items():
        runtime = zml.configured(stage)
        if runtime is None:
            raise ValueError(f"Configure the {stage} stage")
        profile, size = stage.rsplit("_", 1)
        grid = int(size) // 16
        positions = rng.choice(grid**3, size=args.rows, replace=False)
        xyz = np.stack(np.unravel_index(positions, (grid, grid, grid)), axis=-1)
        coord = np.column_stack((np.zeros(args.rows), xyz))
        coords = torch.from_numpy(coord).int().cuda()
        noise = sparse(feats=tensor(args.rows, 32), coords=coords)
        projected = profile == "shape_multiview"
        context = tensor(1, 5 if projected else 37, 1024)
        kwargs = {}
        if projected:
            pro = sparse(feats=tensor(args.rows, 2048), coords=coords)
            cond = {"global": context, "proj": pro}
            neg = {"global": torch.zeros_like(context), "proj": pro.replace(torch.zeros_like(pro.feats))}
        else:
            cond, neg = context, torch.zeros_like(context)
        if profile == "texture":
            kwargs["concat_cond"] = sparse(feats=tensor(args.rows, 32), coords=coords)

        def torch_model(latent, timestep, cur_cond, concat_cond=None):
            context = cur_cond["global"] if projected else cur_cond
            projection = array(cur_cond["proj"].feats) if projected else np.zeros((len(xyz), 1), dtype=np.float32)
            features = latent.feats
            if concat_cond is not None:
                features = torch.cat((features, concat_cond.feats), dim=-1)
            expected = reference(
                args.weights_root / f"{checkpoint}.safetensors", array(features), xyz.astype(np.float32),
                array(timestep), array(context[0]), projection, "cuda:0", projected,
            )
            return latent.replace(torch.from_numpy(expected).to(latent.feats.device))

        def sample(model):
            return zml.sample_flow(
                sampler_type(sigma_min=1e-5), model, noise,
                cond=cond, neg_cond=neg, steps=2, guidance_strength=4.0, guidance_interval=(0.0, 1.0),
                dino_lock=0, verbose=False, **kwargs,
            )

        actual = sample(zml.SparseLatentFlow(runtime, profile, int(size)))
        expected = sample(torch_model)
        if not torch.equal(actual.samples.coords, expected.samples.coords):
            raise RuntimeError(f"{stage} changed its sparse coordinates")
        cases = []
        for left, right in zip(actual.pred_x_t, expected.pred_x_t, strict=True):
            delta = left.feats.double() - right.feats.double()
            rmse = delta.square().mean().sqrt().item()
            if not np.isfinite(rmse) or rmse > args.rmse:
                raise RuntimeError(f"{stage} RMSE {rmse:.8g} exceeds {args.rmse:.8g}")
            cases.append({"rmse": rmse, "max_abs": delta.abs().max().item()})
        if len(cases) != 2:
            raise RuntimeError(f"{stage} ran {len(cases)} steps")
        reports[stage] = {"steps": cases, "rows": args.rows, "pjrt": runtime.pjrt, "device": runtime.device}
        print(stage, json.dumps(cases), flush=True)
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "zml-source", "weights-root", "report"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--rows", type=int, default=48)
    parser.add_argument("--rmse", type=float, default=0.001)
    args = parser.parse_args()
    report = run(args)
    with args.report.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
        file.write("\n")


if __name__ == "__main__":
    main()
