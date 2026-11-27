"""Opt-in ZML stages used by the regular LocalMesh generation pipeline."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass
from functools import lru_cache
import json
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image


CONFIG_ENV = "LOCALMESH_ZML_CONFIG"
MAX_SPARSE_ROWS = 65_536
STAGES = (
    "dinov3", "naf", "structure", "structure_flow", "structure_multiview_flow",
    "shape_512", "shape_1024", "shape_multiview_512", "shape_multiview_1024",
    "texture_512", "texture_1024",
    "moge2_camera", "moge2_normals", "da3_base", "birefnet_hr",
    "shape_encode", "shape_decode", "texture_encode", "texture_decode",
    "pixal_structure", "pixal_structure_flow", "pixal_shape_512", "pixal_shape_1024",
    "pixal_texture_1024", "pixal_shape_decode", "pixal_texture_decode",
)
VAE_STAGES = frozenset((
    "shape_encode", "shape_decode", "texture_encode", "texture_decode",
    "pixal_shape_decode", "pixal_texture_decode",
))
PLACEMENT = re.compile(r"\bbackend=(\w+) pjrt=(\w+) device=(.+?) shards=(\d+)$", re.MULTILINE)


def absolute_path(value, *, directory=False):
    path = Path(value)
    if not path.is_absolute() or not (path.is_dir() if directory else path.is_file()):
        raise ValueError(f"Expected an existing absolute path: {path}")
    return path.resolve(strict=True)


@dataclass(frozen=True)
class Stage:
    probe: Path
    weights: Path


@dataclass(frozen=True)
class Runtime:
    backend: str
    pjrt: str
    device: str
    scratch: Path
    stages: dict[str, Stage]
    max_sparse_rows: int = 49_152

    def environment(self, folder):
        env = os.environ.copy()
        if self.backend == "cuda" and os.name != "nt":
            env.setdefault("XLA_FLAGS", "--xla_gpu_enable_triton_gemm=false --xla_gpu_enable_cublaslt=false")
            env.setdefault("NVIDIA_TF32_OVERRIDE", "0")
        env.update(TMPDIR=str(folder), TMP=str(folder), TEMP=str(folder), XDG_CACHE_HOME=str(folder))
        return env

    def verify_placement(self, stage, placement, calls=1):
        if len(placement) != calls or any(
            actual != self.backend or pjrt.casefold() != self.pjrt.casefold()
            or self.device.casefold() not in device.casefold() or shards != "1"
            for actual, pjrt, device, shards in placement
        ):
            raise RuntimeError(f"Unexpected ZML {stage} placement: {placement!r}")

    @contextmanager
    def flow_worker(self, stage, profile, rows, context_rows, output_width):
        config = self.stages[stage]
        with TemporaryDirectory(prefix=f"localmesh-{stage}-", dir=self.scratch) as folder:
            with (Path(folder) / "probe.log").open("w+b") as log:
                with subprocess.Popen(
                    [config.probe, profile, self.backend, config.weights, str(rows), str(context_rows), "stream"],
                    env=self.environment(folder), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                ) as process:
                    def failure():
                        log.seek(0, os.SEEK_END)
                        length = log.tell()
                        log.seek(0)
                        if length > 5000:
                            first = log.read(2000)
                            log.seek(length - 3000)
                            message = first + b"\n...\n" + log.read()
                        else:
                            message = log.read()
                        return RuntimeError(f"ZML {stage} failed\n{message.decode(errors='replace')}")

                    def predict(inputs):
                        try:
                            process.stdin.write(b"\x00")
                            for value in inputs:
                                process.stdin.write(memoryview(value).cast("B"))
                            process.stdin.flush()
                        except BrokenPipeError as exc:
                            raise failure() from exc
                        response = process.stdout.readline(4096)
                        if not response.endswith(b"\n"):
                            raise failure()
                        self.verify_placement(stage, PLACEMENT.findall(response.decode(errors="replace")))
                        data = process.stdout.read(rows * output_width * 4)
                        if len(data) != rows * output_width * 4:
                            raise failure()
                        result = np.frombuffer(data, dtype="<f4").reshape(rows, output_width).copy()
                        if not np.isfinite(result).all():
                            raise RuntimeError(f"ZML {stage} returned nonfinite output")
                        return result

                    try:
                        if process.stdout.readline(4096) != b"ready\n":
                            raise failure()
                        yield predict
                        process.stdin.close()
                        if process.wait(timeout=15):
                            raise failure()
                    finally:
                        if process.poll() is None:
                            process.kill()
                            process.wait()

    def execute(self, stage, inputs, args, output_shape, *, calls=1):
        config = self.stages[stage]
        with TemporaryDirectory(prefix=f"localmesh-{stage}-", dir=self.scratch) as directory:
            folder = Path(directory)
            paths = []
            for index, values in enumerate(inputs):
                values = np.asarray(values, dtype="<f4", order="C")
                if not np.isfinite(values).all():
                    raise ValueError(f"Nonfinite input for {stage}")
                path = folder / f"input-{index}.f32"
                values.tofile(path)
                paths.append(str(path))
            output = folder / "output.f32"
            result = subprocess.run(
                [config.probe, *args(self.backend, str(config.weights), paths, str(output))],
                env=self.environment(folder), capture_output=True, text=True, errors="replace",
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            if result.returncode:
                details = result.stderr
                if len(details) > 5000:
                    details = details[:2000] + "\n...\n" + details[-3000:]
                raise RuntimeError(f"ZML {stage} failed ({result.returncode})\n{details}")
            self.verify_placement(stage, PLACEMENT.findall(result.stderr), calls)
            expected = np.prod(output_shape, dtype=np.int64)
            if output.stat().st_size != expected * 4:
                raise RuntimeError(f"ZML {stage} returned an incorrect byte count")
            values = np.fromfile(output, dtype="<f4").reshape(output_shape)
            if not np.isfinite(values).all():
                raise RuntimeError(f"ZML {stage} returned nonfinite output")
            return values

    def image_tokens(self, rgb):
        rgb = np.asarray(rgb, dtype=np.float32)
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError("DINOv3 expects RGB in HWC order")
        h, w = rgb.shape[:2]
        if any(n < 16 or n > 1024 or n % 16 for n in (h, w)):
            raise ValueError("ZML DINOv3 requires image dimensions divisible by 16 and at most 1024")
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        normalized = ((rgb - mean) / std).transpose(2, 0, 1)[None]
        return self.normalized_image_tokens(normalized)

    def normalized_image_tokens(self, normalized):
        if normalized.ndim != 4 or normalized.shape[:2] != (1, 3):
            raise ValueError("Expected a single normalized CHW image")
        h, w = normalized.shape[2:]
        return self.execute(
            "dinov3", [normalized], lambda backend, weights, paths, out: (backend, weights, str(h), str(w), paths[0], out),
            (1, 5 + h * w // 256, 1024),
        )

    def queries(self, rgb, target_size=512):
        if rgb.shape not in ((512, 512, 3), (1024, 1024, 3)):
            raise ValueError("LocalMesh NAF expects a 512- or 1024-pixel square RGB image")
        size = rgb.shape[0]
        if target_size not in (512, size):
            raise ValueError("NAF expects a native-size or half-resolution query map")
        op = "encode" if target_size == size else "encode-half"
        return self.execute(
            "naf", [rgb.transpose(2, 0, 1)[None]],
            lambda backend, weights, paths, out: (op, backend, weights, str(size), str(size), paths[0], out, "1"),
            (1, 256, target_size, target_size),
        )

    def sample(self, queries, features, coordinates):
        if queries.shape not in ((1, 256, 512, 512), (1, 256, 1024, 1024)) or features.ndim != 4 or features.shape[0] != 1:
            raise ValueError("Unexpected NAF feature layout")
        size = queries.shape[-1]
        channels, rows, cols = features.shape[1:]
        if coordinates.ndim != 2 or coordinates.shape[1] != 2:
            raise ValueError("NAF expects [N,2] normalized x,y coordinates")
        count = len(coordinates)
        if not count:
            return np.empty((0, channels), dtype=np.float32)
        if min(rows, cols) < 9 or size % rows or size % cols or not 0 < channels <= 1024 or channels % 4:
            raise ValueError("Unsupported NAF feature grid")
        # The native probe keeps maps resident and tiles queries into batches of 128.
        # Very large shape cascades use several calls to bound the host output.
        pieces = []
        for start in range(0, count, 65_536):
            points = coordinates[start:start + 65_536]
            dims = tuple(map(str, (size, size, rows, cols, channels, len(points))))
            pieces.append(self.execute(
                "naf", [queries, features, points],
                lambda backend, _weights, paths, out: ("sample", backend, *dims, *paths, out),
                (len(points), channels), calls=(len(points) + 127) // 128,
            ))
        return pieces[0] if len(pieces) == 1 else np.concatenate(pieces)

    def occupancy_logits(self, latent, stage="structure"):
        if latent.ndim != 5 or latent.shape[1] != 8 or any(not 1 <= n <= 16 for n in latent.shape[2:]):
            raise ValueError("ZML structure decoder expects [B,8,D,H,W] with spatial edges up to 16")
        dims = tuple(map(str, latent.shape[2:]))
        shape = (1, 1, *(4 * n for n in latent.shape[2:]))
        batches = [
            self.execute(
                stage, [sample[None]],
                lambda backend, weights, paths, out: ("decode", "official", backend, weights, *dims, paths[0], out, "1"),
                shape,
            )
            for sample in latent
        ]
        return batches[0] if len(batches) == 1 else np.concatenate(batches)


@lru_cache(maxsize=4)
def read_config(path: Path):
    data = json.loads(absolute_path(path).read_text(encoding="utf-8-sig"))
    backend, pjrt, device = (data[key] for key in ("backend", "pjrt", "device"))
    if backend not in ("cpu", "cuda", "rocm", "vulkan", "metal") or not all(isinstance(x, str) and x.strip() for x in (pjrt, device)):
        raise ValueError("The ZML configuration requires backend, pjrt and device")
    if not data["stages"] or data["stages"].keys() - set(STAGES):
        raise ValueError("Select supported ZML stages in the configuration")
    scratch = absolute_path(data["scratch"], directory=True)
    if scratch.drive.upper() == "C:":
        raise ValueError("Put the ZML scratch folder on a drive other than C:")
    stages = {
        name: Stage(absolute_path(c["probe"]), absolute_path(c["weights"], directory=name in VAE_STAGES))
        for name, c in data["stages"].items()
    }
    max_rows = data.get("max_sparse_rows", 49_152)
    if type(max_rows) is not int or not 1 <= max_rows <= MAX_SPARSE_ROWS:
        raise ValueError(f"max_sparse_rows must be an integer between 1 and {MAX_SPARSE_ROWS}")
    return Runtime(backend, pjrt, device, scratch, stages, max_rows)


def active_runtime():
    path = os.environ.get(CONFIG_ENV)
    return read_config(Path(path)) if path else None


def configured(stage):
    runtime = active_runtime()
    return runtime if runtime and stage in runtime.stages else None


PROJECTED_PORTABLE_STAGES = frozenset({
    "naf", "structure_multiview_flow", "shape_multiview_512",
    "shape_multiview_1024", "texture_1024",
})


def check_portable_stages(runtime, pipeline_type=None, *, pixal=False, projected=False):
    required = {"birefnet_hr", "dinov3"}
    if pixal:
        required.update({
            "naf", "moge2_camera", "pixal_structure", "pixal_structure_flow",
            "pixal_shape_512", "pixal_shape_1024", "pixal_texture_1024",
            "pixal_shape_decode", "pixal_texture_decode",
        })
    elif projected:
        required.update(PROJECTED_PORTABLE_STAGES | {"structure", "shape_decode", "texture_decode"})
    elif pipeline_type is not None:
        required.update({"structure", "structure_flow", "shape_decode", "texture_decode"})
        size = 512 if pipeline_type == "512" else 1024
        required.update({f"shape_{size}", f"texture_{size}"})
        if pipeline_type.endswith("_cascade"):
            required.add("shape_512")
    if missing := required - runtime.stages.keys():
        labels = ", ".join(sorted(missing))
        raise ValueError(f"Missing ZML stages for non-CUDA generation: {labels}")


class DinoExtractor:
    """Object with the same consumer contract as the original Pillow extractor."""

    def __init__(self, runtime, image_size=512):
        self.runtime = runtime
        self.image_size = image_size
        self.device = "cpu"

    def to(self, device):
        self.device = device
        return self

    def cpu(self):
        return self.to("cpu")

    def __call__(self, images):
        import torch

        if not images:
            raise ValueError("At least one image is required")
        size = (self.image_size, self.image_size)
        tokens = [
            self.runtime.image_tokens(np.asarray(img.convert("RGB").resize(size, Image.Resampling.LANCZOS),
                                                 dtype=np.float32) / 255)
            for img in images
        ]
        features = tokens[0] if len(tokens) == 1 else np.concatenate(tokens)
        return torch.from_numpy(features).to(self.device)


def structure_decoder(runtime, stage="structure"):
    import torch

    class Decoder(torch.nn.Module):
        def forward(self, latent):
            values = runtime.occupancy_logits(latent.detach().float().cpu().numpy(), stage)
            return torch.from_numpy(values).to(latent.device)

    return Decoder()


class _FlowModel:
    """Model callable with one compiled worker per run."""

    def __init__(self, runtime, stage, profile, output_width):
        self.runtime = runtime
        self.stage = stage
        self.profile = profile
        self.output_width = output_width
        self._stack = None
        self._worker = None

    @contextmanager
    def sampling(self):
        if self._stack is not None:
            raise RuntimeError("This ZML flow is already sampling")
        with ExitStack() as stack:
            self._stack = stack
            try:
                yield
            finally:
                self._stack = self._worker = None

    def to(self, _device):
        return self

    def cpu(self):
        return self

    def worker(self, rows, context_rows):
        if self._stack is None:
            raise RuntimeError("The ZML flow requires an active sampling session")
        size = (rows, context_rows)
        if self._worker is None:
            self._worker = self._stack.enter_context(
                self.runtime.flow_worker(self.stage, self.profile, *size, self.output_width),
            )
            self.size = size
        elif self.size != size:
            raise ValueError("Latent or condition token count changed during ZML sampling")
        return self._worker


def sample_flow(sampler, model, *args, **kwargs):
    session = model.sampling() if isinstance(model, _FlowModel) else nullcontext()
    with session:
        return sampler.sample(model, *args, **kwargs)


def _float_array(tensor):
    return np.asarray(tensor.detach().float().cpu().numpy(), dtype="<f4", order="C")


class SparseStructureFlow(_FlowModel):
    """TRELLIS.2 and Pixal3D occupancy flow for a dense 16-cubed grid."""

    resolution = 16
    in_channels = 8

    def __init__(self, runtime, *, multiview=False, stage=None):
        self.multiview = multiview
        profile = "structure_multiview" if multiview else "structure"
        super().__init__(runtime, stage or profile + "_flow", profile, self.in_channels)
        self.coords = np.indices((16, 16, 16), dtype="<f4").reshape(3, -1).T.copy(order="C")

    def __call__(self, latent, timestep, cond):
        import torch
        if latent.ndim != 5 or tuple(latent.shape[1:]) != (8, 16, 16, 16):
            raise ValueError("The ZML flow expects [B,8,16,16,16]")
        if timestep.shape != (len(latent),):
            raise ValueError("The ZML flow expects one timestep per sample")

        batch = len(latent)
        rows = 16**3
        channels = 1024 if self.multiview else 1
        if self.multiview:
            context = cond["global"]
            projection = cond["proj"]
            if projection.shape != (batch, rows, channels):
                raise ValueError("The Pixal3D flow expects one projected feature per voxel")
        else:
            context = cond
            projection = None
        if context.ndim != 3 or context.shape[0] not in (1, batch) or context.shape[2] != 1024:
            raise ValueError("The ZML flow expects [B,N,1024] conditioning")
        context_rows = context.shape[1]
        if not 1 <= context_rows <= 8192:
            raise ValueError("The ZML flow supports at most 8192 condition tokens")
        worker = self.worker(rows, context_rows)
        inputs = _float_array(latent.permute(0, 2, 3, 4, 1).reshape(batch, rows, 8))
        context = _float_array(context)
        steps = _float_array(timestep)
        projected = _float_array(projection) if projection is not None else np.zeros((batch, rows, 1), dtype="<f4")
        predictions = [
            worker((values, self.coords, steps[i:i + 1], context[0 if len(context) == 1 else i], projected[i]))
            for i, values in enumerate(inputs)
        ]
        output = np.stack(predictions).reshape(batch, 16, 16, 16, 8)
        return torch.from_numpy(output).permute(0, 4, 1, 2, 3).contiguous().to(latent.device, latent.dtype)


class SparseLatentFlow(_FlowModel):
    """One LocalMesh shape or texture diffusion on a fixed sparse grid."""

    resolution: int
    out_channels = 32

    def __init__(self, runtime, profile, image_size, *, stage=None):
        self.texture = profile.startswith("texture")
        self.in_channels = 64 if self.texture else 32
        self.resolution = image_size // 16
        super().__init__(runtime, stage or f"{profile}_{image_size}", profile, self.out_channels)

    def __call__(self, latent, timestep, cond, concat_cond=None):
        import torch

        rows = len(latent.feats)
        if len(latent) != 1 or timestep.shape != (1,) or not 1 <= rows <= MAX_SPARSE_ROWS:
            raise ValueError(f"The ZML sparse flow supports one sample of 1 to {MAX_SPARSE_ROWS} latent rows")
        if latent.feats.shape != (rows, self.out_channels):
            raise ValueError("Unexpected shape or texture latent layout")

        features = latent.feats
        if self.texture:
            if concat_cond is None or concat_cond.feats.shape != (rows, 32) or not torch.equal(latent.coords, concat_cond.coords):
                raise ValueError("The ZML texture flow needs a shape latent on the same sparse grid")
            features = torch.cat((features, concat_cond.feats), dim=1)
        elif concat_cond is not None:
            raise ValueError("The ZML shape flow expects image conditioning")

        if self.profile.endswith("_multiview"):
            projected = cond["proj"]
            if projected.feats.shape != (rows, 2048) or not torch.equal(latent.coords, projected.coords):
                raise ValueError("The Pixal3D flow needs projected features on the same sparse grid")
            context = cond["global"]
            projection = _float_array(projected.feats)
        else:
            context = cond
            projection = np.zeros((rows, 1), dtype="<f4")
        if isinstance(context, list):
            if len(context) != 1:
                raise ValueError("The ZML sparse flow supports a single context sequence")
            context = context[0][None]
        if context.ndim != 3 or context.shape[0] != 1 or context.shape[2] != 1024 or not 1 <= context.shape[1] <= 8192:
            raise ValueError("The ZML sparse flow expects [1,N,1024] conditioning with at most 8192 tokens")

        worker = self.worker(rows, context.shape[1])
        output = worker((
            _float_array(features), _float_array(latent.coords[:, 1:]), _float_array(timestep),
            _float_array(context[0]), projection,
        ))
        return latent.replace(torch.from_numpy(output).to(latent.feats.device, latent.feats.dtype))
