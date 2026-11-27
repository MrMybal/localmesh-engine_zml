"""ZML image features and the existing Pixal3D camera projection."""

import numpy as np
from PIL import Image

from .zml_backend import configured


class NativeProjection:
    supports_sparse_projection = True

    def __init__(self, options, dino, naf):
        from localmesh_engine import config

        self.ops = config.trellis("trainers.flow_matching.mixins.image_conditioned_proj")
        self.dino, self.naf = dino, naf
        self.image_size = options["image_size"]
        self.grid_resolution = options["grid_resolution"]
        self.naf_target_size = options.get("naf_target_size", self.image_size)
        self.proj_grid = self.ops.ProjGrid(self.grid_resolution, self.image_size)
        self.use_naf_upsample = options.get("use_naf_upsample", False)

    def to(self, device):
        self.proj_grid.to(device)
        return self

    def cpu(self):
        return self.to("cpu")

    def cuda(self):
        return self.to("cuda")

    def eval(self):
        return self

    def __call__(self, images, *, camera_angle_x, distance, mesh_scale, coords=None):
        import torch

        if not isinstance(images, list) or not images:
            raise ValueError("Pixal3D expects a list of PIL reference images")
        device = camera_angle_x.device
        size = self.image_size
        grid = int(self.grid_resolution)
        projection_size = 2048 if self.use_naf_upsample else 1024
        globals_ = []
        sparse = coords is not None
        projected = torch.empty(
            (len(coords), projection_size) if sparse else (len(images), grid**3, projection_size),
            dtype=torch.float32, device=device,
        )
        points_3d = self.proj_grid.grid_points.to(device)
        if sparse and (coords.ndim != 2 or coords.shape[1] != 4 or bool((coords < 0).any())
                       or bool((coords[:, 0] >= len(images)).any()) or bool((coords[:, 1:] >= grid).any())):
            raise ValueError("Invalid sparse coordinates for Pixal3D projection")

        for b, source in enumerate(images):
            rgb = np.asarray(source.resize((size, size), Image.Resampling.LANCZOS).convert("RGB"), dtype=np.float32) / 255
            tokens = self.dino.image_tokens(rgb)
            globals_.append(torch.from_numpy(tokens[:, :5]).to(device))
            grid_side = size // 16
            patches = tokens[:, 5:].reshape(1, grid_side, grid_side, 1024).transpose(0, 3, 1, 2).copy()
            if sparse:
                active = coords[:, 0] == b
                positions = coords[active, 1:].long()
                linear = positions[:, 0] * grid**2 + positions[:, 1] * grid + positions[:, 2]
                points = points_3d[linear]
            else:
                points = points_3d
            if not len(points):
                continue

            transform = self.proj_grid.front_view_transform_matrix.to(device).clone()[None]
            transform[:, 1, 3] = -distance[b]
            pixels, _, _ = self.ops.project_points_to_image_batch(
                points[None] / mesh_scale[b] / 2, transform, camera_angle_x[b:b + 1], size,
            )
            xy = (pixels + 0.5) / size * 2 - 1
            low = self.ops.sample_features(torch.from_numpy(patches).to(device), xy)[0].T
            if self.use_naf_upsample:
                queries = self.naf.queries(rgb, self.naf_target_size)
                high = self.naf.sample(queries, patches, xy[0].detach().float().cpu().numpy())
                low = torch.cat((low, torch.from_numpy(high).to(device)), dim=1)
            if sparse:
                projected[active] = low
            else:
                projected[b] = low
        return torch.cat(globals_), projected


def configured_projection(options):
    dino = configured("dinov3")
    naf = configured("naf")
    if dino is not None and (not options.get("use_naf_upsample") or naf is not None):
        return NativeProjection(options, dino, naf)
    return None
