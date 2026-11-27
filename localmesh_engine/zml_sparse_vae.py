"""Coordinate bookkeeping for the native TRELLIS.2 sparse VAE graphs."""

from itertools import product
import json

import numpy as np

from .zml_backend import configured


OFFSETS = tuple(product(range(-1, 2), repeat=3))
CHILD_OFFSETS = np.array([[(k >> bit) & 1 for bit in range(3)] for k in range(8)], dtype=np.int32)


def neighbors(coords, indices=None):
    """Indices in kernel depth/height/width order. One past the end denotes zero."""
    if coords.ndim != 2 or coords.shape[1] != 4 or np.any(coords < 0):
        raise ValueError("Sparse coordinates must be nonnegative [batch, x, y, z]")
    padded = coords.max(0).astype(np.int64) + (1, 3, 3, 3)
    stride = np.array((padded[1] * padded[2] * padded[3], padded[2] * padded[3], padded[3], 1))
    keys = (coords + (0, 1, 1, 1)) @ stride
    order = np.argsort(keys)
    ordered = keys[order]
    if np.any(ordered[1:] == ordered[:-1]):
        raise ValueError("Duplicate sparse coordinates")
    if indices is None:
        indices = np.empty((len(coords), 27), dtype=np.float32)
    for tap, delta in enumerate(OFFSETS):
        query = keys + np.dot(stride[1:], delta)
        position = np.searchsorted(ordered, query).clip(max=len(coords) - 1)
        indices[:, tap] = np.where(ordered[position] == query, order[position], len(coords))
    return indices


def downsample(coords, updates, skip):
    coords_next = coords.copy()
    coords_next[:, 1:] //= 2
    child = (coords[:, 1:] % 2) @ np.array([1, 2, 4])
    coords_next, parents = np.unique(coords_next, axis=0, return_inverse=True)
    parents = parents.reshape(-1)
    packed = np.zeros((len(coords_next), 8, updates.shape[1]), dtype=np.float32)
    identity = np.zeros((len(coords_next), 8, skip.shape[1]), dtype=np.float32)
    packed[parents, child], identity[parents, child] = updates, skip
    values = np.concatenate((packed.reshape(len(coords_next), -1), identity.reshape(len(coords_next), -1)), axis=1)
    return coords_next, values, parents, child


def upsample(coords, updates, skip, active):
    parents, child = np.nonzero(active)
    if len(parents) == 0:
        raise ValueError("TRELLIS.2 predicted an empty subdivision")
    coords_next = coords[parents].copy()
    coords_next[:, 1:] = coords_next[:, 1:] * 2 + CHILD_OFFSETS[child]
    projected = updates.reshape(len(coords), 8, -1)[parents, child]
    identity = skip.reshape(len(coords), 8, -1)[parents, child]
    return coords_next, np.concatenate((projected, identity), axis=1)


def guide_from_children(coords):
    parent = coords.copy()
    parent[:, 1:] //= 2
    parent, index = np.unique(parent, axis=0, return_inverse=True)
    slot = (coords[:, 1:] % 2) @ np.array([1, 2, 4])
    active = np.zeros((len(parent), 8), dtype=bool)
    active[index.reshape(-1), slot] = True
    return parent, active


def aligned_guide(coords, guide):
    guide_coords, features = guide
    if features.shape != (len(guide_coords), 8):
        raise ValueError("Invalid subdivision layout")
    if np.array_equal(coords, guide_coords):
        return features > 0
    order = np.lexsort(coords.T[::-1])
    source = np.lexsort(guide_coords.T[::-1])
    if not np.array_equal(coords[order], guide_coords[source]):
        raise ValueError("Shape subdivisions and texture coordinates differ")
    active = np.empty((len(coords), 8), dtype=bool)
    active[order] = features[source] > 0
    return active


class NativeVae:
    low_vram = True
    chunk_size = 65_536
    resolution = 256
    voxel_margin = 0.5

    def __init__(self, runtime, profile, *, stage=None):
        self.runtime = runtime
        self.profile = profile
        self.stage_key = stage or profile
        self.encoding = profile.endswith("_encode")
        self.pred_subdiv = profile == "shape_decode"
        folder = runtime.stages[self.stage_key].weights
        descriptor = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        if descriptor["profile"] != profile:
            raise ValueError(f"Wrong VAE profile in {folder}")

    def to(self, _device):
        return self

    def cpu(self):
        return self

    def cuda(self):
        return self

    def eval(self):
        return self

    def set_resolution(self, resolution):
        self.resolution = resolution

    def stage(self, level, phase, features, coords, out_channels):
        stage_file = self.runtime.stages[self.stage_key].weights / f"{level}-{phase}.safetensors"
        if not stage_file.is_file():
            raise FileNotFoundError(stage_file)
        rows = len(coords)
        if not 1 <= rows <= 2**24 or len(features) != rows:
            raise ValueError(f"Invalid {self.profile} level {level} {phase}: {rows} coordinates and {len(features)} feature rows")
        width = features.shape[1]
        neighbors_and_features = np.empty((rows, width + 27), dtype=np.float32)
        neighbors_and_features[:, :width] = features
        neighbors(coords, neighbors_and_features[:, width:])
        return self.runtime.execute(
            self.stage_key, [neighbors_and_features],
            lambda backend, _folder, paths, output: (
                "infer", self.profile, str(level), phase, backend, stage_file, str(rows), paths[0], output,
            ),
            (rows, out_channels),
        )

    def run(self, coords, features, guided=None, *, stop_at=None, observer=None):
        widths = (64, 128, 256, 512, 1024) if self.encoding else (1024, 512, 256, 128, 64)
        subs = []
        for level, channels in enumerate(widths):
            if level == stop_at:
                return coords, features, subs
            if level == 4:
                output = 64 if self.encoding else 7 if self.pred_subdiv else 6
                features = self.stage(level, "pre", features, coords, output)
                if observer is not None:
                    observer(level, "pre", coords, features)
                return coords, features, subs

            target = widths[level + 1]
            out_conv = target // 8 if self.encoding else target * 8
            combined = self.stage(level, "pre", features, coords, channels + out_conv + (8 if self.pred_subdiv else 0))
            if observer is not None:
                observer(level, "pre", coords, combined)
            updates, skip = combined[:, :out_conv], combined[:, out_conv:out_conv + channels]
            if self.encoding:
                original = coords
                coords, rows, parents, child = downsample(coords, updates, skip)
                subs.append((original, parents, child))
            else:
                if self.pred_subdiv:
                    logits = combined[:, -8:].copy()
                    subs.append((coords, logits))
                    active = logits > 0
                else:
                    if guided is None or len(guided) != 4:
                        raise ValueError("The texture VAE requires four shape subdivision maps")
                    active = aligned_guide(coords, guided[level])
                coords, rows = upsample(coords, updates, skip, active)
            if level + 1 == stop_at:
                return coords, rows, subs
            features = self.stage(level, "post", rows, coords, target)
            if observer is not None:
                observer(level, "post", coords, features)
        raise AssertionError("Unexpected VAE stage count")

    def upsample(self, latent, upsample_times):
        import torch

        if not self.pred_subdiv or not 0 <= upsample_times <= 4:
            raise ValueError("Invalid shape subdivision depth")
        result, _, _ = self.run(
            latent.coords.detach().cpu().numpy(),
            latent.feats.detach().float().cpu().numpy(),
            stop_at=upsample_times,
        )
        return torch.from_numpy(result).to(latent.coords.device, latent.coords.dtype)

    @staticmethod
    def sparse(source, coords, features, factor=1):
        import torch

        output = type(source)(
            feats=torch.from_numpy(np.ascontiguousarray(features)).to(source.feats.device, source.feats.dtype),
            coords=torch.from_numpy(np.ascontiguousarray(coords)).to(source.coords.device, source.coords.dtype),
        )
        output._scale = tuple(value * factor for value in source._scale)
        return output

    def __call__(self, source, intersected=None, *, sample_posterior=False, return_raw=False,
                 guide_subs=None, return_subs=False, useTiled=True):
        import torch
        from fractions import Fraction

        coords = source.coords.detach().cpu().numpy()
        features = source.feats.detach().float().cpu().numpy()
        if self.profile == "shape_encode":
            if intersected is None or not torch.equal(intersected.coords, source.coords):
                raise ValueError("The shape encoder needs matching vertex and intersection coordinates")
            flags = intersected.feats.detach().float().cpu().numpy()
            features = np.concatenate((features - 0.5, flags - 0.5), axis=1)
        guides = None if guide_subs is None else [
            (item.coords.detach().cpu().numpy(), item.feats.detach().float().cpu().numpy()) for item in guide_subs
        ]
        if self.profile == "texture_decode" and guides is None:
            guides = []
            for i in range(4):
                scale = str(tuple(value / 2**i for value in source._scale))
                cache = source._spatial_cache.get(scale, {}).get("channel2spatial_2")
                if cache is None:
                    raise ValueError("The texture decoder needs shape subdivisions or a re-encoded shape")
                guides.append(guide_from_children(cache[0].detach().cpu().numpy()))
        coords, features, subs = self.run(coords, features, guides)
        if self.encoding:
            output = self.sparse(source, coords, features, factor=16)
            for level, (children, parents, slots) in enumerate(subs):
                scale = str(tuple(value * 2**(level + 1) for value in source._scale))
                device = source.coords.device
                output._spatial_cache.setdefault(scale, {})["channel2spatial_2"] = (
                    torch.from_numpy(children).to(device), torch.from_numpy(parents).to(device),
                    torch.from_numpy(slots).to(device),
                )
            mean, logvar = output.feats.chunk(2, dim=-1)
            z = mean + (0.5 * logvar).exp() * torch.randn_like(mean) if sample_posterior else mean
            latent = output.replace(z)
            return (latent, mean, logvar) if return_raw else latent

        decoded = self.sparse(source, coords, features, factor=Fraction(1, 16))
        if self.pred_subdiv:
            from . import config

            decoder = config.trellis("models.sc_vaes.fdg_vae").FlexiDualGridVaeDecoder
            meshes = decoder.mesh_from_grid(self, decoded, useTiled)
            if return_subs:
                return meshes, [self.sparse(source, c, s, factor=Fraction(1, 2**i)) for i, (c, s) in enumerate(subs)]
            return meshes
        return decoded


def configured_vae(profile, stage=None):
    runtime = configured(stage or profile)
    return NativeVae(runtime, profile, stage=stage) if runtime is not None else None
