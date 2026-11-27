"""Host-side extraction and PBR baking for ZML inference without CUDA."""

from itertools import product

import numpy as np


class SparseGrid:
    def __init__(self, coords, size):
        self.size = np.broadcast_to(np.asarray(size, dtype=np.int64), (3,))
        coords = np.asarray(coords)
        if np.any(self.size < 1) or not len(coords) or coords.shape != (len(coords), 3):
            raise ValueError("Expected a nonempty sparse XYZ grid")
        if np.any(coords < 0) or np.any(coords >= self.size):
            raise ValueError("Sparse grid coordinates are out of bounds")
        self.strides = np.array((self.size[1] * self.size[2], self.size[2], 1))
        keys = coords @ self.strides
        self.order = keys.argsort()
        self.keys = keys[self.order]
        if np.any(self.keys[1:] == self.keys[:-1]):
            raise ValueError("Duplicate sparse grid coordinates")

    def lookup(self, coords):
        inside = ((coords >= 0) & (coords < self.size)).all(axis=-1)
        keys = coords @ self.strides
        index = self.keys.searchsorted(keys).clip(max=len(self.keys) - 1)
        return np.where(inside & (self.keys[index] == keys), self.order[index], -1)


def extract_dual_grid(coords, offsets, intersections, split_weight, *, aabb, grid_size):
    """Connect the dual cells surrounding each intersected primal edge."""
    coords = np.asarray(coords, dtype=np.int64)
    grid = SparseGrid(coords, grid_size)
    bounds = np.asarray(aabb, dtype=np.float32)
    vertices = (coords + offsets) * ((bounds[1] - bounds[0]) / grid.size) + bounds[0]
    weights = np.asarray(split_weight).reshape(len(coords))
    faces = []
    # Cyclic transverse axes maintain the winding of the O-Voxel quads.
    for axis in range(3):
        side, up = np.eye(3, dtype=np.int64)[[(axis + 2) % 3, (axis + 1) % 3]]
        corners = np.array((np.zeros(3, dtype=np.int64), side, side + up, up))
        owners = coords[intersections[:, axis]]
        quads = grid.lookup(owners[:, None, :] + corners[None, :, :])
        quads = quads[(quads >= 0).all(axis=1)]
        w = weights[quads]
        split = (w[:, 0] * w[:, 2] > w[:, 1] * w[:, 3])[:, None]
        faces.append(np.where(split, quads[:, (0, 1, 2, 0, 2, 3)],
                              quads[:, (0, 1, 3, 3, 1, 2)]).reshape(-1, 3))
    faces = np.concatenate(faces).astype(np.int32)
    if not len(faces):
        raise ValueError("The flexible dual grid produced no complete faces")
    return vertices.astype(np.float32), faces


def sample_volume(grid, features, positions):
    """Interpolate the available corners of a sparse material field."""
    base = np.floor(positions).astype(np.int64)
    fraction = positions - base
    sampled = np.zeros((len(positions), features.shape[1]), dtype=np.float32)
    coverage = np.zeros(len(positions), dtype=np.float32)
    for corner in product((0, 1), repeat=3):
        rows = grid.lookup(base + corner)
        valid = rows >= 0
        weight = np.where(corner, fraction, 1 - fraction).prod(axis=-1)[valid]
        sampled[valid] += features[rows[valid]] * weight[:, None]
        coverage[valid] += weight
    valid = coverage > 1e-8
    sampled[valid] /= coverage[valid, None]
    return sampled, valid


def bake_pbr(mesh, texture_size, target_faces, *, finish, bake_normals):
    """Bake the decoded PBR volume into the same GLB texture slots as O-Voxel."""
    import cv2
    from PIL import Image
    import torch
    import trimesh
    import xatlas

    from . import uvraster, normalbake

    source = trimesh.Trimesh(vertices=mesh.vertices.detach().cpu().numpy(),
                            faces=mesh.faces.detach().cpu().numpy(), process=False)
    source.update_faces(source.nondegenerate_faces() & source.unique_faces())
    source.remove_unreferenced_vertices()
    source.fix_normals()
    if not len(source.faces):
        raise ValueError("The mesh has no faces to texture")

    model = source
    quads = None
    report = {"topology": finish.topology, "faces_in": len(source.faces), "faces_out": len(source.faces)}
    if finish.topology == "quad" or finish.force_remesh:
        from .cpu_retopology import rebuild_quad_mesh, triangulate

        quad_vertices, quads, resolution, passes = rebuild_quad_mesh(source, target_faces, finish)
        model = trimesh.Trimesh(quad_vertices, triangulate(quads), process=False)
        report.update(remesh_resolution=resolution, quad_passes=passes,
                      quads=len(quads), faces_out=len(model.faces))
    elif len(source.faces) > target_faces:
        model = source.simplify_quadric_decimation(face_count=target_faces)
        report["faces_out"] = len(model.faces)
    if not len(model.faces):
        raise ValueError("Mesh finishing removed all faces")
    report["budget_hit"] = abs(len(model.faces) - target_faces) <= target_faces * 0.12

    atlas = xatlas.Atlas()
    atlas.add_mesh(np.ascontiguousarray(model.vertices, dtype=np.float32),
                   np.ascontiguousarray(model.faces, dtype=np.uint32))
    options = xatlas.PackOptions()
    options.resolution = texture_size
    options.padding = 4
    atlas.generate(pack_options=options)
    mapping, faces, uv = atlas[0]
    if atlas.atlas_count != 1:
        raise RuntimeError("The mesh could not be packed into one texture atlas")
    vertices = np.asarray(model.vertices[mapping], dtype=np.float32)
    low_vertices = torch.from_numpy(vertices)
    low_faces = torch.from_numpy(faces.astype(np.int64))
    low_uv = torch.from_numpy(uv)
    projected = model is not source
    high_vertices = torch.from_numpy(np.array(source.vertices, dtype=np.float32, copy=True))
    high_faces = torch.from_numpy(np.array(source.faces, dtype=np.int32, copy=True))
    trace = normalbake.cpu_ray_tracer(high_vertices, high_faces) if projected else None
    low_normals = np.array(model.vertex_normals[mapping], dtype=np.float32, copy=True)
    attributes = [low_vertices]
    if projected:
        attributes.append(torch.from_numpy(low_normals))
    raster, mask = uvraster.atlas(low_uv, low_faces, texture_size, attributes)
    positions = raster[0].reshape(-1, 3)
    attrs = mesh.attrs.detach().float().cpu().numpy()
    grid = SparseGrid(mesh.coords.detach().cpu().numpy(), mesh.voxel_shape[-3:])
    origin = np.asarray(mesh.origin)
    rgb = np.zeros((texture_size, texture_size, 3), dtype=np.uint8)
    mr = np.zeros_like(rgb)
    alpha = np.zeros(mask.shape, dtype=np.uint8)
    covered = np.zeros(mask.shape, dtype=bool)
    pixels = np.flatnonzero(mask)
    for offset in range(0, len(pixels), 131_072):
        ids = pixels[offset:offset + 131_072]
        surface = positions[ids]
        if trace is not None:
            points = torch.from_numpy(surface)
            normals = torch.nn.functional.normalize(torch.from_numpy(raster[1].reshape(-1, 3)[ids]), dim=-1)
            reach = max(mesh.voxel_size * 2, float(source.extents.max()) * 0.018)
            hit, face, depth = trace(points + normals * reach, -normals)
            keep = ((face >= 0) & (depth <= reach * 2)).numpy()
            surface[keep] = hit.numpy()[keep]
        points = (surface - origin) / mesh.voxel_size
        values, valid = sample_volume(grid, attrs, points)
        ids = ids[valid]
        rgba = np.clip(values[valid] * 255, 0, 255).astype(np.uint8)
        rgb.reshape(-1, 3)[ids] = rgba[:, mesh.layout["base_color"]]
        mr.reshape(-1, 3)[ids, 1:2] = rgba[:, mesh.layout["roughness"]]
        mr.reshape(-1, 3)[ids, 2:3] = rgba[:, mesh.layout["metallic"]]
        alpha.flat[ids] = rgba[:, mesh.layout["alpha"]].ravel()
        covered.flat[ids] = True
    if not covered.any():
        raise RuntimeError("The texture atlas did not intersect the decoded material volume")
    missing = (~covered).astype(np.uint8)
    rgb = cv2.inpaint(rgb, missing, 3, cv2.INPAINT_TELEA)
    mr = cv2.inpaint(mr, missing, 1, cv2.INPAINT_TELEA)
    alpha = cv2.inpaint(alpha, missing, 1, cv2.INPAINT_TELEA)
    material = trimesh.visual.material.PBRMaterial(
        baseColorTexture=Image.fromarray(np.dstack((rgb, alpha))),
        metallicRoughnessTexture=Image.fromarray(mr),
        metallicFactor=1.0, roughnessFactor=1.0, alphaMode="OPAQUE", doubleSided=True,
    )
    if projected and bake_normals:
        del positions, raster
        normal, baked, _ = normalbake.bake(
            high_vertices, high_faces, low_vertices, low_faces, low_uv,
            size=texture_size, device="cpu",
        )
        if normal is None:
            raise RuntimeError("The CPU normal-map transfer produced no image")
        material.normalTexture = Image.fromarray(normal)
        report["normal_map"] = baked.as_dict()

    result = trimesh.Trimesh(
        vertices=vertices[:, (0, 2, 1)] * (1, 1, -1), faces=faces,
        vertex_normals=low_normals[:, (0, 2, 1)] * (1, 1, -1),
        visual=trimesh.visual.TextureVisuals(uv=uv, material=material), process=False,
    )
    quad_geometry = None
    if finish.topology == "quad":
        quad_geometry = (quad_vertices[:, (0, 2, 1)] * (1, 1, -1), quads)
    return result, report, quad_geometry
