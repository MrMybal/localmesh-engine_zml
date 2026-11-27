"""Rebuild a quad surface on the CPU with surface nets."""

from itertools import product
from math import sqrt

import numpy as np

from .portable_mesh import SparseGrid


def surface_net(occupied):
    """Return dual vertices and quads in the coordinate frame of the volume."""
    corners = tuple(product((0, 1), repeat=3))
    shape = np.array(occupied.shape) - 1
    samples = [occupied[tuple(slice(offset, offset + n) for offset, n in zip(corner, shape))]
               for corner in corners]
    interior = np.logical_and.reduce(samples)
    exterior = np.logical_or.reduce(samples)
    cells = np.argwhere(exterior & ~interior)
    if not len(cells):
        raise ValueError("The remeshing grid contains no surface")

    grid = SparseGrid(cells, shape)
    axes = np.eye(3, dtype=np.int64)
    zero = np.zeros(3, dtype=np.int64)
    offsets = np.zeros((len(cells), 3), dtype=np.float32)
    counts = np.zeros(len(cells), dtype=np.int32)
    quads = []
    for axis, along in enumerate(axes):
        across, up = axes[[(axis + 2) % 3, (axis + 1) % 3]]
        for start in (zero, across, up, across + up):
            lower = occupied[tuple((cells + start).T)]
            upper = occupied[tuple((cells + start + along).T)]
            crossed = lower != upper
            offsets[crossed] += start + along * 0.5
            counts[crossed] += 1

        start = cells + across + up
        lower = occupied[tuple(start.T)]
        upper = occupied[tuple((start + along).T)]
        crossed = lower != upper
        corners_at_edge = np.array((zero, across, across + up, up))
        indices = grid.lookup(cells[crossed, None, :] + corners_at_edge)
        complete = (indices >= 0).all(axis=1)
        indices = indices[complete]
        # The ordering above points along the negative axis.
        reverse = lower[crossed][complete]
        indices[reverse] = indices[reverse, ::-1]
        quads.append(indices)
    if not counts.all():
        raise RuntimeError("A dual vertex has no crossed edges")
    quads = np.concatenate(quads)
    if not len(quads):
        raise ValueError("The remeshing grid produced no complete quads")
    used, inverse = np.unique(quads, return_inverse=True)
    vertices = cells[used] + offsets[used] / counts[used, None]
    return vertices, inverse.reshape(-1, 4).astype(np.int32)


def triangulate(quads):
    return quads[:, (0, 1, 2, 0, 2, 3)].reshape(-1, 3)


def rebuild_quad_mesh(model, target_faces, settings):
    """Voxelise the input surface and choose a grid near the triangle budget."""
    from scipy.ndimage import binary_fill_holes
    import trimesh

    extent = float(model.extents.max())
    if extent <= 0:
        raise ValueError("Retopology needs a mesh with nonzero extent")
    requested = settings.remesh_resolution
    resolution = int(requested) if requested is not None else min(384, max(16, round(sqrt(target_faces / 7))))
    if not 8 <= resolution <= 512:
        raise ValueError("CPU remesh resolution must be between 8 and 512")
    best = None
    for attempt in range(1, 2 if requested is not None else 4):
        pitch = extent / resolution
        voxels = model.voxelized(pitch, method="subdivide")
        occupied = binary_fill_holes(np.pad(voxels.matrix, 1))
        if settings.remove_inner_faces:
            from scipy.ndimage import label

            labels, count = label(occupied)
            if count > 1:
                populations = np.bincount(labels.ravel())[1:]
                minimum = max(1, int(populations.max() * settings.floater_area_ratio))
                keep = np.r_[False, populations >= minimum]
                occupied = keep[labels]
        points, quads = surface_net(occupied)
        vertices = voxels.indices_to_points(points - 1)
        error = abs(2 * len(quads) - target_faces)
        if best is None or error < best[0]:
            best = error, vertices, quads, resolution, attempt, pitch
        if requested is not None or error <= 0.12 * target_faces:
            break
        suggested = round(resolution * sqrt(target_faces / (2 * len(quads))))
        new = max(8, min(512, max(resolution // 2, min(suggested, resolution * 2))))
        if new == resolution:
            break
        resolution = new

    _, vertices, quads, resolution, attempt, pitch = best
    if settings.remesh_project > 0:
        from .normalbake import cpu_ray_tracer
        import torch

        triangles = triangulate(quads)
        low = trimesh.Trimesh(vertices, triangles, process=False)
        pos = torch.from_numpy(vertices.astype(np.float32))
        normals = torch.from_numpy(np.array(low.vertex_normals, dtype=np.float32, copy=True))
        trace = cpu_ray_tracer(torch.as_tensor(model.vertices, dtype=torch.float32),
                               torch.as_tensor(model.faces, dtype=torch.int32))
        reach = max(1.0, settings.remesh_band) * 2 * pitch
        hit, face, depth = trace(pos + normals * reach, -normals)
        valid = (face >= 0) & (depth <= 2 * reach)
        vertices[valid.numpy()] += (hit[valid] - pos[valid]).numpy() * settings.remesh_project
    return vertices, quads, resolution, attempt


def write_obj(path, vertices, quads):
    """Quad geometry companion to the triangulated glTF export."""
    temporary = path.with_suffix(".part.obj")
    try:
        with temporary.open("x", encoding="ascii") as stream:
            np.savetxt(stream, vertices, fmt="v %.8g %.8g %.8g")
            np.savetxt(stream, quads + 1, fmt="f %d %d %d %d")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
