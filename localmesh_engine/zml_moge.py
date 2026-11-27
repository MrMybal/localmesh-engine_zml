"""Native MoGe-2 graph with LocalMesh's existing focal calibration."""

import math

import numpy as np

from .zml_backend import configured


def predict(runtime, image, *, normals):
    rgb = np.asarray(image, dtype=np.float32)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape[:2]) < 1:
        raise ValueError("MoGe-2 expects RGB in HWC layout")
    height, width = rgb.shape[:2]
    rows = round(math.sqrt(3600 * height / width))
    cols = round(math.sqrt(3600 * width / height))
    stage, profile = ("moge2_normals", "normal") if normals else ("moge2_camera", "camera")
    shape = (3 * height * width,) if normals else (4 * height * width + 1,)
    return runtime.execute(
        stage, [rgb.transpose(2, 0, 1)[None]],
        lambda backend, weights, paths, output: (
            "infer", profile, backend, weights, str(height), str(width), str(rows), str(cols), "1", paths[0], output,
        ),
        shape,
    )


def normal_map(runtime, image):
    return predict(runtime, image, normals=True).reshape(image.shape)


def camera_parameters(image, runtime=None):
    from ._vendu_moge.utils.geometry_numpy import solve_optimal_focal_shift

    if runtime is None:
        runtime = configured("moge2_camera")
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255
    height, width = rgb.shape[:2]
    count = height * width
    output = predict(runtime, rgb, normals=False)
    points = output[:3 * count].reshape(height, width, 3)
    valid = output[3 * count:4 * count].reshape(height, width) > 0.5
    # MoGe fits focal and depth shift on a nearest-neighbor 64x64 reduction.
    ys = np.arange(64) * height // 64
    xs = np.arange(64) * width // 64
    support = valid[np.ix_(ys, xs)]
    diag = math.hypot(height, width)
    u = (2 * xs + 1 - width).astype(np.float32) / np.float32(diag)
    v = (2 * ys + 1 - height).astype(np.float32) / np.float32(diag)
    uv = np.stack(np.meshgrid(u, v), axis=-1)
    focal = 1.0
    if np.count_nonzero(support) >= 2:
        _, focal = solve_optimal_focal_shift(uv[support], points[np.ix_(ys, xs)][support])
    if not np.isfinite(focal) or focal <= 0:
        raise RuntimeError("MoGe-2 produced an invalid focal length")
    angle = 2 * math.atan(width / (float(focal) * diag))
    return {"camera_angle_x": angle, "distance": 0.5 / math.tan(angle / 2), "mesh_scale": 1.0}
