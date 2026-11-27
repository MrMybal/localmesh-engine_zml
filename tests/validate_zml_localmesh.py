"""Run the LocalMesh CLI and record ZML placement checks and the exported GLB."""

import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from localmesh_engine.__main__ import main as localmesh_main
from localmesh_engine.zml_backend import CONFIG_ENV, Runtime, read_config


def check_glb(path):
    with path.open("rb") as file:
        header = file.read(12)
        if header[:4] != b"glTF" or int.from_bytes(header[4:8], "little") != 2:
            raise ValueError(f"Expected a valid GLB 2.0 header in {path}")
        if int.from_bytes(header[8:12], "little") != path.stat().st_size:
            raise ValueError("GLB file length does not match its header")
        digest = sha256(header)
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    scene = trimesh.load_scene(path)
    meshes = list(scene.geometry.values())
    vertices = sum(len(mesh.vertices) for mesh in meshes)
    faces = sum(len(mesh.faces) for mesh in meshes)
    if vertices == 0 or faces == 0 or not np.isfinite(scene.bounds).all():
        raise ValueError(f"GLB has no finite triangle geometry: {path}")
    textured = 0
    normal_maps = 0
    for mesh in meshes:
        visual = mesh.visual
        material = getattr(visual, "material", None)
        normal_maps += getattr(material, "normalTexture", None) is not None
        texture = getattr(material, "baseColorTexture", None)
        if texture is None:
            texture = getattr(material, "image", None)
        uv = getattr(visual, "uv", None)
        if texture is not None and uv is not None:
            if uv.shape != (len(mesh.vertices), 2) or not np.isfinite(uv).all():
                raise ValueError(f"GLB contains an invalid UV map: {path}")
            textured += 1
    if textured == 0:
        raise ValueError(f"GLB has no base-color texture: {path}")
    return {
        "file": path.name, "sha256": digest.hexdigest(), "bytes": path.stat().st_size,
        "textured_geometries": textured, "normal_maps": normal_maps,
        "vertices": vertices, "faces": faces, "bounds": scene.bounds.tolist(),
    }


def run(args):
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError(f"Expected an empty output directory: {args.output}")
    args.output.mkdir(parents=True, exist_ok=True)
    requested = read_config(args.config.resolve(strict=True))
    if set(args.require_stage) - requested.stages.keys():
        raise ValueError("A required stage is missing from the configuration")
    counts = Counter()
    devices = set()
    finish_report = {}
    quad_path = None
    verify = Runtime.verify_placement

    def verify_and_record(runtime, stage, placement, calls=1):
        verify(runtime, stage, placement, calls)
        counts[stage] += calls
        devices.update((backend, pjrt, device) for backend, pjrt, device, _ in placement)

    cmd = [
        str(args.photo), "--zml-config", str(args.config), "--seed", str(args.seed),
        "--tier", args.tier, "--to", str(args.output),
    ]
    if args.topology == "quad":
        cmd += ["--topology", "quad"]
    if args.remesh_resolution is not None:
        cmd += ["--remesh-resolution", str(args.remesh_resolution)]
    if args.right is not None:
        cmd += ["--right", str(args.right), "--back", str(args.back), "--left", str(args.left)]
    from localmesh_engine.meshops import FinishSettings
    from localmesh_engine.pipeline import Engine, GenerateSettings

    generate = Engine.generate
    def verify_tier(engine, settings, *positional, **options):
        nonlocal quad_path
        result = generate(engine, settings, *positional, **options)
        if result.detail != args.tier:
            raise RuntimeError(f"Expected preset {args.tier}, executed {result.detail}")
        finish_report.update(result.finish_report)
        quad_path = result.quad_obj
        return result

    with (
        patch.object(Runtime, "verify_placement", verify_and_record),
        patch.object(Engine, "generate", verify_tier),
        patch.dict(os.environ, {CONFIG_ENV: str(args.config.resolve(strict=True))}),
    ):
        if args.steps is not None:
            settings = GenerateSettings(
                images=[args.photo], detail="extreme", seed=args.seed,
                steps_structure=args.steps, steps_shape=args.steps, steps_texture=args.steps,
                finish=FinishSettings(topology=args.topology, remesh_resolution=args.remesh_resolution,
                                      force_remesh=args.remesh_resolution is not None),
            )

            def report_progress(label, fraction):
                print(f"{100 * fraction:5.1f}% {label}", file=sys.stderr, flush=True)

            Engine().generate(settings, args.output, progress=report_progress)
        else:
            status = localmesh_main(cmd)
            if status:
                raise RuntimeError(f"LocalMesh CLI exited with {status}")
    missing = set(args.require_stage) - counts.keys()
    if missing:
        raise RuntimeError(f"Stages missing from actual generation: {sorted(missing)}")
    files = sorted(args.output.rglob("*.glb"))
    if not files:
        raise RuntimeError("The CLI produced no GLB")
    outputs = [check_glb(path) for path in files]
    if args.topology == "quad" and requested.backend != "cuda":
        if quad_path is None or not quad_path.is_file():
            raise ValueError("The quad OBJ output is missing")
        with quad_path.open(encoding="ascii") as stream:
            faces = [line.split()[1:] for line in stream if line.startswith("f ")]
        if not faces or any(len(face) != 4 or len(set(face)) != 4 for face in faces):
            raise ValueError("Invalid quad topology in OBJ output")
        if (not all(glb["normal_maps"] for glb in outputs)
                or finish_report.get("normal_map", {}).get("coverage_pct", 0) <= 0):
            raise ValueError("No valid normal transfer in the quad GLB")
    return {
        "views": 4 if args.right is not None else 1, "seed": args.seed, "tier": args.tier,
        "entrypoint": "Engine.generate" if args.steps is not None else "CLI", "step_override": args.steps,
        "placements": dict(counts), "device": requested.device, "pjrt": requested.pjrt,
        "observed_devices": [
            {"backend": backend, "pjrt": pjrt, "device": device}
            for backend, pjrt, device in sorted(devices)
        ],
        "glb": outputs, "finish": finish_report,
        "quad_obj": quad_path.name if quad_path is not None else None,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("photo", "config", "output", "report"):
        p.add_argument(f"--{name}", type=Path, required=True)
    for name in ("right", "back", "left"):
        p.add_argument(f"--{name}", type=Path)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--topology", choices=("tri", "quad"), default="tri")
    p.add_argument("--remesh-resolution", type=int)
    p.add_argument("--tier", choices=("draft", "standard", "high", "max", "extreme"), default="draft")
    p.add_argument("--steps", type=int, help="override the three Pixal3D sampler step counts")
    p.add_argument("--require-stage", action="append", default=[])
    args = p.parse_args()
    if any(value is not None for value in (args.right, args.back, args.left)) and not all(
        value is not None for value in (args.right, args.back, args.left)
    ):
        p.error("Provide right, back and left views together")
    if args.steps is not None and (args.tier != "extreme" or args.steps < 1):
        p.error("--steps expects a positive count for the programmatic extreme recipe")
    if args.tier == "extreme" and args.right is not None:
        p.error("The Pixal3D extreme recipe accepts only the front photo")
    report = run(args)
    with args.report.open("x", encoding="utf-8") as out:
        json.dump(report, out, indent=2)
        out.write("\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
