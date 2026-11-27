"""Exercise LocalMesh inference orchestration and GLB export without CUDA."""
from contextlib import contextmanager
from io import BytesIO
from itertools import product
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
import trimesh

from localmesh_engine import zml_backend
from localmesh_engine.portable_mesh import SparseGrid, extract_dual_grid, sample_volume
from localmesh_engine.zml_sparse_vae import NativeVae


class PortableGenerationTests(unittest.TestCase):
    def test_sparse_grid_has_no_wraparound_and_normalizes_missing_corners(self):
        grid = SparseGrid(np.array([[0, 0, 0], [0, 0, 1], [0, 1, 0]]), 2)
        np.testing.assert_array_equal(grid.lookup(np.array([[0, -1, 2], [0, 0, 2], [0, 1, 0]])), [-1, -1, 2])
        values, valid = sample_volume(grid, np.array([[2], [4], [6]], dtype=np.float32),
                                      np.array([[0, 0.5, 0.5], [5, 5, 5]], dtype=np.float32))
        np.testing.assert_array_equal(valid, [True, False])
        np.testing.assert_allclose(values[:, 0], [4, 0])

    def test_dual_grid_uses_weighted_diagonal_and_skips_partial_quads(self):
        coords = np.asarray([[1, 1, 1], [1, 2, 1], [2, 2, 1], [2, 1, 1]])
        flags = np.zeros_like(coords, dtype=bool)
        flags[[0, 1], 2] = True
        v, f = extract_dual_grid(coords, np.full((4, 3), 0.5), flags, [3, 1, 3, 1],
                                 aabb=[[-0.5] * 3, [0.5] * 3], grid_size=4)
        np.testing.assert_array_equal(f, [[0, 1, 2], [0, 2, 3]])
        np.testing.assert_allclose(v[0], [-0.125] * 3)

    def test_surface_net_builds_closed_outward_quads(self):
        from localmesh_engine.cpu_retopology import surface_net, triangulate

        occupied = np.zeros((8, 8, 8), dtype=bool)
        occupied[2:6, 2:6, 2:6] = True
        vertices, quads = surface_net(occupied)
        self.assertEqual(quads.shape, (96, 4))
        self.assertTrue(all(len(set(quad)) == 4 for quad in quads))
        mesh = trimesh.Trimesh(vertices, triangulate(quads), process=False)
        self.assertTrue(mesh.is_watertight and mesh.is_winding_consistent)
        self.assertGreater(mesh.volume, 0)

    def test_cpu_normal_bake_captures_relief_and_moves_texture(self):
        from localmesh_engine.normalbake import _vertex_tangents, bake

        vertices = torch.tensor([[-.5, -.5, 0], [.5, -.5, 0], [.5, .5, 0], [-.5, .5, 0]])
        high = torch.cat((vertices, torch.tensor([[0, 0, .012]])))
        low_faces = torch.tensor([[0, 1, 2], [0, 2, 3]])
        high_faces = torch.tensor([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]])
        uv = vertices[:, :2] + .5
        high_uv = high[:, :2] + .5
        source = np.full((16, 16, 3), [0.2, 0.5, 0.8], dtype=np.float32)
        normal, report, transferred = bake(high, high_faces, vertices, low_faces, uv,
                                            size=64, high_uv=high_uv,
                                            transfer={"base": source}, device="cpu")
        self.assertGreater(report.coverage, 0.95)
        self.assertGreater(np.ptp(normal[..., 0]), 2)
        np.testing.assert_allclose(transferred["base"][32, 32], [51, 128, 204], atol=1)
        mirror = torch.stack((1 - uv[:, 0], uv[:, 1]), dim=-1)
        normals = torch.tensor([[0, 0, 1.0]]).expand(len(vertices), -1)
        tangent_frame = _vertex_tangents(vertices, low_faces, mirror, normals, handedness=True)
        torch.testing.assert_close(tangent_frame[:, 3], -torch.ones(len(vertices)))

    def test_accelerator_config_preserves_requested_backend_and_device(self):
        root = Path(self.enterContext(TemporaryDirectory(dir=os.environ.get("ZML_TEMP_ROOT"))))
        placeholder = root / "placeholder"
        placeholder.touch()
        for backend, pjrt, device in (("cpu", "cpu", "cpu:0"), ("rocm", "iree_rocm", "AMD GPU"),
                                      ("vulkan", "iree_vulkan", "AMD GPU"), ("metal", "metal", "Apple GPU")):
            with self.subTest(backend=backend):
                path = root / f"{backend}.json"
                path.write_text(json.dumps({
                    "backend": backend, "pjrt": pjrt, "device": device, "scratch": str(root),
                    "stages": {"dinov3": {"probe": str(placeholder), "weights": str(placeholder)}},
                }), encoding="utf-8")
                runtime = zml_backend.read_config(path)
                runtime.verify_placement("dinov3", [(backend, pjrt, device, "1")])
                with self.assertRaisesRegex(RuntimeError, "placement"):
                    runtime.verify_placement("dinov3", [(backend, pjrt, "unexpected GPU", "1")])
                with self.assertRaisesRegex(ValueError, "Missing ZML stages"):
                    zml_backend.check_portable_stages(runtime, "512")

    def test_engine_exports_textured_glb_from_all_inference_routes(self):
        root = Path(self.enterContext(TemporaryDirectory(dir=os.environ.get("ZML_TEMP_ROOT"))))
        with patch.dict(os.environ, {"LOCALMESH_ROOT": str(root)}):
            from localmesh_engine import config, projection, Engine, GenerateSettings
            from localmesh_engine.meshops import FinishSettings

        weights = root / "trellis"
        weights.mkdir()
        sampler = {"name": "FlowEulerGuidanceIntervalSampler", "args": {"sigma_min": 1e-5},
                   "params": {"guidance_strength": 1.0, "guidance_interval": [0.0, 1.0]}}
        stats = {"std": [1.0] * 32, "mean": [0.0] * 32}
        (weights / "pipeline.json").write_text(json.dumps({"args": {
            "models": dict.fromkeys(("sparse_structure_flow_model", "sparse_structure_decoder",
                                     "shape_slat_flow_model_512", "shape_slat_flow_model_1024",
                                     "tex_slat_flow_model_512", "tex_slat_flow_model_1024",
                                     "shape_slat_decoder", "tex_slat_decoder")),
            "sparse_structure_sampler": sampler, "shape_slat_sampler": sampler,
            "tex_slat_sampler": sampler, "shape_slat_normalization": stats,
            "tex_slat_normalization": stats,
            "image_cond_model": {"name": "DinoV3FeatureExtractor", "args": {}},
        }}), encoding="utf-8")
        probe = root / "placeholder"
        probe.touch()
        profiles = {"birefnet_hr", "dinov3", "structure", "structure_flow",
                    "shape_512", "texture_512", "shape_decode", "texture_decode"}
        projected_profiles = profiles - {"structure_flow", "shape_512", "texture_512"} | {
            "naf", "structure_multiview_flow", "shape_multiview_512", "shape_multiview_1024",
            "texture_1024",
        }
        pixal_profiles = {
            "birefnet_hr", "dinov3", "naf", "moge2_camera", "pixal_structure", "pixal_structure_flow",
            "pixal_shape_512", "pixal_shape_1024", "pixal_texture_1024",
            "pixal_shape_decode", "pixal_texture_decode",
        }
        stages = {}
        for name in profiles | projected_profiles | pixal_profiles:
            checkpoint = probe
            profile = name.removeprefix("pixal_")
            if profile in {"shape_decode", "texture_decode"}:
                checkpoint = root / name
                checkpoint.mkdir()
                (checkpoint / "manifest.json").write_text(json.dumps({"profile": profile}), encoding="utf-8")
            stages[name] = {"probe": str(probe), "weights": str(checkpoint)}

        def write_config(case, selected):
            conf = root / f"{case}.json"
            conf.write_text(json.dumps({"backend": "cpu", "pjrt": "cpu", "device": "cpu:0",
                                        "scratch": str(root),
                                        "stages": {name: stages[name] for name in selected}}),
                            encoding="utf-8")
            return conf

        photo = root / "reference.png"
        Image.new("RGB", (64, 64), (160, 120, 80)).save(photo)

        events = []
        def execute(_runtime, stage, inputs, args, output_shape, **kwargs):
            events.append(stage)
            result = np.zeros(output_shape, dtype=np.float32)
            if stage == "birefnet_hr":
                result[128:896, 128:896] = 1
            elif stage in {"structure", "pixal_structure"}:
                result.fill(-1)
                result[..., 20:22, 20:22, 20:22] = 1
            elif stage not in {"dinov3", "moge2_camera"}:
                raise AssertionError(stage)
            return result

        @contextmanager
        def flow(_runtime, stage, profile, rows, context, width):
            events.append(stage)
            yield lambda _inputs: np.zeros((rows, width), dtype=np.float32)

        def decode(vae, coords, features, guides=None, **kwargs):
            events.append(vae.stage_key)
            xyz = np.array(list(product(range(240, 247), repeat=3)), dtype=np.int32)
            coords = np.column_stack((np.zeros(len(xyz), dtype=np.int32), xyz))
            values = np.zeros((len(coords), 7 if vae.pred_subdiv else 6), dtype=np.float32)
            if vae.pred_subdiv:
                values[:, 3:6] = -1
                values[xyz[:, 2] == 242, 5] = 1
            else:
                values[:] = (0.6, -0.4, -0.8, -0.7, 0.2, 1)
            return coords, values, []

        def queries(_runtime, rgb, size=512):
            events.append("naf")
            return np.broadcast_to(np.float32(0), (1, 256, 512, 512))

        four = dict.fromkeys(("droite", "gauche", "dos"), photo)
        camera_settings = projection.Reglages(r_cal=48, r_fin=96, azimut_libre=0, roulis_libre=0,
                                              roulis_libre_mv=0)
        with (
            patch.object(projection, "Reglages", return_value=camera_settings),
            patch.object(config, "TRELLIS_WEIGHTS", weights),
            patch.object(config, "PIXAL3D_WEIGHTS", weights),
            patch.object(zml_backend.Runtime, "queries", queries),
            patch.object(zml_backend.Runtime, "sample",
                         lambda _, queries, features, coords: np.zeros((len(coords), 1024), dtype=np.float32)),
            patch.object(zml_backend.Runtime, "execute", execute),
            patch.object(zml_backend.Runtime, "flow_worker", flow),
            patch.object(NativeVae, "run", decode),
            patch.object(torch.cuda, "is_available", side_effect=AssertionError("CUDA queried")),
            patch.object(torch.cuda, "empty_cache", side_effect=AssertionError("CUDA called")),
        ):
            cases = (
                ("mono", {}, "draft", profiles, profiles),
                ("quad", {}, "draft", profiles, profiles),
                ("four", four, "draft", profiles, profiles),
                ("projected", four, "draft", projected_profiles, projected_profiles),
                ("pixal", {}, "extreme", pixal_profiles, pixal_profiles),
            )
            for case, views, detail, selected, expected in cases:
                with self.subTest(case=case), patch.dict(os.environ, {
                    zml_backend.CONFIG_ENV: str(write_config(case, selected)),
                }):
                    events.clear()
                    progress = []
                    engine = Engine()
                    result = engine.generate(GenerateSettings(
                        images=[photo], vues=views, detail=detail, seed=42,
                        texture_size=128, steps_structure=1, steps_shape=1, steps_texture=1,
                        finish=FinishSettings(topology="quad", remesh_resolution=12) if case == "quad" else FinishSettings(),
                    ), root / case, progress=lambda label, _: progress.append(label))
                    self.assertEqual(result.detail, detail)
                    self.assertEqual(result.peak_vram_gb, 0)
                    if case != "pixal":
                        self.assertIn("projection de la photo", progress)
                        self.assertFalse(any("projection des photos a échoué" in note for note in result.notes))
                    scene = trimesh.load(BytesIO(result.glb_path.read_bytes()), file_type="glb", process=False)
                    geometry, = scene.geometry.values()
                    if case == "quad":
                        quad_lines = [line.split()[1:] for line in result.quad_obj.read_text().splitlines()
                                      if line.startswith("f ")]
                        self.assertTrue(all(len(set(line)) == 4 for line in quad_lines))
                        self.assertEqual(len(quad_lines), result.finish_report["quads"])
                        self.assertEqual(len(geometry.faces), 2 * len(quad_lines))
                        self.assertIsNotNone(geometry.visual.material.normalTexture)
                        self.assertGreater(result.finish_report["normal_map"]["coverage_pct"], 0)
                    else:
                        self.assertEqual(len(geometry.faces), 72)
                    self.assertEqual(geometry.visual.uv.shape, (len(geometry.vertices), 2))
                    material = geometry.visual.material
                    colors = np.asarray(material.baseColorTexture)
                    self.assertGreater(colors[..., 0].max(), 150)
                    self.assertIsNotNone(material.metallicRoughnessTexture)
                    self.assertEqual(set(events), expected)
                    self.assertIsNotNone(result.thumbnail)
                    engine.unload()
