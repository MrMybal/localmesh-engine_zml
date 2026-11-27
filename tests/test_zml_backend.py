from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from localmesh_engine import zml_backend


class ZmlBackendTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory(dir=os.environ.get("ZML_TEMP_ROOT"))))
        self.probe = self.root / "probe"
        self.probe.touch()
        self.weights = self.root / "weights.safetensors"
        self.weights.touch()
        self.settings = self.root / "settings.json"

    def config(self, stages):
        self.settings.write_text(json.dumps({
            "backend": "cpu", "pjrt": "cpu", "device": "cpu:0", "scratch": str(self.root),
            "stages": {stage: {"probe": str(self.probe), "weights": str(self.weights)} for stage in stages},
        }), encoding="utf-8")
        return zml_backend.read_config(self.settings)

    def test_default_and_partial_stage_selection(self):
        with patch.dict(os.environ, {zml_backend.CONFIG_ENV: ""}):
            self.assertIsNone(zml_backend.configured("dinov3"))
        runtime = self.config(["naf"])
        with patch.dict(os.environ, {zml_backend.CONFIG_ENV: str(self.settings)}):
            self.assertIs(zml_backend.configured("naf"), runtime)
            self.assertIsNone(zml_backend.configured("dinov3"))

    def test_encoder_sends_normalized_fp32_and_checks_placement(self):
        runtime = self.config(["dinov3"])

        def respond(args, **kwargs):
            self.assertEqual(args[1:5], ["cpu", str(self.weights), "16", "32"])
            values = np.fromfile(args[-2], dtype="<f4").reshape(1, 3, 16, 32)
            self.assertAlmostEqual(float(values[0, 0, 0, 0]), (0.5 - 0.485) / 0.229, places=6)
            np.full((1, 7, 1024), 2.0, dtype="<f4").tofile(args[-1])
            return subprocess.CompletedProcess(args, 0, stdout="", stderr="info: backend=cpu pjrt=cpu device=cpu:0 shards=1\n")

        with patch.object(zml_backend.subprocess, "run", side_effect=respond):
            tokens = runtime.image_tokens(np.full((16, 32, 3), 0.5))
        self.assertEqual(tokens.shape, (1, 7, 1024))
        self.assertTrue(np.all(tokens == 2))
        self.assertFalse(list(self.root.glob("localmesh-*")))

        def wrong(args, **kwargs):
            return subprocess.CompletedProcess(args, 0, stdout="", stderr="info: backend=cuda pjrt=cuda device=cuda:0 shards=1\n")

        with patch.object(zml_backend.subprocess, "run", side_effect=wrong):
            with self.assertRaisesRegex(RuntimeError, "placement"):
                runtime.image_tokens(np.zeros((16, 32, 3)))
        self.assertFalse(list(self.root.glob("localmesh-*")))

    def test_multiview_stage_boundaries(self):
        from localmesh_engine.multivue.traits import encoder

        class Fixture:
            def image_tokens(self, rgb):
                return np.ones((1, 1029, 1024), dtype=np.float32)

            def queries(self, rgb):
                return np.broadcast_to(np.float32(3), (1, 256, 512, 512))

        images = {name: np.zeros((24, 18, 3), dtype=np.float32) for name in ("front", "right", "back", "left")}
        with patch.object(zml_backend, "configured", return_value=Fixture()):
            views = encoder(None, images, None)
        self.assertEqual(tuple(views), tuple(images))
        for view in views.values():
            self.assertEqual(view["jetons"].shape, (1, 1029, 1024))
            self.assertEqual(view["requetes"].shape, (1, 256, 512, 512))
            self.assertEqual(view["requetes"][0, 0, 0, 0], 3)

    def test_decoder_is_usable_from_torch(self):
        import torch

        runtime = self.config(["structure"])
        expected = np.ones((1, 1, 8, 12, 16), dtype=np.float32)
        with patch.object(zml_backend.Runtime, "occupancy_logits", return_value=expected):
            output = zml_backend.structure_decoder(runtime)(torch.zeros((1, 8, 2, 3, 4)))
        self.assertEqual(tuple(output.shape), expected.shape)
        self.assertEqual(output.device.type, "cpu")
        self.assertTrue((output > 0).all().item())


    def test_multiview_accepts_substituted_weights(self):
        from localmesh_engine.multivue import Poids

        self.config(["structure_multiview_flow", "naf"])
        with patch.dict(os.environ, {zml_backend.CONFIG_ENV: str(self.settings)}):
            self.assertEqual(Poids.depuis(self.root).manquants(), ["forme 512", "forme 1024"])

    def test_structure_sampler_reuses_worker_across_calls(self):
        import torch

        runtime = self.config(["structure_flow"])
        events = []

        @contextmanager
        def worker(_runtime, stage, profile, rows, context_rows, output_width):
            events.append(("start", stage, profile, rows, context_rows, output_width))

            def predict(inputs):
                latent, coords, t, context, projection = inputs
                np.testing.assert_array_equal(coords[-1], [15, 15, 15])
                self.assertEqual(context.shape, (5, 1024))
                self.assertEqual(projection.shape, (4096, 1))
                events.append(("step", t.item()))
                return latent + t

            try:
                yield predict
            finally:
                events.append(("stop",))

        model = zml_backend.SparseStructureFlow(runtime)
        latent = torch.zeros((1, 8, 16, 16, 16))
        context = torch.zeros((1, 5, 1024))
        with patch.object(zml_backend.Runtime, "flow_worker", worker):
            with model.sampling():
                for timestep in (42.0, 18.0):
                    actual = model(latent, torch.tensor([timestep]), context)
                    self.assertTrue(torch.equal(actual, torch.full_like(latent, timestep)))
        self.assertEqual(events, [
            ("start", "structure_flow", "structure", 4096, 5, 8), ("step", 42.0), ("step", 18.0), ("stop",),
        ])


if __name__ == "__main__":
    unittest.main()
