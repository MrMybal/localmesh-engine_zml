# LocalMesh with ZML

This fork can run selected inference stages with the Zig probes from
[MrMybal/zml_lib](https://github.com/MrMybal/zml_lib). The normal single-photo
and four-photo commands accept `--zml-config FILE`. An embedding application can
set LOCALMESH_ZML_CONFIG before constructing the engine.

The configuration selects DINOv3 image conditioning, NAF queries and sampled
features, the TRELLIS and Pixal3D occupancy denoisers, and the TRELLIS
occupancy decoder independently. The 512- and 1024-pixel shape and texture
denoisers can also be enabled per checkpoint. Selected stages require the
configured ZML backend and fail on a placement mismatch. LocalMesh uses its
existing samplers and keeps one compiled ZML worker alive per denoising stage.
Matting, DA3-BASE, MoGe-2 and the sparse VAEs have separate native options.
Camera fitting, contour extraction, UV rasterization and GLB export use
the existing engine. Built with DINOv3. Use your locally licensed Meta checkpoint.

Example for a Linux CUDA build using CUDA PJRT. Every path is an absolute
operator-supplied path.

```json
{
  "backend": "cuda",
  "pjrt": "cuda",
  "device": "cuda:0",
  "scratch": "/path/to/localmesh-scratch",
  "stages": {
    "dinov3": {
      "probe": "/path/to/bin/dinov3_condition",
      "weights": "/path/to/models/facebook/dinov3-vitl16-pretrain-lvd1689m/model.safetensors"
    },
    "naf": {
      "probe": "/path/to/bin/naf_probe",
      "weights": "/path/to/models/multivue/champ.safetensors"
    },
    "structure_flow": {
      "probe": "/path/to/bin/trellis2_flow",
      "weights": "/path/to/converted/ss_flow_img_dit_1_3B_64_fp8.zml.safetensors"
    },
    "structure_multiview_flow": {
      "probe": "/path/to/bin/trellis2_flow",
      "weights": "/path/to/converted/structure_mv_fp8.zml.safetensors"
    },
    "structure": {
      "probe": "/path/to/bin/trellis_structure",
      "weights": "/path/to/converted/structure-f32.safetensors"
    }
  }
}
```

The occupancy checkpoint is the FP32 result of the zml_lib TRELLIS
structure_io.py convert command. DINOv3 and NAF can read their original
SafeTensors files. See the zml_lib build targets
//libraries/dinov3:dinov3_condition, //libraries/naf:naf_probe and
//libraries/trellis:trellis_structure. Build //libraries/trellis2:trellis2_flow
and prepare its weights with zml_lib libraries/trellis2/prepare.py. Use the
structure profile for the TRELLIS.2 single-photo model and structure_multiview
for the Pixal3D four-photo model. Create the scratch folder first. The image and
decoder probes use temporary files owned by that generation. The denoiser
workers exchange little-endian FP32 tensors over pipes.

| Optional stage keys | Converter profile | Checkpoint family |
| --- | --- | --- |
| shape_512, shape_1024 | shape | slat_flow_img2shape_dit |
| shape_multiview_512, shape_multiview_1024 | shape_multiview | forme_512_mv_fp8, forme_1024_mv_fp8 |
| texture_512, texture_1024 | texture | slat_flow_imgshape2tex_dit |

Each stage takes its own prepared checkpoint and the same trellis2_flow
executable. The sparse stages accept one sample per generation with up to
65,536 latent rows. Pass recipes within that limit when those stages are
enabled. The PyTorch scheduling and geometry operations still require their
usual dependencies.

On Windows, configure the CUDA plugin and compiler DLLs of zml_win and use
iree_cuda with a device substring matching the actual RTX name. Place the
configuration, weights and scratch on disk, with scratch outside C:. The
DINOv3 probe currently accepts dimensions divisible by 16 up to 1024; recipes
requesting a larger conditioning image still require the stock encoder.

```powershell
python -m localmesh_engine photo.png --zml-config D:/AI/config/localmesh-zml.json --to D:/AI/output
```

Contract tests with simulated probes use python -B -m unittest discover -s tests.
Run the real numerical comparisons in zml_lib before enabling a new device.
The fork provides a separate CUDA comparison of the 12-step occupancy recipe.
It uses the prepared checkpoints from the config, both original denoiser
checkpoints and the four samurai example photos.

```bash
python -B tests/validate_zml_structure.py --config "$config" --zml-source "$zml_source" \
  --trellis2 "$original_occupancy" --pixal "$original_multiview_occupancy" --report "$report"
```


The Colab L4 run used the official LocalMesh checkpoints and PyTorch CUDA with
the same FP32 calculations. Over 12 steps, the final latent RMSE was
0.0005443 for one photo and 0.00002096 for four photos. The four-photo
sample produced the same 3,763 occupied cells in both runs. A ZML shape
denoiser pass also matched PyTorch CUDA at 20,000 rows and 4,101 context
tokens with RMSE 0.00006090.

The six sparse stages also passed the fork's two-step comparison at 48 rows,
with a maximum second-step RMSE of 0.0002363. This exercises the Pixal3D
feature projection and the texture model's concatenated shape latent.

```bash
python -B tests/validate_zml_slat.py --config "$config" --zml-source "$zml_source" \
  --weights-root "$original_checkpoints" --report "$report"
```

## Matting, cameras and sparse VAEs

Add independent stage entries to the same configuration. Build and prepare
the checkpoints with the validation commands in zml_lib.

| Stage key | Probe | Prepared weights |
| --- | --- | --- |
| birefnet_hr | birefnet_probe | BiRefNet_HR SafeTensors |
| da3_base | da3_probe | DA3-BASE four-photo SafeTensors |
| moge2_camera | moge2_probe | MoGe-2 ViT-L SafeTensors |
| moge2_normals | moge2_probe | MoGe-2 ViT-L Normal SafeTensors |
| shape_encode, shape_decode | trellis2_vae_probe | One prepared directory per VAE |
| texture_encode, texture_decode | trellis2_vae_probe | One prepared directory per VAE |

DA3-BASE still uses the original image loader and geometric fit from the
camera bundle. The full export continues to use the standard LocalMesh
Python 3.12 environment with CuMesh, FlexGEMM and o_voxel installed.
The texture encoder is available through configured_vae("texture_encode").
The two standard CLI generation paths use the texture decoder. The Pixal3D extreme recipe uses its own official weights and configuration.

## Pixal3D projection recipe

The programmatic extreme recipe uses the official TencentARC Pixal3D
checkpoints. Configure these stages alongside dinov3, naf, birefnet_hr and
moge2_camera. [Official weights](https://huggingface.co/TencentARC/Pixal3D/tree/b0cb2e1b794cab9aa0ac38a95d794a4d9337437f)

| Stage key | Probe | Converter profile or command | Original checkpoint |
| --- | --- | --- | --- |
| pixal_structure_flow | trellis2_flow | structure_multiview | ss_flow_img_dit_1_3B_64_bf16 |
| pixal_structure | trellis_structure | structure_io.py convert | ss_dec_conv3d_16l8_fp16 |
| pixal_shape_512 | trellis2_flow | shape_multiview | slat_flow_img2shape_dit_1_3B_512_bf16 |
| pixal_shape_1024 | trellis2_flow | shape_multiview | slat_flow_img2shape_dit_1_3B_1024_bf16 |
| pixal_texture_1024 | trellis2_flow | texture_multiview | slat_flow_imgshape2tex_dit_1_3B_1024_bf16 |
| pixal_shape_decode | trellis2_vae_probe | shape_decode | shape_dec_next_dc_f16c32_fp16 |
| pixal_texture_decode | trellis2_vae_probe | texture_decode | tex_dec_next_dc_f16c32_fp16 |

Put the model descriptor in the Pixal3D directory under LOCALMESH_ROOT/models.
The native feature path evaluates DINOv3 and NAF and uses the engine camera
projection. Shape and texture project the selected sparse cells. Texture
uses NAF queries at 1024 pixels.

The CLI accepts `--tier extreme` with a front photo. The validation driver
runs the CLI at the recipe defaults. Its optional `--steps` flag calls
`Engine.generate` directly to override the step counts.

## Export validation

Use a CuMesh build that exposes cumesh.remeshing.reconstruct_mesh_dc_quad.
The third-party wheel mentioned in INSTALL.md can lack that function. Use
the established Python 3.12 and PyTorch CUDA 12.8 ABI for the geometry
extensions. [CuMesh source with quad remeshing](https://github.com/visualbruno/CuMesh/tree/d10e54c30ddd03d11472c1431693f985501c7966)

```bash
python -B tests/validate_zml_localmesh.py --config "$config" --photo "$front" \
  --tier draft --output "$out" --report "$report" \
  --require-stage birefnet_hr --require-stage dinov3 --require-stage structure_flow \
  --require-stage structure --require-stage shape_512 --require-stage shape_decode \
  --require-stage shape_encode --require-stage texture_512 --require-stage texture_decode
```

For the four-photo path supply --right, --back and --left in the same
invocation. Require da3_base, naf, structure_multiview_flow,
shape_multiview_512 and shape_multiview_1024 for the camera-aware route.
Use an empty output directory for each test. The report records successful
placement checks and reopens the GLB to validate triangle geometry, UVs
and the base-color texture.

The draft CLI completed both paths on an NVIDIA L4 with the official
weights, seed 42 and the samurai reference photos.

| Input | Textured GLB faces | ZML stages checked | Peak board memory |
| --- | ---: | ---: | ---: |
| One photo | 79,672 | 9 | 19.93 GiB |
| Four photos | 74,817 | 12 | 20.18 GiB |

The programmatic Pixal3D extreme run used the official BF16 and FP16
checkpoints, eight steps per stage and shape resolution 1536. It produced
a textured GLB with 493,754 faces. The report verifies 11 ZML stages,
including the MoGe-2 camera, projected texture flow and both VAE decoders.


## Run without NVIDIA CUDA

Install the host geometry dependencies with `python -m pip install -e ".[portable]"`.
On Windows or Linux, install the pinned CPU PyTorch and torchvision wheels
first. On macOS arm64 use the native PyTorch wheels. CUDA installations use
`.[cuda]` and the extensions from [INSTALL.md](INSTALL.md).

Use `--zml-config` to select the ZML `backend`, the expected `pjrt` platform
name and a substring of the expected device name. On Windows, use the
compiler and plugin DLLs from the pinned
[zml_win guide](https://github.com/MrMybal/zml_win/blob/windows-x64/docs/windows-x64.md).

| ZML backend | Runtime to supply |
| --- | --- |
| `cpu` | CPU PJRT with `pjrt` set to `cpu` and `device` set to `cpu:0` |
| `rocm` | ROCm PJRT, `iree_rocm` with the Windows fork |
| `vulkan` | Vulkan PJRT, `iree_vulkan` with the Windows fork. On a mixed-GPU system, select the AMD ICD explicitly |
| `metal` | ZML Metal plugin on macOS arm64. Build with `--@zml//platforms:metal=true` and set the expected name from that plugin |

In all four modes, ZML runs the neural networks on the selected device.
PyTorch runs the sampler and the photo projection on the CPU. The engine
extracts triangles from the sparse dual grid on the CPU, simplifies before
unwrapping with xatlas, and bakes the decoded base color, roughness, metallic
and alpha into the GLB. The host workflow uses the decoded volume directly.

Use `--topology quad` to rebuild a quad surface on the CPU. The engine
voxelizes the surface, reconstructs its connectivity with surface nets,
and projects the new vertices toward the dense mesh. Embree casts rays
from the new UV atlas to transfer the dense surface normals. The output
contains a textured GLB with the tangent-space normal map and a companion
OBJ with four indices per face. GLB stores the triangulated surface. The
API reports the companion path in `quad_obj` and the normal coverage in
`finish_report["normal_map"]`. `--remesh-resolution` selects a fixed grid
when a caller needs reproducible topology. A pure triangle job can also
request remeshing through that option.

The same host code runs with the CPU PyTorch wheel on Windows and Linux.
The `.[portable]` extra supplies xatlas, the CPU simplifier and Embree.

For `draft`, provide `birefnet_hr`, `dinov3`, `structure`, `structure_flow`,
`shape_512`, `texture_512`, `shape_decode` and `texture_decode`.
For `standard` and `high`, provide the 1024 checkpoints for shape and
texture. For `max`, provide both shape stages and `texture_1024`.
For the projected four-view path also configure `naf`,
`structure_multiview_flow`, `shape_multiview_512`, `shape_multiview_1024` and
`texture_1024`. The `da3_base` stage supplies optional camera measurements when
the DA3 image loader is installed. The engine reports when it uses TRELLIS.2
spatial fusion. For `extreme`, use the Pixal3D stages above. A missing
required stage stops generation before it can load a CUDA-only model.

Set `LOCALMESH_ROOT` to the runtime folder containing local model descriptors
and set `scratch` in the ZML configuration to an existing temporary directory.
The default `max_sparse_rows` value is 49152. Set it according to the
available device memory for cascade recipes.

Use the validation driver with an empty output directory per test and a
report path outside that directory. This example checks the CPU draft path
and rejects missing stages or an unexpected PJRT placement.

```powershell
$required = @('birefnet_hr', 'dinov3', 'structure', 'structure_flow',
              'shape_512', 'texture_512', 'shape_decode', 'texture_decode')
$stages = foreach ($stage in $required) { '--require-stage'; $stage }
python -B tests/validate_zml_localmesh.py --config $config --photo $front --tier draft --seed 42 --output $output --report $report @stages
```

For four views, add `--right`, `--back` and `--left`. Add the projected stages
to `--require-stage` to verify that path. For `max`, set `LUMENGEN_SANS_REPLI=1`
in the environment to reject a lower tier. For `extreme`, omit `--steps` to
run the four 24-step passes.

The host integration test exercises the mono, legacy four-view,
projected four-view and Pixal3D routes with simulated probe outputs and real
GLB export. The 14 tests covering CPU quad reconstruction and normal transfer passed on Windows x64
with Python 3.12.13 and PyTorch 2.8.0 CPU. The earlier 12-test suite passed on
Linux x64 with Python 3.12.3.
Set `ZML_TEMP_ROOT` to a directory outside C: on Windows and run
`python -B -m unittest discover -s tests`.

The eight probes also compiled on Windows x64 with Bazel 9.3.0, Zig 0.17.0
and the CPU PJRT backend enabled. The occupancy decoder ran on `cpu:0`
over a 4³ input with the official TRELLIS-image-large weights. Against
PyTorch 2.8.0 CPU, its output logits had RMSE 8.288 × 10⁻⁵ and maximum
absolute error 3.510 × 10⁻⁴. The full Windows CPU draft produced a textured
GLB with a normal map and an OBJ with 37,856 quads. The Windows ROCm
BiRefNet-HR mask at 1024 × 1024 matched ZML CPU with HIP synchronization
enabled. End-to-end AMD, the revised Vulkan graph and a full Linux CPU
run remain to be verified. [Validation results and HIP settings](ZML-VALIDATION.md)
[Official occupancy checkpoint](https://huggingface.co/microsoft/TRELLIS-image-large/blob/6e593eeeed704e3cee9aa3cc9c386016028e5fe5/ckpts/ss_dec_conv3d_16l8_fp16.safetensors)


### Windows test with official weights

The driver in this fork at `tests/windows/validate_localmesh_portable.py`
uses the samurai front image, the `draft` recipe, seed 42 and quad
retopology. It requires all eight model stages and verifies the actual
PJRT platform and device. A successful run must produce a textured GLB
with a normal map and an OBJ with only quad faces. The driver runs CPU,
ROCm, and Vulkan in that order and archives each case before deleting
its private temporary directory.

Put the matched checkpoints under the external scratch root in
`localmesh-native`. The required inputs are the LocalMeshEngine bundle at
revision `72e67cbb4e8442b9257ed5a239f4662c776c3a5d` in `models`, the
authorized DINOv3 ViT-L/16 checkpoint in `dinov3/model.safetensors`, and
BiRefNet_HR in `birefnet/model.safetensors`. Put a Python 3.12 virtual
environment with LocalMesh's portable dependencies and PyTorch CPU in
`venv` in that same directory. This directory is shared by the three
cases and can be removed once their reports and outputs are archived.

From zml_lib, build the LocalMesh probes using the documented targets
and append these flags to the Windows build command.

```powershell
-- --@zml//platforms:cuda=false --@zml//platforms:rocm=true --@zml//platforms:vulkan=true --then python -B ../localmesh-engine_zml/tests/windows/validate_localmesh_portable.py
```

The adapters in this guide are available in [zml_lib commit 0dd0077](https://github.com/MrMybal/zml_lib/commit/0dd00779091b7d6dad5d0e3ccadf9c6fde709cf5).
The validator expects a sibling checkout of zml_lib. Set LOCALMESH_ZML_LIB
to its absolute path when using a different layout. Reports go in the
fork's validation-output directory.

The Windows test uses the AMD ICD from the zml_win guide. Pass
`--amd-icd PATH` when the installed AMD driver has a different manifest
path. If reproducing on Linux, build the same probes with the Linux PJRT
configuration, prepare the same checkpoints, and run the fork's
`tests/validate_zml_localmesh.py` with `--topology quad` and the
eight required stages. The geometry and GLB/OBJ export use the same
implementation on both systems.
