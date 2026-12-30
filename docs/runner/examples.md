# Model and hardware examples

For a first image-generation command, use the [quick start](runner.md).
These examples cover task-specific inputs and hardware settings. Check the
[model list](models.md) and [installation](installation.md) before adapting them.
For StepVideo and Mochi, see [external model integrations](#external-model-integrations).

## Text-to-video

```bash
xdit --model Wan2.2-T2V \
    --prompt "A cat playing with a ball" \
    --height 720 \
    --width 1280 \
    --num_frames 49 \
    --ulysses_degree 8
```

## Chunk-wise video streams (MAGI-1)

[MAGI-1](https://github.com/SandAI-org/MAGI-1) generates video autoregressively in
chunks of 24 frames and denoises up to four chunks at the same time, at different noise
levels. It runs only with a [v2 config and a request file](typed_models.md). The runner
uses MAGI-1's upstream inference code: check it out, install its other dependencies, and
put it on `PYTHONPATH`.

```bash
git clone https://github.com/SandAI-org/MAGI-1
git -C MAGI-1 checkout 0fcefde
pip install ffmpeg-python==0.2.0 future torchdiffeq==0.2.4
export PYTHONPATH=$PWD/MAGI-1:$PYTHONPATH
```

Where flash-attn and FlashInfer are not installed, xDiT supplies PyTorch versions of the
functions that MAGI-1 imports. The weights come from `sand-ai/MAGI-1`: the runner reads
`ckpt/magi/<variant>`, `ckpt/vae` and `ckpt/t5/t5-v1_1-xxl`. The MAGI-1.1 checkpoints
are under `ckpt/magi1.1/<variant>`.

```yaml
version: 2
model: sand-ai/MAGI-1
model_options:
  variant: 24B_distill    # 4.5B_distill, 4.5B_base, 24B_distill or 24B_base
parallel:
  ulysses_degree: 8       # must divide the 8 key/value heads
runtime:
  attention_backend: SDPA # or another dense backend, for example AITER or AITER_BF16
```

`parallel.ulysses_degree` sets MAGI-1's own context parallelism: every process holds the
full model, the tokens of each chunk are split over the processes, and the heads are
exchanged with all-to-all around attention. Attention runs on the selected xDiT backend;
the grouped key/value heads are repeated for backends that need equal head counts.

A request returns the whole video, from text, from a first frame (`image`), or as a
continuation of a video (`prefix_video`). `num_frames` is a multiple of 24 and
`num_inference_steps` a multiple of 4. A session streams the video: open it with the
fields of a request, and each step returns the next 24-frame chunk as soon as it is
finished; `metadata.last` marks the last chunk. A step can carry a new prompt for the
chunks that have not been returned. The chunks in progress use it for their remaining
steps, so the video changes over the next chunks while the scene continues.
`window_size` (1 to 4) sets how many chunks are denoised at the same time: a smaller
window makes a new prompt take effect sooner, and generates more slowly.

MAGI-1.1 uses the same requests, sessions and parallel degree as MAGI-1, and has two
24B checkpoints. The `MAGI-1.1` model name selects the distilled, quantized checkpoint
by default; select the base weights with `24B_1.1_base`. The model name `MAGI-1` also
accepts these variants when `model_options.variant` names one.

```yaml
version: 2
model: MAGI-1.1
model_options:
  variant: 24B_1.1_distill_quant  # or 24B_1.1_base
parallel:
  ulysses_degree: 8
```

The quantized checkpoint needs an installed FlashInfer with `flashinfer.gemm.bmm_fp8`;
xDiT's fallback kernels do not replace that FP8 GEMM.

```json
{"session": {"prompt": "A red fox walks across a snowy clearing.", "num_frames": 144,
             "height": 720, "width": 720, "seed": 0, "window_size": 1},
 "steps": [{}, {}, {"prompt": "The fox sits down in the snow and looks at the camera."}, {}, {}, {}]}
```

## MAGI-2 Preview text or image to video with audio

Install xDiT in a Python 3.12
[MAGI-2 Preview inference environment](https://github.com/SandAI-org/MAGI-2-preview).
Install the matching MagiCompiler package and use the [tested MAGI-2 revision](https://github.com/feifeibear/MAGI-2-preview/commit/411e8ec28754ae82ee524b98c9191670cde38894),
which exposes `Attention.attention_fn`. Put the checkout on `PYTHONPATH` and set
`MAGI2_CKPT_ROOT` to the directory containing `preview`, `text_encoder`,
`vae`, `turbo_vae`, and `stable-audio-open-1.0`. Install FFmpeg and Python's
`soundfile` package to save the audio track.

The following four-rank smoke run uses dense cuDNN attention for each packed
sample and the upstream compiled model with its default TurboVAE. It was tested
with PyTorch 2.9.1 and cuDNN 9.15.1. The first request includes compilation.

```bash
export PYTHONPATH=/path/to/MAGI-2-preview
export MAGI2_CKPT_ROOT=/path/to/MAGI-2-weights
export MAGI_COMPILE_COMPILE_MODE=MAGI_COMPILE
export MAGI2_TEXT_ENC_OFFLOAD_MODE=cpu
export MAGI2_PREVIEW_OFFLOAD_MODE=gpu
export MAGI2_VAE_OFFLOAD_MODE=gpu
prompt="A red fox with a white-tipped tail walks from left to right across a snowy clearing."
prompt="$prompt Its paws leave tracks. A fixed camera frames the full animal in daylight."
prompt="$prompt Soft wind and quiet footsteps are audible."
xdit --model MAGI-2-preview --ulysses_degree 4 --ring_degree 1 \
    --attention_backend CUDNN --height 512 --width 896 --num_frames 125 \
    --num_inference_steps 4 --seed 42 --prompt "$prompt" \
    --warmup_calls 0 --num_iterations 1 --output_directory ./output
```

Omit `--num_inference_steps` for the checkpoint's 100-step Preview preset.
The output is a 10-second, 12.5 fps clip with generated audio. Add
`--input_images reference.png` for image-to-video. The default attention
backend, `SDPA_FLASH`, uses PyTorch's packed FlashAttention when the ring
degree is one. For a hybrid four-rank run, use `--ulysses_degree 2` and
`--ring_degree 2`. The Ulysses degree must divide 24 attention heads, and
the sequence parallel degree must divide the 48-token packing alignment.
Each rank loads its expert-parallel shard from the same checkpoint.

The default routed MoE implementation uses the upstream Triton kernel. To use
FlashInfer for the local expert computation, use a FlashInfer build that exports
`multi_head_latent_moe` and `prepare_multi_head_latent_moe_weights`, then set
`MAGI2_MOE_BACKEND=flashinfer` before running the same command. The integration
uses BF16 expert weights and the checkpoint's effective router bias. Weight
packing runs once when the model is loaded. The [kernel implementation](https://github.com/flashinfer-ai/flashinfer/pull/10199)
and its [tested revision](https://github.com/lishunyang12/flashinfer/commit/bd6d501c3e77f25bf04d7dbaf6843cd9ec8bceeb)
describe the required FlashInfer and CuTe DSL dependencies.

### Generate the released 1080p tier

Install the upstream Refiner dependencies, including Flash Attention 2 for rotary
embeddings. The MAGI-2 checkout must expose `magi2_refiner.Attention.window_attention_fn`.
Include the `refiner` subdirectory in the same checkpoint root. This preset uses
the default 100-step 896 × 512 Preview and applies the released five-step windowed
Refiner. It writes 249 frames at 25 fps at the upstream aligned size of 1920 × 1088
with the Preview audio. The Ulysses degree must divide the eight Refiner KV heads. The configured
attention backend applies to Preview. The Refiner runs the native layers eagerly
so Flash Attention 2 rotary can execute. Its window attention uses compiled
PyTorch FlexAttention after the Ulysses exchange.

```bash
export MAGI2_PREVIEW_OFFLOAD_MODE=roundtrip
export MAGI2_REFINER_OFFLOAD_MODE=roundtrip
export MAGI2_VAE_OFFLOAD_MODE=roundtrip
xdit --model MAGI-2-preview-1080p --ulysses_degree 4 --ring_degree 1 \
    --prompt "A red fox crosses a snowy field" --output_directory ./refined
```

### On ROCm (MI355X)

On ROCm the same model names select a separate runner: SandAI's inference code vendored under
`xfuser/model_executor/models/magi2/`, with AITER attention in place of FA3 and MagiAttention, run eagerly.
It needs no SandAI checkout or MagiCompiler; install its dependencies with `pip install "xfuser[magi2]"` and
have `ffmpeg` on the `PATH` for the audio track. Set `MAGI2_CKPT_ROOT` to a local checkpoint directory, or leave it
unset to load `sand-ai/MAGI-2-preview` from the Hugging Face cache. Components stay on the GPU unless
`MAGI2_*_OFFLOAD_MODE` says otherwise. Ulysses runs over every rank, and the multi-head MoE runs expert parallel
over the largest divisor of the world size that divides its 12 heads. `--height` / `--width` above 512x896 run
the refiner to that size; `MAGI-2-preview-1080p` defaults to 1088x1920. The clip is 10 s with the checkpoint's
own negative prompt and guidance, so `--negative_prompt`, `--guidance_scale` and `--num_frames` are refused.

```bash
xdit --model MAGI-2-preview-1080p --ulysses_degree 8 \
    --prompt "A red fox crosses a snowy field" --output_directory ./refined
```

The default attention backend is `AITER_BF16` (MHA v4); `AITER` selects MHA v3.

## Distilled image-to-video

```bash
xdit --model Wan2.2-Distilled-I2V \
    --distilled_transformer_path   /path/to/wan2.2_i2v_A14b_high_noise_lightx2v_4step_720p_260412.safetensors \
    --distilled_transformer_2_path /path/to/wan2.2_i2v_A14b_low_noise_lightx2v_4step_720p_260412.safetensors \
    --input_images /path/to/image.jpg \
    --prompt "A cat walking in a garden" \
    --ulysses_degree 8
```

## Image-to-video with audio (Prism)

Prism animates one reference image and generates a matching 48 kHz audio track.
`TRITON_BSA` runs Prism's block-sparse attention on the video self-attention; every
other attention call uses `--cross_attention_backend`.

```bash
torchrun --nproc_per_node=8 -m xfuser.runner \
    --model Prism \
    --input_images ./reference.png \
    --prompt "A woman speaks to the camera in a quiet room" \
    --audio_prompt "A woman speaks in a calm, low voice" \
    --ulysses_degree 8 \
    --attention_backend TRITON_BSA \
    --cross_attention_backend AITER
```

## Text or image to video with audio (Kandinsky 6.0)

Kandinsky 6.0 Pro generates 121 frames at 480x864 with a synchronized 44.1 kHz audio
track. Add `--input_images` with one image to condition the first frame. Ulysses or ring
shards the video stream; the audio and text streams stay whole on every rank.

`Kandinsky-6.0-Pro` runs 50 steps with classifier-free guidance (scale 5).
`--use_cfg_parallel` runs the conditional and unconditional branches on two rank groups,
and `--negative_prompt` replaces the pipeline's default negative prompt.

```bash
xdit --model Kandinsky-6.0-Pro \
    --prompt "A red fox trots through a snowy pine forest. Audio: crunching snow, wind in the trees." \
    --use_cfg_parallel --ulysses_degree 4 \
    --use_torch_compile \
    --use_parallel_vae --enable_tiling
```

`Kandinsky-6.0-Pro-distill` runs 10 steps without guidance, so it takes no CFG parallel:

```bash
xdit --model Kandinsky-6.0-Pro-distill \
    --prompt "A red fox trots through a snowy pine forest. Audio: crunching snow, wind in the trees." \
    --ulysses_degree 8 \
    --use_torch_compile \
    --use_parallel_vae --enable_tiling
```

## Speech and image to video (Kandinsky S2V 1.0)

Use Diffusers with `KandinskyS2VModularPipeline` and
`KandinskyS2VDistilledModularPipeline`, Transformers with Qwen2.5-Omni, and
`librosa`. Supply one reference image and a local speech recording. The runner
converts the recording to 16 kHz mono and includes it in the MP4. It uses the
model's prompt unless you set `--prompt`.

Run Lite distill on two GPUs (omit `--ulysses_degree 2` for one GPU).

```bash
xdit --model Kandinsky-S2V-1.0-Lite-distill \
    --input_images portrait.png --input_audio speech.wav \
    --ulysses_degree 2 --seed 42
```

The runner selects 512x512, 512x768, or 768x512 pixels from the image aspect
ratio. To override this, set both `--height` and `--width`. The pipeline generates
five-second chunks and trims to the speech duration at 25 fps. Omit
`--num_frames`. Each request takes one recording and one prompt.

`Kandinsky-S2V-1.0-Lite-distill` and `Kandinsky-S2V-1.0-Pro-distill` use 16
PiFlow steps without guidance. For Pro on an 80 GB GPU, add
`--enable_model_cpu_offload` to move components between CPU and GPU.

`Kandinsky-S2V-1.0-Lite` and `Kandinsky-S2V-1.0-Pro` use 50 schedule points
(49 Euler updates) and guidance scale 3. Use `--negative_prompt` to change the
unconditional prompt. Use `--use_cfg_parallel` to split the two predictions
across two GPU groups.

Ulysses and ring split the visual tokens. Each rank keeps complete latent
frames and the corresponding speech groups. The product of the two degrees
must divide 32 and the number of reference and memory tokens. Ulysses must
also divide the attention head count (28 for Lite, 32 for Pro).

## Text-to-video with audio (VDN-H3)

VDN-H3 combines window softmax attention with Video-Delta linear attention.
First, prepare its transformer with the materialization script below. The script
merges two VDN LoRA adapters into the MiniMax-H3 base and adds the linear-branch
weights from `OpenVDN/vdn-minimax-h3`. The runner loads the remaining pipeline
components from `MiniMaxAI/MiniMax-H3`.

```bash
python scripts/vdn/materialize_transformer.py --output /path/to/vdn-h3

torchrun --nproc_per_node=8 -m xfuser.runner \
    --model OpenVDN/vdn-minimax-h3 \
    --vdn_transformer_dir /path/to/vdn-h3 \
    --task t2va \
    --prompt "A red fox trots through a snowy pine forest." \
    --num_frames 124 \
    --ulysses_degree 8 \
    --use_parallel_vae \
    --gemm_quantization fp8 \
    --attention_backend SDPA \
    --vdn_window_backend aiter_ck \
    --use_torch_compile
```

The `stage-dmd-step-250` checkpoint uses eight transformer forward passes.
`--num_inference_steps` defaults to 8, and the runner rejects other values.
The model card expresses the same schedule as Diffusers `num_inference_steps=9`,
which counts nine sigma points.

## Text-to-image and editing (MiniMax-H3-Image)

MiniMax-H3-Image is the MiniMax-H3 transformer without audio. The checkpoint
samples six fixed steps and has guidance distilled into its weights. The runner
fixes `--num_inference_steps` at 6 and rejects `--negative_prompt`;
`--guidance_scale` has no effect. It needs Diffusers installed from source.

```bash
torchrun --nproc_per_node=8 -m xfuser.runner \
    --model MiniMax-H3-Image \
    --prompt "An overhead photograph of a rustic farm-to-table spread on a weathered wooden table." \
    --height 4096 \
    --width 4096 \
    --ulysses_degree 8 \
    --use_parallel_vae \
    --attention_backend AITER_BF16 \
    --use_torch_compile
```

- The model generates at 4 megapixels or more. A smaller size is generated on a
  larger canvas of the same aspect ratio and resized back. MiniMax recommends
  4096x4096 for a square image.
- `--ulysses_degree` must be 1, 2, 4, or 8. The first rank encodes the prompt and
  broadcasts it to the other ranks.
- The VAE decodes fixed-size tiles in one batch. `--use_parallel_vae` divides the
  tiles among the ranks.

To edit images, pass them with `--input_images`. The prompt refers to them in
order as `<Picture 1>`, `<Picture 2>`, and so on:

```bash
torchrun --nproc_per_node=8 -m xfuser.runner \
    --model MiniMax-H3-Image \
    --input_images ./reference.png \
    --prompt "Keep everything in <Picture 1> as it is, but remove the headphones." \
    --height 4096 \
    --width 4096 \
    --ulysses_degree 8 \
    --use_parallel_vae
```

## Text-to-image and editing (Ideogram 4.6)

Ideogram 4.6 dev samples 12 steps without classifier-free guidance. It needs
Diffusers installed from source and Transformers 5.18 or later.

```bash
torchrun --nproc_per_node=8 -m xfuser.runner \
    --model Ideogram-4.6 \
    --prompt "A vintage travel poster for the coastal town of Saltwick that reads 'VISIT SALTWICK'." \
    --height 2048 \
    --width 2048 \
    --ulysses_degree 8 \
    --use_torch_compile
```

- The model is trained on Ideogram's JSON caption. With `--prompt_upsampling`, a
  prompt that is not JSON is rewritten into one by Ideogram's magic-prompt LoRA
  before generation, on the first rank of each model replica. This needs `peft`
  and runs remote code from `ideogram-ai/Ideogram-4.6-dev-prompt-enhancer`; if it
  cannot load, the run stops. A JSON prompt is never rewritten. Without the flag,
  prompts are encoded as given. Upsampling a prompt takes longer than generating
  the image.
- `ideogram-ai/Ideogram-4.6-dev-fp8` loads Ideogram's FP8 checkpoint as bf16 weights.
- `--guidance_scale` defaults to 1 (no guidance). A larger value adds a second
  forward pass with `--negative_prompt` at every step, for LoRAs trained with
  caption dropout.

To edit images, pass them with `--input_images`. Without `--height` and
`--width`, the output has the size of the first reference image:

```bash
torchrun --nproc_per_node=2 -m xfuser.runner \
    --model Ideogram-4.6 \
    --input_images ./reference.png \
    --prompt "Make the suit bright red, keep everything else the same" \
    --ulysses_degree 2
```

With `opencv-python` installed, pixels the edit did not change are restored
from the reference (snapback), as in Diffusers.

## Action tasks (Cosmos3)

Cosmos3-Super and Cosmos3-Nano also predict and follow robot and vehicle actions. These
tasks take action chunks and frame sequences, so they run with a
[v2 config and a request file](typed_models.md) instead of runner flags. The `task` field
of a request selects one of:

| Task | Input | Output |
| --- | --- | --- |
| `generate` | prompt, optional first frame | video |
| `policy` | first frame | video and an action chunk |
| `forward_dynamics` | first frame and an action chunk | video |
| `inverse_dynamics` | video of `chunk_size + 1` frames | action chunk |

`generate` is the text-to-video and image-to-video generation that the runner flags also
run. An action task also sets `embodiment` (for example `av`, `camera_pose`,
`droid_lerobot`, `agibotworld`), `chunk_size`, `fps`, `resolution_tier` and `view_point`.
The embodiment sets the action width, and requests with a different width or a different
number of steps are refused. `xdit describe nvidia/Cosmos3-Super` lists every field.

Actions are in the model's space, not in physical units: row t is the motion from frame t
to frame t+1 in the frame-t coordinates, a pose block is a translation followed by the
first two columns of the rotation matrix, and most embodiments were trained with
per-dataset quantile normalization. Convert to and from physical units with the
statistics of the dataset that you use.

```json
{"task": "inverse_dynamics", "prompt": "You are an autonomous vehicle planning system.",
 "embodiment": "av", "chunk_size": 60, "fps": 10, "resolution_tier": 480,
 "video": "clip.mp4", "num_inference_steps": 30, "guidance_scale": 1.0, "seed": 0}
```

The checkpoint ships action examples with reference outputs.
`tests/e2e/cosmos3_action_assets.py` turns them into a config and requests, and compares
the results with the references:

```bash
python tests/e2e/cosmos3_action_assets.py prepare ./cosmos3
xdit run --config ./cosmos3/config.yaml --request ./cosmos3/requests.json
python tests/e2e/cosmos3_action_assets.py compare ./cosmos3
```

To check a server instead, replay the requests with the client and compare the saved
responses:

```bash
python -m xfuser.engine.client --model nvidia/Cosmos3-Super --url http://127.0.0.1:8000 \
  --request ./cosmos3/requests.json --wait 1200 --save ./cosmos3/served
python tests/e2e/cosmos3_action_assets.py compare ./cosmos3 --served
```

<a id="amd-hardware-examples"></a>

## Hardware recipes

These examples adapt workloads from AMD's
[configuration snapshot](https://github.com/AMD-AGI/diffusion-models-inference/tree/13fbb792d3c447e7356114ad219940f5b337c778/benchmark_configs/xdit).
Use a matching AMD environment with the selected kernels and model support.
The [RDNA 4 Dockerfile](https://github.com/AMD-AGI/diffusion-models-inference/blob/13fbb792d3c447e7356114ad219940f5b337c778/docker/Dockerfile.rdna4)
and [Instinct CI Dockerfile](https://github.com/AMD-AGI/diffusion-models-inference/blob/13fbb792d3c447e7356114ad219940f5b337c778/docker/Dockerfile.ci)
use different xDiT, AITER, and dependency revisions. Check your selected image
rather than treating those Dockerfile defaults as minimum package requirements.

### FLUX.1-dev on one RDNA 4 GPU

Adapted from `flux.1gpu.rdna4` in
[flux.yaml](https://github.com/AMD-AGI/diffusion-models-inference/blob/13fbb792d3c447e7356114ad219940f5b337c778/benchmark_configs/xdit/flux.yaml).
This targets `gfx1201`, with compatible AITER/FlyDSL FP8 attention kernels and
Cache-DiT installed. It uses the model's guidance default and one generation;
the benchmark source instead sets guidance to zero and repeats timed calls.
FLUX.1-dev requires Hugging Face model access.

```bash
xdit --model black-forest-labs/FLUX.1-dev \
    --prompt "A small cat" \
    --seed 42 \
    --height 1024 --width 1024 \
    --num_inference_steps 25 \
    --max_sequence_length 256 \
    --attention_backend aiter_flydsl_fp8 \
    --gemm_quantization fp8 \
    --use_fp8_text_encoder \
    --cache_method dbcache \
    --cache_config '{"residual_diff_threshold": 0.16}' \
    --use_torch_compile
```

### Wan2.2 image-to-video on eight Instinct GPUs

Adapted from `wan2_2.default.gfx942` in
[wan2_2.yaml](https://github.com/AMD-AGI/diffusion-models-inference/blob/13fbb792d3c447e7356114ad219940f5b337c778/benchmark_configs/xdit/wan2_2.yaml).
This targets eight `gfx942` GPUs and compatible AITER attention kernels.
Replace the image path with a local file visible inside your environment. The
source's `gfx950` default selects `aiter_bf16`; use the workload for your hardware
when selecting an attention backend.

```bash
xdit --model Wan-AI/Wan2.2-I2V-A14B-Diffusers \
    --input_images /path/to/wan_input.jpg \
    --prompt "A white cat wearing sunglasses on a surfboard at the beach" \
    --seed 42 \
    --height 720 --width 1280 \
    --num_frames 81 \
    --num_inference_steps 40 \
    --ulysses_degree 8 \
    --use_parallel_vae \
    --attention_backend aiter \
    --memory_efficient_replicated_load \
    --use_torch_compile
```

Quantization and caching affect computation and output quality. Evaluate their
settings on your workload; these adapted commands do not reproduce benchmark
measurements.

## External model integrations

These models run from separate repositories, with their own launchers and
dependency requirements. They are not registered `xdit --model` names, and their
features are not included in the runner's capability tables.

| Model | Integration | Parallelism |
| --- | --- | --- |
| Step-Video-T2V | [Upstream multi-GPU deployment](https://github.com/stepfun-ai/Step-Video-T2V#multi-gpu-parallel-deployment) | The upstream `run_parallel.py` uses Ulysses and xDiT's transformer TP applicator. Follow its instructions for separate text-encoder and VAE services. |
| Mochi-1 preview | [mochi-xdit](https://github.com/xdit-project/mochi-xdit) | Provides Ulysses, Ring, and CFG parallelism through a dedicated inference implementation. |

<a id="dedicated-pipeline-examples"></a>

## Legacy pipeline examples

These scripts use the separate legacy pipeline interface.
Run them from the repository root after a source installation. Pass a compatible
checkpoint ID or local directory to `--model` and follow each script's inputs.

| Model or workflow | Example script |
| --- | --- |
| PixArt-alpha / PixArt-Sigma | [alpha](https://github.com/xdit-project/xDiT/blob/main/examples/pixartalpha_example.py), [Sigma](https://github.com/xdit-project/xDiT/blob/main/examples/pixartsigma_example.py) |
| HunyuanDiT | [HunyuanDiT](https://github.com/xdit-project/xDiT/blob/main/examples/hunyuandit_example.py) |
| CogVideoX / CogVideoX1.5 | [CogVideoX](https://github.com/xdit-project/xDiT/blob/main/examples/cogvideox_example.py), [USP](https://github.com/xdit-project/xDiT/blob/main/examples/cogvideox_usp_example.py) |
| ConsisID | [ConsisID](https://github.com/xdit-project/xDiT/blob/main/examples/consisid_example.py), [USP](https://github.com/xdit-project/xDiT/blob/main/examples/consisid_usp_example.py) |
| Latte | [Latte](https://github.com/xdit-project/xDiT/blob/main/examples/latte_example.py) |
| SANA / SANA Sprint | [SANA](https://github.com/xdit-project/xDiT/blob/main/examples/sana_example.py), [Sprint](https://github.com/xdit-project/xDiT/blob/main/examples/sana_sprint_example.py) |
| SDXL | [SDXL](https://github.com/xdit-project/xDiT/blob/main/examples/sdxl_example.py) |
| FLUX.2 direct pipeline | [FLUX.2](https://github.com/xdit-project/xDiT/blob/main/examples/flux2_example.py) |
| FLUX ControlNet | [ControlNet](https://github.com/xdit-project/xDiT/blob/main/examples/flux_control_example.py) |

Launch the individual scripts with `torchrun`, matching the parallel degrees to
the process count. The unified runner's parallel VAE reuses model ranks.

The direct FLUX.2 script requires a downloaded checkpoint directory containing
`model_index.json`:

```bash
torchrun --nproc_per_node=4 examples/flux2_example.py \
    --model /path/to/FLUX.2-klein-4B \
    --height 1024 --width 1024 --num_inference_steps 4 \
    --ulysses_degree 4 --prompt "A cute dog"
```

### Legacy tensor parallelism

The [FLUX ControlNet script](https://github.com/xdit-project/xDiT/blob/main/examples/flux_control_example.py)
uses the legacy FLUX wrapper. With `--tensor_parallel_degree` greater than 1,
it shards feed-forward weights and combines their outputs with an all-reduce.
Attention and other transformer weights stay replicated across TP ranks.

This script uses the legacy parser; the unified runner does not enable this TP path.
Set a compatible checkpoint and match the parallel degrees to the process count.
For ControlNet, set the hard-coded `test_imgs/016#.png` path to your control image.
