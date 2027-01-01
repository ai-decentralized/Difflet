from __future__ import annotations

import argparse
import math
import os
import sys

from difflet import envs
from difflet.cli.quant import add_quant_flags as _add_quant_flags
from difflet.cli.quant import validate_quant
from difflet.pipeline.parallel_config import (
    CP_KERNELS,
    CP_MODES,
    cp_kernel_switches,
    detected_platform,
    resolve_cp_kernel_auto,
)
from difflet.quant.spec import ATTN_QUANT_ENV

VALID_MODELS = {
    "black-forest-labs/FLUX.1-dev",
    "Wan-AI/Wan2.2-T2V-A14B-Diffusers",
    "Wan-AI/Wan2.1-T2V-14B-Diffusers",
    "hunyuanvideo-community/HunyuanVideo",
    "hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_t2v",
    "Qwen/Qwen-Image",
    "MiniMaxAI/MiniMax-H3",
    "Lightricks/LTX-2",
}

SERVE_VALID_MODELS = {
    "black-forest-labs/FLUX.1-dev",
    "Wan-AI/Wan2.2-T2V-A14B-Diffusers",
    "Wan-AI/Wan2.1-T2V-14B-Diffusers",
    "hunyuanvideo-community/HunyuanVideo",
    "hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_t2v",
    "Qwen/Qwen-Image",
    "Lightricks/LTX-2",
    "MiniMaxAI/MiniMax-H3",
}

_MODEL_TYPE: dict[str, str] = {
    "black-forest-labs/FLUX.1-dev": "flux",
    "Wan-AI/Wan2.2-T2V-A14B-Diffusers": "wan",
    "Wan-AI/Wan2.1-T2V-14B-Diffusers": "wan",
    "hunyuanvideo-community/HunyuanVideo": "hunyuan_video",
    "hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_t2v": "hunyuan_video_15",
    "Qwen/Qwen-Image": "qwen_image",
    "MiniMaxAI/MiniMax-H3": "minimax_h3",
    "Lightricks/LTX-2": "ltx_2",
}


def _add_model_flag(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--model-id",
        required=True,
        dest="model_id",
        help="HuggingFace model ID. One of:\n  " + "\n  ".join(sorted(VALID_MODELS)),
    )


def _add_serve_model_flag(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--model-id",
        required=True,
        dest="model_id",
        help="HuggingFace model ID. One of:\n  " + "\n  ".join(sorted(SERVE_VALID_MODELS)),
    )


def _add_parallel_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--tp-degree",
        type=int,
        default=None,
        help="Tensor-parallel degree (default: registry default)",
    )
    p.add_argument(
        "--cp-degree",
        type=int,
        default=None,
        help="Context-parallel degree (default: 1)",
    )
    p.add_argument(
        "--cp-mode",
        choices=list(CP_MODES),
        default="gather_kv",
        help="Context-parallel attention strategy (default: gather_kv). "
        "'ring' rotates the K,V shards; 'ulysses' all-to-alls the "
        "sequence shard into a head shard. Both need --cp-degree > 1; "
        "'ulysses' additionally needs the model's head count divisible "
        "by tp_degree * cp_degree. On --backend neuron, --cp-kernel picks what gather_kv and "
        "ring run.",
    )
    p.add_argument(
        "--tp-reduce-dtype",
        dest="tp_reduce_dtype",
        choices=["bf16", "fp32"],
        default=None,
        help="Precision of the tensor-parallel all-reduce (default: bf16). "
        "'fp32' makes every tensor-parallel all-reduce fp32 (DiT and text "
        "encoders) and reuses the pre-bf16 artifacts of Qwen-Image, LTX-2 and "
        "HunyuanVideo; Flux and Wan artifacts recompile once with either "
        "value. Not supported for MiniMax-H3.",
    )
    p.add_argument(
        "--cfg-parallel",
        dest="cfg_parallel",
        action="store_true",
        help="Split the uncond/cond CFG passes across 2 data-parallel "
        "ranks (doubles world_size). Mutually exclusive with "
        "--cp-degree>1. Only for true-CFG models (Flux, Wan, LTX-2).",
    )
    p.add_argument(
        "--sp",
        dest="sp_enabled",
        action="store_true",
        help="Enable Megatron-style sequence parallelism: shard the "
        "norm/modulation/residual regions along the sequence axis "
        "across the tensor-parallel group (reduce-scatter replaces "
        "the row-parallel all-reduce; world_size unchanged). "
        "Mutually exclusive with --cp-degree>1. Supported: Flux, "
        "Wan, HunyuanVideo.",
    )
    p.add_argument(
        "--dp",
        type=int,
        default=None,
        help="Data-parallel replica count. The router spawns N workers, "
        "each a full dp=1 model copy on its own core range; requests "
        "are distributed across them (default: 1)",
    )
    p.add_argument(
        "--mode",
        choices=["latency", "throughput", "mixed"],
        default=None,
        help="Runtime mode preset selecting dp/cfg/cp per model class "
        "(explicit parallelism flags override individual fields)",
    )
    p.add_argument(
        "--dp-schedule",
        choices=["round_robin", "least_loaded"],
        default="round_robin",
        help="Request-to-replica schedule for --dp>1 (default: round_robin)",
    )
    p.add_argument(
        "--total-cores",
        type=int,
        default=None,
        help="Total NeuronCores available for dp*cfg*cp*tp validation "
        "(default: NEURON_RT_NUM_CORES when set, else unchecked)",
    )


def _add_shape_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("--height", type=int, default=None)
    p.add_argument("--width", type=int, default=None)
    p.add_argument("--num-frames", type=int, default=None)
    p.add_argument(
        "--shapes",
        default=None,
        metavar="HxWxF[,HxWxF...]",
        help="Compile a bucketed artifact covering several request shapes "
        "(e.g. 320x512x61,320x512x33; HxW for image models). All shapes "
        "share one weight copy on device. For generate, --height/--width/"
        "--num-frames select the request shape, which must be in this set.",
    )


def _add_cache_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--cache-dir",
        default=None,
        help="Compiled artifact cache root (default: ~/.cache/difflet/). Trainium/TPU: the "
        "compiled stage artifacts. --backend neuron: the stage manifests, and the NEFF/HLO "
        "compile cache under <dir>/neuron/ (exported as DIFFLET_COMPILE_CACHE when that is "
        "unset; an exported DIFFLET_COMPILE_CACHE keeps the compile cache).",
    )
    p.add_argument(
        "--force", action="store_true", help="Recompile even if a valid cache entry exists"
    )
    p.add_argument(
        "--host-vae",
        dest="host_vae",
        action="store_true",
        help="Decode the VAE on host CPU via diffusers (fp32) instead of on a NeuronCore. "
        "Trainium (AoT): Wan and HunyuanVideo 1.5 already decode on the host by default "
        "(Wan's compiled bf16 device "
        "VAE degrades short clips; beyond ~9 frames its graph exceeds the compiler instruction "
        "limit, NCC_EVRF007); the flag remains for other models and for explicitness. "
        "--backend neuron: optional; Wan's VAE stage otherwise decodes on one core (bf16 up to "
        "9 frames, fp32 beyond), as Qwen-Image's does by default; --host-vae keeps the decode "
        "on the host instead.",
    )
    p.add_argument(
        "--device-vae",
        dest="device_vae",
        action="store_true",
        help="Trainium (AoT), Wan: decode with the compiled bf16 Neuron VAE instead of the default "
        "fp32 host decode. Known to degrade short clips (blur, grid artifacts; under "
        "investigation); beyond ~9 frames the graph also exceeds the compiler instruction limit "
        "(NCC_EVRF007). Trainium (AoT), HunyuanVideo 1.5: likewise opts into the compiled tiled "
        "bf16 decoder (compiled by `difflet compile`; it does not build on neuronx-cc 2.26). "
        "--backend neuron, Qwen-Image and HunyuanVideo: decode in a VAE stage of its own on one "
        "NeuronCore (see --vae-dtype and --vae-exec-mode), after the generate launch has exited, "
        "instead of on the host CPU. The default for Qwen-Image (HunyuanVideo's is "
        "--vae-in-process); mutually exclusive with --host-vae and --vae-in-process.",
    )
    p.add_argument(
        "--vae-in-process",
        dest="vae_in_process",
        action="store_true",
        help="HunyuanVideo on --backend neuron: decode on rank 0's NeuronCore inside the "
        "generate launch, after the denoise, beside rank 0's DiT shard (no second launch). "
        "The default; mutually exclusive with --host-vae and --device-vae.",
    )
    p.add_argument(
        "--vae-dtype",
        dest="vae_dtype",
        choices=["bf16", "fp32"],
        default=None,
        help="--backend neuron: the device VAE decoder's precision. HunyuanVideo: in the vae "
        "launch or in process (default: bf16). Wan: in the vae stage (default: bf16 up to 9 "
        "frames, fp32 beyond, as the Trainium path decodes). Qwen-Image: in the vae stage "
        "(default: bf16). In bf16 the Wan/Qwen-Image decoder keeps the norms, the attention "
        "scores and the output head in fp32. Not with --host-vae.",
    )
    p.add_argument(
        "--vae-exec-mode",
        dest="vae_exec_mode",
        choices=["eager", "compile"],
        default=None,
        help="--backend neuron: the device VAE decoder compiled region by region or run op by "
        "op. HunyuanVideo: on fixed-size tiles (compile, the default) or on diffusers' tiles "
        "(eager). Wan and Qwen-Image: in the vae stage, eager (the default) or compile (the "
        "opt-in: whole frames, one set of graphs for the first latent frame and one for every "
        "later frame). Not with --host-vae.",
    )
    p.add_argument(
        "--vae-cores",
        dest="vae_cores",
        type=int,
        default=None,
        help="--backend neuron, HunyuanVideo 1.5: NeuronCores for the vae stage, which decodes "
        "diffusers' tiles across them (bit-identical to one core). Default: the transformer "
        "stage's core count; 1 decodes on one core.",
    )
    p.add_argument(
        "--host-text-encoder",
        dest="host_text_encoder",
        action="store_true",
        help="Wan and LTX-2 on the neuron backend: encode prompts on rank 0's host CPU (Wan: "
        "umT5 in fp32; LTX-2: Gemma-3 in bf16) instead of on the device (TP-sharded, the "
        "default). Set automatically when the "
        "TP group is too narrow for umT5 to fit beside the DiT (tp2, e.g. --cfg-parallel or "
        "--cp-degree 2 on four cores, or --dp 2 --tp-degree 2)",
    )
    p.add_argument(
        "--text-encoder-dtype",
        dest="text_encoder_dtype",
        choices=["bf16", "fp32"],
        default=None,
        help="Wan on --backend neuron: umT5's precision, on the device or with "
        "--host-text-encoder on the host (default: bf16, as the Trainium path runs it; the "
        "neuron weight store keeps a bf16 copy). fp32 doubles what umT5 reads and holds, so at "
        "tp2 it moves to the host.",
    )
    p.add_argument(
        "--device-text-encoder",
        dest="device_text_encoder",
        action="store_true",
        help="Qwen-Image on the neuron backend: encode prompts with Qwen2.5-VL's language model "
        "on the device (bf16, TP-sharded beside the DiT) instead of on rank 0's host CPU (the "
        "default for now; LTX-2's Gemma-3 is on the device by default). Dropped, with a note, "
        "when the TP group is too narrow for it to fit "
        "beside the DiT (tp2, e.g. --cp-degree 2 on four cores or --dp 2 --tp-degree 2)",
    )
    p.add_argument(
        "--taef1",
        dest="taef1",
        action="store_true",
        help="Replace the standard VAE decoder with the lightweight TAEF1 "
        "decoder (Flux only). Requires --taef1-path.",
    )
    p.add_argument(
        "--taef1-path",
        default=None,
        metavar="REPO_ID",
        help="HuggingFace repo id of the tiny VAE (e.g. madebyollin/taef1). " "Implies --taef1.",
    )


def _add_serve_profile_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--tp-degree",
        type=int,
        default=None,
        help="Tensor-parallel degree (default: registry default)",
    )
    p.add_argument(
        "--cp-degree",
        type=int,
        default=None,
        help="Context-parallel degree (default: registry default)",
    )
    p.add_argument(
        "--cp-mode",
        # Every mode the parallel config knows; each serving adapter refuses the ones its
        # model does not run (e.g. MiniMax-H3 serves ulysses or gather_kv).
        choices=list(CP_MODES),
        default=None,
        help="Context-parallel attention strategy (default: registry default)",
    )
    cfg = p.add_mutually_exclusive_group()
    cfg.add_argument(
        "--cfg-parallel",
        dest="cfg_parallel",
        action="store_true",
        help="Enable CFG-parallel startup topology",
    )
    cfg.add_argument(
        "--no-cfg-parallel",
        dest="cfg_parallel",
        action="store_false",
        help="Disable CFG-parallel startup topology",
    )
    p.set_defaults(cfg_parallel=None)
    sp = p.add_mutually_exclusive_group()
    sp.add_argument(
        "--sp",
        dest="sp_enabled",
        action="store_true",
        help="Enable sequence parallelism for the resident model profile",
    )
    sp.add_argument(
        "--no-sp",
        dest="sp_enabled",
        action="store_false",
        help="Disable sequence parallelism for the resident model profile",
    )
    p.set_defaults(sp_enabled=None)
    p.add_argument("--height", type=int, default=None)
    p.add_argument("--width", type=int, default=None)
    p.add_argument("--num-frames", type=int, default=None)
    p.add_argument(
        "--shapes",
        default=None,
        metavar="HxWxF[,HxWxF...]",
        help="Serve several request shapes from ONE bucketed artifact / one "
        "resident worker (HxWxF for HunyuanVideo/Wan video serving, HxW for "
        "Flux/Qwen-Image image serving). Requests outside the set are "
        "rejected with profile_mismatch.",
    )
    p.add_argument(
        "--cache-dir",
        default=None,
        help="Compiled artifact cache root (default: ~/.cache/difflet/)",
    )
    p.add_argument(
        "--force", action="store_true", help="Recompile even if a valid cache entry exists"
    )
    p.add_argument(
        "--host-vae",
        dest="host_vae",
        action="store_true",
        help="Decode the video VAE on the host CPU instead of the model's "
        "default serving placement",
    )
    p.add_argument(
        "--clip-placement",
        choices=["host", "neuron"],
        default=None,
        help="HunyuanVideo CLIP placement for this immutable serving profile",
    )
    p.add_argument(
        "--attention",
        choices=ATTENTION_CHOICES,
        default=None,
        help="DiT attention kernel of this serving profile on the native neuron backend "
        "(default: cte). 'const-max': nkilib attention_const_max with each layer's committed "
        "score bound for the layers its table allows (the rest stay on cte); FLUX.1-dev, "
        "Qwen-Image, Wan 2.1, HunyuanVideo, LTX-2 and MiniMax-H3. With --cp-mode gather_kv at "
        "--cp-degree > 1 those layers run the gather-KV const-max kernel (--cp-kernel) on the "
        "models that have it. Set for every rank before it loads; "
        f"do not export {CONSTMAX_ENV} yourself.",
    )
    p.add_argument(
        "--cp-kernel",
        dest="cp_kernel",
        choices=list(CP_KERNELS),
        default=None,
        help="What runs the context-parallel attention of this serving profile on the native "
        "neuron backend (default: the kernel of the profile's --cp-mode where a call is "
        "eligible). --cp-mode gather_kv: 'graph' or 'const-max' (the gather-KV const-max kernel; "
        "needs --attention const-max). --cp-mode ring: 'loop', 'running-max' (Wan, FLUX.1-dev), "
        "'const-max', 'const-max-nosplit' (HunyuanVideo, HunyuanVideo-1.5); at most 16,384 rows "
        "per rank. 'auto': the measured choice for this host's platform, the model and the "
        "mode (recorded in the profile as the kernel it resolves to; without a measurement, "
        "the mode default). Part of the profile identity. Set for every rank before it loads; "
        "do not export the DIFFLET_NEURON_* kernel switches yourself.",
    )
    p.add_argument(
        "--quant",
        dest="quant",
        choices=["mxfp8"],
        default=None,
        help="Native neuron backend on Trainium3: run the DiT's target linears in OCP MXFP8 "
        "(the `difflet compile --quant mxfp8` recipe, at this profile's tp). The quantized "
        "checkpoint is written under --cache-dir at the first start and reused after. "
        "FLUX.1-dev, Qwen-Image, Wan 2.1, HunyuanVideo and LTX-2.",
    )
    p.add_argument(
        "--teacache-cadence",
        type=int,
        default=None,
        metavar="N",
        help="Fixed-cadence TeaCache: skip every N-th DiT step (N >= 2). Served on the TPU and "
        "native neuron backends for FLUX, Qwen-Image, Wan 2.1, HunyuanVideo and LTX-2",
    )
    p.add_argument(
        "--teacache-online-delta",
        type=float,
        default=None,
        metavar="ALPHA",
        help="Online-delta TeaCache: skip a step whose output delta is below ALPHA times the "
        "first post-warmup delta. Served where --teacache-cadence is",
    )
    p.add_argument(
        "--teacache-speedup",
        type=float,
        default=None,
        metavar="X",
        help="Adaptive TeaCache target speedup",
    )
    p.add_argument(
        "--teacache-calibration", default=None, metavar="PATH", help="TeaCache calibration JSON"
    )


def _add_teacache_flags(p: argparse.ArgumentParser) -> None:
    """TeaCache flags, shared by ``compile`` and ``generate``.

    The probe-free modes (cadence / online-delta) are runtime-only, but the
    calibrated-adaptive mode (--teacache-speedup + --teacache-calibration) is
    part of the artifact: flux compiles a separate probe NEFF identity and
    qwen_image / hunyuan_video add a probe component to the DiT stage, so
    ``difflet compile`` has to see the same flags as ``difflet generate``.
    """
    p.add_argument(
        "--teacache-cadence",
        type=int,
        default=None,
        metavar="N",
        help="Skip every N-th DiT step, N >= 2 (fixed cadence, no calibration)",
    )
    p.add_argument(
        "--teacache-online-delta",
        type=float,
        default=None,
        metavar="ALPHA",
        help="Online-delta TeaCache alpha (no calibration)",
    )
    p.add_argument(
        "--teacache-speedup",
        type=float,
        default=None,
        metavar="X",
        help="Adaptive TeaCache target speedup (requires --teacache-calibration)",
    )
    p.add_argument(
        "--teacache-calibration",
        default=None,
        metavar="PATH",
        help="Path to TeaCache calibration JSON",
    )


def _add_dual_expert_flag(p: argparse.ArgumentParser) -> None:
    """On compile as well as generate/run: compile prepares both experts' weights (neuron: each
    expert's bf16 copy; trainium: transformer_2 compiled and pre-sharded as its own component),
    so the first two-expert request does not."""
    p.add_argument(
        "--dual-expert",
        dest="dual_expert",
        action="store_true",
        help="Wan 2.2 A14B on the neuron and trainium backends: hold both experts, the "
        "high-noise one at or above the checkpoint's boundary timestep and the low-noise one "
        "below it (default: the high-noise expert for every step, as on tpu). On trainium both "
        "experts and umT5 sit on every core of the TP group, which fits at --tp-degree 4",
    )


def _add_generate_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("--prompt", required=False, default=None)
    p.add_argument("--output", required=False, default=None, help="Output file path (.png or .mp4)")
    p.add_argument(
        "--requests",
        default=None,
        help="JSONL batch file: one request per line with prompt/output/"
        "seed and optional negative_prompt/guidance_scale/steps",
    )
    p.add_argument("--requests-dir", default=None, help=argparse.SUPPRESS)  # worker mode
    p.add_argument("--worker-index", type=int, default=None, help=argparse.SUPPRESS)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--guidance-scale", type=float, default=None)
    p.add_argument(
        "--guidance-scale-2",
        dest="guidance_scale_2",
        type=float,
        default=None,
        help="Wan 2.2 A14B with --dual-expert: guidance for the low-noise expert's steps "
        "(default: --guidance-scale)",
    )
    _add_dual_expert_flag(p)
    p.add_argument(
        "--true-cfg-scale",
        dest="true_cfg_scale",
        type=float,
        default=None,
        help="Qwen-Image on the neuron backend: opt-in true classifier-free guidance, two DiT "
        "forwards per step combined as diffusers' QwenImagePipeline does (above 1 enables it; "
        "default: off, one forward per step). Needed for --cfg-parallel, which runs the two "
        "branches on two TP groups",
    )
    p.add_argument(
        "--negative-prompt",
        dest="negative_prompt",
        default=None,
        help="Qwen-Image on the neuron backend: the negative prompt of --true-cfg-scale "
        "(default with --true-cfg-scale: ' ', diffusers' empty negative prompt); Wan: the "
        "negative prompt of its CFG (--guidance-scale above 1; default ''). A --requests "
        "line's negative_prompt wins over it",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--first-frame",
        dest="first_frame",
        default=None,
        metavar="IMAGE",
        help="MiniMax-H3 on the neuron backend: the keyframe the video starts from (FL2VA; "
        "the canvas follows its aspect ratio unless --height/--width are given)",
    )
    p.add_argument(
        "--last-frame",
        dest="last_frame",
        default=None,
        metavar="IMAGE",
        help="MiniMax-H3 on the neuron backend: the keyframe the video ends on (FL2VA; alone or "
        "with --first-frame)",
    )
    p.add_argument(
        "--torch-compile",
        action="store_true",
        help="CUDA backend only: torch.compile the DiT blocks (opt-in; eager is the default)",
    )
    p.add_argument(
        "--work-dir", default=None, help="Directory for inter-stage tensors (staged models only)"
    )
    p.add_argument(
        "--keep-work-dir",
        action="store_true",
        help="Do not delete work-dir after successful generation",
    )
    _add_teacache_flags(p)


ATTENTION_CHOICES = ("cte", "const-max", "mx_attention")
#: The env var the neuron attention and the models read for --attention const-max.
CONSTMAX_ENV = "DIFFLET_EXP_ATTN_CONSTMAX"
#: Models with committed const-max tables (one per DiT; Wan: one per expert).
CONSTMAX_MODELS = frozenset(
    {
        "black-forest-labs/FLUX.1-dev",
        "Qwen/Qwen-Image",
        "Lightricks/LTX-2",
        "Wan-AI/Wan2.1-T2V-14B-Diffusers",
        "Wan-AI/Wan2.2-T2V-A14B-Diffusers",
        "hunyuanvideo-community/HunyuanVideo",
        "hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_t2v",
        "MiniMaxAI/MiniMax-H3",
    }
)


def _add_backend_flags(p: argparse.ArgumentParser) -> None:
    # Imported here, not at module top: `python -m difflet.cli.stage` imports the
    # difflet.cli package (and so this module) before running the stage module as
    # __main__, and a top-level import would make runpy load it twice.
    from difflet.backends.registry import available_backends
    from difflet.cli.stage import EXEC_MODE_CHOICES

    p.add_argument(
        "--backend",
        choices=available_backends(),
        default=None,
        help="Hardware backend (default: $DIFFLET_BACKEND, else auto-detected). Exported "
        "as DIFFLET_BACKEND to every stage; 'neuron' runs each stage under torchrun, "
        "one process per NeuronCore.",
    )
    p.add_argument(
        "--exec-mode",
        dest="exec_mode",
        choices=EXEC_MODE_CHOICES,
        default=None,
        help="Execution mode for non-AoT backends: 'eager', or 'compile' (per-block "
        "torch.compile). Default: $DIFFLET_EXEC_MODE, else compile. Unrelated to "
        "--mode, the latency/throughput preset.",
    )
    p.add_argument(
        "--attention",
        choices=ATTENTION_CHOICES,
        default=None,
        help="DiT attention kernel on --backend neuron (default: cte, nkilib attention_cte). "
        "'const-max': nkilib attention_const_max with each layer's committed score bound for "
        "the layers its table allows (the rest stay on cte); 0.50-0.95x the DiT step on the "
        "seven DiTs; against CPU fp32 within bf16's distance except HunyuanVideo-1.5 "
        "(-1.5 dB), one prompt and seed per model. "
        "With --cp-mode gather_kv at --cp-degree > 1 those layers run the gather-KV const-max "
        "kernel (--cp-kernel) on the models that have it. "
        "'mx_attention': Difflet's MXFP8 attention kernel for self/joint attention (QK^T and PV "
        "on nc_matmul_mx, K smoothed; the softmax and cross-attention stay bf16); trn3, compile "
        "mode, models with MXFP8 target layers; slower than cte and costs quality on some "
        "models; independent of --quant. Pass it to compile and generate alike. Exported to "
        f"every stage: const-max as {CONSTMAX_ENV}=1, mx_attention as {ATTN_QUANT_ENV}=mxfp8 "
        "(each clears the other's).",
    )
    p.add_argument(
        "--cp-kernel",
        dest="cp_kernel",
        choices=list(CP_KERNELS),
        default=None,
        help="What runs the context-parallel attention on --backend neuron at --cp-degree > 1 "
        "(default: the kernel of the chosen --cp-mode where a call is eligible). With --cp-mode "
        "gather_kv: 'graph', K and V all-gathered in the graph, then --attention's kernel; "
        "'const-max', the gather-KV const-max kernel (the all-gather inside the kernel) for the "
        "layers the table allows: the default under --attention const-max, which it needs; Wan, "
        "HunyuanVideo, HunyuanVideo-1.5, Qwen-Image. With --cp-mode ring: 'loop', the permute "
        "loop (one attention kernel call and one K/V hand-off per step); 'running-max', the "
        "running-max ring kernel (Wan, FLUX.1-dev); 'const-max', the const-max ring kernel for "
        "the layers the table allows (the default; the joint const-max ring kernel on "
        "Qwen-Image, HunyuanVideo and HunyuanVideo-1.5); 'const-max-nosplit', that joint kernel "
        "with every rank computing all text queries. 'auto': the measured choice for this "
        "host's platform (neuron-ls), the model and the mode, printed at start; without a "
        "measurement, the mode default. A ring kernel takes at most 16,384 rows "
        "per rank; a call over that runs the permute loop. A value that does not apply to the "
        "model or the --cp-mode is refused. Pass it to compile and generate alike. Exported to "
        "every stage as DIFFLET_NEURON_GATHER_KV_KERNEL, DIFFLET_NEURON_RING_KERNEL, "
        "DIFFLET_NEURON_RING_CONSTMAX, DIFFLET_NEURON_JOINT_RING_KERNEL and "
        "DIFFLET_NEURON_JOINT_RING_TEXT_SPLIT (each 0 or 1); without the flag the environment "
        "is kept.",
    )


def _apply_backend_flags(args: argparse.Namespace) -> None:
    """Check --backend / --exec-mode / --attention, then export them for every process this
    command spawns (--attention const-max as DIFFLET_EXP_ATTN_CONSTMAX=1, mx_attention as
    DIFFLET_ATTN_QUANT=mxfp8, each unsetting the other; cte by unsetting both). The neuron
    attention reads both once, at its import, so this runs before anything imports a backend.
    --cp-kernel is ``_apply_cp_kernel``'s: it needs the CP degree --mode resolves after this.

    Stages inherit the environment; nothing goes through the orchestrators'
    ``_shared_cli_args``, whose flags the stage-parser drift test pins
    (tests/unit/cli/test_stage.py:109-145). Exits with code 2, before anything is
    exported or any orchestrator is built, when the model's registry entry does not
    list --backend, or when --exec-mode is given for an AoT backend.

    Without --backend, a DIFFLET_BACKEND already in the environment selects the backend
    the same way (a torchrun backend such as neuron makes every stage a torchrun launch), so
    the model check runs for it too when it names a torchrun backend; other backends (the
    AoT ones, the CPU reference, GPUs) keep their old path, which never checked here. An
    unknown DIFFLET_BACKEND exits 2 as well.
    """
    backend = getattr(args, "backend", None)
    exec_mode = getattr(args, "exec_mode", None)
    model_id = getattr(args, "model_id", None)
    if backend is not None and model_id is not None:
        _require_model_backend(model_id, backend)
    elif backend is None and model_id is not None and envs.DIFFLET_BACKEND:
        ambient = _lookup_backend(None)
        if ambient.capabilities.flow == "torchrun":
            _require_model_backend(
                model_id, ambient.name, source=f"DIFFLET_BACKEND={envs.DIFFLET_BACKEND}"
            )
    if exec_mode is not None:
        runtime = _lookup_backend(backend)
        if runtime.capabilities.requires_aot:
            print(
                f"Error: --exec-mode applies to non-AoT backends only; backend "
                f"{runtime.name!r} compiles ahead of time (use --backend neuron).",
                file=sys.stderr,
            )
            raise SystemExit(2)
    attention = getattr(args, "attention", None)
    if attention == "const-max":
        if (backend or os.environ.get("DIFFLET_BACKEND")) != "neuron":
            print(
                "Error: --attention const-max runs on the neuron backend only "
                "(pass --backend neuron).",
                file=sys.stderr,
            )
            raise SystemExit(2)
        if model_id not in CONSTMAX_MODELS:
            print(
                f"Error: --attention const-max has no const-max table for {model_id!r}; "
                f"models with one: {', '.join(sorted(CONSTMAX_MODELS))}.",
                file=sys.stderr,
            )
            raise SystemExit(2)
    if attention == "mx_attention" and (backend or os.environ.get("DIFFLET_BACKEND")) != "neuron":
        # Its other refusals (trn3 and compile mode, a model with MXFP8 target layers, no ring or
        # Ulysses CP) are validate_quant's, beside --quant's.
        print(
            "Error: --attention mx_attention runs on the neuron backend only "
            "(pass --backend neuron).",
            file=sys.stderr,
        )
        raise SystemExit(2)
    if backend is not None:
        os.environ["DIFFLET_BACKEND"] = backend
    if exec_mode is not None:
        os.environ["DIFFLET_EXEC_MODE"] = exec_mode
    # Unset, the ambient variables are kept (the experiment scripts export them themselves).
    # Given, it selects one kernel: the other kernel's variable is cleared, so the two are never
    # both active (ops_impl/attention.py refuses that at its import).
    if attention == "const-max":
        os.environ[CONSTMAX_ENV] = "1"
        os.environ.pop(ATTN_QUANT_ENV, None)
    elif attention == "mx_attention":
        os.environ[ATTN_QUANT_ENV] = "mxfp8"
        os.environ.pop(CONSTMAX_ENV, None)
    elif attention == "cte":
        os.environ.pop(CONSTMAX_ENV, None)
        os.environ.pop(ATTN_QUANT_ENV, None)


def _apply_cp_kernel(args: argparse.Namespace) -> None:
    """Check --cp-kernel against the backend, the model, --cp-mode, the resolved CP degree and
    --attention, then export its five switches for every process this command spawns (stages
    and DP workers inherit them, as --attention's). Exits with code 2 before anything is
    exported. Without the flag nothing is checked or written: a DP worker's command line
    carries no --cp-kernel and must keep what its router exported."""
    kernel = getattr(args, "cp_kernel", None)
    if kernel is None:
        return
    if (getattr(args, "backend", None) or os.environ.get("DIFFLET_BACKEND")) != "neuron":
        print(
            "Error: --cp-kernel runs on the neuron backend only (pass --backend neuron).",
            file=sys.stderr,
        )
        raise SystemExit(2)
    if kernel == "auto":
        platform = detected_platform()
        kernel = resolve_cp_kernel_auto(
            platform=platform, model_type=_MODEL_TYPE.get(args.model_id),
            cp_mode=args.cp_mode or "gather_kv", cp_degree=args.cp_degree or 1,
            const_max=os.environ.get(CONSTMAX_ENV) == "1",
        )
        print(f"[difflet] --cp-kernel auto on {platform or 'an unknown platform'}: "
              f"{kernel or 'the mode default'}", file=sys.stderr)
        if kernel is None:
            return
        args.cp_kernel = kernel
    try:
        switches = cp_kernel_switches(
            kernel,
            model_type=_MODEL_TYPE.get(args.model_id),
            cp_mode=args.cp_mode or "gather_kv",
            cp_degree=args.cp_degree or 1,
            # From the environment, as the ranks will read it: an ambient value counts.
            const_max=os.environ.get(CONSTMAX_ENV) == "1",
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(2)
    os.environ.update(switches)


_TPU_CLI_UNSUPPORTED = (
    "Error: 'difflet {command}' is not supported on the tpu backend.\n"
    "  Why: compile/generate/run are the ahead-of-time flow -- 'compile' writes compiled\n"
    "  artifacts to disk and 'generate' loads them, through stage processes built on the\n"
    "  Neuron toolchain. The TPU backend runs on TorchTPU, which compiles just in time: the\n"
    "  first request traces and compiles each graph, and the executables persist in\n"
    "  TorchTPU's on-disk compilation cache (.difflet-cache/torchtpu, or\n"
    "  $DIFFLET_TPU_CACHE_DIR), so there is no artifact for 'compile' to produce.\n"
    "  Use instead:\n"
    "    difflet serve --model-id {model_id}           (warms the cache before /ready)\n"
    "    python -m benchmark.bench --backend tpu --model <slug>   (one-shot run)"
)


_FURIOSA_CLI_UNSUPPORTED = (
    "Error: 'difflet {command}' is not supported on the furiosa backend.\n"
    "  Use resident serving instead:\n"
    "    DIFFLET_BACKEND=furiosa difflet serve --model-id {model_id}"
)


def _refuse_cli(args: argparse.Namespace) -> None:
    """Exit 2 when compile/generate/run is asked of a backend that only runs ``difflet serve``."""
    messages = {"tpu": _TPU_CLI_UNSUPPORTED, "furiosa": _FURIOSA_CLI_UNSUPPORTED}
    template = messages.get(_lookup_backend(None).name)
    if template is not None:
        print(template.format(command=args.command, model_id=args.model_id), file=sys.stderr)
        raise SystemExit(2)


def _lookup_backend(name: str | None):
    """``get_backend(name)``; ``None`` means DIFFLET_BACKEND, else auto-detection.

    An unknown DIFFLET_BACKEND exits 2 with the registry's message instead of a traceback
    (--backend itself is limited to the known names by argparse).
    """
    from difflet.backends import get_backend

    try:
        return get_backend(name)
    except ValueError as exc:
        source = "DIFFLET_BACKEND" if name is None else "--backend"
        print(f"Error: {exc} ({source}).", file=sys.stderr)
        raise SystemExit(2) from None


def _require_model_backend(model_id: str, backend: str, *, source: str | None = None) -> None:
    """Exit 2 unless ``model_id``'s registry entry lists ``backend`` (ModelEntry.require_backend).

    ``source`` names where the backend came from in the message (default ``--backend NAME``).
    """
    from difflet.registry import resolve_model

    entry = resolve_model(model_id, model_type=_MODEL_TYPE.get(model_id))
    try:
        entry.require_backend(backend)
    except ValueError as exc:
        print(f"Error: {exc} ({source or f'--backend {backend}'}).", file=sys.stderr)
        raise SystemExit(2) from None


def _add_serve_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8091)
    p.add_argument(
        "--torch-compile",
        action="store_true",
        help="CUDA backend only: torch.compile the DiT blocks (opt-in; eager is the default)",
    )
    p.add_argument(
        "--api-key",
        type=_api_key,
        default=None,
        metavar="KEY",
        help=(
            "Bearer API key required by /v1 endpoints "
            "(default: DIFFLET_API_KEY; disabled when unset)"
        ),
    )
    p.add_argument(
        "--max-queued-requests",
        type=_nonnegative_int,
        default=8,
        metavar="COUNT",
        help="Maximum requests waiting behind the active request (default: 8; 0 disables queuing)",
    )
    p.add_argument(
        "--dp-degree",
        dest="replicas",
        type=_positive_int,
        default=1,
        metavar="N",
        help=(
            "Resident replicas of the model, one device/group each; requests go to the least "
            "loaded (CUDA and Furiosa backends; default: 1)"
        ),
    )
    p.add_argument(
        "--queue-timeout",
        type=_positive_finite_float,
        default=None,
        metavar="SECONDS",
        help=(
            "Maximum time a request may wait in the queue before 429 queue_timeout (default: "
            "image requests wait until --request-timeout; 86400 for video)"
        ),
    )
    p.add_argument(
        "--request-timeout",
        type=_positive_finite_float,
        default=300.0,
        metavar="SECONDS",
        help=(
            "Maximum request execution time after queue admission for video, "
            "or total request time for image (default: 300)"
        ),
    )
    p.add_argument(
        "--artifact-store-timeout",
        type=_positive_finite_float,
        default=60.0,
        metavar="SECONDS",
        help="Maximum time for each artifact upload or URL operation (default: 60)",
    )
    p.add_argument(
        "--worker-cancel-timeout",
        type=_positive_finite_float,
        default=10.0,
        metavar="SECONDS",
        help="Time to wait for cooperative worker cancellation before restart (default: 10)",
    )
    p.add_argument(
        "--worker-restart-timeout",
        type=_positive_finite_float,
        default=900.0,
        metavar="SECONDS",
        help="Maximum time for worker restart and readiness recovery (default: 900)",
    )
    p.add_argument(
        "--worker-heartbeat-interval",
        type=float,
        default=30.0,
        metavar="SECONDS",
        help="Worker heartbeat interval in seconds, 5-120 inclusive (default: 30)",
    )
    p.add_argument(
        "--validation-workers",
        type=_positive_int,
        default=4,
        metavar="COUNT",
        help="CPU request-validation threads (default: 4)",
    )
    p.add_argument(
        "--validation-max-waiting",
        type=_nonnegative_int,
        default=32,
        metavar="COUNT",
        help="Maximum validation submissions waiting for a thread (default: 32)",
    )
    p.add_argument(
        "--validation-timeout",
        type=_positive_finite_float,
        default=30.0,
        metavar="SECONDS",
        help="Maximum validation wait plus execution time (default: 30)",
    )
    p.add_argument(
        "--video-retention-seconds",
        type=_positive_int,
        default=25 * 60 * 60,
        metavar="SECONDS",
        help="Terminal in-process video job retention (default: 90000, 25 hours)",
    )
    p.add_argument(
        "--video-max-jobs",
        type=_positive_int,
        default=4096,
        metavar="COUNT",
        help="Maximum retained asynchronous video job records (default: 4096)",
    )
    p.add_argument(
        "--video-sweep-interval",
        type=_positive_finite_float,
        default=5 * 60.0,
        metavar="SECONDS",
        help="Expired-video sweep interval (default: 300)",
    )


def _nonnegative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be zero or greater")
    return parsed


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return parsed


def _api_key(value: str) -> str:
    if not value or any(character.isspace() for character in value):
        raise argparse.ArgumentTypeError("must be non-empty and cannot contain whitespace")
    return value


def _positive_finite_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0:
        raise argparse.ArgumentTypeError("must be a finite number greater than zero")
    return parsed


def _build_parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(
        prog="difflet", description="Difflet — diffusion inference on Trainium"
    )
    sub = root.add_subparsers(dest="command", required=True)

    dl = sub.add_parser("download", help="Download model weights from HuggingFace")
    _add_model_flag(dl)
    dl.add_argument("--revision", default=None)

    cp_cmd = sub.add_parser("compile", help="AOT-compile model NEFFs and cache on disk")
    _add_model_flag(cp_cmd)
    cp_cmd.add_argument("--revision", default=None)
    _add_parallel_flags(cp_cmd)
    _add_shape_flags(cp_cmd)
    _add_cache_flags(cp_cmd)
    _add_teacache_flags(cp_cmd)
    _add_dual_expert_flag(cp_cmd)
    _add_backend_flags(cp_cmd)
    _add_quant_flags(cp_cmd)

    gen = sub.add_parser("generate", help="Run inference (requires prior compile)")
    _add_model_flag(gen)
    gen.add_argument("--revision", default=None)
    _add_parallel_flags(gen)
    _add_shape_flags(gen)
    _add_cache_flags(gen)
    _add_generate_flags(gen)
    _add_backend_flags(gen)
    _add_quant_flags(gen)

    run_cmd = sub.add_parser(
        "run", help="Download + compile + generate in one shot (benchmarks: `difflet bench run`)"
    )
    _add_model_flag(run_cmd)
    run_cmd.add_argument("--revision", default=None)
    _add_parallel_flags(run_cmd)
    _add_shape_flags(run_cmd)
    _add_cache_flags(run_cmd)
    _add_generate_flags(run_cmd)
    _add_backend_flags(run_cmd)
    _add_quant_flags(run_cmd)

    plan_cmd = sub.add_parser(
        "plan",
        help="List the parallel configurations this host and model allow "
        "(read-only: no device, no compile)",
    )
    _add_model_flag(plan_cmd)
    _add_shape_flags(plan_cmd)
    _add_cache_flags(plan_cmd)
    plan_cmd.add_argument(
        "--objective",
        choices=["latency", "throughput", "balanced"],
        default="latency",
        help="What to optimize: single-request latency, aggregate throughput, "
        "or the geometric mean of both (default: latency)",
    )
    plan_cmd.add_argument(
        "--steps",
        type=int,
        default=None,
        help="Denoise steps to score against (default: 20)",
    )
    plan_cmd.add_argument(
        "--total-cores",
        type=int,
        default=None,
        help="Plan for this many NeuronCores instead of the detected count",
    )
    plan_cmd.add_argument(
        "--serving",
        action="store_true",
        help="Apply the extra restrictions `difflet serve` imposes",
    )
    plan_cmd.add_argument(
        "--survivors",
        type=int,
        default=None,
        metavar="K",
        help="Stage-1 cut: only the top-K candidates reach the topology-aware "
        "stage 2 (default: all)",
    )
    plan_cmd.add_argument(
        "--no-topology",
        action="store_true",
        help="Skip stage 2 (topology-aware placement ranking) entirely",
    )
    plan_cmd.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON instead of a table",
    )

    clean = sub.add_parser(
        "clean",
        help="Remove Neuron compiler scratch (hash dirs, neuronxcc-*/, "
        "log-neuron-cc.txt) from a directory",
    )
    clean.add_argument(
        "--dir",
        default=".",
        help="Directory to sweep (default: current working directory)",
    )
    clean.add_argument(
        "--dry-run",
        dest="dry_run",
        action="store_true",
        help="List what would be removed without deleting anything",
    )

    serve = sub.add_parser("serve", help="Start OpenAI-compatible image/video serving")
    _add_serve_model_flag(serve)
    serve.add_argument("--revision", default=None)
    _add_serve_profile_flags(serve)
    _add_serve_flags(serve)

    gateway = sub.add_parser(
        "gateway",
        help="One endpoint routing by model to several `difflet serve` backends, one per device",
    )
    gateway.add_argument(
        "gateway_action",
        choices=["serve", "up", "down", "status", "page"],
        help="serve: run the gateway; up/down: start/stop the fleet's backends; "
        "status: print each backend's status; page: write the page as a static file",
    )
    gateway.add_argument(
        "--config",
        default=None,
        help="Fleet file, required except for page (example: examples/serving/fleet.yaml)",
    )
    gateway.add_argument(
        "--api-base", default=None, help="page: the gateway's URL the static page calls"
    )
    gateway.add_argument("--out", default=None, help="page: the HTML file to write")
    gateway.add_argument(
        "--api-key",
        default=None,
        help="Bearer token required on the gateway's /v1 routes (default: DIFFLET_API_KEY)",
    )

    cache = sub.add_parser("cache", help="Inspect the compiled-artifact cache")
    cache.add_argument(
        "cache_action",
        choices=["ls"],
        help="ls: list artifacts (hash dir -> shapes/tp/dtype) from their manifests",
    )
    cache.add_argument(
        "--cache-dir",
        default=None,
        help="Compiled artifact cache root (default: ~/.cache/difflet/)",
    )
    cache.add_argument("--json", action="store_true", help="Emit JSON instead of a table")

    # Listed for `difflet --help` only: main() hands `difflet bench ...` to difflet.bench.cli
    # before this parser runs (see `difflet bench --help`).
    sub.add_parser(
        "bench",
        help="Benchmark named recipes and record results with provenance (not `difflet run`)",
        add_help=False,
    )

    return root


def _validate_teacache(args: argparse.Namespace) -> None:
    cadence = getattr(args, "teacache_cadence", None)
    online = getattr(args, "teacache_online_delta", None)
    speedup = getattr(args, "teacache_speedup", None)
    calib = getattr(args, "teacache_calibration", None)

    active = [
        ("--teacache-cadence", cadence is not None),
        ("--teacache-online-delta", online is not None),
        ("--teacache-speedup", speedup is not None),
    ]
    active_names = [name for name, on in active if on]
    if len(active_names) > 1:
        print(
            f"Error: {active_names[0]} and {active_names[1]} are mutually exclusive.",
            file=sys.stderr,
        )
        raise SystemExit(1)
    if cadence is not None and cadence < 2:
        # cadence 1 skips every step inside the warmup/cooldown window
        print(
            "Error: --teacache-cadence must be an integer >= 2 (skip every N-th DiT step).",
            file=sys.stderr,
        )
        raise SystemExit(1)
    if online is not None and not (math.isfinite(online) and online > 0):
        print("Error: --teacache-online-delta must be a finite positive alpha.", file=sys.stderr)
        raise SystemExit(1)
    if speedup is not None and not calib:
        print("Error: --teacache-speedup requires --teacache-calibration PATH.", file=sys.stderr)
        raise SystemExit(1)


def _capabilities(model_id: str):
    """The registry's parallel-strategy declaration for a CLI model id.

    ``difflet/registry.py`` is the single source of truth; the CLI used to keep
    its own ``_DISTILLED_MODELS`` / ``_SP_SUPPORTED_MODELS`` copies, which
    ``scripts/verify_cli.py`` then copied again and a drift-guard test pinned
    together.
    """

    from difflet.registry import resolve_model

    return resolve_model(model_id, model_type=_MODEL_TYPE[model_id]).require_capabilities()


def _validate_sp(args: argparse.Namespace) -> None:
    if not getattr(args, "sp_enabled", False):
        return
    if (getattr(args, "cp_degree", 1) or 1) > 1:
        print(
            "Error: --sp and --cp-degree>1 are mutually exclusive (SP shards the "
            "sequence over the tensor-parallel group, CP over the data-parallel "
            "group).",
            file=sys.stderr,
        )
        raise SystemExit(1)
    if not _capabilities(args.model_id).supports_sp:
        print(
            f"Error: {args.model_id} does not support --sp. Sequence parallelism "
            "is available for Flux, Wan, HunyuanVideo, and Qwen-Image.",
            file=sys.stderr,
        )
        raise SystemExit(1)


def _validate_taef1(args: argparse.Namespace) -> None:
    if getattr(args, "taef1_path", None) is not None:
        setattr(args, "taef1", True)  # --taef1-path implies --taef1
    if not getattr(args, "taef1", False):
        return
    if not args.taef1_path:
        print(
            "Error: --taef1 requires --taef1-path REPO_ID (e.g. madebyollin/taef1).",
            file=sys.stderr,
        )
        raise SystemExit(1)
    if args.model_id != "black-forest-labs/FLUX.1-dev":
        print(
            f"Error: {args.model_id} does not support --taef1. The lightweight "
            "TAEF1 VAE is only wired into the Flux application.",
            file=sys.stderr,
        )
        raise SystemExit(1)


def _validate_keyframes(args: argparse.Namespace) -> None:
    """--first-frame / --last-frame only for models whose serving metadata declares
    ``input_keyframes`` (the flag the Videos API reads too); every other model refuses the
    flags rather than ignoring them."""
    frames = [
        f for f in (getattr(args, "first_frame", None), getattr(args, "last_frame", None)) if f
    ]
    if not frames:
        return
    from difflet.serving.model_registry import model_accepts_keyframes

    if not model_accepts_keyframes(args.model_id):
        print(
            f"Error: {args.model_id} does not support --first-frame/--last-frame "
            "(no keyframe conditioning for this model).",
            file=sys.stderr,
        )
        raise SystemExit(1)
    for frame in frames:
        if not os.path.isfile(frame):
            print(f"Error: keyframe image not found: {frame}", file=sys.stderr)
            raise SystemExit(1)


def _validate_cfg_parallel(args: argparse.Namespace) -> None:
    if not getattr(args, "cfg_parallel", False):
        return
    from difflet.pipeline.parallel_config import cfg_cp_composable

    if (getattr(args, "cp_degree", 1) or 1) > 1 and not cfg_cp_composable(
        getattr(args, "backend", None)
    ):
        print(
            "Error: --cfg-parallel and --cp-degree>1 are mutually exclusive on this backend "
            "(both consume the data-parallel lanes; they compose on --backend neuron).",
            file=sys.stderr,
        )
        raise SystemExit(1)
    # The staged CLI path builds the app directly, bypassing each model's
    # entry.py guard, so this has to reject before dispatch.
    capabilities = _capabilities(args.model_id)
    if not capabilities.supports_cfg_parallel and _opt_in_true_cfg_backend(capabilities):
        # A distilled-by-default model with opt-in true CFG on this backend (Qwen-Image on
        # neuron): compile only warms the batch-2 graph up; generate needs the two branches.
        if args.command == "compile" or (getattr(args, "true_cfg_scale", None) or 0) > 1:
            return
        print(
            f"Error: --cfg-parallel splits the two branches of true classifier-free guidance; "
            f"{args.model_id} runs them only with --true-cfg-scale > 1 (opt-in; by default it "
            "runs one forward per step).",
            file=sys.stderr,
        )
        raise SystemExit(1)
    if not capabilities.supports_cfg_parallel:
        print(
            f"Error: {args.model_id} is guidance-distilled (single forward pass "
            "with the guidance scale baked into the timestep embedding); "
            "CFG-parallel requires true two-pass classifier-free guidance and "
            "does not apply.",
            file=sys.stderr,
        )
        raise SystemExit(1)


def _opt_in_true_cfg_backend(capabilities) -> bool:
    """Whether the selected torchrun backend is one where this model runs opt-in true CFG
    (``ModelCapabilities.true_cfg_backends``)."""
    if not capabilities.true_cfg_backends or not _torchrun_backend_selected():
        return False
    return _lookup_backend(None).name in capabilities.true_cfg_backends


def _platform():
    from difflet.platforms import current_platform

    return current_platform()


def _registry_layout(args: argparse.Namespace) -> tuple[int, bool]:
    """(tp, cfg_parallel) of a replica on a platform with no default tp (Trainium).

    A registry default that declares a whole layout (hv15: TP2 x CFG2) applies only when the
    user gave none of tp, cfg, cp; once any is given the rest default to 1, as the model's
    orchestrator does (``hunyuan_video_15._layout``). Other entries only default the tp.
    """
    from difflet.registry import resolve_model

    default = resolve_model(args.model_id, model_type=_MODEL_TYPE[args.model_id]).default_parallel
    cfg = bool(getattr(args, "cfg_parallel", False))
    if default.cfg_parallel_enabled and not (args.tp_degree or cfg or (args.cp_degree or 1) > 1):
        return default.tp_degree, True
    if default.cfg_parallel_enabled:
        return args.tp_degree or 1, cfg
    return args.tp_degree or default.tp_degree, cfg


def _registry_layout_is_cfg_parallel(args: argparse.Namespace) -> bool:
    """Whether the model's registry default declares a CFG-parallel layout (hv15)."""
    from difflet.registry import resolve_model

    entry = resolve_model(args.model_id, model_type=_MODEL_TYPE[args.model_id])
    return bool(entry.default_parallel.cfg_parallel_enabled)


def _replica_tp(args: argparse.Namespace) -> int:
    """The tp degree one replica runs at: the platform's default when it has one (1 on a GPU
    platform, where a replica is ``cfg x cp x tp`` GPUs), else the registry default."""
    platform_default = _platform().default_tp_degree()
    if platform_default is not None:
        return args.tp_degree or platform_default
    return _registry_layout(args)[0]


def _replica_cfg(args: argparse.Namespace) -> bool:
    if _platform().default_tp_degree() is not None:
        return bool(getattr(args, "cfg_parallel", False))
    return _registry_layout(args)[1]


def _replica_cores(args: argparse.Namespace) -> int:
    """Devices per replica: NeuronCores on Trainium, GPUs on CUDA (``cfg x cp x tp``)."""
    cfg = 2 if _replica_cfg(args) else 1
    return _replica_tp(args) * (args.cp_degree or 1) * cfg


def _resolve_total_cores(args: argparse.Namespace) -> tuple[int | None, str]:
    """The core budget to validate against, and where the number came from.

    Returns ``(None, ...)`` when the budget is genuinely unknown -- no flag, no
    env var, and no ``neuron-ls`` to ask. An unknown budget must not be treated
    as zero or as "fits": validating against a guess would reject configurations
    that run fine on the user's actual box. Detected values are only trusted
    when they came from the driver; ``hardware``'s per-platform fallback
    constants are a shape assumption, not a measurement.
    """

    total = getattr(args, "total_cores", None)
    if total is not None:
        return total, "--total-cores"

    platform = _platform()
    if platform.capabilities.flow == "gpu":
        # GPUs, not NeuronCores: the visible-devices variable already narrows the count.
        count = platform.device_count()
        if count is not None:
            return count, f"torch.{platform.device_type}.device_count()"
        return None, "undetected"

    # The inherited allocation first, as planner/hardware._resolve_allocated_cores counts it:
    # the DP router hands out exactly these cores, so a budget read from NEURON_RT_NUM_CORES (or
    # from neuron-ls, when it is reachable) would let a too-small allocation through to the router.
    from difflet.backends.neuron.runtime import VISIBLE_CORES_ENV, parse_core_list

    visible = os.environ.get(VISIBLE_CORES_ENV, "").strip()
    try:
        visible_count = len(parse_core_list(visible))
    except ValueError:
        visible_count = 0  # malformed: the runtime path rejects it with its own message
    if visible_count:
        return visible_count, f"{VISIBLE_CORES_ENV}={visible}"

    env_value = os.environ.get("NEURON_RT_NUM_CORES", "").strip()
    if env_value:
        try:
            return int(env_value), "NEURON_RT_NUM_CORES"
        except ValueError:
            pass

    from difflet.planner.hardware import detect_hardware

    hardware = detect_hardware()
    if hardware.source.startswith("neuron-ls"):
        return hardware.allocated_cores, f"detected on {hardware.instance_type}"
    return None, "undetected"


def _validate_capacity(args: argparse.Namespace) -> None:
    """Reject a parallel config that cannot fit the available NeuronCores (GPUs on CUDA).

    ``world_size = dp * cfg * cp * tp`` is a hard requirement: every rank needs
    its own core. Before hardware detection this could only be checked when the
    user volunteered ``--total-cores`` or ``NEURON_RT_NUM_CORES``, so the usual
    outcome of an over-subscribed config was a SIGSEGV or a ``global
    communicator`` error minutes into a compile. Failing here costs nothing.
    """

    total, origin = _resolve_total_cores(args)
    if total is None:
        return
    replica = _replica_cores(args)
    needed = (getattr(args, "dp", None) or 1) * replica
    if needed <= total:
        return

    tp = _replica_tp(args)
    platform = _platform()
    if platform.capabilities.flow == "gpu":
        unit, tp_note = platform.capabilities.device_unit, ""
    else:
        from difflet.registry import resolve_model

        entry = resolve_model(args.model_id, model_type=_MODEL_TYPE[args.model_id])
        unit = "NeuronCores"
        tp_note = "" if args.tp_degree else f" (registry default for {entry.name})"
    print(
        f"Error: this parallel config needs {needed} {unit} but only "
        f"{total} are available ({origin}).\n"
        f"  dp={getattr(args, 'dp', None) or 1} x cfg={2 if _replica_cfg(args) else 1} "
        f"x cp={args.cp_degree or 1} x tp={tp}{tp_note} = {needed}\n"
        f"  Lower a degree, or pass --total-cores to plan for a larger host.",
        file=sys.stderr,
    )
    raise SystemExit(1)


def _validate_dp(args: argparse.Namespace) -> None:
    batch = getattr(args, "requests", None) is not None or (getattr(args, "dp", None) or 1) > 1
    worker = getattr(args, "requests_dir", None) is not None
    if args.command in ("generate", "run") and not worker:
        if not batch and not (args.prompt and args.output):
            print(
                "Error: --prompt and --output are required (or use --requests FILE).",
                file=sys.stderr,
            )
            raise SystemExit(1)
        if batch and args.prompt and args.requests:
            print("Error: --prompt and --requests are mutually exclusive.", file=sys.stderr)
            raise SystemExit(1)
    if (getattr(args, "dp", None) or 1) > 1 and any(
        getattr(args, name, None) is not None
        for name in ("teacache_cadence", "teacache_online_delta", "teacache_speedup")
    ):
        print(
            "Error: TeaCache flags are not supported with DP replicas (--dp > 1).",
            file=sys.stderr,
        )
        raise SystemExit(1)
    if (getattr(args, "dp", None) or 1) > 1 and not worker:
        _validate_capacity(args)


def _dispatch_dp(args: argparse.Namespace) -> None:
    """Route batch/DP generate runs through the router; exits the process."""
    if _platform().capabilities.flow == "gpu":
        # Refuse an unsupported option before any request or checkpoint I/O; the workers
        # would otherwise fail every request with it.
        _get_orchestrator(args).refuse_unsupported()
    from difflet.cli.dp import router
    from difflet.cli.dp.requests_io import RequestSpec, load_requests_jsonl

    if args.requests:
        requests = load_requests_jsonl(args.requests)
    else:
        requests = [
            RequestSpec(
                index=0,
                prompt=args.prompt,
                output=args.output,
                seed=args.seed,
                negative_prompt=getattr(args, "negative_prompt", None),
                guidance_scale=args.guidance_scale,
                steps=args.steps,
            )
        ]
    dp = args.dp or 1
    if dp > 1 and len(requests) == 1:
        print("Warning: --dp > 1 with a single request leaves replicas idle.", file=sys.stderr)
    if args.command == "run":
        orch = _get_orchestrator(args)
        orch.download()
        orch.compile()
    replica = _replica_cores(args)
    if _platform().default_tp_degree() is None and _registry_layout_is_cfg_parallel(args):
        # Hand the workers the layout the replica was sized for (hv15: TP2 x CFG2), not their
        # own defaults. Both are read before either is written: _registry_layout drops to
        # tp 1 once cfg is set. Other models' workers keep their own defaults, as before.
        args.tp_degree, args.cfg_parallel = _registry_layout(args)
    try:
        rc = router.run_router(args, requests, replica_cores=replica)
    except ValueError as exc:  # e.g. an inherited core allocation too small for every replica
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1) from None
    raise SystemExit(rc)


def _get_orchestrator(args: argparse.Namespace):
    platform = _platform()
    if getattr(args, "torch_compile", False) and not platform.capabilities.supports_torch_compile:
        raise SystemExit(
            "[difflet] --torch-compile is a GPU-backend option; "
            f"the {platform.name} backend does not take it"
        )
    if platform.capabilities.flow == "gpu":
        # The whole model runs in one process: no Neuron stages.
        from difflet.backends.gpu.cli import GpuOrchestrator
        from difflet.models.spec import gpu_spec_for_cli_model_id

        spec = gpu_spec_for_cli_model_id(args.model_id)
        if spec is None:
            raise SystemExit(
                f"[difflet] {args.model_id} is not supported on the {platform.display_name} "
                "backend yet; set DIFFLET_BACKEND=trainium for the staged Neuron path"
            )
        return GpuOrchestrator(args, spec)

    from difflet.cli.orchestrators.flux import FluxOrchestrator
    from difflet.cli.orchestrators.hunyuan_video import HunyuanVideoOrchestrator
    from difflet.cli.orchestrators.hunyuan_video_15 import HunyuanVideo15Orchestrator
    from difflet.cli.orchestrators.ltx_2 import LTX2Orchestrator
    from difflet.cli.orchestrators.minimax_h3 import MiniMaxH3Orchestrator
    from difflet.cli.orchestrators.qwen_image import QwenImageOrchestrator
    from difflet.cli.orchestrators.wan import WanOrchestrator

    mapping = {
        "black-forest-labs/FLUX.1-dev": FluxOrchestrator,
        "Lightricks/LTX-2": LTX2Orchestrator,
        "MiniMaxAI/MiniMax-H3": MiniMaxH3Orchestrator,
        "Wan-AI/Wan2.2-T2V-A14B-Diffusers": WanOrchestrator,
        "Wan-AI/Wan2.1-T2V-14B-Diffusers": WanOrchestrator,
        "hunyuanvideo-community/HunyuanVideo": HunyuanVideoOrchestrator,
        "hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_t2v": HunyuanVideo15Orchestrator,
        "Qwen/Qwen-Image": QwenImageOrchestrator,
    }
    return mapping[args.model_id](args)


def _ensure_jemalloc() -> None:
    """Re-exec once with jemalloc preloaded.

    The concurrent per-rank weight load (``torch.ops.neuron._parallel_load``,
    one thread per rank) spends most of its CPU in glibc ``calloc``/``free`` +
    page faults; the rank threads contend on the malloc arena lock / mmap_lock.
    jemalloc's per-thread arenas remove that contention — ~17% faster warm
    weight load, bit-identical output (validated trn3/FLUX).

    jemalloc ships inside ``torch_neuronx`` but its preload is disabled upstream
    (``torch_neuronx/__init__.py``: ``# _add_lib_preload("jemalloc")``).
    ``LD_PRELOAD`` must be set before the process starts, so we re-exec once.
    Opt out with ``DIFFLET_NO_JEMALLOC=1``.
    """
    if os.environ.get("DIFFLET_NO_JEMALLOC"):
        return
    if "libjemalloc" in os.environ.get("LD_PRELOAD", ""):
        return  # already preloaded / re-exec'd — avoid an exec loop
    import importlib.util

    spec = importlib.util.find_spec("torch_neuronx")  # locate without importing
    if spec is None or spec.origin is None:
        return
    lib = os.path.join(os.path.dirname(spec.origin), "lib", "libjemalloc.so")
    if not os.path.exists(lib):
        return
    os.environ["LD_PRELOAD"] = os.pathsep.join(
        p for p in (lib, os.environ.get("LD_PRELOAD", "")) if p
    )
    os.execv(sys.executable, [sys.executable, "-m", "difflet.cli.main", *sys.argv[1:]])


def _torchrun_backend_selected() -> bool:
    """Whether DIFFLET_BACKEND (which ``_apply_backend_flags`` exports from --backend) names a
    non-AoT torchrun-MPMD backend (neuron): the launcher's own rule
    (``runner._torchrun_mpmd_selected``), true exactly when every stage runs as torchrun ranks.
    Unset, trainium and tpu are False; auto-detection is not consulted."""
    from difflet.cli import runner

    return runner._torchrun_mpmd_selected()


def check_command_args(args: argparse.Namespace) -> None:
    """Every argument check ``main`` runs before it dispatches a command; exits like ``main``.

    It has ``main``'s side effects too: ``_apply_backend_flags`` exports DIFFLET_BACKEND and
    DIFFLET_EXEC_MODE (later checks read them back), ``--taef1-path`` sets ``args.taef1`` and
    ``--mode`` rewrites ``args.dp``/``cfg_parallel``/``cp_degree``. ``difflet bench`` calls it on a
    throwaway Namespace with ``os.environ`` restored afterwards, to refuse a bad combination before
    any compile starts.
    """
    valid_models = SERVE_VALID_MODELS if args.command == "serve" else VALID_MODELS
    if args.command == "plan" and getattr(args, "serving", False):
        valid_models = SERVE_VALID_MODELS
    if args.model_id not in valid_models:
        print(
            f"Error: Unknown model-id '{args.model_id}'. Valid model IDs:\n"
            + "\n".join(f"  {m}" for m in sorted(valid_models)),
            file=sys.stderr,
        )
        raise SystemExit(1)

    if args.command in ("compile", "generate", "run"):
        _apply_backend_flags(args)
        _refuse_cli(args)
        _validate_cfg_parallel(args)
        _validate_sp(args)
        _validate_taef1(args)
        _validate_keyframes(args)
        validate_quant(args)
        from difflet.cli.modes import resolve_mode

        mode_cfg = resolve_mode(args.model_id, getattr(args, "mode", None), args)
        if mode_cfg is not None:
            args.dp = mode_cfg.dp
            args.cfg_parallel = mode_cfg.cfg_parallel
            args.cp_degree = mode_cfg.cp_degree
            print(
                f"[difflet] parallel: dp={args.dp or 1} "
                f"cfg={2 if args.cfg_parallel else 1} cp={args.cp_degree or 1} "
                f"(mode={args.mode})",
                flush=True,
            )
            _validate_cfg_parallel(args)  # re-run with resolved flags
            _validate_sp(args)
        # After mode resolution: --mode rewrites dp/cfg/cp, so --cp-kernel and the core
        # budget have to be checked against the values that will actually be compiled.
        _apply_cp_kernel(args)
        _validate_capacity(args)

    if args.command == "compile":
        # Calibrated-adaptive TeaCache changes the artifact (probe NEFF), so
        # compile takes the TeaCache flags and checks them like generate does.
        _validate_teacache(args)
    if args.command in ("generate", "run"):
        _validate_teacache(args)
        _validate_dp(args)


def main(argv: list[str] | None = None) -> None:
    raw = sys.argv[1:] if argv is None else list(argv)
    if raw[:1] == ["bench"]:
        # Before parsing: bench has its own parser (and a ``--`` pass-through to compile and
        # generate), and none of the checks below apply to it.
        from difflet.bench.cli import main as bench_main

        raise SystemExit(bench_main(raw[1:]))
    if raw[:1] == ["serve-text"]:
        # Text models have their own engine and flags; see difflet/cli/serve_text.py.
        from difflet.cli.serve_text import main as serve_text_main

        raise SystemExit(serve_text_main(raw[1:]))

    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "clean":
        from difflet.cli.clean import run as run_clean

        run_clean(args)
        return

    if args.command == "cache":
        from difflet.cli.cache_cmd import run_cache_command

        raise SystemExit(run_cache_command(args))

    if args.command == "gateway":
        # Before check_command_args: the gateway takes no --model-id.
        from difflet.cli.gateway import run as run_gateway

        run_gateway(args)
        return

    check_command_args(args)
    if (
        args.command in ("compile", "generate", "run")
        and envs.DIFFLET_BACKEND
        and _lookup_backend(None).name == "neuron"
    ):
        # Autoload imports torch_neuronx (seconds) into every process that imports torch: this
        # driver and the torchrun agents never touch the device, and each rank imports it in
        # NeuronBackend.prepare_runtime. Set before this process first imports torch.
        os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
    from difflet.utils import bench_timing

    bench_timing.event("args", command=args.command, args=vars(args))

    if args.command in ("generate", "run"):
        if args.requests_dir is None and (args.requests is not None or (args.dp or 1) > 1):
            # Both backends: on CUDA each replica is a single-GPU (or cfg-pair torchrun)
            # worker pinned through CUDA_VISIBLE_DEVICES.
            _dispatch_dp(args)  # raises SystemExit

    # Only for the weight-loading commands, where jemalloc pays off. This list
    # is NOT the safety boundary for compilation: `run` also compiles when the
    # cache is cold, and neuronx-cc aborts under jemalloc. The compile path
    # strips the preload itself for exactly that reason -- see
    # difflet/backends/trainium/utils/compile_allocator.py. A torchrun backend (neuron)
    # gets no preload at all: run_stage hands this process's environment to torchrun and
    # its ranks, whose per-block torch.compile warm-up spawns neuronx-cc with it, and the
    # weight load jemalloc speeds up is the Trainium one.
    if argv is None and args.command in ("generate", "run") and not _torchrun_backend_selected():
        _ensure_jemalloc()

    if args.command == "plan":
        from difflet.cli.plan import run as run_plan

        run_plan(args)
    elif args.command == "serve":
        from difflet.cli.serve import run, validate_serve_args

        validate_serve_args(args)
        run(args)
    else:
        orchestrator = _get_orchestrator(args)
        getattr(orchestrator, args.command)()


if __name__ == "__main__":
    main()
