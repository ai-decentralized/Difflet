"""MiniMax-H3 serving spec on Furiosa RNGD, reusing Difflet's shared ``ModelSpec``."""

from __future__ import annotations

from dataclasses import replace

from difflet.backends.cuda.minimax_h3.spec import SPEC as _BASE_SPEC
from difflet.models.spec import ModelSpec, PromptBudget

REVISION = "42ed227ee7df40d41602854ae760620d6eb651fe"
SNAPSHOT_SUBDIR = "FL2VA"
REQUIRED_FILES = (
    "FL2VA/model_index.json",
    "FL2VA/transformer/config.json",
    "FL2VA/text_encoder/config.json",
    "FL2VA/video_vae/config.json",
    "FL2VA/audio_vae/config.json",
    "scheduler/scheduler_config.json",
    "audio_scheduler/scheduler_config.json",
)
WEIGHT_DIRS = (
    "FL2VA/transformer",
    "FL2VA/text_encoder",
    "FL2VA/video_vae",
    "FL2VA/audio_vae",
)
TEACACHE_MODES = frozenset({"adaptive", "cadence", "online"})

SPEC: ModelSpec = replace(
    _BASE_SPEC,
    default_steps=30,
    tp_degrees=(4,),
    keyframe_anchors=(),
    refused_serving_options=(
        ("shapes", "--shapes (bucketed request shapes)"),
        ("host_vae", "--host-vae (the VAEs run on RNGD)"),
        ("torch_compile", "--torch-compile (CUDA only)"),
        ("quant", "--quant (unsupported on Furiosa RNGD)"),
        ("cp_kernel", "--cp-kernel (unsupported on Furiosa RNGD)"),
        ("clip_placement", "--clip-placement (unsupported on Furiosa RNGD)"),
    ),
    prompt_budgets=(
        PromptBudget(
            tokenizer_subdir="tokenizer",
            max_tokens=2048,
            too_long="MiniMax-H3 {name} exceeds 2048 text tokens",
        ),
    ),
    application="difflet.backends.furiosa.minimax_h3.resident:Resident",
    download_patterns=("FL2VA/**", "scheduler/*", "audio_scheduler/*"),
)

__all__ = ["REQUIRED_FILES", "REVISION", "SNAPSHOT_SUBDIR", "SPEC", "TEACACHE_MODES", "WEIGHT_DIRS"]
