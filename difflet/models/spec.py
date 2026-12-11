"""What a model declares to run on the generic GPU flow (``difflet.backends.gpu``).

Each model that runs there has ``difflet/models/<model>/spec.py`` with one ``SPEC``. The spec is
data: the CLI, ``difflet serve`` and the application read it instead of each model carrying its
own copy of the same flow. Behaviour that is genuinely the model's own lives in the
application subclass ``application`` names, under ``difflet/backends/<backend>/<model>/``.

This module and the spec modules must not import torch: the serving parent process reads specs
without loading it.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass


@dataclass(frozen=True)
class PromptBudget:
    """One text encoder's token limit, as the serving validator checks it."""

    tokenizer_subdir: str
    max_tokens: int
    #: The message for a prompt over the limit; ``{name}`` is ``prompt`` or ``negative_prompt``.
    too_long: str
    #: A chat template the pipeline wraps the prompt in, and the prefix tokens it drops.
    template: str | None = None
    drop_prefix_tokens: int = 0
    applies_to_negative_prompt: bool = False


@dataclass(frozen=True)
class ModelSpec:
    model_type: str
    #: The model's name in messages.
    display_name: str
    #: A short name for allocation ids ("qwen" gives "qwen-cuda").
    short_name: str
    #: Checkpoints ``difflet run`` routes to this model; the first is the default.
    cli_model_ids: tuple[str, ...]
    #: Checkpoints ``difflet serve`` accepts.
    served_checkpoint_ids: tuple[str, ...]
    output: str  # "image" | "video"
    default_height: int
    default_width: int
    default_num_frames: int | None
    default_steps: int
    #: "none": the model takes no guidance scale; "distilled": one pass with the scale as an
    #: input; "cfg": two passes per step.
    guidance: str
    default_guidance_scale: float | None
    max_guidance_scale: float = 20.0
    #: For a model that takes no guidance: the value its pipeline fills into the unused input,
    #: which is also the only value a served request may carry.
    serving_noop_guidance_scale: float | None = None
    #: Why a guidance scale has no effect, for the refusal messages.
    no_guidance_reason: str = ""
    default_fps: int | None = None
    #: Checkpoints whose application takes ``guidance_scale_2``, the scale of a second
    #: denoising stage (Wan 2.2's low-noise expert): ``difflet run --guidance-scale-2`` and a
    #: served ``guidance_scale_2`` reach ``generate`` for these and are refused before
    #: ``generate`` for every other checkpoint (for ``difflet run``, before any download or
    #: load).
    guidance_scale_2_checkpoint_ids: tuple[str, ...] = ()
    accepts_cfg_parallel: bool = False
    #: The context-parallel attention modes (``--cp-mode``) the model runs with ``--cp-degree >
    #: 1`` on the GPU flow; empty refuses context parallelism. A subset of the registry's
    #: ``cp_modes``, which describe the Trainium backends.
    cp_modes: tuple[str, ...] = ()
    #: The ``--tp-degree`` values above 1 the application runs on the GPU flow (one process per
    #: GPU under ``torchrun``, the DiT's linears sharded across the TP group): the degrees that
    #: divide its attention heads and every sharded width. Empty refuses tensor parallelism.
    tp_degrees: tuple[int, ...] = ()
    #: The application runs ``--sp``, Megatron sequence parallelism inside the TP group.
    accepts_sequence_parallel: bool = False
    #: The application runs ``--tp-degree`` beside ``--cfg-parallel``, one TP group per guidance
    #: branch; for any other model the pair is refused before any download or load.
    tp_beside_cfg_parallel: bool = False
    #: The side, in pixels, of the image patch one DiT token covers (VAE downscale x patch size).
    #: With ``--sp`` an image's token count must divide by the TP degree; an image model that
    #: accepts SP sets it so that the shape is refused before any download or load.
    sequence_token_pixels: int | None = None
    accepts_negative_prompt: bool = False
    #: The keyframes a request may condition on (``"first"``, ``"last"``): ``difflet run
    #: --first-frame/--last-frame`` and a served video request's ``first_frame``/``last_frame``
    #: uploads reach ``generate(first_image=..., last_image=...)`` as RGB PIL images.
    keyframe_anchors: tuple[str, ...] = ()
    #: ``generate`` returns ``video`` (``(1, 3, F, H, W)`` in [0, 1]), ``audio`` (``(1, 2,
    #: samples)`` in [-1, 1]) and ``sample_rate``, written as one MP4 with an AAC stereo track.
    output_has_audio: bool = False
    #: CLI options the model refuses: (argparse attribute, how the message names it).
    refused_cli_flags: tuple[tuple[str, str], ...] = ()
    #: CLI options forwarded to the application as keyword arguments when set.
    forwarded_cli_flags: tuple[str, ...] = ("torch_compile",)
    #: Serving profile options the model refuses: (profile attribute, how the message names it).
    refused_serving_options: tuple[tuple[str, str], ...] = ()
    #: Video request fields the model refuses: (field, why).
    refused_video_fields: tuple[tuple[str, str], ...] = ()
    #: Application keyword arguments the model refuses when they carry a value, by name or by
    #: prefix, and why.
    refused_application_kwargs: tuple[str, ...] = ()
    refused_application_kwarg_prefixes: tuple[str, ...] = ()
    refused_application_kwargs_reason: str = ""
    prompt_budgets: tuple[PromptBudget, ...] = ()
    smoke_steps: int = 4
    smoke_prompt: str = "a small red square"
    #: The application class, as ``module:attribute``; imported only where torch is loaded.
    application: str = ""
    #: The checkpoint files ``difflet run`` and ``difflet serve`` download (Hugging Face allow
    #: patterns). ``None`` keeps their defaults: the registry entry's subset for ``run``, the
    #: diffusers component folders (``DEFAULT_DIFFUSERS_PATTERNS``) for ``serve``.
    download_patterns: tuple[str, ...] | None = None


#: Models with a GPU spec, by registry entry name.
_GPU_SPEC_MODULES = {
    "qwen_image": "difflet.models.qwen_image.spec",
    "flux": "difflet.models.flux.spec",
    "wan": "difflet.models.wan.spec",
    "hunyuan_video": "difflet.models.hunyuan_video.spec",
    "ltx_2": "difflet.models.ltx_2.spec",
    "hunyuan_video_15": "difflet.models.hunyuan_video_15.spec",
    # The neuron and Trainium backends own difflet/models/minimax_h3/; CUDA's spec is its own.
    "minimax_h3": "difflet.backends.cuda.minimax_h3.spec",
}


def gpu_model_spec(model_type: str) -> ModelSpec | None:
    """The spec of ``model_type``, or ``None`` when it does not run on the generic GPU flow."""
    module = _GPU_SPEC_MODULES.get(model_type)
    return None if module is None else importlib.import_module(module).SPEC


def gpu_model_specs() -> tuple[ModelSpec, ...]:
    return tuple(gpu_model_spec(name) for name in _GPU_SPEC_MODULES)


def gpu_spec_for_cli_model_id(model_id: str) -> ModelSpec | None:
    """The spec whose ``cli_model_ids`` list ``model_id``."""
    for spec in gpu_model_specs():
        if model_id in spec.cli_model_ids:
            return spec
    return None


__all__ = [
    "ModelSpec",
    "PromptBudget",
    "gpu_model_spec",
    "gpu_model_specs",
    "gpu_spec_for_cli_model_id",
]
