"""Configuration objects for `difflet serve`."""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from difflet.common.registry.base import TeaCacheMode
from difflet.pipeline.parallel_config import (
    DiffletParallelConfig,
    cp_kernel_switches,
    detected_platform,
    resolve_cp_kernel_auto,
)
from difflet.registry import ModelEntry
from difflet.serving.errors import invalid_extra_body
from difflet.serving.types import OutputModality, ServingPlacement, ServingProfile

MIN_WORKER_HEARTBEAT_INTERVAL_SECONDS = 5.0
MAX_WORKER_HEARTBEAT_INTERVAL_SECONDS = 120.0


def validate_worker_heartbeat_interval(value: float) -> float:
    interval = float(value)
    if (
        not math.isfinite(interval)
        or interval < MIN_WORKER_HEARTBEAT_INTERVAL_SECONDS
        or interval > MAX_WORKER_HEARTBEAT_INTERVAL_SECONDS
    ):
        raise ValueError(
            "worker heartbeat interval must be finite and between "
            f"{MIN_WORKER_HEARTBEAT_INTERVAL_SECONDS:g} and "
            f"{MAX_WORKER_HEARTBEAT_INTERVAL_SECONDS:g} seconds inclusive"
        )
    return interval


class DownloadPolicy(str, Enum):
    AUTO = "auto"
    NEVER = "never"


class CompilePolicy(str, Enum):
    AUTO = "auto"
    NEVER = "never"
    FORCE = "force"


@dataclass(frozen=True)
class ServeOptions:
    model_id: str
    revision: str | None = None
    host: str = "0.0.0.0"
    port: int = 8091
    api_key: str | None = field(default=None, repr=False)
    tp_degree: int | None = None
    cp_degree: int | None = None
    cp_mode: str | None = None
    cfg_parallel: bool | None = None
    sp_enabled: bool | None = None
    height: int | None = None
    width: int | None = None
    num_frames: int | None = None
    # CSV shape set ("320x512x61,320x512x33"): serve K shapes from one
    # bucketed artifact / one resident worker (HunyuanVideo video serving).
    shapes: str | None = None
    cache_dir: str | None = None
    host_vae: bool = False
    clip_placement: ServingPlacement | None = None
    # Native neuron backend: the DiT attention kernel ("cte", the default, or "const-max").
    attention: str | None = None
    # Native neuron backend: what runs the CP attention (a CP_KERNELS value).
    cp_kernel: str | None = None
    # Native neuron backend: "mxfp8" runs the DiT's target linears in MXFP8.
    quant: str | None = None
    teacache_cadence: int | None = None
    teacache_online_delta: float | None = None
    teacache_speedup: float | None = None
    teacache_calibration: str | None = None
    # CUDA backend only: torch.compile the DiT blocks in the resident worker (opt-in).
    torch_compile: bool = False
    download_policy: DownloadPolicy = DownloadPolicy.AUTO
    compile_policy: CompilePolicy = CompilePolicy.AUTO
    max_running_requests: int = 1
    max_queued_requests: int = 8
    # Resident replicas of the model, one GPU each (`--dp-degree`); 1 is one
    # resident worker. Not a DiffletParallelConfig axis: each replica is a dp=1 worker.
    replicas: int = 1
    # None uses the modality default (effective_queue_timeout): an image request waits
    # until its request timeout, a video request up to 24 hours in the shared video FIFO.
    queue_timeout: float | None = None
    request_timeout: float = 300.0
    artifact_store_timeout: float = 60.0
    worker_cancel_timeout: float = 10.0
    worker_restart_timeout: float = 900.0
    worker_heartbeat_interval: float = 30.0
    artifact_ttl_seconds: int = 3600
    validation_workers: int = 4
    validation_max_waiting: int = 32
    validation_timeout: float = 30.0
    video_retention_seconds: int = 25 * 60 * 60
    video_max_jobs: int = 4096
    video_sweep_interval_seconds: float = 5 * 60.0

    def __post_init__(self) -> None:
        validate_worker_heartbeat_interval(self.worker_heartbeat_interval)
        if self.api_key is not None and (
            not isinstance(self.api_key, str)
            or not self.api_key
            or any(character.isspace() for character in self.api_key)
        ):
            raise ValueError("API key must be non-empty and cannot contain whitespace")
        if self.queue_timeout is not None and (
            not math.isfinite(self.queue_timeout) or self.queue_timeout <= 0
        ):
            raise ValueError("queue timeout must be positive")
        if (
            isinstance(self.replicas, bool)
            or not isinstance(self.replicas, int)
            or self.replicas < 1
        ):
            raise ValueError("replicas (--dp-degree) must be a positive integer")
        if self.clip_placement not in {None, "host", "neuron"}:
            raise ValueError("clip placement must be 'host' or 'neuron'")
        if (
            isinstance(self.validation_workers, bool)
            or not isinstance(self.validation_workers, int)
            or self.validation_workers <= 0
            or isinstance(self.validation_max_waiting, bool)
            or not isinstance(self.validation_max_waiting, int)
            or self.validation_max_waiting < 0
        ):
            raise ValueError("validation worker/waiting limits are invalid")
        if not math.isfinite(self.validation_timeout) or self.validation_timeout <= 0:
            raise ValueError("validation timeout must be positive")
        if (
            isinstance(self.video_retention_seconds, bool)
            or not isinstance(self.video_retention_seconds, int)
            or self.video_retention_seconds <= 0
            or isinstance(self.video_max_jobs, bool)
            or not isinstance(self.video_max_jobs, int)
            or self.video_max_jobs <= 0
        ):
            raise ValueError("video retention and job limits must be positive")
        if (
            not math.isfinite(self.video_sweep_interval_seconds)
            or self.video_sweep_interval_seconds <= 0
        ):
            raise ValueError("video sweep interval must be positive")

    def effective_queue_timeout(self, output_modality: OutputModality) -> float:
        if self.queue_timeout is not None:
            return float(self.queue_timeout)
        if output_modality == "video":
            return 24.0 * 60.0 * 60.0
        # An image request's request_timeout counts from receipt, so it already bounds the
        # wait for the worker.
        return float(self.request_timeout)


# Serving adapters that wire the probe-free TeaCache controller
# (--teacache-cadence / --teacache-online-delta) into their denoise loop, on the
# TPU backend and on the native neuron backend (difflet.backends.neuron.serving,
# which hands the flags to the same pipelines `difflet generate` runs). Every other
# backend refuses both modes in serving (see _validate_probe_free_teacache).
_PROBE_FREE_TEACACHE_SERVING_MODELS = frozenset(
    {"flux", "qwen_image", "wan", "hunyuan_video", "hunyuan_video_15", "ltx_2"}
)
_PROBE_FREE_TEACACHE_SERVING_BACKENDS = frozenset({"tpu", "neuron"})

# --cfg-parallel splits the two classifier-free-guidance branches (uncond, cond) over two rank
# groups. Served on the native neuron backend (difflet.backends.neuron.serving) for the models
# whose resident app runs both branches on the request path: Wan 2.1, HunyuanVideo 1.5 and
# LTX-2 take the request's guidance_scale and negative prompt and, under CFG parallel, make one
# batch-2 DiT call per step (TP2 x CFG2 is the trn3 eval's best layout for Wan 2.1 and LTX-2 and
# HunyuanVideo 1.5's registry default).
_NATIVE_CFG_PARALLEL_SERVING_MODELS = frozenset({"wan", "hunyuan_video_15", "ltx_2"})
# Guidance-distilled DiTs: one forward per step, so there is no second branch to split.
_GUIDANCE_DISTILLED_MODELS = frozenset({"flux", "hunyuan_video", "minimax_h3"})

# --attention const-max: the models served natively (difflet.backends.neuron.serving) that
# have a committed const-max table (difflet/models/<model>/attn_constmax.json; the CLI's
# CONSTMAX_MODELS), and MiniMax-H3, whose own adapter (difflet.serving.models.minimax_h3) exports the
# variable the same way.
_CONSTMAX_SERVING_MODELS = frozenset(
    {"flux", "qwen_image", "wan", "hunyuan_video", "hunyuan_video_15", "ltx_2", "minimax_h3"}
)

# --quant mxfp8: the models served natively (difflet.backends.neuron.serving) that have MXFP8
# target layers (difflet.quant.targets; the CLI's QUANT_MODELS). MiniMax-H3 has none yet.
_MXFP8_SERVING_MODELS = frozenset({"flux", "qwen_image", "wan", "hunyuan_video", "ltx_2"})


# The --cp-mode values `difflet serve` accepts. Every model keeps the two modes serving has
# always accepted; a model listed here has qualified others for serving (MiniMax-H3's DiT
# runs Ulysses on the native neuron backend). The parallel config knows more modes than
# serving has qualified for a given model, so the CLI's choice list alone is not the gate.
_DEFAULT_SERVING_CP_MODES = frozenset({"gather_kv", "ring"})
_SERVING_CP_MODES: dict[str, frozenset[str]] = {
    "minimax_h3": frozenset({"gather_kv", "ulysses"}),
}


def serving_cp_modes(model_type: str) -> frozenset[str]:
    return _SERVING_CP_MODES.get(model_type, _DEFAULT_SERVING_CP_MODES)


# (model_type, output_modality) pairs whose serving adapters route a compiled
# shape SET on one resident worker. HunyuanVideo 1.5 and LTX-2 are excluded:
# their applications do not accept K>1 bucket sets.
_MULTI_SHAPE_SERVING_MODELS: frozenset[tuple[str, str]] = frozenset(
    {
        ("hunyuan_video", "video"),
        ("wan", "video"),
        ("flux", "image"),
        ("qwen_image", "image"),
    }
)


def build_serving_profile(
    *,
    model_id: str,
    model_type: str,
    entry: ModelEntry,
    output_modality: OutputModality,
    output_mime_type: str,
    default_fps: int | None,
    default_host_vae: bool,
    revision: str | None,
    cache_dir: str | None,
    tp_degree: int | None,
    cp_degree: int | None,
    cp_mode: str | None,
    cfg_parallel: bool | None,
    sp_enabled: bool | None,
    height: int | None,
    width: int | None,
    num_frames: int | None,
    shapes: str | None = None,
    host_vae: bool,
    clip_placement: ServingPlacement | None,
    teacache_cadence: int | None,
    teacache_online_delta: float | None,
    teacache_speedup: float | None,
    teacache_calibration: str | None,
    teacache_modes: frozenset[TeaCacheMode] = frozenset(),
    torch_compile: bool = False,
    attention: str | None = None,
    cp_kernel: str | None = None,
    quant: str | None = None,
) -> ServingProfile:
    """Resolve registry defaults plus `difflet serve` overrides."""

    resolved_attention = _resolve_attention(
        model_id=model_id, model_type=model_type, attention=attention
    )
    resolved_quant = _resolve_quant(
        model_id=model_id, model_type=model_type, quant=quant, teacache_speedup=teacache_speedup
    )

    if output_modality == "image" and num_frames is not None:
        raise invalid_extra_body(
            "--num-frames is reserved for future video serving; Qwen/Flux image serving "
            "requires num_frames to be omitted."
        )
    if output_modality == "image" and host_vae:
        raise invalid_extra_body("Qwen/Flux image serving does not support --host-vae.")
    if output_modality == "image" and clip_placement is not None:
        raise invalid_extra_body(
            "Qwen/Flux image serving does not support CLIP placement overrides."
        )
    if clip_placement is not None and model_type != "hunyuan_video":
        raise invalid_extra_body(
            f"{model_id} does not support --clip-placement; it is HunyuanVideo-only."
        )
    if cfg_parallel:
        _validate_cfg_parallel(model_id=model_id, model_type=model_type)
    if sp_enabled and not entry.require_capabilities().supports_sp:
        raise invalid_extra_body(f"{model_id} does not support --sp serving.")
    _validate_probe_free_teacache(
        model_type=model_type,
        teacache_cadence=teacache_cadence,
        teacache_online_delta=teacache_online_delta,
        teacache_speedup=teacache_speedup,
        teacache_modes=teacache_modes,
    )
    if (
        output_modality == "video"
        and teacache_speedup is not None
        and "adaptive" not in teacache_modes
    ):
        raise invalid_extra_body("resident video serving does not yet expose adaptive TeaCache.")
    canonical_shapes = None
    if shapes:
        if (model_type, output_modality) not in _MULTI_SHAPE_SERVING_MODELS:
            raise invalid_extra_body(
                "--shapes (multi-shape bucketed serving) is supported for "
                "HunyuanVideo/Wan video serving and Flux/Qwen-Image image serving only."
            )
        if teacache_speedup is not None:
            raise invalid_extra_body(
                "multi-shape serving does not support TeaCache: calibrations are frozen "
                "per shape; drop --shapes or --teacache-speedup."
            )
        from difflet.pipeline.bucketing import canonicalize_shapes
        from difflet.cli.orchestrators.base import parse_shapes_arg

        try:
            canonical_shapes = canonicalize_shapes(parse_shapes_arg(shapes))
        except ValueError as exc:
            raise invalid_extra_body(f"invalid --shapes: {exc}") from exc
        if output_modality == "video" and canonical_shapes[0][2] is None:
            raise invalid_extra_body(
                "invalid --shapes: video serving takes HxWxF entries (e.g. 480x832x9)."
            )
        if output_modality == "image" and canonical_shapes[0][2] is not None:
            raise invalid_extra_body(
                "invalid --shapes: image serving takes HxW entries (e.g. 1024x1024)."
            )
        # The profile's single h/w/f is pinned to the largest (priority) shape.
        height, width, num_frames = canonical_shapes[0]
    shape = entry.resolve_shape(
        height=height,
        width=width,
        num_frames=num_frames if output_modality == "video" else None,
    )
    resolved_height = shape.get("height")
    resolved_width = shape.get("width")
    if resolved_height is None or resolved_width is None:
        raise ValueError(f"model {model_type!r} must define default height and width")

    frozen_calibration = None
    if teacache_speedup is not None:
        if not math.isfinite(teacache_speedup) or teacache_speedup <= 0:
            raise invalid_extra_body("--teacache-speedup must be a finite positive number.")
        if not teacache_calibration:
            raise invalid_extra_body("--teacache-speedup requires --teacache-calibration PATH.")
        try:
            frozen_calibration = _load_serving_teacache_calibration(
                teacache_calibration,
                model=model_type,
                shape_label=f"{int(resolved_height)}x{int(resolved_width)}",
                requested_speedup=teacache_speedup,
            )
        except (OSError, TypeError, ValueError, OverflowError, KeyError) as exc:
            raise invalid_extra_body(f"invalid TeaCache calibration: {exc}") from exc

    if cp_mode is not None and cp_mode not in serving_cp_modes(model_type):
        allowed = ", ".join(sorted(serving_cp_modes(model_type)))
        raise invalid_extra_body(
            f"--cp-mode {cp_mode} is not served for {model_type}; served modes: {allowed}"
        )
    default_parallel = entry.default_parallel
    resolved_cfg_parallel = (
        default_parallel.cfg_parallel_enabled if cfg_parallel is None else cfg_parallel
    )
    resolved_sp = default_parallel.sp_enabled if sp_enabled is None else sp_enabled
    try:
        parallel = DiffletParallelConfig(
            tp_degree=tp_degree if tp_degree is not None else default_parallel.tp_degree,
            cp_degree=cp_degree if cp_degree is not None else default_parallel.cp_degree,
            cp_mode=cp_mode if cp_mode is not None else default_parallel.cp_mode,
            cfg_parallel_enabled=resolved_cfg_parallel,
            sp_enabled=resolved_sp,
            dp_degree=default_parallel.dp_degree,
        )
    except ValueError as exc:
        raise invalid_extra_body(f"invalid serving parallel profile: {exc}") from exc
    if model_type == "qwen_image" and parallel.cp_degree != 1:
        raise invalid_extra_body("Qwen-Image P0 serving requires cp_degree=1.")
    resolved_cp_kernel = _resolve_cp_kernel(
        model_type=model_type, cp_kernel=cp_kernel, parallel=parallel,
        attention=resolved_attention,
    )

    resolved_num_frames = shape.get("num_frames")
    if output_modality == "video":
        if resolved_num_frames is None or int(resolved_num_frames) <= 0:
            raise ValueError(f"video model {model_type!r} must define positive num_frames")
        if default_fps is None or default_fps <= 0:
            raise ValueError(f"video model {model_type!r} must define a positive FPS")
    else:
        resolved_num_frames = None

    resolved_clip_placement: ServingPlacement | None = None
    if model_type == "hunyuan_video":
        resolved_clip_placement = clip_placement or "host"

    return ServingProfile(
        model_id=model_id,
        model_type=model_type,
        height=int(resolved_height),
        width=int(resolved_width),
        num_frames=int(resolved_num_frames) if resolved_num_frames is not None else None,
        parallel=parallel,
        cache_dir=cache_dir,
        revision=revision,
        output_modality=output_modality,
        output_mime_type=output_mime_type,
        teacache_speedup=teacache_speedup,
        teacache_calibration=None,
        teacache_calibration_data=frozen_calibration,
        teacache_cadence=teacache_cadence,
        teacache_online_delta=teacache_online_delta,
        output_fps=default_fps if output_modality == "video" else None,
        host_vae=(default_host_vae or host_vae) if output_modality == "video" else False,
        clip_placement=resolved_clip_placement,
        shapes=canonical_shapes,
        torch_compile=bool(torch_compile),
        attention=resolved_attention,
        cp_kernel=resolved_cp_kernel,
        quant=resolved_quant,
    )


def _validate_cfg_parallel(*, model_id: str, model_type: str) -> None:
    """Accept --cfg-parallel where a served app runs both CFG branches per request: Wan 2.1,
    HunyuanVideo 1.5 and LTX-2 on the native neuron backend. Everything else is refused at option resolution,
    before a worker loads any weights, with the reason."""
    from difflet.backends.registry import current_backend

    if current_backend() == "neuron" and model_type in _NATIVE_CFG_PARALLEL_SERVING_MODELS:
        return
    if model_type in _GUIDANCE_DISTILLED_MODELS:
        raise invalid_extra_body(
            f"{model_id} is guidance-distilled: it runs one DiT forward per step, so there is "
            "no second CFG branch for --cfg-parallel to split."
        )
    if model_type == "qwen_image":
        # TODO(cfg-parallel): Qwen-Image's true CFG (true_cfg_scale with a negative prompt)
        # is not on the serving request path yet, so a served request runs one branch. Once
        # serving passes it, add "qwen_image" to _NATIVE_CFG_PARALLEL_SERVING_MODELS: a later
        # optimization, deliberately left out of the first CFG-parallel serving change.
        raise invalid_extra_body(
            f"{model_id} serving does not run true CFG yet, so --cfg-parallel has no second "
            "branch to split (planned)."
        )
    raise invalid_extra_body(
        f"{model_id} serving does not expose the true-CFG request path required by "
        "--cfg-parallel on this backend (served on the native neuron backend for: "
        f"{', '.join(sorted(_NATIVE_CFG_PARALLEL_SERVING_MODELS))})."
    )


def _resolve_attention(*, model_id: str, model_type: str, attention: str | None) -> str | None:
    """``--attention``: None for the default kernel (cte, so a default profile keeps its
    identity), "const-max" where the native neuron backend serves the model and its const-max
    table is committed. Refused everywhere else, before a worker loads any weights."""
    if attention in (None, "cte"):
        return None
    if attention != "const-max":
        raise invalid_extra_body(f"--attention must be 'cte' or 'const-max', got {attention!r}.")
    from difflet.backends.registry import current_backend

    if current_backend() != "neuron":
        raise invalid_extra_body(
            "--attention const-max runs on the native neuron backend only (DIFFLET_BACKEND=neuron)."
        )
    if model_type not in _CONSTMAX_SERVING_MODELS:
        served = ", ".join(sorted(_CONSTMAX_SERVING_MODELS))
        raise invalid_extra_body(
            f"--attention const-max needs a committed const-max table; {model_id} has none "
            f"(served for: {served})."
        )
    return "const-max"


def _resolve_cp_kernel(
    *, model_type: str, cp_kernel: str | None, parallel: DiffletParallelConfig,
    attention: str | None,
) -> str | None:
    """``--cp-kernel``: None keeps the ambient kernel switches (and the profile identity); a
    value is refused, before a worker loads any weights, where the CLI refuses it."""
    if cp_kernel is None:
        return None
    from difflet.backends.registry import current_backend

    if current_backend() != "neuron":
        raise invalid_extra_body(
            "--cp-kernel runs on the native neuron backend only (DIFFLET_BACKEND=neuron)."
        )
    if cp_kernel == "auto":
        # The profile records the resolved kernel (its identity names what runs), or None.
        cp_kernel = resolve_cp_kernel_auto(
            platform=detected_platform(), model_type=model_type, cp_mode=parallel.cp_mode,
            cp_degree=parallel.cp_degree, const_max=attention == "const-max",
        )
        if cp_kernel is None:
            return None
    try:
        cp_kernel_switches(
            cp_kernel, model_type=model_type, cp_mode=parallel.cp_mode,
            cp_degree=parallel.cp_degree, const_max=attention == "const-max",
        )
    except ValueError as exc:
        raise invalid_extra_body(str(exc)) from exc
    return cp_kernel


def _resolve_quant(
    *, model_id: str, model_type: str, quant: str | None, teacache_speedup: float | None
) -> str | None:
    """``--quant``: None (bf16) or "mxfp8" where the native neuron backend serves a model with
    MXFP8 target layers. The CLI's refusals (``difflet/cli/quant.py``) apply, at option
    resolution, before a worker loads any weights."""
    if quant is None:
        return None
    if quant != "mxfp8":
        raise invalid_extra_body(f"--quant must be 'mxfp8', got {quant!r}.")
    from difflet.backends.registry import current_backend

    if current_backend() != "neuron":
        raise invalid_extra_body(
            "--quant mxfp8 runs on the native neuron backend only (DIFFLET_BACKEND=neuron)."
        )
    if model_type not in _MXFP8_SERVING_MODELS:
        served = ", ".join(sorted(_MXFP8_SERVING_MODELS))
        raise invalid_extra_body(
            f"--quant mxfp8 needs MXFP8 target layers; {model_id} has none (served for: {served})."
        )
    if teacache_speedup is not None:
        raise invalid_extra_body(
            "--quant and adaptive TeaCache (--teacache-speedup) are mutually exclusive; use "
            "--teacache-cadence instead."
        )
    if os.environ.get("UNSAFE_FP8FNCAST"):
        raise invalid_extra_body(
            "--quant: unset UNSAFE_FP8FNCAST; it makes neuronx-cc mix the legacy fp8 type "
            "with OCP float8_e4m3fn (NCC_EOCP001)."
        )
    return "mxfp8"


def _validate_probe_free_teacache(
    *,
    model_type: str,
    teacache_cadence: int | None,
    teacache_online_delta: float | None,
    teacache_speedup: float | None,
    teacache_modes: frozenset[TeaCacheMode] = frozenset(),
) -> None:
    """Check the probe-free TeaCache flags (`--teacache-cadence` / `--teacache-online-delta`).

    Both modes are host-side controller state in the model's pipeline and need
    no probe graph or calibration file, which is what makes them available on
    the eager TPU backend as well as Trainium. Only the adapters that wire the
    controller are accepted here, so a misconfigured profile fails at option
    resolution instead of after a worker has loaded 20B of weights.

    TPU and the native neuron backend only: the native neuron resident pipelines are
    the ones `difflet generate` runs with these flags (measured on trn3). The AoT
    Trainium adapters and the GPU flow keep refusing them as they did.
    """
    from difflet.backends.registry import current_backend

    metadata_allows = (teacache_cadence is not None and "cadence" in teacache_modes) or (
        teacache_online_delta is not None and "online" in teacache_modes
    )
    if (
        (teacache_cadence is not None or teacache_online_delta is not None)
        and not metadata_allows
        and current_backend() not in _PROBE_FREE_TEACACHE_SERVING_BACKENDS
    ):
        raise invalid_extra_body(
            "resident serving does not yet implement --teacache-cadence or "
            "--teacache-online-delta on this backend (served on: "
            f"{', '.join(sorted(_PROBE_FREE_TEACACHE_SERVING_BACKENDS))}); use adaptive "
            "--teacache-speedup with a calibration file."
        )
    active = [
        name
        for name, on in (
            ("--teacache-cadence", teacache_cadence is not None),
            ("--teacache-online-delta", teacache_online_delta is not None),
            ("--teacache-speedup", teacache_speedup is not None),
        )
        if on
    ]
    if len(active) > 1:
        raise invalid_extra_body(f"{active[0]} and {active[1]} are mutually exclusive.")
    if teacache_cadence is None and teacache_online_delta is None:
        return
    if not metadata_allows and model_type not in _PROBE_FREE_TEACACHE_SERVING_MODELS:
        supported = ", ".join(sorted(_PROBE_FREE_TEACACHE_SERVING_MODELS))
        raise invalid_extra_body(
            "--teacache-cadence / --teacache-online-delta are implemented for "
            f"{supported} serving only (got model type {model_type!r}); use adaptive "
            "--teacache-speedup with a calibration file where the adapter supports it."
        )
    if teacache_cadence is not None and (
        isinstance(teacache_cadence, bool)
        or not isinstance(teacache_cadence, int)
        or teacache_cadence < 2
    ):
        # cadence=1 would skip EVERY step inside the warmup/cooldown window —
        # a resident server misconfigured that way serves garbage for hours.
        raise invalid_extra_body(
            "--teacache-cadence must be an integer >= 2 (skip every N-th DiT step)."
        )
    if teacache_online_delta is not None and (
        isinstance(teacache_online_delta, bool)
        or not math.isfinite(teacache_online_delta)
        or teacache_online_delta <= 0
    ):
        raise invalid_extra_body(
            "--teacache-online-delta must be a finite positive alpha (fraction of the "
            "first post-warmup output delta below which a step is skipped)."
        )


def _load_serving_teacache_calibration(
    path: str,
    *,
    model: str,
    shape_label: str,
    requested_speedup: float,
):
    from difflet.pipeline.teacache import CALIBRATION_SCHEMA, TeaCacheCalibration

    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("TeaCache calibration must be a JSON object")
    if raw.get("schema") != CALIBRATION_SCHEMA:
        raise ValueError(f"unsupported TeaCache calibration schema: {raw.get('schema')!r}")
    if type(raw.get("model")) is not str or raw["model"] != model:
        raise ValueError(f"TeaCache calibration model must be {model!r}")
    if type(raw.get("shape_label")) is not str or raw["shape_label"] != shape_label:
        raise ValueError(f"TeaCache calibration shape must be {shape_label!r}")

    num_steps = _strict_int(raw.get("num_steps"), "num_steps", minimum=1)
    poly_coef = raw.get("poly_coef")
    if not isinstance(poly_coef, list) or not poly_coef:
        raise ValueError("poly_coef must be a nonempty JSON array")
    for value in poly_coef:
        _strict_finite_number(value, "poly_coef entry")
    _strict_finite_number(raw.get("threshold"), "threshold", minimum=0.0)
    warmup_steps = _strict_int(raw.get("warmup_steps", 5), "warmup_steps", minimum=0)
    cooldown_steps = _strict_int(raw.get("cooldown_steps", 5), "cooldown_steps", minimum=0)
    if warmup_steps + cooldown_steps >= num_steps:
        raise ValueError("warmup_steps + cooldown_steps must be lower than num_steps")
    _strict_int(raw.get("skip_run_length", 1), "skip_run_length", minimum=1)
    if type(raw.get("accumulate", False)) is not bool:
        raise ValueError("accumulate must be a JSON boolean")
    if _strict_int(raw.get("cadence", 0), "cadence", minimum=0) != 0:
        raise ValueError("resident serving supports adaptive TeaCache only; cadence must be 0")
    if (
        _strict_finite_number(
            raw.get("online_delta_alpha", 0.0),
            "online_delta_alpha",
            minimum=0.0,
        )
        != 0.0
    ):
        raise ValueError(
            "resident serving supports adaptive TeaCache only; online_delta_alpha must be 0"
        )
    if raw.get("mod_input_source", "block0_modulated_input") != "block0_modulated_input":
        raise ValueError("unsupported TeaCache mod_input_source")

    target_speedup = raw.get("target_speedup")
    if target_speedup is not None:
        target_speedup = _strict_finite_number(
            target_speedup,
            "target_speedup",
            minimum=0.0,
            minimum_inclusive=False,
        )
        if requested_speedup > target_speedup + 1e-6:
            raise ValueError("calibration target speedup is lower than requested speedup")
    if raw.get("fit_r2") is not None:
        _strict_finite_number(raw["fit_r2"], "fit_r2")
    if raw.get("n_samples") is not None:
        _strict_int(raw["n_samples"], "n_samples", minimum=1)

    return TeaCacheCalibration.from_dict(raw)


def _strict_int(value: Any, name: str, *, minimum: int) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _strict_finite_number(
    value: Any,
    name: str,
    *,
    minimum: float | None = None,
    minimum_inclusive: bool = True,
) -> float:
    if type(value) not in (int, float):
        raise ValueError(f"{name} must be a finite JSON number")
    try:
        value = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be a finite JSON number") from exc
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite JSON number")
    if minimum is not None:
        valid = value >= minimum if minimum_inclusive else value > minimum
        if not valid:
            operator = ">=" if minimum_inclusive else ">"
            raise ValueError(f"{name} must be {operator} {minimum}")
    return value
