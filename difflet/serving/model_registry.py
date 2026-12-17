"""Serving-specific model registry overlay."""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Any, Callable

from difflet.backends.registry import current_backend
from difflet.common.registry.base import ServingModelMetadata
from difflet.registry import ModelEntry, resolve_model
from difflet.serving.options import ServeOptions, build_serving_profile
from difflet.serving.types import ServingProfile

Factory = Callable[..., Any]

_SERVING_METADATA: dict[str, ServingModelMetadata] = {}
_BUILTINS_LOADED = False


@dataclass(frozen=True)
class ResolvedServingModel:
    model_id: str
    base_entry: ModelEntry
    metadata: ServingModelMetadata
    profile: ServingProfile


def register_serving_model(metadata: ServingModelMetadata) -> ServingModelMetadata:
    _SERVING_METADATA[metadata.model_type] = metadata
    return metadata


def resolve_serving_model(options: ServeOptions) -> ResolvedServingModel:
    _ensure_builtin_serving_models_registered()
    entry = resolve_model(options.model_id)
    # The CLI path gates on the registry's backend list in DiffletPipeline;
    # serving never did, so on a TPU host an unported model resolved (or
    # downloaded) its weights and then died inside the Neuron compile path
    # with a ModuleNotFoundError. Fail here, before any weight traffic.
    # TPU only: every other backend keeps the path it had.
    if current_backend() == "tpu":
        entry.require_backend("tpu")
    from difflet.platforms import current_platform
    from difflet.serving.errors import feature_not_supported

    tp_degree = options.tp_degree
    platform = current_platform()
    on_gpu = platform.capabilities.flow == "gpu"
    normalized = options.model_id.rstrip("/")

    if on_gpu:
        # A GPU-flow model's serving metadata comes from its GPU spec.
        metadata = _gpu_serving_metadata(entry.name, options.model_id, platform)
        if normalized not in metadata.checkpoint_ids:
            allowed = ", ".join(metadata.checkpoint_ids)
            raise feature_not_supported(
                f"checkpoint {options.model_id!r} is not served on the "
                f"{platform.display_name} backend yet; served for {entry.name}: {allowed}"
            )
        if options.teacache_calibration and options.teacache_speedup is None:
            # The profile keeps no calibration without a speedup, so the file would be ignored
            # silently; the GPU CLI refuses it by name the same way.
            raise feature_not_supported(
                "--teacache-calibration without --teacache-speedup is ignored by resident "
                f"serving; on the {platform.display_name} backend TeaCache is a `difflet run` "
                "option (Qwen-Image's fixed cadence) and not served — drop the flag"
            )
    elif (platform_metadata := platform.serving_metadata(entry.name, options.model_id)) is not None:
        metadata = platform_metadata
        if normalized not in metadata.checkpoint_ids:
            allowed = ", ".join(metadata.checkpoint_ids)
            raise feature_not_supported(
                f"checkpoint {options.model_id!r} is not served on the "
                f"{platform.display_name} backend yet; served for {entry.name}: {allowed}"
            )
        if options.teacache_calibration and options.teacache_speedup is None:
            raise feature_not_supported(
                "--teacache-calibration requires --teacache-speedup for adaptive TeaCache"
            )
    else:
        try:
            metadata = _native_neuron_metadata(entry.name) or _SERVING_METADATA[entry.name]
        except KeyError as exc:
            # A model served only on GPUs (HunyuanVideo 1.5) is refused here, not with a
            # traceback.
            raise feature_not_supported(
                f"model type {entry.name!r} is not enabled for serving on the "
                f"{platform.display_name} backend"
            ) from exc
        if normalized not in metadata.checkpoint_ids:
            allowed = ", ".join(metadata.checkpoint_ids)
            raise ValueError(
                f"checkpoint {options.model_id!r} is not enabled for P0 serving; "
                f"allowed for {entry.name}: {allowed}"
            )
    _refuse_unsupported_replicas(int(options.replicas), platform)
    cfg_parallel = options.cfg_parallel
    if on_gpu and tp_degree is None:
        # The registry default (tp=4) is a Trainium topology; the GPU CLI uses
        # `args.tp_degree or 1`.
        tp_degree = platform.default_tp_degree()
    if on_gpu and cfg_parallel is None:
        # Likewise a registry CFG-parallel layout is Trainium's; `--cfg-parallel` is opt-in on
        # the GPU CLI, so it defaults off here too.
        cfg_parallel = False
    profile = build_serving_profile(
        model_id=options.model_id,
        model_type=metadata.model_type,
        entry=entry,
        output_modality=metadata.output_modality,
        output_mime_type=metadata.output_mime_type,
        default_fps=metadata.default_fps,
        default_host_vae=metadata.default_host_vae,
        revision=options.revision,
        cache_dir=options.cache_dir,
        tp_degree=tp_degree,
        cp_degree=options.cp_degree,
        cp_mode=options.cp_mode,
        cfg_parallel=cfg_parallel,
        sp_enabled=options.sp_enabled,
        height=options.height,
        width=options.width,
        num_frames=options.num_frames,
        shapes=getattr(options, "shapes", None),
        host_vae=options.host_vae,
        clip_placement=options.clip_placement,
        teacache_cadence=options.teacache_cadence,
        teacache_online_delta=options.teacache_online_delta,
        teacache_speedup=options.teacache_speedup,
        teacache_calibration=options.teacache_calibration,
        teacache_modes=metadata.teacache_modes,
        torch_compile=bool(getattr(options, "torch_compile", False)),
        attention=getattr(options, "attention", None),
        cp_kernel=getattr(options, "cp_kernel", None),
        quant=getattr(options, "quant", None),
    )
    if on_gpu and entry.name == "hunyuan_video":
        from difflet.backends.cuda.hunyuan_video.serving import resolve_clip_profile

        profile = resolve_clip_profile(options, profile)
    return ResolvedServingModel(
        model_id=options.model_id,
        base_entry=entry,
        metadata=metadata,
        profile=profile,
    )


def _native_neuron_metadata(entry_name: str) -> ServingModelMetadata | None:
    """On the native neuron backend, the models with a native resident path
    (``difflet.backends.neuron.serving``) instead of their Trainium AoT adapters, which need
    neuronx_distributed. MiniMax-H3's own metadata is already native; None for every other
    model and backend."""
    if current_backend() != "neuron":
        return None
    from difflet.backends.neuron.serving import NATIVE_SERVED_CHECKPOINTS, neuron_serving_metadata

    if entry_name not in NATIVE_SERVED_CHECKPOINTS:
        return None
    return neuron_serving_metadata(entry_name)


def _visible_gpu_count(platform) -> int:
    return int(platform.device_count() or 0)


def _refuse_unsupported_replicas(dp_degree: int, platform) -> None:
    """``--dp-degree N > 1``: one resident replica per visible device or device group on platforms
    that expose ``visible_devices_var``; refused before any snapshot resolution elsewhere."""
    if dp_degree <= 1:
        return
    from difflet.serving.errors import feature_not_supported

    if "dp" not in platform.capabilities.parallel_modes or platform.visible_devices_var is None:
        raise feature_not_supported(
            f"--dp-degree {dp_degree}: data-parallel serving replicas (one resident worker "
            f"per device or device group) exist on the GPU and Furiosa backends only; the "
            f"{platform.name} backend serves one resident worker"
        )
    try:
        count = _visible_gpu_count(platform)
    except ValueError as exc:
        raise feature_not_supported(str(exc)) from exc
    if dp_degree > count:
        raise feature_not_supported(
            f"--dp-degree {dp_degree} exceeds the {count} visible "
            f"{platform.capabilities.device_unit} ({platform.visible_devices_var})"
        )


def _gpu_serving_metadata(entry_name: str, model_id: str, platform) -> ServingModelMetadata:
    from difflet.models.spec import gpu_model_spec, gpu_model_specs

    spec = gpu_model_spec(entry_name)
    if spec is None:
        from difflet.serving.errors import feature_not_supported

        served = ", ".join(c for s in gpu_model_specs() for c in s.served_checkpoint_ids)
        raise feature_not_supported(
            f"{model_id} cannot be served on the {platform.display_name} backend: serving there "
            f"exists for {served}; set DIFFLET_BACKEND=trainium for the staged Neuron path"
        )
    from difflet.backends.gpu.serving import gpu_serving_metadata

    return gpu_serving_metadata(spec)


def model_accepts_keyframes(model_id: str) -> bool:
    """Whether a built-in model takes first/last keyframes: its ``ServingModelMetadata``
    declares ``input_keyframes``. The one flag behind both the Videos API's keyframe uploads
    and the CLI's ``--first-frame`` / ``--last-frame``."""
    _ensure_builtin_serving_models_registered()
    normalized = model_id.rstrip("/")
    return any(normalized in metadata.checkpoint_ids and metadata.input_keyframes
               for metadata in _SERVING_METADATA.values())


def serving_output_modality(model_id: str) -> str:
    """``"image"`` or ``"video"``: what the built-in model serving ``model_id`` returns, read
    from its ``ServingModelMetadata``; ``ValueError`` when no built-in model serves it."""
    _ensure_builtin_serving_models_registered()
    normalized = model_id.rstrip("/")
    for metadata in _SERVING_METADATA.values():
        if normalized in metadata.checkpoint_ids:
            return metadata.output_modality
    # A checkpoint only the native neuron backend serves (HunyuanVideo 1.5) has no registered
    # metadata; the gateway, which runs on no backend, still has to know what it returns.
    from difflet.backends.neuron.serving import NATIVE_SERVED_CHECKPOINTS, neuron_serving_metadata

    for name, checkpoint_ids in NATIVE_SERVED_CHECKPOINTS.items():
        if normalized in checkpoint_ids:
            return neuron_serving_metadata(name).output_modality
    raise ValueError(f"{model_id!r} is not a servable checkpoint")


def serving_default_steps(model_id: str) -> int | None:
    """The built-in ``ServingModelMetadata``'s default steps for ``model_id``, None when no
    built-in model serves it. (A model with a ``ModelSpec`` defaults to the spec's steps on the GPU
    and native neuron flows; this is the value for one without, such as MiniMax-H3.)"""
    _ensure_builtin_serving_models_registered()
    normalized = model_id.rstrip("/")
    return next((m.default_steps for m in _SERVING_METADATA.values()
                 if normalized in m.checkpoint_ids), None)


def _ensure_builtin_serving_models_registered() -> None:
    global _BUILTINS_LOADED
    if _BUILTINS_LOADED:
        return
    _BUILTINS_LOADED = True
    from difflet.common.registry import flux, hunyuan_video, ltx_2, minimax_h3, qwen_image, wan

    register_serving_model(flux.serving_metadata())
    register_serving_model(hunyuan_video.serving_metadata())
    register_serving_model(ltx_2.serving_metadata())
    register_serving_model(minimax_h3.serving_metadata())
    register_serving_model(qwen_image.serving_metadata())
    register_serving_model(wan.serving_metadata())


def load_factory(path: str) -> Factory:
    module_name, sep, attr = path.partition(":")
    if sep != ":":
        raise ValueError(f"invalid factory reference {path!r}")
    module = importlib.import_module(module_name)
    factory = getattr(module, attr)
    if not callable(factory):
        raise TypeError(f"factory {path!r} is not callable")
    return factory


def load_artifact_preparer_factory(metadata: ServingModelMetadata) -> Factory:
    return load_factory(metadata.artifact_preparer_factory)


def load_request_validator_factory(metadata: ServingModelMetadata) -> Factory | None:
    if metadata.request_validator_factory is None:
        return None
    return load_factory(metadata.request_validator_factory)
