"""Policy shared by the GPU application, CLI and serving: which platform the flow runs on and
which requests it refuses.

Importing this module must not import torch: ``difflet serve``'s parent process refuses
unsupported profiles before any worker starts.
"""

from __future__ import annotations

from typing import Any

from difflet.models.spec import ModelSpec
from difflet.pipeline.parallel_config import DiffletParallelConfig
from difflet.platforms import current_platform, get_platform
from difflet.platforms.base import PARALLEL_MODE_FLAGS, Platform
from difflet.registry import resolve_model


def gpu_platform() -> Platform:
    """The GPU platform this flow runs on: the current one, or CUDA when the flow is exercised
    from another platform (unit tests and tooling on a host without a GPU)."""
    platform = current_platform()
    return platform if platform.capabilities.flow == "gpu" else get_platform("cuda")


def is_set(value: Any) -> bool:
    """An option carries a request: not None, not False, not an empty sequence."""
    if value is None or value is False:
        return False
    if isinstance(value, (list, tuple, str)) and not value:
        return False
    return True


def _cp_mode(parallel: Any) -> str:
    return getattr(parallel, "cp_mode", None) or "gather_kv"


def unsupported_parallel(spec: ModelSpec, parallel: Any, platform: Platform) -> list[str]:
    """The parallel modes ``parallel`` asks for that the platform does not implement, plus
    CFG-parallel, tensor-parallel and sequence-parallel modes the model does not accept, and
    context parallelism in a ``--cp-mode`` the model does not run (``ModelSpec.cp_modes``)."""
    modes = platform.unsupported_parallel_modes(parallel)
    if (
        getattr(parallel, "cfg_parallel_enabled", False)
        and not spec.accepts_cfg_parallel
        and "cfg" not in modes
    ):
        modes.append("cfg")
    if (
        int(getattr(parallel, "cp_degree", 1) or 1) > 1
        and _cp_mode(parallel) not in spec.cp_modes
        and "cp" not in modes
    ):
        modes.append("cp")
    for mode, requested, accepted in (
        ("tp", int(getattr(parallel, "tp_degree", 1) or 1) > 1, bool(spec.tp_degrees)),
        ("sp", bool(getattr(parallel, "sp_enabled", False)), spec.accepts_sequence_parallel),
    ):
        if requested and not accepted and mode not in modes:
            modes.append(mode)
    return modes


def ulysses_heads_refusal(spec: ModelSpec, parallel: DiffletParallelConfig) -> str | None:
    """Why ``--cp-mode ulysses`` cannot split the model's attention heads, or ``None``.

    Ulysses shards the heads over the cp group on top of the TP head shard, so the registry's
    ``num_attention_heads`` must be divisible by ``tp_degree * cp_degree``; checked here, before
    any download or load, rather than at the first attention call."""
    if parallel.cp_degree <= 1 or parallel.cp_mode != "ulysses":
        return None
    entry = resolve_model(spec.cli_model_ids[0], model_type=spec.model_type)
    heads = entry.require_capabilities().num_attention_heads
    ranks = parallel.tp_degree * parallel.cp_degree
    if heads % ranks == 0:
        return None
    return (
        f"--cp-mode ulysses splits {spec.display_name}'s {heads} attention heads over "
        f"tp_degree × cp_degree = {ranks} ranks, which does not divide them; choose --cp-degree "
        f"so that tp_degree × cp_degree divides {heads}, or use --cp-mode gather_kv"
    )


def tensor_parallel_refusal(
    spec: ModelSpec, parallel: DiffletParallelConfig, *, height: int, width: int
) -> str | None:
    """Why the model cannot split at this ``--tp-degree`` (with ``--sp``, at this image shape),
    or ``None``.

    A degree outside ``ModelSpec.tp_degrees`` does not divide the DiT's heads or sharded widths,
    and ``--sp`` shards the image tokens, ``(height / p) x (width / p)`` (one frame's, for a
    video) for the spec's ``sequence_token_pixels`` ``p``, across the TP group. TP next to
    ``--cp-degree > 1`` is refused, and next to ``--cfg-parallel`` unless the spec sets
    ``tp_beside_cfg_parallel``: no other pairing has been measured on GPUs. Checked here, before
    any download or load, rather than when the sharded module is built. A model that runs no TP
    is refused by ``unsupported_parallel`` instead."""
    tp = int(parallel.tp_degree)
    if tp <= 1 or not spec.tp_degrees:
        return None
    if tp not in spec.tp_degrees:
        degrees = ", ".join(str(d) for d in spec.tp_degrees)
        return (
            f"--tp-degree {tp} does not split {spec.display_name}'s layers evenly; it runs "
            f"--tp-degree {degrees}"
        )
    beside = [
        flag
        for flag, requested in (
            ("--cfg-parallel", parallel.cfg_parallel_enabled and not spec.tp_beside_cfg_parallel),
            ("--cp-degree > 1", parallel.cp_degree > 1),
        )
        if requested
    ]
    if beside:
        return (
            f"--tp-degree {tp} with {' and '.join(beside)} is not supported for "
            f"{spec.display_name} on GPUs yet; run one of them alone"
        )
    pixels = spec.sequence_token_pixels
    if parallel.sp_enabled and pixels:
        tokens = (int(height) // pixels) * (int(width) // pixels)
        if tokens % tp:
            return (
                f"--sp shards {spec.display_name}'s {tokens} image tokens at {height}x{width} "
                f"across {tp} ranks, which does not divide them; choose a height and width whose "
                f"token count divides by {tp}, or drop --sp"
            )
    return None


def parallel_mode_label(spec: ModelSpec, parallel: Any, mode: str) -> str:
    """How a refused mode from ``unsupported_parallel`` is named in messages: by its flag, and
    for a model that runs context parallelism in other ``--cp-mode``s, by the mode with the
    ones it runs."""
    if mode == "cp" and spec.cp_modes:
        return (
            f"--cp-mode {_cp_mode(parallel)} ({spec.display_name} runs --cp-mode "
            f"{' or '.join(spec.cp_modes)})"
        )
    return PARALLEL_MODE_FLAGS[mode]


def cfg_parallel_refusal(spec: ModelSpec) -> str:
    """Why ``--cfg-parallel`` is refused for a model that does not accept it: a true-CFG model
    has the pair but the split is not implemented yet; any other model has no pair at all."""
    if spec.guidance == "cfg":
        return f"--cfg-parallel is not implemented for {spec.display_name} on GPUs yet"
    return (
        f"--cfg-parallel does not apply to {spec.display_name}: it runs one transformer pass per "
        "step, with no conditional/unconditional pair to split"
    )


def guidance_scale_2_refusal(spec: ModelSpec, model_id: str) -> str | None:
    """Why ``guidance_scale_2`` is refused for ``model_id``, or ``None`` when its application
    takes it (``spec.guidance_scale_2_checkpoint_ids``): the one wording ``difflet run`` and
    ``difflet serve`` give before ``generate`` (for ``difflet run``, before any download or
    load). A trailing slash is ignored, as the serving registry ignores it."""
    if model_id.rstrip("/") in spec.guidance_scale_2_checkpoint_ids:
        return None
    return (
        f"guidance_scale_2 has no effect on {model_id}: it has one denoising stage, so every "
        "step uses guidance_scale"
    )


__all__ = [
    "cfg_parallel_refusal",
    "gpu_platform",
    "guidance_scale_2_refusal",
    "is_set",
    "parallel_mode_label",
    "tensor_parallel_refusal",
    "ulysses_heads_refusal",
    "unsupported_parallel",
]
