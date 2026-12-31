"""Parallelism configuration for Difflet pipelines."""

from __future__ import annotations

from dataclasses import InitVar, asdict, dataclass

from difflet.pipeline.parallel_mesh import MeshSpec

#: Backends whose ranks form an orthogonal {dp, cfg, cp, tp} mesh with a process group per axis,
#: so CFG branches and CP shards are separate axes and compose. Elsewhere (AoT's NxD groups)
#: both draw on the same data-parallel group and stay mutually exclusive.
_CFG_CP_COMPOSABLE_BACKENDS = frozenset({"neuron"})


def cfg_cp_composable(backend: str | None = None) -> bool:
    """True when ``backend`` (default: the active one) composes CP with CFG parallelism."""
    from difflet.backends.registry import resolve_backend_name

    try:
        return resolve_backend_name(backend) in _CFG_CP_COMPOSABLE_BACKENDS
    except Exception:  # unknown or undetectable backend: keep the conservative rule
        return False

# The CP attention strategies, in the order the CLI offers them. Single source of
# truth: the argparse ``choices`` in difflet.cli.main and difflet.cli.stage import
# this rather than re-declaring the list.
CP_MODES: tuple[str, ...] = ("gather_kv", "ring", "ulysses")

# ``--cp-kernel``: what runs the CP attention of a mode on the neuron backend. Single source of
# truth for the CLI and serve parsers, like CP_MODES.
CP_KERNELS: tuple[str, ...] = ("graph", "loop", "running-max", "const-max", "const-max-nosplit", "auto")
# The switches the neuron attention module reads once, at its import. Repeated here as strings
# because the CLI must not import a backend module; test_neuron_gather_kv_kernel.py pins them
# to the module's names.
CP_KERNEL_ENVS: tuple[str, ...] = (
    "DIFFLET_NEURON_GATHER_KV_KERNEL",
    "DIFFLET_NEURON_RING_KERNEL",
    "DIFFLET_NEURON_RING_CONSTMAX",
    "DIFFLET_NEURON_JOINT_RING_KERNEL",
    "DIFFLET_NEURON_JOINT_RING_TEXT_SPLIT",
)
_JOINT_RING_MODELS = frozenset({"qwen_image", "hunyuan_video", "hunyuan_video_15"})
# (cp_mode, kernel) -> (the switches written "0", the model types whose attention calls the
# kernel; None: any model the mode runs on). Ulysses has no row: it has no CP kernel.
_CP_KERNEL_TABLE: dict[tuple[str, str], tuple[tuple[str, ...], frozenset[str] | None]] = {
    ("gather_kv", "graph"): (("DIFFLET_NEURON_GATHER_KV_KERNEL",), None),
    ("gather_kv", "const-max"): ((), _JOINT_RING_MODELS | {"wan"}),
    ("ring", "loop"): (("DIFFLET_NEURON_RING_KERNEL",), None),
    ("ring", "running-max"): (("DIFFLET_NEURON_RING_CONSTMAX",), frozenset({"wan", "flux"})),
    ("ring", "const-max"): ((), _JOINT_RING_MODELS | {"wan", "flux"}),
    ("ring", "const-max-nosplit"): (("DIFFLET_NEURON_JOINT_RING_TEXT_SPLIT",), _JOINT_RING_MODELS),
}


# ``--cp-kernel auto``: the measured choice per (platform, cp_mode, model type), DiT step of the
# kernel against the graph path under --attention const-max at the same layout.
#   trn2 (2026-12-28, NKI 0.8, two runs each): Wan 2.2 TP4xCP4 -0.9%, HunyuanVideo 1.5 TP4xCP2
#   -0.4%, Qwen-Image TP4xCP4 -2.0%, HunyuanVideo TP4xCP4 +1.4% (the kernel slower).
#   trn3 (CP-attention report, NKI 0.7): -2.7% to -6.1% for all four.
# A combination without an entry keeps the mode's default (as without --cp-kernel).
_CP_KERNEL_AUTO: dict[tuple[str, str, str], str] = {
    ("trn2", "gather_kv", "wan"): "const-max",
    ("trn2", "gather_kv", "hunyuan_video_15"): "const-max",
    ("trn2", "gather_kv", "qwen_image"): "const-max",
    ("trn2", "gather_kv", "hunyuan_video"): "graph",
    ("trn3", "gather_kv", "wan"): "const-max",
    ("trn3", "gather_kv", "hunyuan_video_15"): "const-max",
    ("trn3", "gather_kv", "qwen_image"): "const-max",
    ("trn3", "gather_kv", "hunyuan_video"): "const-max",
}


def resolve_cp_kernel_auto(
    *, platform: str | None, model_type: str | None, cp_mode: str, cp_degree: int,
    const_max: bool,
) -> str | None:
    """The kernel ``--cp-kernel auto`` stands for, or None: no CP (CP 1), no measured entry for
    the platform, mode and model, or a const-max choice without ``--attention const-max`` (the
    gather-KV kernel needs it). None keeps the mode's default switches, as without the flag."""
    if cp_degree <= 1 or platform is None or model_type is None:
        return None
    kernel = _CP_KERNEL_AUTO.get((platform, cp_mode, model_type))
    if kernel == "const-max" and cp_mode == "gather_kv" and not const_max:
        return None
    return kernel


def detected_platform() -> str | None:
    """``trn2``, ``trn3`` ...: the host's Neuron platform (``neuron-ls``; the planner's probe), or
    None when it cannot be told (no Neuron tools and no torch_neuronx)."""
    try:
        from difflet.planner.hardware import detect_hardware

        profile = detect_hardware()
    except Exception:
        return None
    if profile.source.startswith("fallback") and profile.instance_type.endswith(".unknown"):
        # The fallback names a platform only when torch_neuronx reported one.
        from difflet.planner.hardware import _platform_target_via_torch

        return _platform_target_via_torch()
    return profile.platform_target or None


def cp_kernel_switches(
    kernel: str, *, model_type: str | None, cp_mode: str, cp_degree: int, const_max: bool
) -> dict[str, str]:
    """The value of every ``CP_KERNEL_ENVS`` switch for ``--cp-kernel kernel``: all five, so an
    ambient one cannot change what the flag names. ``ValueError`` with the user-facing message
    when the value does not apply to the CP degree, the mode, the model or ``--attention``."""
    if cp_degree <= 1:
        raise ValueError(
            f"--cp-kernel {kernel} needs context parallelism (--cp-degree > 1): at CP 1 no "
            "context-parallel attention runs."
        )
    if (cp_mode, kernel) not in _CP_KERNEL_TABLE:
        allowed = [name for mode, name in _CP_KERNEL_TABLE if mode == cp_mode]
        if not allowed:
            raise ValueError(
                f"--cp-kernel {kernel} does not apply to --cp-mode ulysses: Ulysses attention "
                "has no CP kernel (each rank runs an ordinary attention kernel on its head shard)."
            )
        raise ValueError(
            f"--cp-kernel {kernel} does not apply to --cp-mode {cp_mode}; with --cp-mode "
            f"{cp_mode} choose one of: {', '.join(allowed)}."
        )
    zeroed, models = _CP_KERNEL_TABLE[(cp_mode, kernel)]
    if models is not None and model_type not in models:
        raise ValueError(
            f"--cp-kernel {kernel} with --cp-mode {cp_mode} is not available for {model_type}; "
            f"models with it: {', '.join(sorted(models))}."
        )
    if (cp_mode, kernel) == ("gather_kv", "const-max") and not const_max:
        raise ValueError(
            "--cp-kernel const-max with --cp-mode gather_kv is the gather-KV const-max kernel: "
            "it needs --attention const-max (--cp-kernel graph is the path that runs with cte "
            "or mx_attention)."
        )
    return {name: "0" if name in zeroed else "1" for name in CP_KERNEL_ENVS}


@dataclass(frozen=True)
class DiffletParallelConfig:
    """Tensor, context, CFG, and data parallel settings.

    Context parallelism is configured via ``cp_degree`` (1 = disabled) and
    ``cp_mode`` selects the CP attention strategy (``CP_MODES``):

    - ``"gather_kv"`` (default) — every rank all-gathers the full K,V, then attends
      its query shard against the whole sequence.
    - ``"ring"`` — K,V shards rotate around the cp ring; per-hop partials merge by
      online softmax.
    - ``"ulysses"`` — an all-to-all trades the sequence shard for a head shard, so
      one *ordinary dense* attention sees the full sequence, then a second all-to-all
      restores the layout. Exact (same math as gather-KV) and needs no special
      attention kernel, but shards heads on top of the TP head shard and so requires
      ``num_attention_heads`` divisible by ``tp_degree * cp_degree``.

    Every mode other than ``gather_kv`` requires ``cp_degree > 1``.

    Context parallelism and CFG parallelism compose on mesh backends (``cfg_cp_composable``):
    the CFG branches and the CP shards are separate mesh axes, ``world = tp x cp x cfg``. On
    other backends both consume the same data-parallel lanes and are mutually exclusive.
    ``backend`` (init-only, not stored) names the backend that rule is checked for; it defaults
    to the active one. A registry default for a model that runs on one mesh backend names it,
    because the registry loads on every host (MAGI-2: cfg 2 x cp 16, neuron only).

    ``sp_enabled`` turns on **Megatron-style sequence parallelism**: the
    otherwise-replicated norm / modulation / residual regions are sharded along
    the sequence axis across the *existing tensor-parallel group*, with the
    row-parallel all-reduce replaced by reduce-scatter and an all-gather added
    before each column-parallel projection. SP reuses the TP group and adds no
    new parallel axis, so ``world_size`` is unchanged. Because SP shards the
    sequence over the TP group while CP shards it over the data-parallel group,
    the two are mutually exclusive in this increment (``sp_enabled`` requires
    ``cp_degree == 1``).
    """

    tp_degree: int = 1
    cp_degree: int = 1
    cfg_parallel_enabled: bool = False
    cp_mode: str = "gather_kv"
    sp_enabled: bool = False
    dp_degree: int = 1
    backend: InitVar[str | None] = None

    def __post_init__(self, backend: str | None) -> None:
        if self.tp_degree < 1:
            raise ValueError("tp_degree must be >= 1")
        if self.cp_degree < 1:
            raise ValueError("cp_degree must be >= 1")
        if self.dp_degree < 1:
            raise ValueError("dp_degree must be >= 1")
        if self.cp_degree > 1 and self.cfg_parallel_enabled and not cfg_cp_composable(backend):
            raise ValueError("cp_degree > 1 and cfg_parallel_enabled are mutually exclusive "
                             "on this backend (they compose on the neuron mesh)")
        if self.cp_mode not in CP_MODES:
            raise ValueError(
                f"cp_mode must be one of {set(CP_MODES)}, got {self.cp_mode!r}"
            )
        if self.cp_mode != "gather_kv" and self.cp_degree <= 1:
            raise ValueError(f"cp_mode={self.cp_mode!r} requires cp_degree > 1")
        if self.sp_enabled and self.cp_degree > 1:
            raise ValueError("sp_enabled and cp_degree > 1 are mutually exclusive")

    @property
    def mesh_spec(self) -> MeshSpec:
        """The orthogonal {dp, cfg, cp, tp} device-mesh spec for this config."""
        return MeshSpec(
            dp=self.dp_degree,
            cfg=2 if self.cfg_parallel_enabled else 1,
            cp=self.cp_degree,
            tp=self.tp_degree,
        )

    @property
    def world_size(self) -> int:
        # Megatron-style SP reuses the tensor-parallel group; it does not add a
        # new world-size axis, so it never appears in this product.
        return self.mesh_spec.world_size

    def to_cache_dict(self) -> dict[str, object]:
        # Additive-only: omit cp_mode at its default, sp_enabled when off, and
        # dp_degree at 1 so a default config keeps a compile-cache key
        # byte-identical to every pre-cp_mode / pre-sp / pre-dp model cache.
        d = asdict(self)
        if self.cp_mode == "gather_kv":
            d.pop("cp_mode")
        if not self.sp_enabled:
            d.pop("sp_enabled")
        if self.dp_degree == 1:
            d.pop("dp_degree")
        return d


@dataclass(frozen=True)
class CandidateConfig:
    """Candidate (``N``) axis for the candidate-aware latent runtime.

    ``N`` is a *batch-like* axis, **not** a parallel axis: it never
    changes ``DiffletParallelConfig.world_size`` and introduces no new
    collectives (cclog 43 §3.1). It is carried alongside
    ``DiffletParallelConfig`` rather than merged into it so the
    parallel/communicator contract every model depends on is untouched.

    - ``max_candidates`` — the candidate batch the AOT artifact is
      traced for. Part of the compile-cache key (different ``max`` =
      different artifact).
    - ``active_candidates`` — runtime count, ``1 <= active <= max``.
      Smaller ``N`` is padding/masking *within* the ``max`` artifact,
      not a recompile, so it is **not** part of the cache key. Defaults
      to ``max_candidates``.

    The default ``max_candidates=1`` is exactly the pre-candidate
    behavior; a ``None`` / default config must leave the compile-cache
    key byte-identical to legacy (back-compat, enforced in
    ``compile_cache``).
    """

    max_candidates: int = 1
    active_candidates: int | None = None

    def __post_init__(self) -> None:
        if self.max_candidates < 1:
            raise ValueError("max_candidates must be >= 1")
        if self.active_candidates is None:
            object.__setattr__(self, "active_candidates", self.max_candidates)
        if not (1 <= self.active_candidates <= self.max_candidates):
            raise ValueError(
                "active_candidates must satisfy 1 <= active <= "
                f"max_candidates ({self.max_candidates}), got "
                f"{self.active_candidates}"
            )

    @property
    def is_trivial(self) -> bool:
        """True when this config is the legacy no-candidate-axis case."""

        return self.max_candidates == 1

    def world_size(self, parallel: DiffletParallelConfig) -> int:
        """The candidate axis never changes ``world_size`` (cclog 43 §3.1)."""

        return parallel.world_size

    def to_cache_dict(self) -> dict[str, object]:
        """Only ``max_candidates`` drives artifact identity.

        ``active_candidates`` is a runtime occupancy knob within the
        traced ``max`` artifact and is deliberately excluded.
        """

        return {"max_candidates": self.max_candidates}
