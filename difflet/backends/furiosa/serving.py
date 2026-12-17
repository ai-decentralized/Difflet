"""Generic ``difflet serve`` flow for Furiosa RNGD models, driven by Difflet's ``ModelSpec``.

Importing this module must not import torch: the serving parent process resolves
preparer and validator factories directly.
"""

from __future__ import annotations

import asyncio
import importlib
import math
import time
from collections import OrderedDict
from dataclasses import replace
from pathlib import Path
from typing import Any

from difflet.backends.furiosa.minimax_h3 import spec as _minimax_h3_spec
from difflet.backends.gpu.serving import gpu_serving_metadata
from difflet.common.registry.base import ServingModelMetadata
from difflet.models.spec import ModelSpec
from difflet.serving.engines.stage_pipeline import (
    ErasedStageRunner,
    ValidatedStageRunner,
    require_exact_payload,
    stage_result,
)
from difflet.serving.errors import (
    feature_not_supported,
    invalid_extra_body,
    profile_mismatch,
    prompt_too_long,
)
from difflet.serving.models._common import StartupSmokeTarget, require_video_target
from difflet.serving.models.minimax_h3 import (
    MiniMaxH3FinalPayload,
    MiniMaxH3InitialPayload,
    request_should_stop,
    write_av_mp4,
)
from difflet.serving.options import CompilePolicy, DownloadPolicy
from difflet.serving.orchestrators.base import resolve_hf_model_source
from difflet.serving.types import (
    ArtifactSet,
    DiffletGenerateOutput,
    DiffletGenerateRequest,
    DistributedProcessEnvironment,
    FileBackedGenerateOutput,
    GenerateOutput,
    ParallelTopology,
    ResolvedRuntimeBundle,
    RuntimeEnvironment,
    RuntimePlan,
    ServingProfile,
    StageExecutionResult,
    StageInvocation,
    StagePayload,
    StageRuntimeSpec,
    VideoGenerateOptions,
    WorkerAllocationSpec,
)

_MODULE = "difflet.backends.furiosa.serving"
_STAGE_ID = "pipeline"
_MAX_SEED = 2**63 - 1
_SPECS: dict[str, Any] = {"minimax_h3": _minimax_h3_spec}


def metadata(entry_name: str, platform: Any) -> ServingModelMetadata:
    """Build ``ServingModelMetadata`` from the model's ``ModelSpec`` for Furiosa serving."""
    mod = _SPECS.get(entry_name)
    if mod is None:
        raise feature_not_supported(
            f"model type {entry_name!r} is not enabled on {platform.display_name}; "
            f"served: {', '.join(sorted(_SPECS))}"
        )
    return replace(
        gpu_serving_metadata(mod.SPEC),
        artifact_preparer_factory=f"{_MODULE}:ArtifactPreparer",
        orchestrator_factory=f"{_MODULE}:StageAdapter",
        request_validator_factory=f"{_MODULE}:RequestValidator",
        teacache_modes=mod.TEACACHE_MODES,
    )


class ArtifactPreparer:
    """Resolve the pinned snapshot and build the single-allocation Furiosa runtime plan."""

    def __init__(self, model_id: str, revision: str | None = None) -> None:
        from difflet.registry import resolve_model

        name = resolve_model(model_id).name
        if name not in _SPECS:
            raise feature_not_supported(f"model type {name!r} is not enabled on Furiosa RNGD")
        self._mod = _SPECS[name]
        self.spec: ModelSpec = self._mod.SPEC
        self.model_id = model_id
        self.model_type = self.spec.model_type
        self.revision = revision

    def prepare_runtime(
        self,
        profile: ServingProfile,
        *,
        download_policy: DownloadPolicy,
        compile_policy: CompilePolicy,
    ) -> ResolvedRuntimeBundle:
        from difflet.backends.furiosa.minimax_h3 import teacache

        spec, mod = self.spec, self._mod
        tp, parallel = spec.tp_degrees[0], profile.parallel
        if profile.model_type != spec.model_type or profile.model_id.rstrip(
            "/"
        ) != self.model_id.rstrip("/"):
            raise invalid_extra_body("serving profile does not match the adapter")
        if profile.revision != self.revision:
            raise invalid_extra_body("preparer revision must match the serving profile")
        if self.revision not in (None, mod.REVISION):
            raise feature_not_supported(f"Furiosa {spec.display_name} requires {mod.REVISION}")
        if (profile.height, profile.width, profile.num_frames) != (
            spec.default_height,
            spec.default_width,
            spec.default_num_frames,
        ):
            raise feature_not_supported(
                f"Furiosa {spec.display_name} requires "
                f"{spec.default_width}x{spec.default_height}, {spec.default_num_frames}f"
            )
        if (
            profile.cache_dir is not None
            or str(getattr(compile_policy, "value", compile_policy)) == "force"
        ):
            raise feature_not_supported("Furiosa serving does not use Difflet's compile cache")
        if int(parallel.tp_degree) != tp or int(parallel.cp_degree) != 1:
            raise feature_not_supported(f"Furiosa {spec.display_name} requires TP{tp}")
        if (
            parallel.cfg_parallel_enabled
            or parallel.sp_enabled
            or int(parallel.dp_degree) != 1
            or profile.attention not in (None, "cte")
        ):
            raise feature_not_supported(f"Furiosa {spec.display_name} unsupported parallel/attn")
        for attr, label in spec.refused_serving_options:
            if getattr(profile, attr, None):
                raise feature_not_supported(label)
        try:
            teacache.parse(profile)
        except ValueError as exc:
            raise invalid_extra_body(str(exc)) from exc

        source = resolve_hf_model_source(
            self.model_id,
            revision=mod.REVISION,
            download_policy=download_policy,
            allow_patterns=spec.download_patterns,
        )
        root = Path(source.pinned_model_path)
        missing = [
            *(str(root / rel) for rel in mod.REQUIRED_FILES if not (root / rel).is_file()),
            *(
                f"{root / rel} (safetensors)"
                for rel in mod.WEIGHT_DIRS
                if not any((root / rel).rglob("*.safetensors"))
                and not any((root / rel).rglob("*.safetensors.index.json"))
            ),
        ]
        if missing:
            raise FileNotFoundError("pinned snapshot is incomplete: " + ", ".join(missing))
        source = replace(
            source,
            pinned_model_path=str(root / mod.SNAPSHOT_SUBDIR if mod.SNAPSHOT_SUBDIR else root),
        )
        pipeline_def = gpu_serving_metadata(spec).pipeline_definition
        if pipeline_def is None:
            raise RuntimeError("missing pipeline_definition")
        proc = DistributedProcessEnvironment(1, 1, 0, 0)
        alloc = WorkerAllocationSpec(f"{spec.short_name}-rngd", 1, 1, 1)
        plan = RuntimePlan(
            mode="resident",
            profile_identity=f"{spec.short_name}-rngd-tp{tp}",
            environment=RuntimeEnvironment((0,), None, None, None, proc, proc),
            allocations=(alloc,),
            stages=(
                StageRuntimeSpec(
                    _STAGE_ID, alloc.allocation_id, ParallelTopology(tp, 1, tp), None, "furiosa"
                ),
            ),
        )
        plan.validate_against(pipeline_def)
        return ResolvedRuntimeBundle(profile, source, pipeline_def, plan, (), ArtifactSet(()))


class RequestValidator:
    """Request contract driven by the model's ``ModelSpec``."""

    def __init__(self, runtime: ResolvedRuntimeBundle) -> None:
        self.spec: ModelSpec = _SPECS[runtime.profile.model_type].SPEC
        self.runtime = runtime
        self.model_id = runtime.profile.model_id
        self.model_type = self.spec.model_type
        self._tokenizers: dict[str, Any] = {}

    def preload(self) -> None:
        for budget in self.spec.prompt_budgets:
            self._tokenizer(budget.tokenizer_subdir)

    def validate(self, request: DiffletGenerateRequest) -> None:
        profile, spec, video = self.runtime.profile, self.spec, request.video
        if request.model.rstrip("/") != profile.model_id.rstrip("/"):
            raise profile_mismatch("request model does not match the loaded serving profile")
        if (request.height, request.width) != (profile.height, profile.width):
            raise profile_mismatch("request shape does not match the loaded profile")
        if request.output_format != "mp4":
            raise invalid_extra_body(f"{spec.display_name} serving writes MP4 only")
        if (
            type(request.num_inference_steps) is not int
            or not 2 <= request.num_inference_steps <= 200
        ):
            raise invalid_extra_body("num_inference_steps must be an integer between 2 and 200")
        if type(request.guidance_scale) not in (int, float) or not math.isfinite(
            float(request.guidance_scale)
        ):
            raise invalid_extra_body("guidance_scale must be a finite number")
        if type(request.seed) is not int or not 0 <= request.seed <= _MAX_SEED:
            raise invalid_extra_body(f"seed must be an integer between 0 and {_MAX_SEED}")
        if video is None:
            raise invalid_extra_body("serving requires video request options")
        if video.num_frames != profile.num_frames or video.fps != profile.output_fps:
            raise profile_mismatch("request num_frames or fps does not match the loaded profile")
        for field, why in spec.refused_video_fields:
            if getattr(video, field, None) is not None:
                raise invalid_extra_body(f"{field} is not supported: {why}")
        if any(
            kf.anchor not in spec.keyframe_anchors for kf in (getattr(video, "keyframes", ()) or ())
        ):
            raise invalid_extra_body(f"{spec.display_name} serves text-to-video only")
        for budget in spec.prompt_budgets:
            tokens = self._tokenizer(budget.tokenizer_subdir)(
                request.prompt, add_special_tokens=False
            )["input_ids"]
            if not tokens:
                raise invalid_extra_body("prompt must produce at least one token")
            if len(tokens) > budget.max_tokens:
                raise prompt_too_long(budget.too_long.format(name="prompt"))

    def _tokenizer(self, subdir: str) -> Any:
        if subdir not in self._tokenizers:
            from transformers import AutoTokenizer

            self._tokenizers[subdir] = AutoTokenizer.from_pretrained(
                str(Path(self.runtime.source.pinned_model_path) / subdir)
            )
        return self._tokenizers[subdir]


class StageAdapter:
    """Bridge a Furiosa resident model into Difflet's generic resident stage engine."""

    def __init__(self, model_id: str) -> None:
        from difflet.registry import resolve_model

        self.spec: ModelSpec = _SPECS[resolve_model(model_id).name].SPEC
        self.model_id = model_id
        self.model_type = self.spec.model_type
        self.active_profile: ServingProfile | None = None
        self._smoke: StartupSmokeTarget | None = None

    async def create_loaded_runners(
        self, runtime: ResolvedRuntimeBundle
    ) -> OrderedDict[str, ErasedStageRunner]:
        from difflet.backends.furiosa.minimax_h3 import teacache

        profile = runtime.profile
        self.active_profile = profile
        mod_name, _, attr = self.spec.application.partition(":")
        resident_cls = getattr(importlib.import_module(mod_name), attr)
        resident = resident_cls(
            model_dir=runtime.source.pinned_model_path,
            resolved_source_id=runtime.source.resolved_source_id,
            height=profile.height,
            width=profile.width,
            num_frames=int(profile.num_frames or self.spec.default_num_frames or 1),
            max_text_tokens=self.spec.prompt_budgets[0].max_tokens,
            replica_index=int(runtime.runtime_plan.environment.available_core_ids[0]),
            log=lambda msg: print(f"[difflet serve] {self.spec.model_type}: {msg}", flush=True),
            cache=teacache.parse(profile),
        )
        resident.load()
        runner = ValidatedStageRunner(
            _PipelineRunner(resident, profile),
            MiniMaxH3InitialPayload,
            MiniMaxH3FinalPayload,
        )
        return OrderedDict(((_STAGE_ID, runner),))

    def initial_payload(self, request: DiffletGenerateRequest) -> MiniMaxH3InitialPayload:
        del request
        return MiniMaxH3InitialPayload()

    def finalize(self, payload: StagePayload) -> FileBackedGenerateOutput:
        return require_exact_payload(payload, MiniMaxH3FinalPayload, boundary="final").output

    def smoke_request(self) -> DiffletGenerateRequest:
        profile = self.active_profile
        if profile is None or profile.num_frames is None or profile.output_fps is None:
            raise RuntimeError("serving profile is not loaded")
        self._cleanup_smoke()
        self._smoke = StartupSmokeTarget()
        return DiffletGenerateRequest(
            "startup-smoke",
            profile.model_id,
            "a small red ball rolls slowly across a wooden table",
            profile.height,
            profile.width,
            2,
            1.0,
            0,
            "mp4",
            video=VideoGenerateOptions(
                num_frames=int(profile.num_frames),
                fps=int(profile.output_fps),
                output_target=self._smoke.file_target(),
                keyframes=(),
            ),
        )

    def validate_smoke_output(self, output: GenerateOutput | DiffletGenerateOutput) -> None:
        from difflet.serving.video_media import validate_mp4

        profile, smoke = self.active_profile, self._smoke
        try:
            if profile is None or smoke is None:
                raise RuntimeError("smoke target is not active")
            if not isinstance(output, FileBackedGenerateOutput) or output.path != str(smoke.path):
                raise RuntimeError("smoke did not write its temporary target")
            validate_mp4(
                smoke.path,
                expected_width=profile.width,
                expected_height=profile.height,
                expected_num_frames=profile.num_frames,
                expected_fps=profile.output_fps,
                require_silent=False,
            )
        finally:
            self._cleanup_smoke()

    def reset_request_state(self, outcome: str) -> None:
        if outcome == "error":
            self._cleanup_smoke()

    async def shutdown(self) -> None:
        self._cleanup_smoke()
        self.active_profile = None

    def _cleanup_smoke(self) -> None:
        smoke, self._smoke = self._smoke, None
        if smoke is not None:
            smoke.cleanup()


class _PipelineRunner:
    def __init__(self, resident: Any, profile: ServingProfile) -> None:
        self.resident = resident
        self.profile = profile

    async def execute(
        self, invocation: StageInvocation[MiniMaxH3InitialPayload]
    ) -> StageExecutionResult[MiniMaxH3FinalPayload]:
        started = time.monotonic()
        req, ctx = invocation.request, invocation.context
        ctx.cancellation.throw_if_cancelled()
        target = require_video_target(req)
        if req.video is None or self.profile.output_fps is None:
            raise RuntimeError("serving request missing video options or profile FPS")

        def on_step() -> None:
            if request_should_stop(ctx):
                raise asyncio.CancelledError("request cancelled or deadline exceeded")

        res = self.resident.generate(
            req.prompt,
            steps=req.num_inference_steps,
            seed=req.seed,
            on_step=on_step,
        )
        ctx.cancellation.throw_if_cancelled()
        media = write_av_mp4(
            res.video, res.audio, res.sample_rate, target.staging_path, fps=int(req.video.fps)
        )
        expected = (
            self.profile.width,
            self.profile.height,
            self.profile.num_frames,
            float(self.profile.output_fps),
        )
        actual = (media.width, media.height, media.num_frames, float(media.fps))
        if actual != expected:
            raise RuntimeError(f"media mismatch: expected {expected!r}, got {actual!r}")
        return stage_result(
            MiniMaxH3FinalPayload(
                FileBackedGenerateOutput(
                    target.staging_path,
                    target.mime_type,
                    target.output_format,
                    media.size_bytes,
                    media.width,
                    media.height,
                    media.num_frames,
                    media.fps,
                    media.duration_s,
                )
            ),
            started_monotonic=started,
        )

    async def shutdown(self) -> None:
        if self.resident is not None:
            self.resident.shutdown()
        self.resident = None


__all__ = ["ArtifactPreparer", "RequestValidator", "StageAdapter", "metadata"]
