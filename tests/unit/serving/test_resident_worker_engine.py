from __future__ import annotations

import asyncio
import logging
import os
import threading
from dataclasses import replace
from pathlib import Path

import pytest

from difflet.pipeline.parallel_config import DiffletParallelConfig
from difflet.serving.errors import DiffletServingError
from difflet.serving.engines.resident_worker import (
    ResidentWorkerConfig,
    ResidentWorkerServingEngine,
    _apply_worker_runtime_environment,
    _error_from_reply,
    _reply_from_error,
)
from difflet.serving.options import ServeOptions
from difflet.serving.types import (
    ArtifactBinding,
    ArtifactSet,
    CompileArtifactIdentity,
    DiffletCompileSpec,
    DiffletGenerateRequest,
    DistributedProcessEnvironment,
    ParallelTopology,
    PipelineDefinition,
    ResolvedModelSource,
    ResolvedRuntimeBundle,
    RuntimeEnvironment,
    RuntimePlan,
    ServingProfile,
    StageDefinition,
    StageRuntimeSpec,
    WorkerAllocationSpec,
)

_WORKER_ENVIRONMENT_NAMES = (
    "NEURON_RT_VISIBLE_CORES",
    "NEURON_RT_NUM_CORES",
    "NEURON_RT_VIRTUAL_CORE_SIZE",
    "NEURON_LOGICAL_NC_CONFIG",
    "WORLD_SIZE",
    "LOCAL_WORLD_SIZE",
    "RANK",
    "LOCAL_RANK",
)


@pytest.fixture
def preserve_worker_environment():
    original = {name: os.environ.get(name) for name in _WORKER_ENVIRONMENT_NAMES}
    yield
    for name, value in original.items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value


def _profile() -> ServingProfile:
    return ServingProfile(
        model_id="fake/model",
        model_type="fake",
        height=64,
        width=64,
        num_frames=None,
        parallel=DiffletParallelConfig(tp_degree=1),
    )


def _runtime() -> ResolvedRuntimeBundle:
    profile = _profile()
    pipeline = PipelineDefinition(
        model_type="fake",
        stages=(
            StageDefinition(
                stage_id="pipeline",
                kind="opaque_pipeline",
                role="pipeline",
                final_output=True,
            ),
        ),
    )
    distributed = DistributedProcessEnvironment(1, 1, 0, 0)
    environment = RuntimeEnvironment((0,), None, None, None, distributed, distributed)
    allocation = WorkerAllocationSpec("fake-worker", 1, 1, 1)
    topology = ParallelTopology(1, 1, 1)
    identity = CompileArtifactIdentity.from_cache_inputs({"model": "fake"})
    spec = DiffletCompileSpec("pipeline", "pipeline", identity)
    path = Path("/tmp/difflet-fake-artifact")
    binding = ArtifactBinding(
        "pipeline",
        path,
        path / "difflet_generation_manifest.json",
        identity,
        "g0000000000000001",
        "0" * 64,
    )
    return ResolvedRuntimeBundle(
        profile=profile,
        source=ResolvedModelSource("hf_snapshot", "fake/model", None, "/tmp/fake-model", "a" * 40),
        pipeline_definition=pipeline,
        runtime_plan=RuntimePlan(
            "resident",
            identity.digest,
            environment,
            (allocation,),
            (StageRuntimeSpec("pipeline", allocation.allocation_id, topology, "pipeline"),),
        ),
        compile_specs=(spec,),
        artifacts=ArtifactSet((binding,)),
    )


def _request(request_id: str, prompt: str) -> DiffletGenerateRequest:
    return DiffletGenerateRequest(
        request_id=request_id,
        model="fake/model",
        prompt=prompt,
        height=64,
        width=64,
        num_inference_steps=1,
        guidance_scale=1.0,
        seed=0,
    )


def test_resident_worker_engine_generates_with_child_process():
    async def _run():
        engine = ResidentWorkerServingEngine(
            runtime=_runtime(),
            orchestrator_factory="tests.unit.serving.fake_worker:FakeServingOrchestrator",
            config=ResidentWorkerConfig(request_timeout=5, worker_restart_timeout=5),
        )
        await engine.start()
        try:
            out = await engine.generate(_request("req-1", "hello"))
        finally:
            await engine.shutdown()
        return out

    output = asyncio.run(_run())

    assert output.data == b"hello:64x64"
    assert output.mime_type == "image/png"


def test_resident_worker_startup_failure_closes_per_spawn_resources():
    async def _run():
        engine = ResidentWorkerServingEngine(
            runtime=_runtime(),
            orchestrator_factory="tests.unit.serving.fake_worker:MissingOrchestrator",
            config=ResidentWorkerConfig(worker_restart_timeout=5),
        )
        with pytest.raises(DiffletServingError) as exc:
            await engine.start()
        return engine, exc.value

    engine, error = asyncio.run(_run())

    assert error.code == "internal_error"
    assert engine._worker._process is None
    assert engine._worker._status_thread is None
    assert engine._worker._cmd_q is None
    assert engine._worker._cancel_q is None
    assert engine._worker._reply_q is None


def test_resident_worker_applies_runtime_environment_before_orchestrator(monkeypatch):
    async def _run():
        runtime = _runtime()
        allocation = replace(
            runtime.runtime_plan.allocations[0],
            requested_virtual_core_size=2,
            effective_virtual_core_size=2,
            requested_logical_nc_config=1,
            effective_logical_nc_config=1,
        )
        runtime = replace(
            runtime,
            runtime_plan=replace(runtime.runtime_plan, allocations=(allocation,)),
        )
        engine = ResidentWorkerServingEngine(
            runtime=runtime,
            orchestrator_factory="tests.unit.serving.fake_worker:FakeServingOrchestrator",
            config=ResidentWorkerConfig(request_timeout=5, worker_restart_timeout=5),
        )
        await engine.start()
        try:
            return await engine.generate(_request("runtime-env", "runtime-env"))
        finally:
            await engine.shutdown()

    monkeypatch.setenv("NEURON_RT_VISIBLE_CORES", "9")
    monkeypatch.setenv("NEURON_RT_NUM_CORES", "9")
    monkeypatch.setenv("NEURON_RT_VIRTUAL_CORE_SIZE", "9")
    monkeypatch.setenv("NEURON_LOGICAL_NC_CONFIG", "9")
    monkeypatch.setenv("WORLD_SIZE", "9")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "9")
    monkeypatch.setenv("RANK", "8")
    monkeypatch.setenv("LOCAL_RANK", "8")

    output = asyncio.run(_run())

    assert output.data == b"0:1:2:1:1:1:0:0"


def test_worker_environment_clears_unspecified_optional_neuron_settings(
    monkeypatch, preserve_worker_environment
):
    monkeypatch.setenv("NEURON_RT_VIRTUAL_CORE_SIZE", "9")
    monkeypatch.setenv("NEURON_LOGICAL_NC_CONFIG", "9")

    _apply_worker_runtime_environment(_runtime())

    assert "NEURON_RT_VIRTUAL_CORE_SIZE" not in os.environ
    assert "NEURON_LOGICAL_NC_CONFIG" not in os.environ


def test_worker_environment_applies_partitioned_core_assignment(preserve_worker_environment):
    runtime = _runtime()
    environment = replace(runtime.runtime_plan.environment, available_core_ids=(4, 5, 6, 7))
    allocation = replace(
        runtime.runtime_plan.allocations[0],
        requested_num_cores=4,
        effective_num_cores=4,
        world_size=4,
    )
    runtime = replace(
        runtime,
        runtime_plan=replace(
            runtime.runtime_plan,
            environment=environment,
            allocations=(allocation,),
        ),
    )

    _apply_worker_runtime_environment(runtime)

    assert os.environ["NEURON_RT_VISIBLE_CORES"] == "4,5,6,7"
    assert os.environ["NEURON_RT_NUM_CORES"] == "4"


@pytest.mark.parametrize(
    "runtime,error",
    [
        (
            lambda runtime: replace(
                runtime,
                runtime_plan=replace(
                    runtime.runtime_plan,
                    allocations=(
                        runtime.runtime_plan.allocations[0],
                        replace(
                            runtime.runtime_plan.allocations[0],
                            allocation_id="extra-worker",
                        ),
                    ),
                ),
            ),
            "exactly one allocation",
        ),
        (
            lambda runtime: replace(
                runtime,
                runtime_plan=replace(
                    runtime.runtime_plan,
                    environment=replace(
                        runtime.runtime_plan.environment,
                        available_core_ids=(),
                    ),
                ),
            ),
            "exceeds available cores",
        ),
    ],
)
def test_worker_environment_rejects_invalid_allocation_before_mutation(monkeypatch, runtime, error):
    monkeypatch.setenv("NEURON_RT_NUM_CORES", "9")

    with pytest.raises(ValueError, match=error):
        _apply_worker_runtime_environment(runtime(_runtime()))

    assert os.environ["NEURON_RT_NUM_CORES"] == "9"


def test_resident_worker_engine_recovers_after_inflight_timeout():
    async def _run():
        engine = ResidentWorkerServingEngine(
            runtime=_runtime(),
            orchestrator_factory="tests.unit.serving.fake_worker:FakeServingOrchestrator",
            config=ResidentWorkerConfig(request_timeout=0.1, worker_restart_timeout=5),
        )
        await engine.start()
        try:
            with pytest.raises(DiffletServingError) as exc:
                await engine.generate(_request("req-timeout", "sleep:1"))
            assert exc.value.code == "request_timeout"

            for _ in range(50):
                if engine.ready:
                    break
                await asyncio.sleep(0.05)

            out = await engine.generate(_request("req-2", "hello"))
        finally:
            await engine.shutdown()
        return out

    output = asyncio.run(_run())

    assert output.data == b"hello:64x64"


def test_resident_worker_engine_restarts_when_cancel_is_not_acknowledged():
    async def _run():
        engine = ResidentWorkerServingEngine(
            runtime=_runtime(),
            orchestrator_factory="tests.unit.serving.fake_worker:FakeServingOrchestrator",
            config=ResidentWorkerConfig(
                request_timeout=0.2,
                worker_cancel_timeout=0.02,
                worker_restart_timeout=5,
            ),
        )
        await engine.start()
        try:
            with pytest.raises(DiffletServingError) as exc:
                await engine.generate(_request("req-no-ack", "ignore-cancel:1.0"))
            assert exc.value.code == "request_timeout"

            for _ in range(100):
                if engine.ready:
                    break
                await asyncio.sleep(0.05)

            out = await engine.generate(_request("req-after-restart", "hello"))
        finally:
            await engine.shutdown()
        return out

    output = asyncio.run(_run())

    assert output.data == b"hello:64x64"


def _fake_engine(**config) -> ResidentWorkerServingEngine:
    return ResidentWorkerServingEngine(
        runtime=_runtime(),
        orchestrator_factory="tests.unit.serving.fake_worker:FakeServingOrchestrator",
        config=ResidentWorkerConfig(worker_restart_timeout=5, **config),
    )


def test_caller_disconnect_lets_an_uncancellable_run_finish_without_a_restart():
    # A single-stage image pipeline (FLUX, Qwen-Image) cannot stop mid-generation. A client
    # that disconnects must not get the healthy worker killed and its model reloaded.
    async def _run():
        engine = _fake_engine(request_timeout=10, worker_cancel_timeout=0.05)
        await engine.start()
        try:
            pid = engine._worker._process.pid
            gone = asyncio.create_task(engine.generate(_request("req-gone", "ignore-cancel:0.6")))
            await asyncio.sleep(0.2)
            gone.cancel()
            with pytest.raises(asyncio.CancelledError):
                await gone
            # Busy, not broken: the engine stays ready and the next request queues (no 503).
            assert engine.ready
            # Callers that clean up after a cancelled request stay fenced until the run is over.
            with pytest.raises(asyncio.TimeoutError):
                await engine.wait_for_recovery(timeout=0.1)
            out = await engine.generate(_request("req-next", "hello"))
            await engine.wait_for_recovery(timeout=2)
            return out, pid, engine._worker._process.pid
        finally:
            await engine.shutdown()

    out, pid_before, pid_after = asyncio.run(_run())

    assert out.data == b"hello:64x64"
    assert pid_after == pid_before


def test_a_run_that_returns_normally_during_its_cancel_wait_ends_cleanly(monkeypatch):
    # The cancel can land after the pipeline's last cancellation check: the run then returns its
    # output, and the idle, healthy worker must be kept rather than restarted.
    async def _run():
        engine = _fake_engine(request_timeout=1, worker_cancel_timeout=0.5)
        monkeypatch.setattr(engine._worker, "is_ready", lambda: True)
        monkeypatch.setattr(engine._worker, "is_healthy", lambda: True)
        run_task = asyncio.create_task(asyncio.sleep(0, result="output"))
        return await engine._wait_for_terminal_state(run_task)

    assert asyncio.run(_run()) is True


def test_caller_disconnect_still_restarts_a_worker_that_overruns_the_deadline():
    async def _run():
        engine = _fake_engine(request_timeout=0.5, worker_cancel_timeout=0.05)
        await engine.start()
        try:
            pid = engine._worker._process.pid
            gone = asyncio.create_task(engine.generate(_request("req-stuck", "ignore-cancel:3.0")))
            await asyncio.sleep(0.1)
            gone.cancel()
            with pytest.raises(asyncio.CancelledError):
                await gone
            await engine.wait_for_recovery(timeout=5)
            out = await engine.generate(_request("req-after-restart", "hello"))
            return out, pid, engine._worker._process.pid
        finally:
            await engine.shutdown()

    out, pid_before, pid_after = asyncio.run(_run())

    assert out.data == b"hello:64x64"
    assert pid_after != pid_before


def test_shutdown_does_not_wait_out_an_abandoned_run():
    async def _run():
        engine = _fake_engine(request_timeout=30, worker_cancel_timeout=0.05)
        await engine.start()
        gone = asyncio.create_task(engine.generate(_request("req-gone", "ignore-cancel:20")))
        await asyncio.sleep(0.2)
        gone.cancel()
        with pytest.raises(asyncio.CancelledError):
            await gone
        started = asyncio.get_running_loop().time()
        await engine.shutdown()
        return asyncio.get_running_loop().time() - started

    assert asyncio.run(_run()) < 10


def test_resident_worker_engine_ready_reflects_idle_worker_death():
    async def _run():
        engine = ResidentWorkerServingEngine(
            runtime=_runtime(),
            orchestrator_factory="tests.unit.serving.fake_worker:FakeServingOrchestrator",
            config=ResidentWorkerConfig(request_timeout=5, worker_restart_timeout=5),
        )
        await engine.start()
        try:
            assert engine.ready
            assert engine.healthy
            engine._worker.terminate()
            return engine.ready, engine.healthy
        finally:
            await engine.shutdown()

    ready, healthy = asyncio.run(_run())

    assert ready is False
    assert healthy is False


def test_resident_worker_engine_health_stays_ok_during_recovery():
    engine = ResidentWorkerServingEngine(
        runtime=_runtime(),
        orchestrator_factory="tests.unit.serving.fake_worker:FakeServingOrchestrator",
    )
    engine._recovering = True
    engine._worker.mark_error()

    assert engine.ready is False
    assert engine.healthy is True

    engine._unrecoverable = True

    assert engine.healthy is False


@pytest.mark.parametrize(
    ("queue_timeout", "status", "code"),
    [(5, 504, "request_timeout"), (None, 504, "request_timeout"), (0.05, 429, "queue_timeout")],
)
def test_queue_wait_ends_at_the_earlier_of_the_queue_and_request_timeouts(
    queue_timeout, status, code
):
    # Serve's default (None) lets an image request wait for the worker until its request timeout.
    options = ServeOptions(model_id="fake/model", queue_timeout=queue_timeout, request_timeout=0.3)

    async def _run():
        engine = _fake_engine(
            queue_timeout=options.effective_queue_timeout("image"),
            request_timeout=options.request_timeout,
        )
        engine._worker.ready = True
        engine._worker.healthy = True
        await engine._run_lock.acquire()
        try:
            with pytest.raises(DiffletServingError) as exc:
                await engine.generate(_request("req-deadline", "hello"))
            return exc.value
        finally:
            engine._run_lock.release()

    error = asyncio.run(_run())

    assert (error.status_code, error.code) == (status, code)


def test_concurrent_requests_queue_in_arrival_order_up_to_capacity():
    async def _run():
        engine = _fake_engine(max_queued_requests=2, request_timeout=10)
        await engine.start()
        try:
            finished: list[str] = []
            tasks = []
            for request_id, prompt in (("first", "sleep:0.5"), ("second", "b"), ("third", "c")):
                task = asyncio.create_task(engine.generate(_request(request_id, prompt)))
                task.add_done_callback(lambda _, request_id=request_id: finished.append(request_id))
                tasks.append(task)
                while engine.pending_requests < len(tasks):
                    await asyncio.sleep(0)
            with pytest.raises(DiffletServingError) as rejected:
                await engine.generate(_request("fourth", "d"))
            outputs = await asyncio.gather(*tasks)
            return rejected.value, finished, [output.data for output in outputs]
        finally:
            await engine.shutdown()

    rejected, finished, outputs = asyncio.run(_run())

    assert (rejected.status_code, rejected.code) == (429, "queue_full")
    assert finished == ["first", "second", "third"]
    assert outputs == [b"sleep:0.5:64x64", b"b:64x64", b"c:64x64"]


def test_cancelled_queued_caller_does_not_later_acquire_run_lock():
    async def _run():
        engine = ResidentWorkerServingEngine(
            runtime=_runtime(),
            orchestrator_factory="tests.unit.serving.fake_worker:FakeServingOrchestrator",
        )
        engine._worker.ready = True
        engine._worker.healthy = True
        await engine._run_lock.acquire()
        queued = asyncio.create_task(engine.generate(_request("cancelled-queue", "hello")))
        while engine._pending < 1:
            await asyncio.sleep(0)

        queued.cancel()
        with pytest.raises(asyncio.CancelledError):
            await queued
        engine._run_lock.release()

        await asyncio.wait_for(engine._run_lock.acquire(), timeout=0.1)
        engine._run_lock.release()
        return engine._pending

    assert asyncio.run(_run()) == 0


def test_closed_engine_recovery_does_not_restart_worker(monkeypatch):
    async def _run():
        engine = ResidentWorkerServingEngine(
            runtime=_runtime(),
            orchestrator_factory="tests.unit.serving.fake_worker:FakeServingOrchestrator",
        )
        starts = []
        monkeypatch.setattr(engine._worker, "start", lambda: starts.append(True))
        engine._closed = True
        engine._draining = True
        engine._recovering = True
        run_task = asyncio.create_task(asyncio.sleep(0))

        await engine._recover_worker(run_task, reason="engine_unavailable")
        await run_task
        return starts

    assert asyncio.run(_run()) == []


def test_shutdown_waits_for_non_cancellable_initial_start(monkeypatch):
    async def _run():
        engine = ResidentWorkerServingEngine(
            runtime=_runtime(),
            orchestrator_factory="tests.unit.serving.fake_worker:FakeServingOrchestrator",
        )
        start_entered = threading.Event()
        release_start = threading.Event()
        calls: list[str] = []

        def _slow_start() -> None:
            calls.append("start_entered")
            start_entered.set()
            assert release_start.wait(timeout=3.0)
            engine._worker.ready = True
            engine._worker.healthy = True
            calls.append("start_finished")

        def _shutdown() -> None:
            calls.append("shutdown")
            engine._worker.ready = False
            engine._worker.healthy = False

        monkeypatch.setattr(engine._worker, "start", _slow_start)
        monkeypatch.setattr(engine._worker, "shutdown", _shutdown)

        start_task = asyncio.create_task(engine.start())
        assert await asyncio.to_thread(start_entered.wait, 1.0)
        shutdown_task = asyncio.create_task(engine.shutdown())
        await asyncio.sleep(0.05)

        assert shutdown_task.done() is False
        assert "shutdown" not in calls
        release_start.set()
        with pytest.raises(DiffletServingError) as starting:
            await start_task
        assert starting.value.code == "engine_draining"
        await asyncio.wait_for(shutdown_task, timeout=1.0)
        return calls, engine

    calls, engine = asyncio.run(_run())

    assert calls == ["start_entered", "start_finished", "shutdown"]
    assert engine._closed is True
    assert engine._worker.ready is False


def test_shutdown_waits_for_recovery_restart_before_final_worker_shutdown(monkeypatch):
    async def _run():
        engine = ResidentWorkerServingEngine(
            runtime=_runtime(),
            orchestrator_factory="tests.unit.serving.fake_worker:FakeServingOrchestrator",
        )
        engine._worker.ready = True
        engine._worker.healthy = True
        start_entered = threading.Event()
        release_start = threading.Event()
        calls: list[str] = []

        def _terminate() -> None:
            calls.append("terminate")
            engine._worker.ready = False
            engine._worker.healthy = False

        def _slow_restart() -> None:
            calls.append("restart_entered")
            start_entered.set()
            assert release_start.wait(timeout=3.0)
            engine._worker.ready = True
            engine._worker.healthy = True
            calls.append("restart_finished")

        def _shutdown() -> None:
            calls.append("shutdown")
            engine._worker.ready = False
            engine._worker.healthy = False

        monkeypatch.setattr(engine._worker, "terminate", _terminate)
        monkeypatch.setattr(engine._worker, "start", _slow_restart)
        monkeypatch.setattr(engine._worker, "shutdown", _shutdown)

        run_task = asyncio.create_task(asyncio.sleep(0))
        assert engine._start_inflight_recovery(run_task, reason="engine_unavailable")
        recovery_task = engine._recovery_task
        assert recovery_task is not None
        assert await asyncio.to_thread(start_entered.wait, 1.0)

        shutdown_task = asyncio.create_task(engine.shutdown())
        await asyncio.sleep(0.05)
        assert shutdown_task.done() is False
        assert "shutdown" not in calls

        release_start.set()
        await asyncio.wait_for(shutdown_task, timeout=1.0)
        await recovery_task
        await run_task
        return calls, engine

    calls, engine = asyncio.run(_run())

    assert calls == ["terminate", "restart_entered", "restart_finished", "shutdown"]
    assert engine._closed is True
    assert engine._worker.ready is False
    assert engine._recovery_done.is_set()


def test_recovery_exception_waits_for_termination_before_signalling_fence(monkeypatch):
    async def _run():
        engine = ResidentWorkerServingEngine(
            runtime=_runtime(),
            orchestrator_factory="tests.unit.serving.fake_worker:FakeServingOrchestrator",
        )
        engine._worker.ready = True
        engine._worker.healthy = True
        terminate_entered = threading.Event()
        release_terminate = threading.Event()
        terminate_calls = 0

        def _cancel_failure() -> None:
            raise RuntimeError("cancel transport failed")

        def _blocking_terminate() -> None:
            nonlocal terminate_calls
            terminate_calls += 1
            terminate_entered.set()
            assert release_terminate.wait(timeout=3.0)
            engine._worker.ready = False
            engine._worker.healthy = False

        monkeypatch.setattr(engine._worker, "cancel_inflight", _cancel_failure)
        monkeypatch.setattr(engine._worker, "terminate", _blocking_terminate)

        run_task = asyncio.create_task(asyncio.sleep(0))
        assert engine._start_inflight_recovery(run_task, reason="timeout")
        recovery_task = engine._recovery_task
        assert recovery_task is not None
        assert await asyncio.to_thread(terminate_entered.wait, 1.0)

        waiter = asyncio.create_task(engine.wait_for_recovery())
        await asyncio.sleep(0.05)
        assert recovery_task.done() is False
        assert waiter.done() is False
        assert engine._recovery_done.is_set() is False

        release_terminate.set()
        await asyncio.wait_for(recovery_task, timeout=1.0)
        with pytest.raises(DiffletServingError) as unavailable:
            await waiter
        assert unavailable.value.code == "engine_unavailable"
        await run_task
        return terminate_calls, engine

    terminate_calls, engine = asyncio.run(_run())

    assert terminate_calls == 1
    assert engine._unrecoverable is True
    assert engine._recovering is False
    assert engine._recovery_done.is_set()


def test_recovery_does_not_open_fence_when_termination_cannot_be_confirmed(monkeypatch):
    async def _run():
        engine = ResidentWorkerServingEngine(
            runtime=_runtime(),
            orchestrator_factory="tests.unit.serving.fake_worker:FakeServingOrchestrator",
        )
        engine._worker.ready = True
        engine._worker.healthy = True
        original_terminate = engine._worker.terminate
        terminate_calls = 0

        def _cancel_failure() -> None:
            raise RuntimeError("cancel transport failed")

        def _terminate_failure() -> None:
            nonlocal terminate_calls
            terminate_calls += 1
            raise RuntimeError("process death not confirmed")

        monkeypatch.setattr(engine._worker, "cancel_inflight", _cancel_failure)
        monkeypatch.setattr(engine._worker, "terminate", _terminate_failure)

        run_task = asyncio.create_task(asyncio.sleep(0))
        assert engine._start_inflight_recovery(run_task, reason="timeout")
        recovery_task = engine._recovery_task
        assert recovery_task is not None
        await asyncio.wait_for(recovery_task, timeout=1.0)

        assert engine._recovering is True
        assert engine._recovery_done.is_set() is False
        with pytest.raises(asyncio.TimeoutError):
            await engine.wait_for_recovery(timeout=0.02)

        monkeypatch.setattr(engine._worker, "terminate", original_terminate)
        await engine.shutdown()
        await run_task
        return terminate_calls, engine

    terminate_calls, engine = asyncio.run(_run())

    assert terminate_calls == 1
    assert engine._unrecoverable is True
    assert engine._closed is True
    assert engine._recovery_done.is_set()


def test_worker_terminate_escalates_and_confirms_process_death():
    class _StubbornProcess:
        def __init__(self) -> None:
            self.alive = True
            self.killed = False
            self.calls: list[tuple[str, float | None]] = []

        def is_alive(self) -> bool:
            return self.alive

        def terminate(self) -> None:
            self.calls.append(("terminate", None))

        def kill(self) -> None:
            self.calls.append(("kill", None))
            self.killed = True

        def join(self, timeout: float | None = None) -> None:
            self.calls.append(("join", timeout))
            if self.killed and timeout is None:
                self.alive = False

    engine = ResidentWorkerServingEngine(
        runtime=_runtime(),
        orchestrator_factory="tests.unit.serving.fake_worker:FakeServingOrchestrator",
    )
    process = _StubbornProcess()
    engine._worker._process = process
    engine._worker.ready = True
    engine._worker.healthy = True

    engine._worker.terminate()

    assert process.calls == [
        ("terminate", None),
        ("join", 10),
        ("kill", None),
        ("join", None),
    ]
    assert process.alive is False
    assert engine._worker._process is None
    assert engine._worker.ready is False
    assert engine._worker.healthy is False


def test_shutdown_terminalizes_running_and_queued_requests_as_draining():
    async def _run():
        engine = ResidentWorkerServingEngine(
            runtime=_runtime(),
            orchestrator_factory="tests.unit.serving.fake_worker:FakeServingOrchestrator",
            config=ResidentWorkerConfig(request_timeout=5, worker_restart_timeout=5),
        )
        await engine.start()
        running = asyncio.create_task(engine.generate(_request("running", "sleep:0.3")))
        while engine._pending < 1:
            await asyncio.sleep(0)
        queued = asyncio.create_task(engine.generate(_request("queued", "hello")))
        while engine._pending < 2:
            await asyncio.sleep(0)

        await engine.shutdown()
        results = await asyncio.gather(running, queued, return_exceptions=True)
        return results

    results = asyncio.run(_run())

    assert all(isinstance(result, DiffletServingError) for result in results)
    assert [result.code for result in results] == ["engine_draining", "engine_draining"]


def test_unknown_worker_error_is_sanitized_before_ipc(caplog):
    caplog.set_level(logging.ERROR, logger="difflet.serving.engines.resident_worker")

    reply = _reply_from_error(RuntimeError("secret cache path /private/models"), request_id="r1")

    assert reply["code"] == "internal_error"
    assert reply["message"] == "Internal model execution error"
    assert "/private/models" not in str(reply)
    assert "/private/models" in caplog.text


def test_non_allowlisted_worker_reply_is_sanitized_defensively():
    error = _error_from_reply(
        {
            "status_code": 503,
            "code": "engine_unavailable",
            "message": "secret backend detail",
            "error_type": "server_error",
        }
    )

    assert error.code == "internal_error"
    assert error.message == "Internal model execution error"


@pytest.mark.parametrize("interval", [0, 4.99, 120.01, float("nan"), float("inf"), -float("inf")])
def test_resident_worker_config_rejects_invalid_heartbeat_interval(interval):
    with pytest.raises(ValueError, match="between 5 and 120 seconds inclusive"):
        ResidentWorkerConfig(worker_heartbeat_interval=interval)


@pytest.mark.parametrize("interval", [5, 120])
def test_resident_worker_config_accepts_heartbeat_boundaries(interval):
    assert (
        ResidentWorkerConfig(worker_heartbeat_interval=interval).worker_heartbeat_interval
        == interval
    )


def test_worker_heartbeat_logs_independently_of_reply_queue(caplog):
    async def _run():
        engine = ResidentWorkerServingEngine(
            runtime=_runtime(),
            orchestrator_factory="tests.unit.serving.fake_worker:FakeServingOrchestrator",
            config=ResidentWorkerConfig(
                request_timeout=10,
                worker_restart_timeout=10,
                worker_heartbeat_interval=5,
            ),
        )
        await engine.start()
        try:
            running = asyncio.create_task(
                engine.generate(_request("heartbeat-running", "sleep:5.1"))
            )
            while engine._pending < 1:
                await asyncio.sleep(0)
            queued = asyncio.create_task(engine.generate(_request("heartbeat-queued", "hello")))
            while engine._pending < 2:
                await asyncio.sleep(0)
            await asyncio.gather(running, queued)
        finally:
            await engine.shutdown()

    caplog.set_level(logging.INFO, logger="difflet.serving.engines.resident_worker")
    asyncio.run(_run())

    heartbeats = [
        record.worker_heartbeat for record in caplog.records if hasattr(record, "worker_heartbeat")
    ]
    assert heartbeats
    assert any(event["state"] == "busy" for event in heartbeats)
    assert any(event["stage"] == "pipeline" for event in heartbeats)
    busy_with_queue = next(
        event for event in heartbeats if event["state"] == "busy" and event["queued_requests"] == 1
    )
    assert busy_with_queue["running_requests"] == 1
    assert busy_with_queue["pending_requests"] == 2
    assert busy_with_queue["request_capacity"] == 9
    assert "running_requests=1 queued_requests=1 pending_requests=2 capacity=9" in caplog.text


# --- GPU: the worker pins its GPU (`difflet serve --dp-degree N`) ---------------------------


def _cuda_runtime(core_ids: tuple[int, ...]) -> ResolvedRuntimeBundle:
    runtime = _runtime()
    plan = runtime.runtime_plan
    stage = replace(plan.stages[0], placement="cuda", artifact_id=None)
    return replace(
        runtime,
        runtime_plan=replace(
            plan,
            environment=replace(plan.environment, available_core_ids=core_ids),
            stages=(stage,),
        ),
    )


def test_cuda_worker_pins_its_gpu(monkeypatch, preserve_worker_environment):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    _apply_worker_runtime_environment(_cuda_runtime((1,)))
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "1"


def test_cuda_worker_pins_within_the_parent_s_visible_devices(
    monkeypatch, preserve_worker_environment
):
    # The plan's core ids count from the parent's visible devices, as the DP router's do.
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,5")
    _apply_worker_runtime_environment(_cuda_runtime((1,)))
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "5"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4")
    with pytest.raises(ValueError, match="outside the parent"):
        _apply_worker_runtime_environment(_cuda_runtime((1,)))


def test_neuron_worker_environment_is_unchanged(monkeypatch, preserve_worker_environment):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    _apply_worker_runtime_environment(_runtime())
    assert "CUDA_VISIBLE_DEVICES" not in os.environ
    assert os.environ["NEURON_RT_VISIBLE_CORES"] == "0"


def test_a_backend_without_torchrun_mpmd_gets_exactly_one_replica(monkeypatch):
    """Trainium must never reach the TPU launch path, and this is what stops it.

    `_initialize_replica_runtime` initializes a TPU chip per process. Its only
    caller guards on `replica_count > 1`, so the guarantee that Trainium never
    executes it rests entirely on `_replica_count()` returning 1 for a backend
    whose `supports_torchrun_mpmd` is False. Nothing was pinning that, and the
    TorchTPU migration (docs/plans/2026-10-22-torchtpu-migration.md) leans on
    it to keep a shared serving file off the Trainium path.
    """
    from difflet.backends.base import BackendCapabilities
    from difflet.serving.engines import resident_worker as rw

    class _Backend:
        capabilities = BackendCapabilities(
            requires_aot=True,
            single_process_multi_core=True,
            supports_torchrun_mpmd=False,  # Trainium's
        )

    monkeypatch.setattr(
        "difflet.backends.get_backend", lambda *a, **k: _Backend(), raising=False
    )

    class _Profile:
        world_size = 8  # would be 8 replicas if the capability were honoured wrongly

    class _Runtime:
        profile = _Profile()

    assert rw._replica_count(_Runtime()) == 1
