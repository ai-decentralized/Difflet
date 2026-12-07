"""Small helpers: offline compile (no device) with timing + instruction stats."""
import glob
import json
import os
import time
from dataclasses import replace



def compile_only(kernel, *args, lnc=2, target="trn2", artifacts_dir=None, verbose=False, **kwargs):
    """Trace + compile `kernel` (an nki.jit kernel) for trn2 to a NEFF, never touching a device.

    Returns dict with mlir/neff times, estimated_utilization, total_time_ns (compiler estimate),
    and per-engine instruction counts from the BIR json.
    """
    from nki._standalone.execute import _resolve_framework_and_get_kernel_frontend
    from nki.framework.compiled import compile_kernel_to_nir
    from nki.framework.kernel import _set_active_top_level_kernel
    from nki.compiler.driver import _compile_bir_to_neff
    import tempfile, sys

    os.environ["NEURON_PLATFORM_TARGET_OVERRIDE"] = target
    os.environ["NEURON_LOGICAL_NC_CONFIG"] = str(lnc)
    k, frontend = _resolve_framework_and_get_kernel_frontend(kernel, sys._getframe(1), *args, **kwargs)
    inputs = k._bind_args(args, kwargs)
    opts = k._compile_opts()
    work = artifacts_dir or tempfile.mkdtemp(prefix="nki_co_", dir=os.environ.get("MAGI2_WORK") or None)
    os.makedirs(work, exist_ok=True)
    opts = replace(opts, artifacts_dir=work, output_path=os.path.join(work, "kernel.neff"),
                   enable_simulation=False, verbose=verbose)
    res = {}
    with _set_active_top_level_kernel(k):
        t0 = time.time()
        nir = compile_kernel_to_nir(k, inputs=inputs, compile_opts=opts, frontend=frontend, enable_cache=False)
        t1 = time.time()
        res["trace_mlir_s"] = round(t1 - t0, 2)
        res["mlir_s"] = round(nir.mlir_time, 2)
        res["estimated_utilization"] = nir.estimated_utilization
        res["total_time_ns"] = nir.total_time_ns
        res["work_dir"] = work
        res["instr"] = bir_stats(nir.descriptor.kernel_json_path if hasattr(nir.descriptor, "kernel_json_path") else None, work)
        t2 = time.time()
        try:
            _compile_bir_to_neff(nir, opts, {})
            res["neff_s"] = round(time.time() - t2, 2)
            neffs = glob.glob(os.path.join(work, "*.neff"))
            res["neff_bytes"] = os.path.getsize(neffs[0]) if neffs else None
        except Exception as e:  # noqa
            res["neff_error"] = repr(e)[:2000]
    return res


def bir_stats(path, work):
    cands = [path] if path else []
    cands += glob.glob(os.path.join(work, "**", "*.json"), recursive=True)
    for p in cands:
        if not p or not os.path.exists(p):
            continue
        try:
            with open(p) as f:
                j = json.load(f)
        except Exception:
            continue
        cnt = {}
        n = 0

        def walk(o):
            nonlocal n
            if isinstance(o, dict):
                if "opcode" in o and ("engine" in o or "eng" in o):
                    e = o.get("engine", o.get("eng"))
                    cnt[str(e)] = cnt.get(str(e), 0) + 1
                    n += 1
                for v in o.values():
                    walk(v)
            elif isinstance(o, list):
                for v in o:
                    walk(v)

        walk(j)
        if n:
            return {"file": os.path.basename(p), "total": n, "per_engine": cnt}
    return None


def device_bench(kernel, per_rank_args, lnc=2, target="trn2", warmup=3, iters=10, artifacts_dir=None,
                 trace_ranks=(0,)):
    """Compile `kernel` once and benchmark it on the device (ranks 0..W-1 = logical cores of the visible set).

    per_rank_args: list (one per rank) of positional numpy args. Returns dict with per-rank latency stats (ms)
    and rank 0's outputs. Set NEURON_RT_VISIBLE_CORES to the cores to use."""
    import sys, tempfile
    from concurrent.futures import ThreadPoolExecutor
    from nki._standalone.execute import _resolve_framework_and_get_kernel_frontend
    from nki.framework.compiled import compile_kernel_to_nir
    from nki.framework.kernel import _set_active_top_level_kernel
    from nki.compiler.driver import _compile_bir_to_neff, _tensor_inputs

    os.environ["NEURON_PLATFORM_TARGET_OVERRIDE"] = target
    os.environ["NEURON_LOGICAL_NC_CONFIG"] = str(lnc)
    k, frontend = _resolve_framework_and_get_kernel_frontend(kernel, sys._getframe(1), *per_rank_args[0])
    inputs = [k._bind_args(a, {}) for a in per_rank_args]
    opts = k._compile_opts()
    work = artifacts_dir or tempfile.mkdtemp(prefix="nki_dev_", dir=os.environ.get("MAGI2_WORK") or None)
    opts = replace(opts, artifacts_dir=work, output_path=os.path.join(work, "kernel.neff"), enable_simulation=False)
    W = len(per_rank_args)
    with _set_active_top_level_kernel(k):
        t0 = time.time()
        nir = compile_kernel_to_nir(k, inputs=inputs[0], compile_opts=opts, frontend=frontend, enable_cache=False)
        compiled = _compile_bir_to_neff(nir, opts, _tensor_inputs(inputs[0]))
        t_compile = time.time() - t0
    exec_inputs = [compiled.prepare_inputs(_tensor_inputs(i)) for i in inputs]
    for r in range(W):
        compiled._ensure_loaded(r, W)
    if W > 1:
        res = _bench_multirank(compiled, exec_inputs, warmup, iters, trace_ranks=trace_ranks)
        res.update(compile_s=round(t_compile, 1), work_dir=work)
        return res

    def run(r):
        return compiled.benchmark(warmup=warmup, iterations=iters, rank_id=r, world_size=W, **exec_inputs[r])

    with ThreadPoolExecutor(max_workers=W) as ex:
        res = list(ex.map(run, range(W)))
    return {
        "compile_s": round(t_compile, 1),
        "lat_ms": [round(x.latency * 1e3, 4) for x in res],
        "lat_min_ms": [round(x.latency_min * 1e3, 4) for x in res],
        "lat_std_ms": [round(x.latency_std * 1e3, 4) for x in res],
        "outputs0": res[0].outputs,
        "outputs": [x.outputs for x in res],
        "work_dir": work,
    }


def _bench_multirank(compiled, exec_inputs, warmup, iters, trace_ranks=(0,)):
    """Multi-rank benchmark in one process. nrtpy's device trace is a process-wide singleton, so
    CompiledKernel.benchmark cannot run on several ranks at once (the 2nd start fails and the collective
    hangs). Here every rank executes in its own thread in lockstep (barriers) and only rank trace_ranks[0]
    is traced on the device (its nc_exec_running events, one per physical core). Host wall time per
    iteration is reported for every rank."""
    import statistics
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from nrtpy import NrtpyTensor
    from nrtpy.nrtpy_model import SystemTraceSession, _parse_trace_durations
    from nrtpy.nrtpy_singleton import get_nrtpy_singleton

    W = len(exec_inputs)
    session = get_nrtpy_singleton()
    models = [compiled._ensure_loaded(r, W) for r in range(W)]
    ins = [{k: NrtpyTensor.from_numpy(v, name=k, core_id=r) for k, v in exec_inputs[r].items()} for r in range(W)]
    outs = [{n: NrtpyTensor.from_numpy(a, name=n, core_id=r) for n, a in compiled.prepare_outputs().items()}
            for r in range(W)]
    bar = threading.Barrier(W)
    tr0 = trace_ranks[0]

    def run(r):
        ref = models[r].model_ref
        ir = {k: v.tensor_ref for k, v in ins[r].items()}
        orf = {k: v.tensor_ref for k, v in outs[r].items()}
        for _ in range(warmup):
            session.execute(ref, ir, orf)
        bar.wait()
        dur = None
        if r == tr0:
            with SystemTraceSession(ref.core_id) as tr:
                tr.drain_events()
                bar.wait()
                t0 = time.time()
                for _ in range(iters):
                    session.execute(ref, ir, orf)
                host = (time.time() - t0) / iters
                dur = _parse_trace_durations(tr.fetch_events_json())
        else:
            bar.wait()
            t0 = time.time()
            for _ in range(iters):
                session.execute(ref, ir, orf)
            host = (time.time() - t0) / iters
        return dur, host

    with ThreadPoolExecutor(max_workers=W) as ex:
        res = list(ex.map(run, range(W)))
    dur = res[tr0][0] or [float("nan")]
    return {
        "lat_ms": [round(statistics.mean(dur), 4)],
        "lat_min_ms": [round(min(dur), 4)],
        "lat_std_ms": [round(statistics.pstdev(dur), 4)],
        "dev_events": len(dur),
        "host_ms": [round(h * 1e3, 3) for _, h in res],
        "outputs0": {k: v.numpy() for k, v in outs[0].items()},
        "outputs": [{k: v.numpy() for k, v in o.items()} for o in outs],
    }
