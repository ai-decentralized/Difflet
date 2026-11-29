"""The composed Wan, Qwen-Image and LTX-2 neuron applications through the pre-sharded weight
store (``core/weight_store.py``; the unit-test conftest turns it off everywhere else), on CPU
and gloo: a first run writes every device component's entry, a second run reads them without
rewriting, and both give the same bits as a run with the store off.

The reference is that store-off run on the same host, not a recorded hash: the bits depend on
the CPU kernels, the thread count and the vector ISA.
"""

import hashlib

import pytest

torch = pytest.importorskip("torch")

from types import SimpleNamespace  # noqa: E402

from difflet.backends.neuron.ops_impl import parallel_mesh  # noqa: E402
from tests.unit.backends._neuron_gloo import run_ranks  # noqa: E402
from tests.unit.backends._neuron_ltx2_toy import (  # noqa: E402
    l2_app_worker,
    write_tiny_ltx2_snapshot,
)
from tests.unit.backends._neuron_qwen_app_toy import (  # noqa: E402
    q2_pipeline_worker,
    write_tiny_qwen_snapshot,
)
from tests.unit.backends._neuron_wan_toy import write_tiny_wan_model  # noqa: E402
from tests.unit.backends._neuron_workers import (  # noqa: E402
    w1_wan_device_vae_worker,
    w1_wan_pipeline_worker,
)

OFFLINE = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}


@pytest.fixture(autouse=True)
def _clean_mesh(monkeypatch):
    monkeypatch.delenv("DIFFLET_EXEC_MODE", raising=False)
    parallel_mesh.destroy_parallel_mesh()
    yield
    parallel_mesh.destroy_parallel_mesh()


@pytest.fixture(scope="module")
def snapshots(tmp_path_factory):
    for module in ("safetensors.torch", "accelerate", "diffusers", "transformers"):
        pytest.importorskip(module)
    wan = tmp_path_factory.mktemp("store_wan")
    write_tiny_wan_model(wan)
    qwen = tmp_path_factory.mktemp("store_qwen")
    write_tiny_qwen_snapshot(qwen)
    ltx = tmp_path_factory.mktemp("store_ltx2")
    write_tiny_ltx2_snapshot(ltx)
    return SimpleNamespace(wan=str(wan), qwen=str(qwen), ltx=str(ltx))


def _sha(*tensors) -> str:
    digest = hashlib.sha256()
    for tensor in tensors:
        digest.update(torch.tensor(tensor, dtype=torch.float32).contiguous().numpy().tobytes())
    return digest.hexdigest()


def _out_sha(result) -> str:
    return result["sha256"]


def _qwen_images_sha(result) -> str:
    return _sha(result["latents"], result["images"])


def _ltx2_sha(result) -> str:
    return _sha(result["video"], result["audio"])


_STORE_CASES = {
    "wan_tp4": (w1_wan_pipeline_worker, "wan", (), 4, _out_sha),
    "wan_tp2_device_vae": (w1_wan_device_vae_worker, "wan", (), 2, _out_sha),
    "qwen_tp2_cp2_gather_kv": (q2_pipeline_worker, "qwen", (2, "gather_kv", "eager", False), 4,
                               _out_sha),
    "qwen_tp2_device_vae": (q2_pipeline_worker, "qwen", (2, "gather_kv", "eager", False, "pt"),
                            2, _qwen_images_sha),
    "ltx2_tp2_cfg2": (l2_app_worker, "ltx", (2, True, 3.0, 3), 4, _ltx2_sha),
}


def _manifests(root):
    return {str(p): p.stat().st_mtime_ns for p in root.rglob("*.manifest.json")}


@pytest.mark.parametrize("case", sorted(_STORE_CASES))
def test_store_written_then_read_gives_the_store_off_bits(snapshots, tmp_path, case):
    worker, model, args, world, digest = _STORE_CASES[case]
    snapshot = getattr(snapshots, model)
    reference = {digest(r) for r in run_ranks(worker, snapshot, *args, world_size=world,
                                              env=OFFLINE)}
    assert len(reference) == 1, f"{case}: the ranks disagree with the store off: {reference}"
    # The tiny snapshots are fp32 and load in fp32: written only with ..._STORE_ALL.
    env = {**OFFLINE, "DIFFLET_NEURON_WEIGHT_STORE": str(tmp_path / "store"),
           "DIFFLET_NEURON_WEIGHT_STORE_ALL": "1"}
    first = run_ranks(worker, snapshot, *args, world_size=world, env=env)
    written = _manifests(tmp_path / "store")
    assert written, "the first run wrote no store entry"
    second = run_ranks(worker, snapshot, *args, world_size=world, env=env)
    assert _manifests(tmp_path / "store") == written  # read, not rewritten
    assert {digest(r) for r in first} == reference, f"{case}: writing the store moved the bits"
    assert {digest(r) for r in second} == reference, f"{case}: reading the store moved the bits"
