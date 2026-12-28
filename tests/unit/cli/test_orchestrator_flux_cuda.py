"""Flux on the GPU CLI flow: what only Flux does (the probe-free TeaCache cadence). The flow
itself is tested once per model in test_gpu_cli.py.

CPU-only: DiffletPipeline.from_pretrained is replaced by a recorder; no weights, no GPU.
"""

from __future__ import annotations

import pytest

from difflet.models.flux.spec import SPEC
from tests.unit.cli import test_gpu_cli as gpu_cli_tests
from tests.unit.cli.test_gpu_cli import _orch

recorder = gpu_cli_tests.recorder


@pytest.fixture
def spec():
    return SPEC


def test_teacache_cadence_is_forwarded_as_an_application_kwarg(recorder, tmp_path):
    out = tmp_path / "flux.png"
    _orch(SPEC, teacache_cadence=2, output=str(out)).generate()
    assert recorder[0][1]["application_kwargs"] == {"teacache_cadence": 2}
