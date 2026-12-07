"""L1 (CPU, gloo): MAGI-2's Qwen3.5 conditioner as a neuron application vs transformers.

A tiny Qwen3.5 (8 layers: three Gated DeltaNet layers then one gated full-attention layer, twice)
saved under MAGI-2's checkpoint keys; the application runs the first 6 layers as a pipeline over
1, 2 or 4 ranks (vocab-parallel embedding, one stage per rank, all-reduce hand-offs) on prompts
right-padded to a 64 or 128 bucket, against transformers' ``hidden_states[-3]`` of the unpadded
prompt. 70 tokens span two delta-rule chunks with padding in the second.
"""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers.models.qwen3_5")

from types import SimpleNamespace  # noqa: E402

from tests.unit.backends._neuron_gloo import run_ranks  # noqa: E402
from tests.unit.backends._neuron_magi2_toy import (  # noqa: E402
    te_ids,
    te_reference,
    te_worker,
    write_tiny_qwen35,
)

OFFLINE = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
LENGTHS = (10, 70)


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    pytest.importorskip("accelerate")
    encoder = write_tiny_qwen35(tmp_path_factory.mktemp("tiny_qwen35"))
    return SimpleNamespace(dir=str(encoder), ref={n: te_reference(encoder, te_ids(n)) for n in LENGTHS})


@pytest.mark.parametrize("world,exec_mode", [(1, "eager"), (2, "eager"), (4, "eager"),
                                             (4, "compile")])
def test_text_encoder_matches_transformers(tiny, world, exec_mode):
    results = run_ranks(te_worker, tiny.dir, exec_mode, LENGTHS, world_size=world, env=OFFLINE,
                        timeout=300.0)
    for rank, r in enumerate(results):
        for n in LENGTHS:
            torch.testing.assert_close(torch.tensor(r["hidden"][n]), tiny.ref[n],
                                       atol=1e-4, rtol=1e-4)
        assert r["report"]["missing"] == [] and r["report"]["unexpected"] == []
        assert "lm_head.weight" in r["report"]["skipped"]
        assert r["vocab_rows"] == 512 // world
    stages = [r["layers"] for r in results]
    expected = {1: [["linear_attention"] * 3 + ["full_attention"] + ["linear_attention"] * 2],
                2: [["linear_attention"] * 3, ["full_attention"] + ["linear_attention"] * 2],
                4: [["linear_attention"] * 2, ["linear_attention", "full_attention"],
                    ["linear_attention"] * 2, []]}[world]
    assert stages == expected
    if exec_mode == "compile":
        assert results[-1]["blocks"] == ["entry.0"]
        assert results[0]["blocks"] == ["entry.0", "stage.layers.0", "stage.layers.1"]


@pytest.mark.parametrize("exec_mode", ["eager", "compile"])
def test_sampler_step_over_cfg_pairs(exec_mode):
    """cfg 2 x cp 2 gloo ranks, cond / uncond text lengths 3 / 9: both ranks of a cfg pair hold the
    same state after every step, equal to the per-modality latent step bit for bit."""
    from difflet.models.magi2.unipc import FlowUniPCTable, cfg_unipc_step
    from tests.unit.backends._neuron_magi2_toy import STEP_VIDEO_SHAPE, step_inputs, step_layouts, step_worker

    steps = 6
    results = run_ranks(step_worker, exec_mode, steps, world_size=4, timeout=300.0)
    video, audio, vels = step_inputs(steps)
    table = FlowUniPCTable.build(100, shift=7.0)
    ref = {"video": [video, *(torch.zeros_like(video),) * 3], "audio": [audio, *(torch.zeros_like(audio),) * 3]}
    cond = step_layouts()[0]
    for i in range(steps):
        for j, (m, s) in enumerate((("video", 5.0), ("audio", 7.0))):
            ref[m] = list(cfg_unipc_step(*ref[m], vels[i][0][j], vels[i][1][j], torch.tensor(s), table.coeffs[i]))
        for c in range(2):
            assert results[c][i] == results[c + 2][i], (i, c)  # the cfg pair stays identical
        rows = torch.stack([torch.tensor(results[c][i]) for c in range(2)])
        got_video, got_audio = cond.unpack(rows, STEP_VIDEO_SHAPE)
        assert torch.equal(got_video, ref["video"][0]) and torch.equal(got_audio, ref["audio"][0]), i


@pytest.mark.parametrize("world,exec_mode", [(2, "eager"), (4, "eager"), (4, "compile")])
def test_turbo_decoder_row_parallel(world, exec_mode):
    """Row strips with a one-row halo before every 3 x 3 conv reproduce the whole-frame decode
    (first and later chunks, so with and without the temporal crop)."""
    from tests.unit.backends._neuron_magi2_toy import tiny_turbo_decoder, tiny_turbo_latent, turbo_rows_worker

    dec, z = tiny_turbo_decoder(), tiny_turbo_latent()
    with torch.no_grad():
        refs = [dec(z, is_first_chunk=first) for first in (True, False)]
    results = run_ranks(turbo_rows_worker, exec_mode, world_size=world, timeout=300.0)
    for k, ref in enumerate(refs):
        got = torch.cat([torch.tensor(r[k]) for r in results], dim=3)
        assert got.shape == ref.shape
        torch.testing.assert_close(got, ref, atol=1e-4, rtol=1e-4)  # fp32 conv blocking differs


@pytest.mark.parametrize("exec_mode", ["eager", "compile"])
def test_pipeline_end_to_end_with_stub_dit(exec_mode):
    """``Magi2NeuronPipeline.generate`` on 4 gloo ranks (cfg 2 x cp 2), the stub DiT (a perfect x0
    predictor) and fake text / decoders: every rank's gathered latents land on the target, rank 0
    assembles the frames of all strips and resamples the audio."""
    import numpy as np

    from difflet.backends.neuron.magi2.decoders import resample_audio
    from tests.unit.backends._neuron_magi2_toy import (
        PIPE_TEXT, pipe_frames, pipe_raw_audio, pipe_targets, pipeline_worker)

    results = run_ranks(pipeline_worker, exec_mode, 20, world_size=4, timeout=300.0)
    for r, res in enumerate(results):
        assert res["video_err"] < 1e-4 and res["audio_err"] < 1e-4, (r, res["video_err"], res["audio_err"])
        assert res["text_lengths"] == list(PIPE_TEXT)
        assert {"text_s", "denoise_s", "video_decode_s", "gather_frames_s", "total_s"} <= set(res["keys"])
    video, audio = pipe_targets()
    np.testing.assert_array_equal(results[0]["frames"], pipe_frames(video).numpy())
    np.testing.assert_allclose(results[0]["audio"], resample_audio(pipe_raw_audio(audio)).numpy(),
                               atol=1e-4)


def test_dit_factories(monkeypatch, tmp_path):
    """``DIFFLET_MAGI2_DIT`` picks the DiT factory (default: the giga wrapper's); a test factory reads its targets
    from ``DIFFLET_MAGI2_STUB_LATENTS``."""
    from difflet.backends.neuron.magi2 import pipeline as pl
    from difflet.models.magi2.layout import Magi2RowLayout
    from tests.unit.backends._neuron_magi2_toy import PIPE_VIDEO_SHAPE, STUB_LATENTS_ENV, pipe_targets

    monkeypatch.delenv(pl.DIT_FACTORY_ENV, raising=False)
    assert pl.load_dit_factory().__name__ == "create_magi2_dit"
    with pytest.raises(ValueError, match="pkg.module:callable"):
        pl.load_dit_factory("no_colon")
    video, audio = pipe_targets()
    torch.save({"latent": video}, tmp_path / "v.pt")
    torch.save({"latent": audio}, tmp_path / "a.pt")
    monkeypatch.setenv(pl.DIT_FACTORY_ENV, "tests.unit.backends._neuron_magi2_toy:create_stub_dit")
    monkeypatch.setenv(STUB_LATENTS_ENV, f"{tmp_path / 'v.pt'},{tmp_path / 'a.pt'}")
    dit = pl.load_dit_factory()("root", None, "cpu")
    layout = Magi2RowLayout(video=24, audio=5, text=3, rows=20, cp=2)
    dit.prepare(None, layout, 1)
    target = layout.pack(video, audio)[1]
    x = target + 2.0 * dit.sigmas[3]
    torch.testing.assert_close(dit(x, None, 3), torch.full_like(x, 2.0))
    assert PIPE_VIDEO_SHAPE == tuple(video.shape)
