"""MAGI-2 sampler on the giga kernel's per-rank rows vs the per-modality step on the latents."""

import pytest

torch = pytest.importorskip("torch")

from difflet.backends.neuron.magi2.step import Magi2SamplerStep, row_scales  # noqa: E402
from difflet.models.magi2.layout import Magi2RowLayout  # noqa: E402
from difflet.models.magi2.unipc import FlowUniPCTable, cfg_unipc_step, init_state  # noqa: E402

VIDEO_SHAPE = (2, 3, 4)  # T, H, W latent: 24 video tokens


def _latents(gen):
    return (torch.randn(1, 48, *VIDEO_SHAPE, generator=gen), torch.randn(1, 5, 64, generator=gen))


def test_layout_seg_and_roundtrip():
    lay = Magi2RowLayout(video=24, audio=5, text=3, rows=10, cp=4)
    assert [lay.seg(c).tolist()[0] for c in range(4)] == [
        [10, 10, 10, 32], [10, 10, 10, 32], [4, 9, 10, 32], [0, 0, 2, 32]]
    video, audio = _latents(torch.Generator().manual_seed(0))
    rows = lay.pack(video, audio)
    assert rows.shape == (4, 10, 64)
    flat = rows.reshape(40, 64)
    assert torch.equal(flat[:24, :48], video[0].permute(1, 2, 3, 0).reshape(24, 48))
    assert (flat[:24, 48:] == 0).all() and (flat[29:] == 0).all()
    v2, a2 = lay.unpack(rows, VIDEO_SHAPE)
    assert torch.equal(v2, video) and torch.equal(a2, audio)


def test_row_scales():
    scale, active = row_scales(torch.tensor([[4, 9, 10, 32]], dtype=torch.int32), 10)
    assert scale[:, 0].tolist() == [5.0] * 4 + [7.0] * 5 + [0.0]
    assert active[:, 0].tolist() == [True] * 9 + [False]


def test_rows_step_is_bit_equal_to_latent_step():
    """100 steps over cp=4 slices (one process per cfg pair, v as [2, S, 64]): every step's state
    equals the per-modality step on the latents, bit for bit; NaN velocities on text/pad rows
    never leak."""
    gen = torch.Generator().manual_seed(1)
    table = FlowUniPCTable.build(100, shift=7.0)
    cond = Magi2RowLayout(video=24, audio=5, text=3, rows=10, cp=4)
    video, audio = _latents(gen)
    ref = {"video": init_state(video), "audio": init_state(audio)}
    state = [dict(zip(("x", "last", "m1", "m2"), (cond.pack(video, audio)[c], *(torch.zeros(10, 64),) * 3)))
             for c in range(4)]
    step = Magi2SamplerStep()
    for i in range(100):
        k = table.coeffs[i]
        vv = {m: (torch.randn(ref[m]["x"].shape, generator=gen), torch.randn(ref[m]["x"].shape, generator=gen))
              for m in ("video", "audio")}
        for m, s in (("video", 5.0), ("audio", 7.0)):
            r = ref[m]
            r["x"], r["last"], r["m1"], r["m2"] = cfg_unipc_step(
                r["x"], r["last"], r["m1"], r["m2"], vv[m][0], vv[m][1], torch.tensor(s), k)
        v_cond = cond.pack(vv["video"][0], vv["audio"][0])
        v_uncond = cond.pack(vv["video"][1], vv["audio"][1])
        flat_c, flat_u = v_cond.view(40, 64), v_uncond.view(40, 64)
        flat_c[29:] = float("nan")  # text / pad rows: whatever the DiT wrote there
        flat_u[29:] = float("nan")
        for c in range(4):
            st = state[c]
            v = torch.stack([v_cond[c], v_uncond[c]])
            st["x"], st["last"], st["m1"], st["m2"] = step(
                st["x"], st["last"], st["m1"], st["m2"], v, cond.seg(c), k)
        rows = torch.stack([s["x"] for s in state])
        got_video, got_audio = cond.unpack(rows, VIDEO_SHAPE)
        assert torch.equal(got_video, ref["video"]["x"]), i
        assert torch.equal(got_audio, ref["audio"]["x"]), i
        assert torch.isfinite(rows).all() and (rows.view(40, 64)[29:] == 0).all()
        assert (rows.view(40, 64)[:24, 48:] == 0).all()
