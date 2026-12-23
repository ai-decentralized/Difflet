"""L1 (CPU): the H3 video VAE decoder as a neuron application, against the reference decoder.

A tiny decoder (2 blocks, 2 heads x 16) with random weights, saved in the checkpoint layout
(encoder keys included, to be skipped). The application pads the tile's 1797 tokens to 1920 and
attends through ``difflet.ops.attention`` with key bounds; the reference is the unpadded host
decoder with diffusers' attention. One rank, CPU, fp32.
"""

import pytest

torch = pytest.importorskip("torch")

import json  # noqa: E402

from tests.unit.backends._neuron_gloo import run_ranks  # noqa: E402
from tests.unit.backends._neuron_h3_toy import vae_worker  # noqa: E402

TINY_VAE = {
    "out_channels": 3, "latent_channels": 24,
    "spatial_downsample_factors": [2, 2, 2, 2, 1, 1],
    "temporal_downsample_factors": [1, 2, 2, 1, 1, 1],
    "decoder_num_layers": 2, "decoder_num_attention_heads": 2,
    "decoder_attention_head_dim": 16, "decoder_num_register_tokens": 4, "decoder_ffn_mult": 2,
    "decoder_rope_theta": 100.0, "decoder_rope_dim_ratio": 0.75, "decoder_norm_eps": 1e-5,
    "clip_length": 17, "token_drop": 3, "latents_mean": [0.0] * 24, "latents_std": [1.0] * 24,
}


def _write(root):
    from safetensors.torch import save_file

    from difflet.models.minimax_h3.host_components import _HostVideoDecoder

    torch.manual_seed(0)
    module = _HostVideoDecoder(TINY_VAE)
    with torch.no_grad():
        for p in module.parameters():
            p.normal_(0.0, 0.2)
    vae = root / "vae"
    vae.mkdir()
    state = {k: v.contiguous() for k, v in module.state_dict().items()}
    state["encoder.dummy.weight"] = torch.zeros(2)
    state["quant_conv.weight"] = torch.zeros(2)
    save_file(state, str(vae / "diffusion_pytorch_model.safetensors"))
    (vae / "config.json").write_text(json.dumps(TINY_VAE))
    return vae


@pytest.mark.parametrize("exec_mode", ["eager", "compile"])
def test_device_vae_matches_reference_decoder(tmp_path, exec_mode):
    pytest.importorskip("safetensors.torch")
    pytest.importorskip("accelerate")
    vae = _write(tmp_path)
    (r,) = run_ranks(vae_worker, str(vae), exec_mode, world_size=1)
    assert r["shape"] == [1, 3, 28, 256, 256] and r["dtype"] == "torch.float32"
    assert r["max_abs"] < 1e-4, r["max_abs"]
    assert r["report"]["missing"] == [] and r["report"]["unexpected"] == []
    assert sorted(r["report"]["skipped"]) == ["encoder.dummy.weight", "quant_conv.weight"]
    assert r["norm_dtype"] == "torch.float32"


def test_tiles_spread_over_ranks_match_one_process(tmp_path):
    pytest.importorskip("safetensors.torch")
    pytest.importorskip("accelerate")
    from tests.unit.backends._neuron_h3_toy import vae_ranks_worker

    vae = _write(tmp_path)
    r0, r1 = run_ranks(vae_ranks_worker, str(vae), str(tmp_path / "tiles"), world_size=2)
    assert r0["equal"] and r0["shape"][:2] == [1, 3] and r0["leftovers"] == []
    assert r1["video_is_none"]
    assert r0["tiles_decoded_here"] > 0 and r1["tiles_decoded_here"] > 0


@pytest.mark.parametrize("world, cp", [(2, 1), (4, 2)])
def test_tp_sharded_decoder_matches_the_whole_one(tmp_path, world, cp):
    """The decoder head-sharded over TP (the ranks of a TP group decode a tile together,
    the groups split the tiles) gives the whole decoder's video."""
    pytest.importorskip("safetensors.torch")
    pytest.importorskip("accelerate")
    from tests.unit.backends._neuron_h3_toy import vae_ranks_worker

    vae = _write(tmp_path)
    results = run_ranks(vae_ranks_worker, str(vae), str(tmp_path / "tiles"), True, cp,
                        world_size=world)
    r0 = results[0]
    assert r0["max_abs"] < 1e-5, r0["max_abs"]
    assert r0["shape"][:2] == [1, 3] and r0["leftovers"] == []
    assert r0["groups"] == cp and r0["local_heads"] == TINY_VAE["decoder_num_attention_heads"] // (world // cp)
    assert r0["report"]["missing"] == [] and r0["report"]["unexpected"] == []
    assert all(r["video_is_none"] for r in results[1:])
    # every rank runs its group's tiles
    assert all(r["tiles_decoded_here"] > 0 for r in results)


@pytest.mark.parametrize("frames,height,width", [(124, 768, 1344), (124, 256, 448), (61, 512, 512),
                                                 (17, 256, 256), (30, 384, 640)])
def test_video_tiles_are_the_decodes_tiles(frames, height, width):
    """``video_tiles`` lists exactly the tiles ``decode_minimax_h3_video`` hands its decoder,
    bit for bit and in its call order, so the ranks can split them without a recording pass."""
    from difflet.backends.neuron.minimax_h3.vae import video_tiles
    from difflet.models.minimax_h3.pipeline import decode_minimax_h3_video

    latent_frames = (frames - 1) // 4 + 1
    gen = torch.Generator().manual_seed(frames + height + width)
    latents = torch.randn(1, 24, latent_frames, height // 16, width // 16, generator=gen)
    kwargs = dict(latents_mean=[0.1 * i for i in range(24)],
                  latents_std=[1.0 + 0.05 * i for i in range(24)], clip_length=17, token_drop=3)
    seen = []

    def record(tile):
        seen.append(tile.clone())
        b, _, t, h, w = tile.shape
        return torch.zeros(b, 3, t * 4, h * 16, w * 16)

    decode_minimax_h3_video(record, latents, **kwargs)
    tiles = video_tiles(latents, **kwargs)
    assert len(tiles) == len(seen) > 0
    for listed, decoded in zip(tiles, seen):
        assert listed.shape == decoded.shape
        assert torch.equal(listed, decoded)


class _BatchedStub:
    """A stand-in tile decoder with ``decode_batch``: tile -> frames, the same function per
    sample whether called alone or stacked, so any call grouping must give the same video."""

    def __init__(self, fail_after: int | None = None):
        self.calls = []
        self.fail_after = fail_after

    def _frames(self, tiles):
        if self.fail_after is not None and len(self.calls) >= self.fail_after:
            raise ValueError("stub decoder failure")
        self.calls.append(tiles.shape[0])
        x = tiles.float()[:, :3].repeat_interleave(4, 2)
        return torch.sigmoid(x.repeat_interleave(16, 3).repeat_interleave(16, 4))

    def __call__(self, tile):
        return self._frames(tile)

    def decode_batch(self, tiles):
        out = self._frames(torch.cat(tiles))
        return [out[i:i + 1] for i in range(len(tiles))]


_STUB_CFG = {"latents_mean": [0.1] * 24, "latents_std": [1.5] * 24, "clip_length": 17,
             "token_drop": 3}


def _stub_latents():
    return torch.randn(1, 24, 12, 32, 40, generator=torch.Generator().manual_seed(3))


def _reference_video(latents):
    from difflet.models.minimax_h3.pipeline import decode_minimax_h3_video

    cfg = _STUB_CFG
    return decode_minimax_h3_video(_BatchedStub(), latents, latents_mean=cfg["latents_mean"],
                                   latents_std=cfg["latents_std"], clip_length=17, token_drop=3)


@pytest.mark.parametrize("batch", ["1", "2", "3", "5"])
@pytest.mark.parametrize("world", [1, 3])
def test_tile_batching_and_groups_give_the_one_process_video(tmp_path, monkeypatch, batch,
                                                             world):
    """Any tiles-per-call (the last call padded) and any group count (the groups' tiles
    handed to group 0 through shared memory; one group: the stitch beside the decode) give
    the video of one process decoding tile by tile, bit for bit, and leave no files."""
    from difflet.backends.neuron.minimax_h3.vae import decode_video_on_ranks
    from tests.unit.backends._neuron_h3_toy import shared_tile_leftovers

    monkeypatch.setenv("DIFFLET_H3_VAE_BATCH", batch)
    latents = _stub_latents()
    scratch = tmp_path / "tiles"
    stubs = {r: _BatchedStub() for r in range(world)}
    # groups 1.. first (their writers leave their tiles), group 0 last (it gathers)
    for r in range(world - 1, -1, -1):
        video = decode_video_on_ranks(stubs[r], latents, _STUB_CFG, rank=r, world=world,
                                      scratch_dir=str(scratch), device=torch.device("cpu"))
        assert (video is None) == (r != 0)
    assert torch.equal(video, _reference_video(latents))
    assert all(size == int(batch) for s in stubs.values() for size in s.calls)
    assert shared_tile_leftovers(str(scratch)) == []


def test_a_failing_tile_decode_stops_the_stitch_thread(tmp_path, monkeypatch):
    import threading

    from difflet.backends.neuron.minimax_h3.vae import decode_video_on_ranks

    monkeypatch.setenv("DIFFLET_H3_VAE_BATCH", "2")
    with pytest.raises(ValueError, match="stub decoder failure"):
        decode_video_on_ranks(_BatchedStub(fail_after=2), _stub_latents(), _STUB_CFG, rank=0,
                              world=1, scratch_dir=str(tmp_path / "tiles"),
                              device=torch.device("cpu"))
    assert not [t for t in threading.enumerate() if t.name == "h3-vae-stitch"]


def test_shared_tiles_round_trip_any_shape_and_dtype(tmp_path):
    from difflet.backends.neuron.minimax_h3.vae import (
        _read_shared_tiles,
        _shared_tile_path,
        _write_shared_tiles,
    )

    gen = torch.Generator().manual_seed(1)
    tiles = {0: torch.randn(1, 3, 8, 16, 16, generator=gen),
             4: torch.randn(1, 3, 5, 16, 12, generator=gen).to(torch.bfloat16),
             9: torch.randn(2, 3, 1, 4, 4, generator=gen)}
    path = _shared_tile_path(tmp_path / "tiles", 3)
    _write_shared_tiles(tiles, path)
    back = _read_shared_tiles(path)
    assert sorted(back) == sorted(tiles)
    assert all(back[i].dtype == t.dtype and torch.equal(back[i], t) for i, t in tiles.items())
    assert not path.with_suffix(".bin").exists() and not path.with_suffix(".json").exists()
    empty = _shared_tile_path(tmp_path / "tiles", 4)
    _write_shared_tiles({}, empty)
    assert _read_shared_tiles(empty) == {}


@pytest.mark.parametrize("name, value, fn", [
    ("DIFFLET_H3_VAE_BATCH", "0", "vae_batch"), ("DIFFLET_H3_VAE_BATCH", "two", "vae_batch"),
    ("DIFFLET_H3_VAE_SHARD", "yes", "vae_tp_shard"),
    ("DIFFLET_H3_VAE_DTYPE", "fp16", "default_vae_dtype_name")])
def test_decoder_settings_refuse_bad_values(monkeypatch, name, value, fn):
    from difflet.backends.neuron.minimax_h3 import vae

    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=name):
        getattr(vae, fn)()


def test_decoder_setting_defaults(monkeypatch):
    from difflet.backends.neuron.minimax_h3 import vae

    for name in ("DIFFLET_H3_VAE_BATCH", "DIFFLET_H3_VAE_SHARD", "DIFFLET_H3_VAE_DTYPE"):
        monkeypatch.delenv(name, raising=False)
    assert vae.vae_batch() == 1 and vae.vae_batch(default=2) == 2 and vae.vae_tp_shard() is True
    assert vae.default_vae_dtype() == torch.bfloat16
