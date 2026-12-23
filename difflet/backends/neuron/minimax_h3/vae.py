"""Neuron application for MiniMax-H3's video VAE decoder (a 36-block ViT, about 2.4B params).

The module is ``_HostVideoDecoder`` (``difflet/models/minimax_h3/host_components.py``):
``post_quant_conv`` then ``MiniMaxH3VideoViTDecoder3d``, with the checkpoint's own keys; the
encoder half is skipped. It decodes one fixed tile per call, the official 256 px tile of 7
latent frames (``(1, 24, 7, 16, 16)``, 1792 patch tokens + 4 registers + 1 cls), which
``decode_minimax_h3_video`` (``pipeline.py``) stitches into the clip; every request shape uses
that one tile shape, so the warm-up compiles everything a request needs.

Neuron-specific, as on Trainium: the token sequence is padded to a multiple of 128 with a key
mask (``sequence_alignment=128``), and ``_NeuronH3VaeAttnProcessor`` attends through
``difflet.ops.attention`` with the mask lowered to per-query key bounds (the bounded flash
kernel), after the q/k RMS norms in fp32 as the reference processor computes them. The 36
identical blocks compile into one shared graph; the patch projection, registers, RoPE, output
norm and unpatchify stay eager.

Precision: ``dtype`` is the weights' and the blocks' activation dtype (bf16 by default, fp32
accepted); the block norms run in fp32 as in the reference, and the caller gets fp32 frames.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import queue
import threading
import time
from pathlib import Path
from typing import Any

import torch

from difflet.backends.neuron.core.application_base import TorchNeuronApplicationBase
from difflet.backends.neuron.core.checkpoint import CheckpointSlice

#: The official decode tile: 7 latent frames x 256 px (16 latents at /16).
TILE_LATENT_SHAPE = (1, 24, 7, 16, 16)
SEQUENCE_ALIGNMENT = 128


class _NeuronH3VaeAttnProcessor:
    """The reference ``MiniMaxH3VideoAttnProcessor`` with the attention through
    ``difflet.ops.attention`` and the padding mask as key bounds."""

    def __init__(self) -> None:
        from difflet.models.minimax_h3.modeling_vae import apply_h3_video_rotary
        from difflet.ops import attention

        self._attention = attention
        self._rotary = apply_h3_video_rotary

    def __call__(self, attn, hidden_states, rotary_emb=None, attention_mask=None):
        dtype = hidden_states.dtype
        query = attn.to_q(hidden_states).unflatten(2, (attn.heads, -1))
        key = attn.to_k(hidden_states).unflatten(2, (attn.heads, -1))
        value = attn.to_v(hidden_states).unflatten(2, (attn.heads, -1))
        query = attn.norm_q(query.float()).to(dtype)
        key = attn.norm_k(key.float()).to(dtype)
        query = self._rotary(query, rotary_emb)
        key = self._rotary(key, rotary_emb)
        q, k, v = (t.transpose(1, 2) for t in (query, key, value))
        batch, heads, length, head_dim = q.shape
        kwargs = {}
        if attention_mask is not None:
            count = attention_mask.sum(dim=-1, keepdim=True).to(torch.int32)
            bound_max = (count[:, None, None, :].expand(batch, heads, length, 1)
                         .reshape(batch * heads, length, 1).contiguous())
            kwargs = {"bound_min": torch.zeros_like(bound_max), "bound_max": bound_max}
        out = self._attention(
            q.reshape(batch * heads, length, head_dim),
            k.reshape(batch * heads, length, head_dim),
            v.reshape(batch * heads, length, head_dim),
            scale=1.0 / math.sqrt(head_dim), causal=False, tp_q=True, tp_k=True, tp_out=False,
            **kwargs,
        )
        out = out.reshape(batch, heads, length, head_dim).transpose(1, 2).flatten(2, 3).to(dtype)
        return attn.to_out[0](out.contiguous())


class _NeuronH3VaeTPSwiGLU(torch.nn.Module):
    """The decoder's SwiGLU (``ff.net.0.proj`` fused ``[hidden; gate]`` rows, both with bias)
    split into column-parallel ``up_proj``/``gate_proj`` and a row-parallel ``down_proj``."""

    def __init__(self, dim: int, inner: int) -> None:
        from difflet.ops import ColumnParallelLinear, RowParallelLinear

        super().__init__()
        self.up_proj = ColumnParallelLinear(dim, inner, bias=True, gather_output=False)
        self.gate_proj = ColumnParallelLinear(dim, inner, bias=True, gather_output=False)
        self.down_proj = RowParallelLinear(inner, dim, bias=True, input_is_parallel=True,
                                           reduce_dtype=torch.float32)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.down_proj(
            self.up_proj(hidden_states) * torch.nn.functional.silu(self.gate_proj(hidden_states))
        )


def _shard_decoder_block(block, tp: int) -> None:
    """Head-shard one ViT block over the TP group: q/k/v column-parallel (the q/k RMS norms
    are per head and weightless), the output projection row-parallel, the SwiGLU split."""
    from difflet.ops import ColumnParallelLinear, RowParallelLinear

    attn = block.attn
    if int(attn.heads) % tp:
        raise ValueError(f"the H3 video VAE has {attn.heads} heads, not divisible by tp={tp}")
    attn.heads = int(attn.heads) // tp
    for name in ("to_q", "to_k", "to_v"):
        linear = getattr(attn, name)
        setattr(attn, name, ColumnParallelLinear(linear.in_features, linear.out_features,
                                                 bias=linear.bias is not None,
                                                 gather_output=False))
    out = attn.to_out[0]
    attn.to_out[0] = RowParallelLinear(out.in_features, out.out_features,
                                       bias=out.bias is not None, input_is_parallel=True,
                                       reduce_dtype=torch.float32)
    up = block.ff.net[0].proj
    block.ff = _NeuronH3VaeTPSwiGLU(up.in_features, up.out_features // 2)


class _NeuronH3VideoDecoder(torch.nn.Module):
    def __init__(self, cfg: dict[str, Any], *, tp_shard: bool = False) -> None:
        super().__init__()
        from difflet.models.minimax_h3.host_components import _HostVideoDecoder

        inner = _HostVideoDecoder(cfg, sequence_alignment=SEQUENCE_ALIGNMENT)
        self.post_quant_conv = inner.post_quant_conv
        self.decoder = inner.decoder
        from difflet.backends.neuron.minimax_h3.transformer import _give_fp32_host_storage

        processor = _NeuronH3VaeAttnProcessor()
        tp = _tp_size() if tp_shard else 1
        for block in self.decoder.transformer_blocks:
            if tp > 1:
                _shard_decoder_block(block, tp)
            block.attn.set_processor(processor)
            # The blocks call these norms on fp32 activations (the reference's precision), so
            # their weights stay fp32 whatever the application dtype.
            _give_fp32_host_storage(block.norm1)
            _give_fp32_host_storage(block.norm2)

    def forward(self, latents: torch.Tensor) -> torch.Tensor:
        latents = latents.to(self.post_quant_conv.weight.dtype)
        return self.decoder(self.post_quant_conv(latents)).float()


def _tp_size() -> int:
    from difflet.models.minimax_h3.modeling_minimax_h3_tp import _safe_tp_size

    return _safe_tp_size()


class NeuronMiniMaxH3VideoVaeApplication(TorchNeuronApplicationBase):
    """The H3 video decoder, one tile per call. ``model_path`` is ``<model>/vae``.

    Under the DiT's mesh (a process holds one), by default every rank loads the whole decoder
    and decodes its own tiles (``decode_video_on_ranks``). ``tp_shard=True`` head-shards the
    36 ViT blocks over the TP group instead (a quarter of the HBM at tp4): the ranks of a TP
    group decode the same tile together and the groups split the tiles."""

    block_attrs = ("decoder.transformer_blocks",)
    skipped_checkpoint_prefixes = ("encoder.", "quant_conv.")

    def __init__(self, *, model_path, parallel=None, dtype=torch.bfloat16,
                 exec_mode: str | None = None, device="neuron", tp_shard: bool = False,
                 **kwargs: Any) -> None:
        super().__init__(model_path=model_path, parallel=parallel, dtype=dtype,
                         exec_mode=exec_mode, device=device, **kwargs)
        self.tp_shard = bool(tp_shard) and int(getattr(self.parallel, "tp_degree", 1) or 1) > 1
        if self.dtype not in (torch.bfloat16, torch.float32):
            raise ValueError(f"the H3 video VAE runs in bf16 or fp32, got {self.dtype}")
        # Under the DiT's mesh (TP, or TP x Ulysses CP) every rank holds the whole decoder and
        # decodes its own tiles; there is nothing to shard, so only DP is refused.
        if int(getattr(self.parallel, "dp_degree", 1) or 1) > 1:
            raise NotImplementedError("the H3 video VAE has no data parallelism")
        with open(Path(str(self.model_path)) / "config.json", encoding="utf-8") as handle:
            self.vae_config = json.load(handle)

    def build_module(self) -> torch.nn.Module:
        return _NeuronH3VideoDecoder(self.vae_config, tp_shard=self.tp_shard)

    def checkpoint_key(self, name: str) -> str:
        return name.replace(".ff.down_proj.", ".ff.net.2.")

    def checkpoint_slices(self) -> dict[str, CheckpointSlice]:
        """With ``tp_shard``: ``up_proj`` = rows ``[0, inner)`` and ``gate_proj`` = rows
        ``[inner, 2 inner)`` of every fused ``ff.net.0.proj`` weight and bias."""
        if not self.tp_shard:
            return {}
        dim = int(self.vae_config["decoder_num_attention_heads"]) * int(
            self.vae_config["decoder_attention_head_dim"])
        inner = dim * int(self.vae_config["decoder_ffn_mult"])
        slices = {}
        for i in range(int(self.vae_config["decoder_num_layers"])):
            prefix = f"decoder.transformer_blocks.{i}.ff"
            for kind in ("weight", "bias"):
                source = f"{prefix}.net.0.proj.{kind}"
                slices[f"{prefix}.up_proj.{kind}"] = CheckpointSlice(source, 0, 0, inner)
                slices[f"{prefix}.gate_proj.{kind}"] = CheckpointSlice(source, 0, inner, inner)
        return slices

    def tile_groups(self, rank: int, world: int) -> tuple[int, int, bool]:
        """``(group, groups, writer)`` for ``decode_video_on_ranks``: each TP group decodes a
        tile together when sharded (its first rank saves it), every rank alone otherwise."""
        if not self.tp_shard:
            return rank, world, True
        tp = int(self.parallel.tp_degree)
        return rank // tp, world // tp, rank % tp == 0

    def get_example_inputs(self) -> tuple[torch.Tensor, ...]:
        gen = torch.Generator().manual_seed(0)
        return (torch.randn(TILE_LATENT_SHAPE, generator=gen),)


#: ``DIFFLET_H3_VAE_TIMING=1``: per-stage timers for the video decode (measurement only; the device is
#: synchronized between stages, so a timed decode is slightly slower than an untimed one).
_TIMING = os.environ.get("DIFFLET_H3_VAE_TIMING", "0") == "1"
_TIMES: dict[str, float] = {}


def _sync() -> None:
    neuron = getattr(torch, "neuron", None)
    if neuron is not None and hasattr(neuron, "synchronize"):
        neuron.synchronize()


def _add(name: str, seconds: float) -> None:
    _TIMES[name] = _TIMES.get(name, 0.0) + seconds


#: ``DIFFLET_H3_VAE_SHARD``: ``1`` (default) head-shards the video decoder over the TP group (the
#: groups split the tiles); ``0`` puts the whole decoder on every rank (every rank a group: no
#: collectives in the decode, the decoder's full weights on every rank).
VAE_SHARD_ENV = "DIFFLET_H3_VAE_SHARD"
#: ``DIFFLET_H3_VAE_BATCH``: tiles per decoder call; default 2 for a head-sharded decoder (two
#: tiles per call amortize the per-block all-reduces) and 1 for a whole one (already
#: compute-bound, and padding would unbalance the groups). A group's last call is padded with
#: copies of its last tile, so every call has the same shape (one compiled graph).
VAE_BATCH_ENV = "DIFFLET_H3_VAE_BATCH"


def vae_batch(default: int = 1) -> int:
    raw = os.environ.get(VAE_BATCH_ENV, str(default)).strip()
    if not raw.isdigit() or int(raw) < 1:
        raise ValueError(f"{VAE_BATCH_ENV} must be a positive integer, got {raw!r}")
    return int(raw)


#: ``DIFFLET_H3_VAE_DTYPE``: the video decoder's dtype where no caller sets it: ``bf16`` (default:
#: bf16 weights and block activations, the block norms and the TP reductions in fp32) or ``fp32``.
VAE_DTYPE_ENV = "DIFFLET_H3_VAE_DTYPE"


def default_vae_dtype_name() -> str:
    raw = os.environ.get(VAE_DTYPE_ENV, "bf16").strip()
    if raw not in ("bf16", "fp32"):
        raise ValueError(f"{VAE_DTYPE_ENV} must be bf16 or fp32, got {raw!r}")
    return raw


def default_vae_dtype() -> torch.dtype:
    return torch.bfloat16 if default_vae_dtype_name() == "bf16" else torch.float32


def vae_tp_shard() -> bool:
    raw = os.environ.get(VAE_SHARD_ENV, "1").strip()
    if raw not in ("0", "1"):
        raise ValueError(f"{VAE_SHARD_ENV} must be 0 or 1, got {raw!r}")
    return raw == "1"


def _peak_hbm_gib() -> float | None:
    neuron = getattr(torch, "neuron", None)
    if neuron is None or not hasattr(neuron, "max_memory_allocated"):
        return None
    return neuron.max_memory_allocated() / 2**30


class _Mark(torch.nn.Module):
    """Runs ``inner`` unchanged and records a synchronized timestamp before or after it."""

    def __init__(self, inner: torch.nn.Module, marks: dict, key: str, *, before: bool) -> None:
        super().__init__()
        self.inner, self._marks, self._key, self._before = inner, marks, key, before

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        if self._before:
            _sync()
            self._marks[self._key] = time.perf_counter()
        out = self.inner(*args, **kwargs)
        if not self._before:
            _sync()
            self._marks[self._key] = time.perf_counter()
        return out


class DeviceTileDecoder:
    """``decode_minimax_h3_video``'s decoder callable on the device: a host tile in, host fp32
    frames out."""

    def __init__(self, app: NeuronMiniMaxH3VideoVaeApplication) -> None:
        self.app = app
        self.config = app.vae_config
        self._marks: dict[str, float] = {}
        #: False on the ranks whose decoded tiles nobody uses (a sharded group's non-writers):
        #: the call then skips the copy to the host and returns None.
        self.download = True
        if _TIMING:
            # Eager wrappers around the first and last (compiled) block mark where the blocks
            # start and end; hooks on a compiled block could be traced into its graph.
            blocks = app.module.decoder.transformer_blocks
            blocks[0] = _Mark(blocks[0], self._marks, "blocks_in", before=True)
            blocks[-1] = _Mark(blocks[-1], self._marks, "blocks_out", before=False)

    def __call__(self, tile: torch.Tensor) -> torch.Tensor:
        if not _TIMING:
            out = self.app(tile.float().contiguous().to(self.app.device))
            return out.cpu() if self.download else None
        t0 = time.perf_counter()
        x = tile.float().contiguous().to(self.app.device)
        _sync()
        t1 = time.perf_counter()
        out = self.app(x)
        _sync()
        t2 = time.perf_counter()
        host = out.cpu() if self.download else None
        t3 = time.perf_counter()
        _add("tiles", 1)
        _add("upload", t1 - t0)
        _add("eager_pre", self._marks["blocks_in"] - t1)
        _add("blocks", self._marks["blocks_out"] - self._marks["blocks_in"])
        _add("eager_post", t2 - self._marks["blocks_out"])
        _add("download", t3 - t2)
        return host

    def decode_batch(self, tiles: list[torch.Tensor]) -> list[torch.Tensor]:
        """Several tiles in one call: stacked on the batch dim (every tile is one
        ``TILE_LATENT_SHAPE`` sample), split back into one host tensor per tile."""
        batch = len(tiles)
        if batch == 1:
            return [self(tiles[0])]
        stacked = torch.cat([t.float() for t in tiles], dim=0).contiguous()
        out = self(stacked)
        if _TIMING:
            _add("tiles", batch - 1)  # __call__ counted the call as one tile
        if out is None:
            return [None] * batch
        return [out[i:i + 1] for i in range(batch)]




def video_tiles(normalized_latents: torch.Tensor, *, latents_mean, latents_std,
                clip_length: int = 17, token_drop: int = 3,
                temporal_compression_ratio: int = 4, spatial_compression_ratio: int = 16,
                tile_sample_size: int = 256, tile_min_overlap: int = 64) -> list[torch.Tensor]:
    """The latent tiles ``decode_minimax_h3_video`` (same arguments, without the decoder)
    hands its decoder, in its call order, without decoding or stitching anything.

    Its chunking and tiling arithmetic, repeated here so the decode it shares with the
    Trainium video_vae stage stays as it is; ``test_video_tiles_are_the_decodes_tiles`` pins
    the two equal.
    """
    from difflet.models.minimax_h3.pipeline import _split_tiles

    mean = torch.tensor(latents_mean, dtype=torch.float32).view(1, -1, 1, 1, 1)
    std = torch.tensor(latents_std, dtype=torch.float32).view(1, -1, 1, 1, 1)
    latents = normalized_latents.float() * std + mean
    chunk = math.ceil(clip_length / temporal_compression_ratio)
    overlap = (-token_drop) % chunk
    s = spatial_compression_ratio
    ys, y_lengths, _ = _split_tiles(latents.shape[-2] * s, tile_size=tile_sample_size,
                                    min_overlap=tile_min_overlap, alignment=s)
    xs, x_lengths, _ = _split_tiles(latents.shape[-1] * s, tile_size=tile_sample_size,
                                    min_overlap=tile_min_overlap, alignment=s)
    num_tokens = latents.shape[2] + token_drop
    pad = (-num_tokens) % chunk
    num_chunks = (num_tokens + pad) // chunk - int(token_drop > 0)
    if pad:
        latents = torch.cat([latents, latents[:, :, -1:].repeat(1, 1, pad, 1, 1)], dim=2)
    tiles = []
    for index in range(num_chunks):
        clip = latents[:, :, index * chunk : index * chunk + chunk + overlap]
        for y, height in zip(ys, y_lengths):
            for x, width in zip(xs, x_lengths):
                tiles.append(clip[..., y // s : y // s + height // s, x // s : x // s + width // s])
    return tiles


def _shared_tile_path(scratch: Path, rank: int) -> Path:
    """Where tile group ``rank``'s writer leaves its tiles: host shared memory (``/dev/shm``)
    when the host has it, else ``scratch``; named after ``scratch``'s full path, so concurrent
    decodes (distinct scratch dirs) never share a file."""
    shm = Path("/dev/shm")
    base = shm if shm.is_dir() and os.access(shm, os.W_OK) else scratch
    base.mkdir(parents=True, exist_ok=True)
    tag = hashlib.sha1(str(scratch.resolve()).encode()).hexdigest()[:16]
    return base / f"difflet-h3-tiles-{tag}-rank{rank}"


def _write_shared_tiles(tiles: dict[int, torch.Tensor], path: Path) -> None:
    """The tiles' raw bytes back to back in ``<path>.bin`` and their layout in ``<path>.json``
    (written last, by rename, so a reader never sees a partial layout)."""
    import numpy as np

    layout, offset = [], 0
    for index in sorted(tiles):
        tile = tiles[index]
        nbytes = tile.numel() * tile.element_size()
        layout.append([index, list(tile.shape), str(tile.dtype).removeprefix("torch."), offset,
                       nbytes])
        offset += nbytes
    data = path.with_suffix(".bin")
    if offset:
        buffer = np.memmap(data, dtype=np.uint8, mode="w+", shape=(offset,))
        for index, _, _, start, nbytes in layout:
            buffer[start:start + nbytes] = (
                tiles[index].contiguous().reshape(-1).view(torch.uint8).numpy())
        buffer.flush()
        del buffer
    partial = path.with_suffix(".json.partial")
    partial.write_text(json.dumps(layout))
    partial.rename(path.with_suffix(".json"))


def _read_shared_tiles(path: Path) -> dict[int, torch.Tensor]:
    """``_write_shared_tiles``'s tiles as views of the mapped file (no copy); the files are
    unlinked at once, the mapping keeps the pages until the views are gone."""
    import numpy as np

    layout_file, data = path.with_suffix(".json"), path.with_suffix(".bin")
    layout = json.loads(layout_file.read_text())
    layout_file.unlink()
    if not layout:
        return {}
    total = layout[-1][3] + layout[-1][4]
    buffer = np.memmap(data, dtype=np.uint8, mode="r+", shape=(total,))
    data.unlink()
    tiles = {}
    for index, shape, dtype, start, nbytes in layout:
        dt = getattr(torch, dtype)
        count = nbytes // torch.empty((), dtype=dt).element_size()
        tiles[index] = torch.frombuffer(buffer, dtype=dt, count=count, offset=start).view(shape)
    return tiles


class _StitchThread:
    """``decode_minimax_h3_video`` on a host thread, fed the decoded tiles in call order as the
    device produces them: the blending and stitching overlap the device decode."""

    _STOP = object()

    def __init__(self, latents: torch.Tensor, kwargs: dict) -> None:
        from difflet.models.minimax_h3.pipeline import decode_minimax_h3_video

        self._tiles: queue.Queue = queue.Queue()
        self.video: torch.Tensor | None = None
        self.error: BaseException | None = None

        def next_tile(_tile: torch.Tensor) -> torch.Tensor:
            item = self._tiles.get()
            if item is self._STOP:
                raise RuntimeError("the video decode stopped before its last tile")
            return item

        def run() -> None:
            try:
                self.video = decode_minimax_h3_video(next_tile, latents, **kwargs)
            except BaseException as error:  # re-raised by result()
                self.error = error

        self._thread = threading.Thread(target=run, name="h3-vae-stitch", daemon=True)
        self._thread.start()

    def put(self, tile: torch.Tensor) -> None:
        self._tiles.put(tile)

    def abort(self) -> None:
        self._tiles.put(self._STOP)
        self._thread.join()

    def result(self) -> torch.Tensor:
        self._thread.join()
        if self.error is not None:
            raise self.error
        return self.video


def decode_video_on_ranks(decoder, latents: torch.Tensor, cfg: dict, *, rank: int, world: int,
                          scratch_dir, device, writer: bool = True) -> torch.Tensor | None:
    """``decode_minimax_h3_video`` with its tiles spread over the ranks, each holding a decoder.

    The decode calls its decoder once per tile in a fixed order (``video_tiles``, the same on
    every rank: the latents are), so group ``rank`` decodes the tiles ``i % world == rank``,
    ``vae_batch()`` per call, and rank 0 runs the decode with a decoder that replays the decoded
    tiles in order, which does the official blending and stitching.

    One group: rank 0 decoded every tile itself, in call order, so the stitch runs on a host
    thread beside the device decode. Several groups: each other group's writer leaves its
    tiles in host shared memory (``_shared_tile_path``, named after ``scratch_dir``; the
    directory itself is used only without ``/dev/shm``), a collective makes rank 0 wait for
    them, and rank 0 maps them without a copy. Returns the video on rank 0, None elsewhere.

    ``rank``/``world`` are tile groups: with a TP-sharded decoder every rank of a group runs
    the group's tiles (the TP collectives need them all) and only its ``writer`` keeps them;
    the others skip the copy to the host.
    """
    import torch.distributed as dist

    from difflet.models.minimax_h3.pipeline import decode_minimax_h3_video

    kwargs = dict(latents_mean=cfg["latents_mean"], latents_std=cfg["latents_std"],
                  clip_length=int(cfg["clip_length"]), token_drop=int(cfg["token_drop"]))
    tiles = video_tiles(latents, **kwargs)
    dump = os.environ.get("DIFFLET_H3_VAE_DUMP")
    if dump and rank == 0 and writer:
        Path(dump).mkdir(parents=True, exist_ok=True)
        torch.save({"latents": latents.detach().cpu(), "cfg": dict(cfg)}, Path(dump) / "latents.pt")
    scratch = Path(scratch_dir)
    _TIMES.clear()
    t_start = time.perf_counter()
    sharded = bool(getattr(getattr(decoder, "app", None), "tp_shard", False))
    batch = vae_batch(default=2 if sharded else 1) if hasattr(decoder, "decode_batch") else 1
    indices = [i for i in range(len(tiles)) if i % world == rank]
    # One group: rank 0 decodes every tile in call order, so the host stitch runs beside the
    # device decode instead of after it.
    stitch = _StitchThread(latents, kwargs) if world == 1 and rank == 0 and writer else None
    if hasattr(decoder, "download"):
        decoder.download = writer
    mine: dict[int, torch.Tensor] = {}
    try:
        for start in range(0, len(indices), batch):
            chunk = indices[start:start + batch]
            if batch == 1:
                outs = [decoder(tiles[chunk[0]])]
            else:
                padded = chunk + [chunk[-1]] * (batch - len(chunk))
                outs = decoder.decode_batch([tiles[i] for i in padded])[:len(chunk)]
            for index, out in zip(chunk, outs):
                if stitch is not None:
                    stitch.put(out)
                elif writer:
                    mine[index] = out
        if not writer:
            _sync()
    except BaseException:
        if stitch is not None:
            stitch.abort()
        raise
    finally:
        if hasattr(decoder, "download"):
            decoder.download = True
    t_tiles = time.perf_counter()
    if world > 1 and writer and rank != 0:
        # The other groups' writers hand their tiles to rank 0 through host shared memory: raw
        # bytes in one file per writer (rank 0 maps them, no copy), the layout in a small json.
        _write_shared_tiles(mine, _shared_tile_path(scratch, rank))
    t_saved = time.perf_counter()
    if world > 1 and dist.is_initialized() and dist.get_world_size() > 1:
        done = torch.ones(1, device=device)
        dist.all_reduce(done)
        if device.type == "neuron":
            torch.neuron.synchronize()
    t_barrier = time.perf_counter()

    def report(**extra: float) -> None:
        if not _TIMING:
            return
        n = int(_TIMES.get("tiles", 0))
        stages = ", ".join(f"{k} {_TIMES.get(k, 0.0):.2f}s" for k in
                           ("upload", "eager_pre", "blocks", "eager_post", "download"))
        rest = ", ".join(f"{k} {v:.2f}s" for k, v in extra.items())
        global_rank = dist.get_rank() if dist.is_initialized() else 0
        peak = _peak_hbm_gib()
        print(f"[h3-vae-timing] rank {global_rank} (group {rank}/{world}, writer {writer}): "
              f"{n} tiles in {t_tiles - t_start:.2f}s ({stages}); save {t_saved - t_tiles:.2f}s, "
              f"barrier {t_barrier - t_saved:.2f}s, {rest}; peak HBM "
              f"{'n/a' if peak is None else f'{peak:.2f} GiB'}; scratch {scratch}", flush=True)

    if rank != 0 or not writer:
        report()
        return None
    if stitch is not None:
        t_loaded = time.perf_counter()
        video = stitch.result()  # the stitch has run beside the decode; its tail is left
    else:
        decoded = dict(mine)
        for r in range(1, world):
            decoded.update(_read_shared_tiles(_shared_tile_path(scratch, r)))
        t_loaded = time.perf_counter()
        order = iter(range(len(tiles)))
        video = decode_minimax_h3_video(lambda tile: decoded[next(order)], latents, **kwargs)
    t_done = time.perf_counter()
    if dump:
        torch.save(video, Path(dump) / "video.pt")
    report(load=t_loaded - t_barrier, stitch=t_done - t_loaded, total=t_done - t_start)
    return video


__all__ = [
    "DeviceTileDecoder",
    "decode_video_on_ranks",
    "default_vae_dtype",
    "default_vae_dtype_name",
    "vae_batch",
    "vae_tp_shard",
    "video_tiles",
    "NeuronMiniMaxH3VideoVaeApplication",
    "TILE_LATENT_SHAPE",
]
