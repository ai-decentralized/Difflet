"""MAGI-2's text encoder on the neuron device: Qwen3.5's first 62 layers as a pipeline over the
ranks, with the negative prompt's embedding cached on the device.

MAGI-2 conditions on ``hidden_states[-3]`` of Qwen3.5-27B's language model, the output of decoder
layer 61 (``difflet/models/magi2/conditioning.py``); the model here is
``difflet/models/magi2/modeling_qwen35_text.py``.

Split (32 ranks, about 1.6 GB of weights per rank):

* the embedding is vocab-parallel: rank ``r`` holds rows ``[r * 7760, (r + 1) * 7760)`` (79 MB);
  each rank looks up the ids it holds (zeros for the others) and one all-reduce sums them;
* the 62 layers are a pipeline of 31 stages of 2 layers: rank ``r < 31`` holds layers ``2r`` and
  ``2r + 1`` (``(linear, linear)`` for even ``r``, ``(linear, full)`` for odd ``r``, 1.5 GB);
  rank 31 holds none. Stage ``s`` runs on rank ``s`` while the others contribute zeros, and one
  all-reduce hands its output to every rank (adding zeros is exact, so this is a broadcast). One
  request is one sequence, so the stages run one after another: the encode time is the sum of
  the 31 stages and the 32 all-reduces;
* fewer ranks (CPU tests) get ``ceil(62 / world)`` layers each.

Tensor parallelism inside each layer would read 1/32 of every layer's weights per rank instead
of all of two layers, but Qwen3.5's head counts (24 query and 4 key/value heads, 16 key and 48
value heads in the delta rule) do not divide by 32, and the encode runs once per request (the
negative prompt is cached), so the pipeline is the simpler choice.

Shapes are static per length bucket (``BUCKETS``, powers of two from 64): a prompt of ``n``
tokens is right-padded to the smallest bucket ``>= n``. Every layer is causal and the padding is
masked out of the delta rule (``valid``), so the prompt rows are the unpadded prompt's. In
compile mode the embedding lookup and each layer are compiled blocks (``block_attrs``): one graph
per block class per bucket, three classes (lookup, linear attention, full attention).

``encode(prompt)`` returns the prompt rows ``[1, n, 5120]`` bf16 on the device, the same tensor
on every rank. ``negative_embedding()`` is computed once per process (at ``load``) and kept on
the device. ``encode_pair(prompt)`` returns both, as the reference's ``_encode_prompts``.
"""

from __future__ import annotations

import logging
import math
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from difflet.backends.neuron.core.application_base import TorchNeuronApplicationBase
from difflet.backends.neuron.core.checkpoint import CheckpointSlice
from difflet.models.magi2 import modeling_qwen35_text as mq

logger = logging.getLogger(__name__)

_PREFIX = "model.language_model."
#: Decoder layers MAGI-2 runs: ``hidden_states[-3]`` of 64 is the output of layer 61.
NUM_LAYERS = 62
#: Layers per rank at 31+ ranks.
LAYERS_PER_RANK = 2
#: Static sequence lengths (multiples of the delta rule's chunk of 64).
BUCKETS = (64, 128, 256, 512, 1024, 2048)


def bucket_for(n_tokens: int, buckets=BUCKETS) -> int:
    for bucket in buckets:
        if n_tokens <= bucket:
            return int(bucket)
    raise ValueError(
        f"MAGI-2 prompt of {n_tokens} tokens exceeds the largest text bucket ({buckets[-1]}); "
        "the reference allows 7000 (longer buckets need query-blocked full attention)"
    )


def layers_per_rank(world: int, num_layers: int = NUM_LAYERS) -> int:
    return max(LAYERS_PER_RANK, math.ceil(num_layers / max(1, int(world))))


def vocab_shard(vocab_size: int, rank: int, world: int) -> tuple[int, int]:
    """``(start, rows)`` of rank ``rank``'s embedding rows."""
    per = math.ceil(vocab_size / world)
    start = rank * per
    return start, max(0, min(per, vocab_size - start))


class VocabShardEmbedding(nn.Module):
    """Rows ``[start, start + rows)`` of the embedding; ids outside them give zero rows.

    ``start`` is a buffer, not a Python constant, so every rank traces the same graph (one NEFF
    for all ranks, not one per vocab shard)."""

    def __init__(self, start: int, rows: int, dim: int) -> None:
        super().__init__()
        self.rows = int(rows)
        self.register_buffer("start", torch.tensor(int(start), dtype=torch.int32), persistent=False)
        self.weight = nn.Parameter(torch.empty(self.rows, dim))

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        local = ids - self.start
        hit = (local >= 0) & (local < self.rows)
        local = torch.where(hit, local, torch.zeros_like(local))
        return F.embedding(local, self.weight) * hit.unsqueeze(-1).to(self.weight.dtype)


def _world_group():
    import torch.distributed as dist

    return dist.group.WORLD if dist.is_available() and dist.is_initialized() else None


def _all_reduce(tensor: torch.Tensor, group) -> torch.Tensor:
    if group is None:
        return tensor
    import torch.distributed._functional_collectives as fc

    out = fc.all_reduce(tensor, "sum", group)
    return out.wait() if isinstance(out, fc.AsyncCollectiveTensor) else out


class Magi2TextEncoderRank(nn.Module):
    """One rank's share: ``entry`` (its vocab shard) and ``stage`` (its layers).

    ``forward(ids [1, L] int32, valid [1, L], cos [L, 64], sin [L, 64]) -> [1, L, 5120]``, the
    same on every rank: eager orchestration around the compiled blocks, every rank issuing the
    same all-reduces in the same order (over ``group``; None runs one process alone).
    """

    def __init__(self, cfg: mq.Qwen35TextConfig, rank: int, world: int,
                 num_layers: int = NUM_LAYERS) -> None:
        super().__init__()
        self.rank, self.world = int(rank), int(world)
        start, rows = vocab_shard(cfg.vocab_size, self.rank, self.world)
        self.entry = nn.ModuleList([VocabShardEmbedding(start, rows, cfg.hidden_size)])
        per = layers_per_rank(self.world, num_layers)
        self.num_stages = math.ceil(num_layers / per)
        first = self.rank * per
        self.stage = mq.Qwen35TextLayers(cfg, first, max(0, min(per, num_layers - first)))
        self.group = None

    def forward(self, ids: torch.Tensor, valid: torch.Tensor, cos: torch.Tensor,
                sin: torch.Tensor) -> torch.Tensor:
        hidden = _all_reduce(self.entry[0](ids), self.group)
        for stage in range(self.num_stages):
            if stage == self.rank:
                part = hidden
                for layer in self.stage.layers:
                    part = layer(part, cos, sin, valid)
            else:
                part = torch.zeros_like(hidden)
            hidden = _all_reduce(part, self.group)
        return hidden


class NeuronMagi2TextEncoderApplication(TorchNeuronApplicationBase):
    """``model_path`` is ``<MAGI-2-preview>/text_encoder`` (weights and tokenizer)."""

    block_attrs = ("entry", "stage.layers")
    # Every rank reads its own layers and vocab rows; the rest of the checkpoint is skipped.
    skipped_checkpoint_prefixes = ("model.visual.", "mtp.", "lm_head.", _PREFIX)

    def __init__(self, *, model_path, parallel=None, dtype=torch.bfloat16,
                 exec_mode: str | None = None, device="neuron", buckets=BUCKETS,
                 num_layers: int = NUM_LAYERS, warm_negative: bool = True,
                 **kwargs: Any) -> None:
        super().__init__(model_path=model_path, parallel=parallel, dtype=dtype,
                         exec_mode=exec_mode, device=device, **kwargs)
        self.config = mq.Qwen35TextConfig.from_pretrained(self.model_path)
        self.buckets = tuple(sorted(int(b) for b in buckets))
        if any(b % mq.CHUNK for b in self.buckets):
            raise ValueError(f"text buckets must be multiples of {mq.CHUNK}: {self.buckets}")
        self.num_layers = int(num_layers)
        self.warm_negative = bool(warm_negative)
        self.tokenizer = None
        self._tables: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self._negative: dict[str, torch.Tensor] = {}
        self.timings: dict[str, float] = {}

    # ------------------------------------------------------------------ build / load

    def build_module(self) -> nn.Module:
        module = Magi2TextEncoderRank(self.config, self.rank, self.world_size, self.num_layers)
        if not module.stage.layers:  # a rank without layers compiles its lookup only
            self.block_attrs = ("entry",)
        return module

    def checkpoint_key(self, name: str) -> str:
        """``stage.layers.{j}.x`` -> ``model.language_model.layers.{first + j}.x``;
        ``entry.0.weight`` is a slice (``checkpoint_slices``)."""
        if name.startswith("stage.layers."):
            _, _, j, rest = name.split(".", 3)
            first = self.rank * layers_per_rank(self.world_size, self.num_layers)
            return f"{_PREFIX}layers.{first + int(j)}.{rest}"
        return name

    def checkpoint_slices(self):
        start, rows = vocab_shard(self.config.vocab_size, self.rank, self.world_size)
        return {"entry.0.weight": CheckpointSlice(f"{_PREFIX}embed_tokens.weight", 0, start, rows)}

    def get_example_inputs(self) -> tuple[torch.Tensor, ...]:
        return self._inputs(torch.zeros(1, 1, dtype=torch.int32), self.buckets[0], on_device=False)

    def warmup(self) -> None:
        self.module.group = _world_group()
        super().warmup()

    def load(self, *args: Any, **kwargs: Any) -> None:
        super().load(*args, **kwargs)
        self.module.group = _world_group()
        from difflet.models.magi2.conditioning import load_tokenizer

        self.tokenizer = load_tokenizer(self.model_path)
        if self.warm_negative:
            self.negative_embedding()

    # ------------------------------------------------------------------ encode

    def _rope(self, length: int) -> tuple[torch.Tensor, torch.Tensor]:
        tables = self._tables.get(length)
        if tables is None:
            cos, sin = mq.rope_tables(self.config, length, self.dtype)
            tables = (cos.to(self.device), sin.to(self.device))
            self._tables[length] = tables
        return tables

    def _inputs(self, ids: torch.Tensor, length: int, *, on_device: bool = True):
        n = ids.shape[-1]
        padded = torch.zeros(1, length, dtype=torch.int32)
        padded[0, :n] = ids.reshape(-1).to(torch.int32)
        valid = (torch.arange(length) < n).to(self.dtype)[None]
        if not on_device:
            cos, sin = mq.rope_tables(self.config, length, self.dtype)
            return padded, valid, cos, sin
        cos, sin = self._rope(length)
        return padded.to(self.device), valid.to(self.device), cos, sin

    def tokenize(self, prompt: str) -> torch.Tensor:
        from difflet.models.magi2.conditioning import tokenize

        if self.tokenizer is None:
            raise RuntimeError(f"{type(self).__name__}.load() first")
        return tokenize(self.tokenizer, prompt)["input_ids"]

    def _sync(self) -> None:
        if self.device.type == "neuron":
            torch.neuron.synchronize()

    @torch.no_grad()
    def encode_ids(self, ids: torch.Tensor) -> torch.Tensor:
        """``ids [1, n]`` -> ``[1, n, 5120]`` on the device (every rank)."""
        n = int(ids.shape[-1])
        if n < 1:
            raise ValueError("MAGI-2 prompt must produce at least one token")
        hidden = self(*self._inputs(ids, bucket_for(n, self.buckets)))
        return hidden[:, :n]

    def encode(self, prompt: str) -> torch.Tensor:
        start = time.perf_counter()
        out = self.encode_ids(self.tokenize(prompt))
        self._sync()
        self.timings["prompt_encode_s"] = time.perf_counter() - start
        return out

    def negative_embedding(self, prompt: str | None = None) -> torch.Tensor:
        """The negative prompt's embedding, encoded once per process and kept on the device."""
        from difflet.models.magi2.conditioning import negative_prompt

        prompt = negative_prompt() if prompt is None else prompt
        cached = self._negative.get(prompt)
        if cached is None:
            start = time.perf_counter()
            cached = self.encode_ids(self.tokenize(prompt))
            self._sync()
            self.timings["negative_encode_s"] = time.perf_counter() - start
            self._negative[prompt] = cached
        return cached

    def encode_pair(self, prompt: str, negative: str | None = None):
        """``(context [1, Lc, 5120], context_null [1, Ln, 5120])`` on the device, unpadded."""
        return self.encode(prompt), self.negative_embedding(negative)

    def release(self) -> None:
        """Drop the weights and the cached embeddings from the device."""
        self.module = None
        self.is_loaded = False
        self._negative.clear()
        self._tables.clear()
        import gc

        gc.collect()
        if self.device.type == "neuron":
            torch.neuron.empty_cache()


__all__ = [
    "BUCKETS",
    "Magi2TextEncoderRank",
    "NeuronMagi2TextEncoderApplication",
    "VocabShardEmbedding",
    "bucket_for",
    "layers_per_rank",
    "vocab_shard",
]
