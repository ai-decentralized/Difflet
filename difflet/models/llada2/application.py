"""LLaDA2 text-generation application: tokenizer + model + step-level batching scheduler.

    app = LLaDA2Application("/path/to/LLaDA2.0-mini", backend="cpu", slots=8)
    app.load()
    outs = app.generate(["What is 2 + 3?", [{"role": "user", "content": "Hi"}]], max_new_tokens=256)
    outs[0]["text"]

`generate` runs a batch offline: all prompts are submitted at once, at most `slots` are in flight.
new_scheduler() gives the same scheduler to a caller that drives it step by step (submit / step).

Neuron (Trainium) with tensor parallelism: launch one process per NeuronCore with torchrun
(`torchrun --nproc-per-node 4 ...`, backend="neuron"); load() binds the core, joins the process
group and the TP mesh, and loads this rank's shard. Rank 0 runs the scheduler and broadcasts every
forward's inputs (lockstep.py); the other ranks call follow() until rank 0 calls close().
The model is wrapped in torch.compile(backend="neuron", dynamic=False), one graph per (slots, block,
s_max), which load() compiles, and the routed experts run on nkilib's moe_tkg kernel.

A static graph can compile without an error and still return wrong tokens: at 16 slots LLaDA2.0-mini
did (neuronx-cc 2.28). load() therefore refuses a compiled Neuron configuration whose outputs nobody
has checked (NEURON_VALIDATED); allow_unvalidated_shape=True overrides that to check a new one.
"""

from __future__ import annotations

import os
from typing import Any

import torch

from .config import EOS_ID, MASK_ID
from .scheduler import BlockDiffusionScheduler, TextRequest
from .weights import load_llada2

_DEVICES = {"cpu": "cpu", "neuron": "neuron"}

# (tp, block, slots, s_max) whose compiled outputs were scored on GSM8K on a trn2.3xlarge.
NEURON_VALIDATED = {(4, 32, 8, 1024), (4, 32, 8, 2048), (4, 32, 12, 2048)}


def check_neuron_shape(tp: int, block: int, slots: int, s_max: int) -> None:
    """Refuse a compiled configuration whose outputs were not checked on the device."""
    if (tp, block, slots, s_max) not in NEURON_VALIDATED:
        known = ", ".join(
            f"tp={t} block={b} slots={r} s_max={s}" for t, b, r, s in sorted(NEURON_VALIDATED)
        )
        raise ValueError(
            f"LLaDA2 on neuron: tp={tp} block={block} slots={slots} s_max={s_max} has not been "
            "validated, and a miscompiled graph returns wrong tokens without an error. Validated: "
            f"{known}. Pass allow_unvalidated_shape=True to run it anyway and check its outputs."
        )


class LLaDA2Application:
    def __init__(
        self,
        model_path: str,
        parallel: Any = None,
        dtype=torch.bfloat16,
        shape: Any = None,
        *,
        backend: str = "cpu",
        slots: int = 8,
        s_max: int = 2048,
        block: int = 32,
        tau: float = 0.95,
        max_new_tokens: int = 512,
        temperature: float = 0.0,
        force_text: str | None = None,
        force_new: int = 32,
        n_layers: int | None = None,
        compile: bool | None = None,
        moe_kernel: str | None = None,
        attention: str = "mask",
        allow_unvalidated_shape: bool = False,
        **kwargs,
    ):
        if kwargs:
            raise TypeError(f"unknown LLaDA2Application options: {sorted(kwargs)}")
        if backend not in _DEVICES:
            raise ValueError(f"LLaDA2 runs on {sorted(_DEVICES)}, not {backend!r}")
        self.model_path, self.parallel, self.dtype, self.backend = (
            model_path,
            parallel,
            dtype,
            backend,
        )
        self.slots, self.s_max, self.block, self.tau = slots, s_max, block, tau
        self.max_new_tokens, self.temperature = max_new_tokens, temperature
        self.force_text, self.force_new, self.n_layers = force_text, force_new, n_layers
        self.use_compile = (backend == "neuron") if compile is None else compile
        if moe_kernel not in (None, "nki", "reference"):
            raise ValueError(f"moe_kernel must be None, 'nki' or 'reference', not {moe_kernel!r}")
        # None: the backend's kernel where there is one (neuron), else the torch reference
        self.moe_kernel = moe_kernel or ("nki" if backend == "neuron" else "reference")
        self.allow_unvalidated_shape = allow_unvalidated_shape
        if attention not in ("mask", "bounds"):
            raise ValueError(f"attention must be 'mask' or 'bounds', not {attention!r}")
        self.attention = attention  # LLaDA2Model.attention_mode
        self.model = self.tokenizer = self.cfg = None
        self.rank, self.world, self.lockstep = 0, 1, None

    def load(self) -> None:
        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        self.mask_id = self.tokenizer.convert_tokens_to_ids("<|mask|>")
        if self.mask_id is None or self.mask_id == self.tokenizer.unk_token_id:
            self.mask_id = MASK_ID
        self.eos_id = (
            self.tokenizer.eos_token_id if self.tokenizer.eos_token_id is not None else EOS_ID
        )
        import torch.distributed as dist

        tp = 1
        if (
            self.backend == "cpu"
            and int(os.environ.get("WORLD_SIZE", "1")) > 1
            and not dist.is_initialized()
        ):
            dist.init_process_group("gloo")  # CPU replicas: tests of the multi-rank protocol
        if self.backend == "neuron":
            from difflet import ops
            from difflet.backends.neuron.runtime import create_backend
            from difflet.pipeline.parallel_mesh import MeshSpec

            create_backend().prepare_runtime(None)  # bind the core, NEFF cache, process group
            tp = dist.get_world_size() if dist.is_initialized() else 1
            if self.use_compile and not self.allow_unvalidated_shape:
                check_neuron_shape(tp, self.block, self.slots, self.s_max)
            ops.init_parallel_mesh(MeshSpec(dp=1, cfg=1, cp=1, tp=tp))
        if dist.is_initialized():
            self.rank, self.world = dist.get_rank(), dist.get_world_size()
        device = torch.device(_DEVICES[self.backend])
        self.model, self.cfg = load_llada2(
            self.model_path,
            device,
            self.dtype,
            rank=self.rank if tp > 1 else 0,
            tp=tp,
            n_layers=self.n_layers,
        )
        self.model.attention_mode = self.attention
        if self.moe_kernel == "nki" and not self.model.prepare_moe_kernels():
            raise RuntimeError(
                f"moe_kernel='nki': no MoE kernel on {self.backend} (is nkilib installed?)"
            )
        if self.use_compile:
            compiler = "neuron" if self.backend == "neuron" else "inductor"
            self.model = torch.compile(self.model, backend=compiler, dynamic=False)
            self._warm_up()
        if self.world > 1:
            from .lockstep import Lockstep

            self.lockstep = Lockstep(self.slots, self.block, device)

    def _warm_up(self) -> None:
        """One forward on dummy rows: compiles the graph now, so that no request waits for it."""
        from .lockstep import run_forward

        ids = torch.full((self.slots, self.block), self.mask_id)
        starts = torch.zeros(self.slots, dtype=torch.long)
        cache = self.model.new_cache(self.s_max, self.slots)
        run_forward(self.model, cache, ids, starts, self.s_max, topk=8)

    def encode(self, prompt) -> list[int]:
        """Chat-template ids of a string (one user turn) or a list of {role, content} messages."""
        messages = prompt if isinstance(prompt, list) else [{"role": "user", "content": prompt}]
        ids = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True
        )
        if isinstance(ids, dict) or hasattr(ids, "input_ids"):
            ids = ids["input_ids"]
        return [int(t) for t in ids]

    def new_scheduler(self) -> BlockDiffusionScheduler:
        force_ids = (
            self.tokenizer.encode(self.force_text, add_special_tokens=False)
            if self.force_text
            else None
        )
        return BlockDiffusionScheduler(
            self.model,
            slots=self.slots,
            s_max=self.s_max,
            block=self.block,
            tau=self.tau,
            temperature=self.temperature,
            force_ids=force_ids,
            force_new=self.force_new,
            mask_id=self.mask_id,
            eos_id=self.eos_id,
            on_forward=self.lockstep.send if self.lockstep is not None else None,
        )

    def decode(self, ids) -> str:
        """Text of generated ids, without special tokens (an answer ends with <|role_end|>)."""
        return self.tokenizer.decode(ids, skip_special_tokens=True)

    def follow(self) -> int:
        """Ranks other than 0: run rank 0's forwards until it calls close(). Returns the count."""
        from .lockstep import follow

        if self.rank == 0 or self.lockstep is None:
            raise RuntimeError("follow() is for ranks 1.. of a multi-rank launch")
        return follow(self.model, self.lockstep, self.s_max)

    def keepalive(self) -> None:
        """Rank 0, while no request runs: a no-op message, so the waiting followers do not time out."""
        if self.rank == 0 and self.lockstep is not None:
            self.lockstep.ping()

    def close(self) -> None:
        """Rank 0: release the followers (they return from follow())."""
        if self.rank == 0 and self.lockstep is not None:
            self.lockstep.stop()
            self.lockstep = None

    def generate(self, prompts, *, max_new_tokens: int | None = None, seeds=None) -> list[dict]:
        if self.model is None:
            raise RuntimeError("call load() first")
        n_new = max_new_tokens or self.max_new_tokens
        reqs = [
            TextRequest(str(i), self.encode(p), n_new, int(seeds[i]) if seeds else 0)
            for i, p in enumerate(prompts)
        ]
        sched = self.new_scheduler()
        done, stats = sched.run(reqs)
        by_id = {r.request_id: m for r, m in done}
        outs = []
        for r in reqs:
            m = by_id[r.request_id]
            outs.append(
                {
                    "text": self.decode(m["out_ids"]),
                    "token_ids": m["out_ids"],
                    "prompt_tokens": len(r.input_ids),
                    "meta": m,
                }
            )
        self.last_stats = stats
        return outs

    __call__ = generate
