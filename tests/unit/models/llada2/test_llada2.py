"""LLaDA2 (block-diffusion MoE LM) on the CPU backend: routed-expert op, weight loading, and the
step-level batching scheduler against a no-cache block-diffusion decoder.

A tiny random checkpoint is written in the HF LLaDA2 layout (fused q/k/v, one tensor per expert),
with a small vocabulary and mask / EOS ids chosen inside it. Everything runs in fp32.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

pytest.importorskip("safetensors")

from safetensors.torch import save_file  # noqa: E402

from difflet import ops  # noqa: E402
from difflet.backends._torch_megatron.moe import moe_experts  # noqa: E402
from difflet.models.llada2.application import LLaDA2Application, check_neuron_shape  # noqa: E402
from difflet.models.llada2.config import LLaDA2Config  # noqa: E402
from difflet.models.llada2.scheduler import (  # noqa: E402
    BlockDiffusionScheduler,
    TextRequest,
    decide,
    one_hot_write,
)
from difflet.models.llada2.weights import load_llada2  # noqa: E402

VOCAB, MASK, EOS, B = 256, 255, 254, 8

CFG = dict(
    vocab_size=VOCAB,
    hidden_size=64,
    num_hidden_layers=3,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=16,
    intermediate_size=96,
    moe_intermediate_size=16,
    num_experts=16,
    num_experts_per_tok=4,
    num_shared_experts=1,
    n_group=4,
    topk_group=2,
    routed_scaling_factor=2.5,
    first_k_dense_replace=1,
    rms_norm_eps=1e-6,
    rope_theta=10000.0,
    partial_rotary_factor=0.5,
)


@pytest.fixture(scope="module")
def ckpt(tmp_path_factory):
    g = torch.Generator().manual_seed(0)
    c = LLaDA2Config(**CFG)

    def r(*shape, s=0.08):
        return (torch.randn(*shape, generator=g) * s).contiguous()

    h, d = c.hidden_size, c.head_dim
    qkv_rows = (c.num_attention_heads + 2 * c.num_key_value_heads) * d
    t = {
        "model.word_embeddings.weight": r(VOCAB, h, s=0.5),
        "lm_head.weight": r(VOCAB, h, s=0.5),
        "model.norm.weight": 1 + r(h),
    }
    for li in range(c.num_hidden_layers):
        p = f"model.layers.{li}."
        t[p + "input_layernorm.weight"] = 1 + r(h)
        t[p + "post_attention_layernorm.weight"] = 1 + r(h)
        t[p + "attention.query_key_value.weight"] = r(qkv_rows, h)
        t[p + "attention.dense.weight"] = r(h, c.num_attention_heads * d)
        t[p + "attention.query_layernorm.weight"] = 1 + r(d)
        t[p + "attention.key_layernorm.weight"] = 1 + r(d)
        if li < c.first_k_dense_replace:
            for n, shape in (
                ("gate_proj", (c.intermediate_size, h)),
                ("up_proj", (c.intermediate_size, h)),
                ("down_proj", (h, c.intermediate_size)),
            ):
                t[f"{p}mlp.{n}.weight"] = r(*shape)
        else:
            t[p + "mlp.gate.weight"] = r(c.num_experts, h, s=0.5)
            t[p + "mlp.gate.expert_bias"] = r(c.num_experts, s=0.1)
            i = c.moe_intermediate_size
            for e in range(c.num_experts):
                for n, shape in (("gate_proj", (i, h)), ("up_proj", (i, h)), ("down_proj", (h, i))):
                    t[f"{p}mlp.experts.{e}.{n}.weight"] = r(*shape)
            for n, shape in (("gate_proj", (i, h)), ("up_proj", (i, h)), ("down_proj", (h, i))):
                t[f"{p}mlp.shared_experts.{n}.weight"] = r(*shape)
    out = tmp_path_factory.mktemp("llada2_tiny")
    save_file(t, str(out / "model.safetensors"))
    (out / "config.json").write_text(json.dumps(CFG))
    return str(out)


@pytest.fixture(scope="module")
def model(ckpt):
    m, _ = load_llada2(ckpt, torch.device("cpu"), torch.float32)
    return m


def test_moe_experts_is_exported_and_matches_a_token_loop():
    g = torch.Generator().manual_seed(1)
    t, h, i, e, k = 11, 8, 6, 12, 3
    x = torch.randn(t, h, generator=g)
    idx = torch.stack([torch.randperm(e, generator=g)[:k] for _ in range(t)])
    w = torch.rand(t, k, generator=g)
    wg, wu, wd = (
        torch.randn(e, i, h, generator=g),
        torch.randn(e, i, h, generator=g),
        torch.randn(e, h, i, generator=g),
    )
    ref = torch.zeros(t, h)
    for tok in range(t):
        for j in range(k):
            ex = int(idx[tok, j])
            y = torch.nn.functional.silu(x[tok] @ wg[ex].T) * (x[tok] @ wu[ex].T)
            ref[tok] += w[tok, j] * (y @ wd[ex].T)
    full = ops.moe_experts(x, idx, w, wg, wu, wd, expert_offset=0, num_experts=e)
    torch.testing.assert_close(full, ref, rtol=1e-4, atol=1e-4)
    # expert-parallel shards (two ranks of 6 experts) sum to the full result
    halves = [
        moe_experts(
            x,
            idx,
            w,
            wg[s : s + 6],
            wu[s : s + 6],
            wd[s : s + 6],
            expert_offset=s,
            num_experts=e,
            chunk=4,
        )
        for s in (0, 6)
    ]
    torch.testing.assert_close(halves[0] + halves[1], ref, rtol=1e-4, atol=1e-4)


def test_tensor_parallel_shards_sum_to_the_full_layer(ckpt, model):
    """Loading rank r of 2 cuts heads / experts / intermediate so the per-rank partials add up."""
    torch.manual_seed(0)
    x = torch.randn(1, B, CFG["hidden_size"])
    shards = [
        load_llada2(ckpt, torch.device("cpu"), torch.float32, rank=r, tp=2)[0] for r in (0, 1)
    ]
    full = model.layers[1].mlp
    h = x.reshape(-1, x.shape[-1])
    idx, w = full.route(h)
    parts = [
        ops.moe_experts(
            h,
            idx,
            w,
            s.layers[1].mlp.w_gate,
            s.layers[1].mlp.w_up,
            s.layers[1].mlp.w_down,
            expert_offset=s.layers[1].mlp.e0,
            num_experts=CFG["num_experts"],
        )
        for s in shards
    ]
    ref = ops.moe_experts(
        h,
        idx,
        w,
        full.w_gate,
        full.w_up,
        full.w_down,
        expert_offset=0,
        num_experts=CFG["num_experts"],
    )
    torch.testing.assert_close(parts[0] + parts[1], ref, rtol=1e-5, atol=1e-5)
    dense = [s.layers[0].mlp(x) for s in shards]
    torch.testing.assert_close(dense[0] + dense[1], model.layers[0].mlp(x), rtol=1e-5, atol=1e-5)


def _no_cache_decode(model, prompt, max_new, tau):
    """Block diffusion without a KV cache: every forward recomputes the whole sequence with a
    block-causal mask (queries of block b see keys < (b + 1) * B)."""
    seq, out, n_pre = list(prompt), [], (len(prompt) // B) * B
    start = n_pre
    while True:
        tail = seq[start : start + B]
        x = torch.tensor(tail + [MASK] * (B - len(tail)))
        pm = torch.zeros(B, dtype=torch.bool)
        pm[: len(tail)] = True
        while True:
            is_mask = (x == MASK) & ~pm
            if not bool(is_mask.any()):
                break
            ids = torch.cat([torch.tensor(seq[:start], dtype=torch.long), x])[None]
            n = ids.shape[1]
            pos = torch.arange(n)[None]
            cache = model.new_cache(n, 1)
            wsel, keep = one_hot_write(pos, n, torch.float32)
            bound = ((torch.arange(n) // B + 1) * B).clamp(max=n).to(torch.int32)[None]
            lse, tl, ti = model(ids, pos, cache, wsel, keep, bound)
            lse, tl, ti = lse[0, start:], tl[0, start:], ti[0, start:]
            _, filled = decide(lse, tl, is_mask, tau)
            x = torch.where(filled, ti[:, 0], x)
        gen = x[len(tail) :].tolist()
        out.extend(gen)
        seq = seq[:start] + x.tolist()
        start += B
        if EOS in gen or len(out) >= max_new:
            trunc = []
            for t in out[:max_new]:
                if t == EOS:
                    break
                trunc.append(t)
            return trunc


@pytest.mark.parametrize("tau", [0.3, 1e-6])
def test_scheduler_matches_no_cache_decoding(model, tau):
    g = torch.Generator().manual_seed(2)
    prompts = [torch.randint(0, 250, (n,), generator=g).tolist() for n in (5, 13, 21, 3, 17)]
    sched = BlockDiffusionScheduler(
        model, slots=3, s_max=128, block=B, tau=tau, mask_id=MASK, eos_id=EOS
    )
    done, stats = sched.run(
        [TextRequest(str(i), p, max_new_tokens=24) for i, p in enumerate(prompts)]
    )
    got = {r.request_id: m["out_ids"] for r, m in done}
    assert stats["forwards"] > 0 and len(done) == len(prompts)
    for i, p in enumerate(prompts):
        assert got[str(i)] == _no_cache_decode(model, p, 24, tau), f"request {i}"


def test_key_mask_and_key_bounds_decode_the_same_tokens(model):
    """attention_mode "mask" (one bool mask per forward -> masked SDPA) and "bounds" (per-query key
    bounds; the bounded attention_cte kernel on neuron) describe the same key ranges."""
    g = torch.Generator().manual_seed(3)
    prompts = [torch.randint(0, 250, (n,), generator=g).tolist() for n in (9, 4, 15)]
    got = {}
    for mode in ("mask", "bounds"):
        model.attention_mode = mode
        sched = BlockDiffusionScheduler(
            model, slots=2, s_max=128, block=B, tau=0.3, mask_id=MASK, eos_id=EOS
        )
        done, _ = sched.run(
            [TextRequest(str(i), p, max_new_tokens=24) for i, p in enumerate(prompts)]
        )
        got[mode] = {r.request_id: m["out_ids"] for r, m in done}
    model.attention_mode = "mask"
    assert got["mask"] == got["bounds"]


def test_budget_forcing_appends_the_suffix_in_place(model):
    force = [7, 8, 9]
    sched = BlockDiffusionScheduler(
        model,
        slots=2,
        s_max=160,
        block=B,
        tau=1e-6,
        force_ids=force,
        force_new=8,
        mask_id=MASK,
        eos_id=EOS,
    )
    done, _ = sched.run([TextRequest("a", [1, 2, 3, 4, 5], max_new_tokens=16)])
    meta = done[0][1]
    if meta["forced"]:
        n = meta["main_tokens"]
        assert meta["out_ids"][n : n + 3] == force
        assert meta["forced_new_tokens"] <= 8
    else:  # the answer ended (EOS) before the limit: nothing to force
        assert EOS in meta["raw_out_ids"]


def test_request_that_does_not_fit_is_refused(model):
    sched = BlockDiffusionScheduler(model, slots=1, s_max=64, block=B, mask_id=MASK, eos_id=EOS)
    with pytest.raises(ValueError, match="does not fit"):
        sched.submit(TextRequest("x", list(range(40)), max_new_tokens=32))


def test_followers_run_every_forward_of_rank_0(ckpt, model, tmp_path):
    """Two gloo ranks: rank 0 schedules, rank 1 follows each forward until rank 0 stops it."""
    sizes = dict(slots=2, s_max=128, block=B, tau=0.3, mask_id=MASK, eos_id=EOS)
    prompts = [[3, 1, 4, 1, 5, 9, 2, 6, 5], [2, 7, 1, 8], [1, 6, 1, 8, 0, 3, 3, 9, 8, 8, 7]]
    job = tmp_path / "job.json"
    job.write_text(
        json.dumps(
            dict(ckpt=ckpt, init_file=str(tmp_path / "init"), prompts=prompts, scheduler=sizes)
        )
    )
    root = Path(__file__).parents[4]
    env = dict(os.environ, PYTHONPATH=str(root), DIFFLET_BACKEND="cpu")
    if sys.platform == "darwin":
        env["GLOO_SOCKET_IFNAME"] = "lo0"
    worker = Path(__file__).with_name("_lockstep_worker.py")
    ranks = [
        subprocess.Popen([sys.executable, str(worker), str(r), str(job)], env=env, cwd=root)
        for r in (0, 1)
    ]
    try:
        assert [p.wait(timeout=120) for p in ranks] == [0, 0]
    finally:
        for p in ranks:
            p.kill()
    rank0, rank1 = (json.loads((tmp_path / f"job.json.{r}").read_text()) for r in (0, 1))
    assert rank0["forwards"] == rank1["forwards"] > 0
    done, _ = BlockDiffusionScheduler(model, **sizes).run(
        [TextRequest(str(i), p, 24) for i, p in enumerate(prompts)]
    )
    assert rank0["out"] == {r.request_id: x["out_ids"] for r, x in done}


def test_application_defaults_per_backend():
    cpu, neuron = LLaDA2Application("unused"), LLaDA2Application("unused", backend="neuron")
    assert (cpu.moe_kernel, cpu.use_compile) == ("reference", False)
    assert (neuron.moe_kernel, neuron.use_compile) == ("nki", True)
    with pytest.raises(ValueError, match="moe_kernel"):
        LLaDA2Application("unused", moe_kernel="fast")
    with pytest.raises(ValueError, match="runs on"):
        LLaDA2Application("unused", backend="trainium")


def test_unvalidated_neuron_shapes_are_refused():
    check_neuron_shape(tp=4, block=32, slots=8, s_max=2048)
    check_neuron_shape(tp=4, block=32, slots=12, s_max=2048)
    for bad in (dict(slots=16), dict(block=16), dict(tp=2), dict(s_max=4096)):
        shape = dict(tp=4, block=32, slots=8, s_max=2048) | bad
        with pytest.raises(ValueError, match="has not been validated"):
            check_neuron_shape(**shape)


def test_application_generates_on_cpu(ckpt, model, monkeypatch):
    """load() and generate() end to end on the tiny checkpoint, with a stand-in tokenizer. load() runs
    a compiled model once, so the first request does not pay for the compile."""

    class Tok:
        unk_token_id, eos_token_id = None, EOS

        def convert_tokens_to_ids(self, token):
            return MASK

        def apply_chat_template(self, messages, **_):
            return [ord(c) % 250 for m in messages for c in m["content"]]

        special = ()

        def decode(self, ids, skip_special_tokens=False):
            return " ".join(str(i) for i in ids if not (skip_special_tokens and i in self.special))

    import transformers

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: Tok())
    forwards = []

    def compile_(module, **_):
        module.register_forward_hook(lambda m, args, out: forwards.append(args[0].shape))
        return module

    monkeypatch.setattr(torch, "compile", compile_)
    sizes = dict(dtype=torch.float32, slots=2, s_max=128, block=B, tau=0.3)
    LLaDA2Application(ckpt, compile=True, **sizes).load()
    assert forwards == [(2, B)]
    app = LLaDA2Application(ckpt, **sizes)
    with pytest.raises(RuntimeError, match="load"):
        app.generate(["hi"])
    app.load()
    outs = app.generate(["hello there", "x"], max_new_tokens=16)
    for prompt, o in zip(["hello there", "x"], outs):
        assert o["token_ids"] == _no_cache_decode(model, app.encode(prompt), 16, 0.3)
        assert o["prompt_tokens"] == len(prompt)
    ids = outs[0]["token_ids"]
    Tok.special = {ids[-1]}  # special tokens stay in token_ids and are left out of the text
    again = app.generate(["hello there"], max_new_tokens=16)[0]
    assert again["token_ids"] == ids
    assert again["text"] == " ".join(str(i) for i in ids if i != ids[-1])
