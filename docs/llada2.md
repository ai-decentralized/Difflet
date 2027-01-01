# LLaDA2.0-mini (text)

[LLaDA2.0-mini](https://huggingface.co/inclusionAI/LLaDA2.0-mini) is a 16B mixture-of-experts
language model that generates text by block diffusion. It starts each block of 32 tokens fully
masked. Every denoising step fills the positions the model is confident about, until the block is
complete; then the next block starts.

Difflet runs it on the native Trainium backend (`DIFFLET_BACKEND=neuron`), tensor-parallel over the
four NeuronCores of a `trn2.3xlarge`. The `cpu` backend is the numerical reference for tests.

## Run

One process per NeuronCore; rank 0 schedules and returns the text, the other ranks follow it:

```python
# generate.py
from difflet.models.llada2.application import LLaDA2Application

app = LLaDA2Application("/path/to/LLaDA2.0-mini", backend="neuron", slots=8, s_max=2048, tau=0.8)
app.load()
if app.rank != 0:
    app.follow()
else:
    for out in app.generate(["What is 2 + 3?", "Name three colors."], max_new_tokens=256):
        print(out["text"])
    app.close()
```

```bash
huggingface-cli download inclusionAI/LLaDA2.0-mini --local-dir /path/to/LLaDA2.0-mini
DIFFLET_BACKEND=neuron torchrun --nproc-per-node 4 generate.py
```

| Option | Default | Meaning |
|---|---|---|
| `slots` | 8 | Requests computed together in one forward |
| `s_max` | 2048 | KV-cache length per request: prompt + new tokens + block padding |
| `tau` | 0.95 | Confidence needed to fill a position; lower is faster (the GSM8K check uses 0.8) |
| `moe_kernel` | per backend | `nki` (nkilib `moe_tkg`) on Trainium, `reference` (torch) elsewhere |
| `attention` | `mask` | `mask` (masked SDPA) or `bounds` (bounded `attention_cte` kernel) |

## Serve

`difflet serve-text` keeps the model resident behind an OpenAI-compatible chat endpoint. Requests that
arrive while others are running join at the next step:

```bash
torchrun --nproc-per-node 4 -m difflet.cli.main serve-text --backend neuron \
  --model-id inclusionAI/LLaDA2.0-mini --slots 8 --tau 0.8 --port 8000

curl localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages": [{"role": "user", "content": "What is 2 + 3?"}], "max_tokens": 256}'
```

- Routes: `POST /v1/chat/completions`, `GET /v1/models`, `/health`, `/ready`, `/stats`.
- Streaming is not supported yet: `"stream": true` is refused, and the answer arrives when it is done.
- Up to `--max-queued` requests (default 256) wait for a slot; more get `429`. A client that
  disconnects frees its slot.
- `--api-key` or `DIFFLET_API_KEY` protects the `/v1` routes, as in `difflet serve`.

## Batching

Requests are batched per step. Every forward carries one block of each running request, whether that
request is reading its prompt, denoising, or committing a finished block to the KV cache. A request
that finishes frees its slot for the next one before the following forward. All forwards have the same
shape, so there is one compiled graph per (`slots`, block, `s_max`). `load()` compiles it, which takes
minutes the first time; later loads read it from the compile cache.

## Validated configurations

A static graph can compile without an error and still return wrong tokens. LLaDA2.0-mini did so at 16
slots with neuronx-cc 2.28. `load()` therefore accepts only compiled configurations whose outputs were
scored on the device:

| TP | Block | `slots` | `s_max` |
|---|---|---|---|
| 4 | 32 | 8 | 1024, 2048 |
| 4 | 32 | 12 | 2048 |

To try another one, pass `allow_unvalidated_shape=True` and score it with
`tests/manual/check_neuron_llada2_gsm8k.py`. If it passes, add it to `NEURON_VALIDATED` in
`difflet/models/llada2/application.py`.
