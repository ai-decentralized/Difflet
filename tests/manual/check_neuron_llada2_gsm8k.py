"""LLaDA2.0-mini on GSM8K: the accuracy and speed check for a compiled Neuron configuration.

On a trn2.3xlarge (4 NeuronCores), with test.jsonl from
https://github.com/openai/grade-school-math/tree/master/grade_school_math/data:

    DIFFLET_BACKEND=neuron torchrun --nproc-per-node 4 tests/manual/check_neuron_llada2_gsm8k.py \\
        --model /path/to/LLaDA2.0-mini --data test.jsonl --limit 250 --slots 8

Greedy decoding, tau 0.8. A miscompiled graph shows up as an accuracy near zero. To check a new
shape add --allow-unvalidated-shape, and add the shape to NEURON_VALIDATED once it passes.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time

from difflet.models.llada2.application import LLaDA2Application

INSTRUCTION = "Please reason step by step, and put your final answer within \\boxed{}."
NUMBER = re.compile(r"-?\d[\d,]*\.?\d*|-?\.\d+")


def last_number(text: str) -> float | None:
    """The number in the last \\boxed{...}, else the last number in the text."""
    boxed = re.findall(r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}", text)
    found = NUMBER.findall((boxed[-1] if boxed else text).replace("$", ""))
    return float(found[-1].replace(",", "").rstrip(".")) if found else None


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model", required=True)
    p.add_argument("--data", required=True, help="GSM8K test.jsonl (question, answer)")
    p.add_argument("--limit", type=int, default=250)
    p.add_argument("--slots", type=int, default=8)
    p.add_argument("--s-max", type=int, default=2048)
    p.add_argument("--tau", type=float, default=0.8)
    p.add_argument("--max-new-tokens", type=int, default=1024)
    p.add_argument("--allow-unvalidated-shape", action="store_true")
    p.add_argument("--out", default=None, help="write one JSON line per problem here")
    args = p.parse_args()

    app = LLaDA2Application(
        args.model,
        backend=os.environ.get("DIFFLET_BACKEND", "neuron"),
        slots=args.slots,
        s_max=args.s_max,
        tau=args.tau,
        max_new_tokens=args.max_new_tokens,
        allow_unvalidated_shape=args.allow_unvalidated_shape,
    )
    t0 = time.time()
    app.load()  # also compiles the graph
    load_s = time.time() - t0
    if app.rank != 0:
        print(f"rank {app.rank} followed {app.follow()} forwards", flush=True)
        return
    with open(args.data) as f:
        rows = [json.loads(line) for line in f if line.strip()][: args.limit]
    prompts = [f"{r['question']}\n{INSTRUCTION}" for r in rows]
    outs = app.generate(prompts)
    stats = app.last_stats
    app.close()
    correct = 0
    for r, o in zip(rows, outs):
        gold = float(r["answer"].split("####")[-1].strip().replace(",", ""))
        o["correct"] = last_number(o["text"]) == gold
        correct += o["correct"]
    if args.out:
        with open(args.out, "w") as f:
            for o in outs:
                row = {k: o[k] for k in ("text", "token_ids", "correct")}
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(
        json.dumps(
            {
                "slots": args.slots,
                "s_max": args.s_max,
                "problems": len(rows),
                "accuracy": round(correct / len(rows), 4),
                "tok_per_s": stats["tok_per_s"],
                "ms_per_forward": round(1000 * stats["wall_s"] / stats["forwards"], 2),
                "forwards": stats["forwards"],
                "load_s": round(load_s, 1),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
