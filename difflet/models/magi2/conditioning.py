"""MAGI-2 Preview text conditioning: prompt normalisation, tokenizer, Qwen3.5 feature extractor.

Backend-neutral. Mirrors vLLM-Omni's ``vllm_omni/diffusion/models/magi2/conditioning.py`` and the
prompt handling of ``pipeline_magi2.py`` (Apache-2.0, adapted from SandAI's MAGI-2 Preview):

* the prompt goes through ``normalize_prompt``: plain text is used byte for byte, a JSON prompt is
  rewritten to MAGI's compact markdown (``json_to_compact_markdown``); no chat template, no
  special tokens (the Qwen3.5 tokenizer adds none);
* T2VA uses no ``<Figure N>`` token (that is image input only, ``ensure_figure_token``);
* the negative prompt is ``DEFAULT_NEGATIVE_PROMPT`` unless ``MAGI2_NEGATIVE_PROMPT`` is set;
* tokenizer: ``AutoTokenizer(text_encoder/, padding_side="right")`` with a CJK "isolated" split
  prepended to the pre-tokenizer; one prompt per call, ``max_length=7000``, truncation;
* features: ``Qwen3_5TextModel(...).hidden_states[-(skip_layer + 1)]`` with ``skip_layer=2``. With
  transformers' output capture, ``hidden_states`` is ``(embeddings, layer 0 .. layer 62 outputs,
  final_norm(layer 63 output))``, so ``hidden_states[-3]`` is the output of decoder layer 61:
  :class:`Magi2TextEncoder` builds only the first 62 layers and no final norm (the same math,
  2 of 64 layers cheaper, about 3 GB less).
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

MAX_LENGTH = 7000
SKIP_LAYER = 2
TEXT_HIDDEN_SIZE = 5120

DEFAULT_NEGATIVE_PROMPT = (
    "Bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, images, static, "
    "overall gray, worst quality, low quality, JPEG compression residue, ugly, incomplete, extra fingers, poorly "
    "drawn hands, poorly drawn faces, deformed, disfigured, misshapen limbs, fused fingers, still picture, messy "
    "background, three legs, many people in the background, walking backwards"
)
DEFAULT_NEGATIVE_PROMPT += (
    ", low quality, worst quality, poor quality, noise, background noise, hiss, hum, buzz, crackle, static, "
    "compression artifacts, MP3 artifacts, digital clipping, distortion, muffled, muddy, unclear, echo, reverb, "
    "room echo, over-reverberated, hollow sound, distant, washed out, harsh, shrill, piercing, grating, tinny, "
    "thin sound, boomy, bass-heavy, flat EQ, over-compressed, abrupt cut, jarring transition, sudden silence, "
    "looping artifact, music, instrumental, sirens, alarms, crowd noise, unrelated sound effects, chaotic, "
    "disorganized, messy, cheap sound"
)
DEFAULT_NEGATIVE_PROMPT += (
    ", emotionless, flat delivery, deadpan, lifeless, apathetic, robotic, mechanical, monotone, flat intonation, "
    "undynamic, boring, reading from a script, AI voice, synthetic, text-to-speech, TTS, insincere, fake emotion, "
    "exaggerated, overly dramatic, melodramatic, cheesy, cringey, hesitant, unconfident, tired, weak voice, "
    "stuttering, stammering, mumbling, slurred speech, mispronounced, bad articulation, lisp, vocal fry, creaky "
    "voice, mouth clicks, lip smacks, wet mouth sounds, heavy breathing, audible inhales, plosives, p-pops, "
    "coughing, clearing throat, sneezing, speaking too fast, rushed, speaking too slow, dragged out, unnatural "
    "pauses, awkward silence, choppy, disconnected, multiple speakers, two voices, background talking, out of tune, "
    "off-key, autotune artifacts"
)

_CJK_PATTERN = (
    r"([ᄀ-ᇿ⺀-꓏ꡀ-힯"
    r"豈-﫿︰-﹏･-ￜ\U00020000-\U0002FFFF])"
)


def negative_prompt() -> str:
    """The negative prompt the reference pipeline uses (``MAGI2_NEGATIVE_PROMPT`` overrides)."""
    return os.environ.get("MAGI2_NEGATIVE_PROMPT", DEFAULT_NEGATIVE_PROMPT)


def ensure_figure_token(prompt: str) -> str:
    """Image-conditioned (TI2VA) prompts only: append the ``<Figure 1>`` reference line."""
    try:
        value = json.loads(prompt)
        if not isinstance(value, dict):
            raise ValueError
        value["reference_layer"] = ["The first frame refers to <Figure 1>"]
        return json.dumps(value, ensure_ascii=False)
    except (json.JSONDecodeError, TypeError, ValueError):
        return prompt + "\nreference_layer:The first frame refers to <Figure 1>"


# --- structured (JSON) prompts --------------------------------------------------------------


def _strip_empty(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {
            key: value
            for key, value in ((key, _strip_empty(value)) for key, value in obj.items())
            if value is not None and value != [] and value != {}
        }
    if isinstance(obj, list):
        return [_strip_empty(value) for value in obj if value is not None]
    return obj


def _one_line(value: Any) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        value = str(value)
    return " ".join(value.split())


def _as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


def _pick(values: dict[str, Any], keys: Iterable[str]) -> list[tuple[str, Any]]:
    return [(key, values[key]) for key in keys if key in values and values[key] not in (None, [], {})]


def json_to_compact_markdown(raw_json: str | dict[str, Any]) -> str:
    """MAGI's structured prompt JSON in its training-time text form (verbatim port)."""
    obj = json.loads(raw_json.strip()) if isinstance(raw_json, str) else raw_json
    obj = _strip_empty(obj)
    if not isinstance(obj, dict) or "global_layer" not in obj:
        return raw_json if isinstance(raw_json, str) else json.dumps(raw_json, ensure_ascii=False)

    global_layer = _as_dict(obj.get("global_layer"))
    dynamic_layer = _as_dict(obj.get("dynamic_layer"))
    reference_layer = obj.get("reference_layer", [])

    lines: list[str] = []
    context = _one_line(global_layer.get("context"))
    description = _one_line(global_layer.get("description"))
    if context or description:
        lines.append(f"context: {context}" if context else "context")
        if description:
            lines.append(description)

    aesthetics = _as_dict(global_layer.get("aesthetics"))
    aesthetic_parts = []
    for label, key in (("style", "style"), ("mood", "mood_atmosphere"), ("color", "color_scheme")):
        value = _one_line(aesthetics.get(key))
        if value:
            aesthetic_parts.append(f"{label}={value}")
    if aesthetic_parts:
        lines.append("aesthetics: " + "; ".join(aesthetic_parts))

    audio = _as_dict(global_layer.get("audio_baseline"))
    dialogue = _as_dict(audio.get("dialogue"))
    audio_parts = []
    language = _one_line(dialogue.get("language"))
    speakers = _as_list(dialogue.get("speaker_tags"))
    ambience = _one_line(audio.get("ambience"))
    if language:
        audio_parts.append(f"language={language}")
    if speakers:
        audio_parts.append("speakers=" + ",".join(map(_one_line, speakers)))
    if ambience:
        audio_parts.append(f"ambience={ambience}")
    if audio_parts:
        lines.append("audio: " + "; ".join(audio_parts))

    subjects = global_layer.get("alive_subjects_static")
    if isinstance(subjects, list) and subjects:
        lines.append("subjects:")
        for subject in subjects:
            if not isinstance(subject, dict):
                continue
            sid = _one_line(subject.get("subject_id"))
            desc = _one_line(subject.get("description"))
            position = _one_line(subject.get("position"))
            orientation = _one_line(subject.get("orientation"))
            attrs = []
            for key, value in _pick(
                _as_dict(subject.get("visual_attributes")),
                ["gender", "age_group", "ethnicity", "clothing", "appearance_details"],
            ):
                value = _one_line(value)
                if value:
                    attrs.append(f"{key}={value}")
            row = " - " + " | ".join(part for part in (sid, desc) if part)
            extra = "; ".join(part for part in (position, orientation) if part)
            if extra:
                row += f" ({extra})"
            if attrs:
                row += " :: " + "; ".join(attrs)
            lines.append(row)

    objects = global_layer.get("objects_static")
    if isinstance(objects, list) and objects:
        lines.append("objects:")
        for obj_item in objects:
            if not isinstance(obj_item, dict):
                continue
            oid = _one_line(obj_item.get("object_id"))
            desc = _one_line(obj_item.get("description"))
            shape = _one_line(obj_item.get("shape_and_color"))
            position = _one_line(obj_item.get("position"))
            row = " - " + " | ".join(part for part in (oid, desc) if part)
            details = "; ".join(part for part in (shape, position) if part)
            if details:
                row += " :: " + details
            lines.append(row)

    segments = dynamic_layer.get("timeline_segments")
    if isinstance(segments, list) and segments:
        lines.append("timeline:")
        for segment in segments:
            if not isinstance(segment, dict):
                continue
            basic = _as_dict(segment.get("segment_basic_info"))
            timestamp = _one_line(basic.get("timestamp_range"))
            desc = _one_line(basic.get("segment_description"))
            head = f" - {timestamp}" if timestamp else " -"
            if desc:
                head += f" {desc}"
            lines.append(head.rstrip())

            segment_audio = _as_dict(segment.get("audio"))
            for dialogue_line in segment_audio.get("dialogue_lines", []) or []:
                if not isinstance(dialogue_line, dict):
                    continue
                speaker = _one_line(dialogue_line.get("speaker"))
                text = _one_line(dialogue_line.get("text"))
                timestamp = _one_line(dialogue_line.get("timestamp"))
                if text:
                    line = (f"   - dialogue {speaker}: " if speaker else "   - dialogue: ") + text
                    if timestamp:
                        line += f" ({timestamp})"
                    lines.append(line)

            for alive in segment.get("alive_subjects", []) or []:
                if not isinstance(alive, dict):
                    continue
                sid = _one_line(alive.get("subject_id"))
                action = _as_dict(alive.get("action"))
                parts = [
                    _one_line(action.get("primary_action")),
                    _one_line(action.get("interaction")),
                    _one_line(action.get("facial_expression")),
                ]
                parts = [part for part in parts if part]
                if parts:
                    lines.append(f"   - action {sid}: " + "; ".join(parts))

            for obj_item in segment.get("objects", []) or []:
                if not isinstance(obj_item, dict):
                    continue
                oid = _one_line(obj_item.get("object_id"))
                state = _as_dict(obj_item.get("dynamic_state"))
                parts = [_one_line(state.get("state_change")), _one_line(state.get("motion_detail"))]
                parts = [part for part in parts if part]
                if parts:
                    lines.append(f"   - objects {oid}: " + "; ".join(parts))

    if isinstance(reference_layer, list):
        lines.extend(str(line) for line in reference_layer if str(line).strip())
    return "\n".join(line for line in lines if line.strip())


def normalize_prompt(prompt: str) -> str:
    """Structured (JSON) prompts to compact markdown; ordinary text byte for byte."""
    try:
        parsed = json.loads(prompt)
    except (json.JSONDecodeError, TypeError):
        return prompt
    if isinstance(parsed, dict | list):
        return json_to_compact_markdown(prompt)
    return prompt


# --- tokenizer ------------------------------------------------------------------------------


def load_tokenizer(model_path: str | Path):
    """The reference tokenizer: right padding plus the CJK isolated split."""
    from tokenizers import Regex, pre_tokenizers
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(model_path), padding_side="right", local_files_only=True)
    cjk_split = pre_tokenizers.Split(pattern=Regex(_CJK_PATTERN), behavior="isolated")
    original = tokenizer.backend_tokenizer.pre_tokenizer
    tokenizer.backend_tokenizer.pre_tokenizer = pre_tokenizers.Sequence([cjk_split, original])
    return tokenizer


def tokenize(tokenizer, prompt: str, *, max_length: int = MAX_LENGTH, offsets: bool = False):
    return tokenizer(
        [normalize_prompt(prompt)],
        return_tensors="pt",
        padding="longest",
        return_offsets_mapping=offsets,
        max_length=max_length,
        truncation=True,
    )


# --- feature extractor ----------------------------------------------------------------------


class Magi2TextEncoder(nn.Module):
    """Qwen3.5-27B truncated to the layers ``hidden_states[-(skip_layer + 1)]`` needs.

    ``encode(prompt)`` returns ``[1, n_tokens, 5120]`` in ``dtype`` (the reference: bf16). The
    weights are read into memory at load (``materialize=True``), so the first request does not
    page-fault 50 GB of mmap'd safetensors.
    """

    def __init__(
        self,
        model_path: str | Path,
        *,
        dtype: torch.dtype = torch.bfloat16,
        max_length: int = MAX_LENGTH,
        skip_layer: int = SKIP_LAYER,
        materialize: bool = True,
    ) -> None:
        super().__init__()
        from transformers import AutoConfig, Qwen3_5TextModel

        self.max_length = int(max_length)
        self.skip_layer = int(skip_layer)
        self.tokenizer = load_tokenizer(model_path)

        config = AutoConfig.from_pretrained(str(model_path), local_files_only=True)
        text_config = getattr(config, "text_config", config)
        total = int(text_config.num_hidden_layers)
        if not 0 <= self.skip_layer < total:
            raise ValueError(f"skip_layer={skip_layer} outside a {total}-layer model")
        self.num_layers = total - self.skip_layer if self.skip_layer else total
        text_config.num_hidden_layers = self.num_layers
        text_config.layer_types = list(text_config.layer_types)[: self.num_layers]
        self.text_model = Qwen3_5TextModel.from_pretrained(
            str(model_path),
            config=text_config,
            dtype=dtype,
            local_files_only=True,
        )
        if self.skip_layer:
            # hidden_states[-(skip+1)] is a raw decoder-layer output: no final norm.
            self.text_model.norm = nn.Identity()
        self.text_model.eval().requires_grad_(False)
        if materialize:
            with torch.no_grad():
                for param in self.text_model.parameters():
                    param.data = param.data.clone()

    @property
    def dtype(self) -> torch.dtype:
        return self.text_model.embed_tokens.weight.dtype

    def tokenize(self, prompt: str):
        return tokenize(self.tokenizer, prompt, max_length=self.max_length)

    @torch.inference_mode()
    def encode(self, prompt: str) -> torch.Tensor:
        inputs = self.tokenize(prompt)
        device = self.text_model.embed_tokens.weight.device
        outputs = self.text_model(
            input_ids=inputs["input_ids"].to(device),
            attention_mask=inputs["attention_mask"].to(device),
            use_cache=False,
            return_dict=True,
        )
        return outputs.last_hidden_state

    forward = encode


def pad_text_pair(context: torch.Tensor, context_null: torch.Tensor):
    """The sampler's padding: both ``[1, L, D]`` zero-padded to ``max(L)``; true lengths kept."""
    length = max(context.shape[1], context_null.shape[1])

    def pad(x: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.pad(x, (0, 0, 0, length - x.shape[1]))

    return pad(context), pad(context_null), (int(context.shape[1]), int(context_null.shape[1]))


__all__ = [
    "DEFAULT_NEGATIVE_PROMPT",
    "MAX_LENGTH",
    "SKIP_LAYER",
    "Magi2TextEncoder",
    "ensure_figure_token",
    "json_to_compact_markdown",
    "load_tokenizer",
    "negative_prompt",
    "normalize_prompt",
    "pad_text_pair",
    "tokenize",
]
