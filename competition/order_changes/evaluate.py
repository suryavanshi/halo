"""Score order-change extraction with the frozen base model or a LoRA adapter."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean
from urllib.request import urlopen

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

BASE_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
BASE_REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
FIELDS = ("shipping_speed", "gift_wrap", "cancel_order")
GENERATION = {
    "do_sample": True,
    "temperature": 0.3,
    "top_p": 0.95,
    "top_k": 0,
    "max_new_tokens": 96,
}


@dataclass(frozen=True)
class Example:
    prompt: dict[str, str]
    expected: dict[str, object]


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Response contains a duplicate JSON key")
    return result


def parse_record(text: str) -> dict[str, object]:
    """Parse exactly one JSON object with the expected fields and types."""
    value = json.loads(text, object_pairs_hook=_reject_duplicate_keys)
    if not isinstance(value, dict) or value.keys() != set(FIELDS):
        raise ValueError("Expected exactly shipping_speed, gift_wrap, and cancel_order")
    if value["shipping_speed"] not in (None, "standard", "express", "overnight"):
        raise ValueError("Invalid shipping_speed")
    for field in ("gift_wrap", "cancel_order"):
        if value[field] is not None and not isinstance(value[field], bool):
            raise ValueError(f"Expected a boolean or null for {field}")
    return value


def load_examples(source: str) -> list[Example]:
    """Load prompt and answer pairs from a local or public Hugging Face JSONL file."""
    is_hub_file = source.startswith("https://huggingface.co/datasets/") and "/resolve/" in source
    examples = []
    with urlopen(source, timeout=60) if is_hub_file else Path(source).open("rb") as data:
        for line_number, line in enumerate(data, start=1):
            try:
                prompt, answer = json.loads(line)["messages"]
                if prompt["role"] != "user" or answer["role"] != "assistant":
                    raise ValueError("Expected user and assistant roles")
                if not isinstance(prompt["content"], str) or not prompt["content"].strip():
                    raise ValueError("Expected a nonempty prompt")
                examples.append(Example(prompt, parse_record(answer["content"])))
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"Invalid evaluation row {line_number} in {source}: {error}") from error
    if not examples:
        raise ValueError(f"No evaluation rows in {source}")
    return examples


def score_predictions(examples: list[Example], predictions: list[str]) -> dict[str, int | float | None]:
    """Score exact match over all rows and unsupported claims over scored null fields."""
    exact_matches = malformed = unsupported_fields = null_fields_scored = 0
    for example, output in zip(examples, predictions, strict=True):
        try:
            prediction = parse_record(output)
        except ValueError:
            malformed += 1
            continue

        exact_matches += prediction == example.expected
        for field, expected in example.expected.items():
            if expected is None:
                null_fields_scored += 1
                unsupported_fields += prediction[field] is not None

    count = len(examples)
    return {
        "examples": count,
        "exact_matches": exact_matches,
        "exact_match_rate": exact_matches / count,
        "malformed_outputs": malformed,
        "malformed_rate": malformed / count,
        "unsupported_fields": unsupported_fields,
        "null_fields_scored": null_fields_scored,
        "unsupported_field_rate": unsupported_fields / null_fields_scored if null_fields_scored else None,
    }


def generate_responses(model, tokenizer, prompts: list[str], batch_size: int) -> list[str]:
    """Generate only the completion tokens for each rendered prompt."""
    completions = []
    with torch.inference_mode():
        for start in range(0, len(prompts), batch_size):
            batch = tokenizer(
                prompts[start : start + batch_size],
                padding=True,
                add_special_tokens=False,
                return_tensors="pt",
            ).to(model.device)
            tokens = model.generate(**batch, **GENERATION, pad_token_id=tokenizer.pad_token_id)
            response_tokens = tokens[:, batch.input_ids.shape[1] :]
            completions.extend(tokenizer.batch_decode(response_tokens, skip_special_tokens=True))
    return completions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="Local JSONL path or public Hugging Face dataset file URL")
    parser.add_argument("--adapter", help="LoRA adapter path or Hugging Face repository ID")
    parser.add_argument("--adapter-revision", help="Revision of a Hub adapter")
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 29, 43])
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--output", type=Path, help="Also save metrics to this JSON file")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if len(set(args.seeds)) != len(args.seeds) or any(not 0 <= seed < 2**32 for seed in args.seeds):
        parser.error("--seeds must be distinct integers from 0 through 2**32 - 1")
    if args.adapter_revision and not args.adapter:
        parser.error("--adapter-revision requires --adapter")

    examples = load_examples(args.data)
    if not torch.cuda.is_available():
        parser.error("Evaluation requires a CUDA GPU in the Halo image")

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, revision=BASE_REVISION, padding_side="left")
    prompts = [
        tokenizer.apply_chat_template([example.prompt], tokenize=False, add_generation_prompt=True)
        for example in examples
    ]
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, revision=BASE_REVISION, dtype=torch.bfloat16).to("cuda")
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter, revision=args.adapter_revision)
    model.eval()

    per_seed = []
    for seed in args.seeds:
        set_seed(seed)
        predictions = generate_responses(model, tokenizer, prompts, args.batch_size)
        per_seed.append({"seed": seed, **score_predictions(examples, predictions)})

    report = {
        "base_model": BASE_MODEL,
        "base_revision": BASE_REVISION,
        "adapter": args.adapter,
        "adapter_revision": args.adapter_revision,
        "data": args.data,
        "hardware": torch.cuda.get_device_name(),
        "batch_size": args.batch_size,
        "generation": GENERATION,
        "per_seed": per_seed,
        "mean_exact_match_rate": fmean(seed["exact_match_rate"] for seed in per_seed),
        "mean_malformed_rate": fmean(seed["malformed_rate"] for seed in per_seed),
    }
    unsupported_fields = sum(seed["unsupported_fields"] for seed in per_seed)
    null_fields_scored = sum(seed["null_fields_scored"] for seed in per_seed)
    report["pooled_unsupported_field_rate"] = unsupported_fields / null_fields_scored if null_fields_scored else None
    output = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.write_text(output, encoding="utf-8")
    sys.stdout.write(output)


if __name__ == "__main__":
    main()
