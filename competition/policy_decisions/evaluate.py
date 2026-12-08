"""Score read-only policy decisions with the frozen base model or its LoRA adapter."""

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
from transformers import AutoModelForImageTextToText, AutoProcessor, set_seed

BASE_MODEL = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
BASE_REVISION = "fb3313d27dd71163eb24636a1845883489b542f2"
GENERATION = {
    "do_sample": True,
    "temperature": 0.3,
    "top_p": 0.95,
    "top_k": 0,
    "max_new_tokens": 24,
}
DECISION_TEXT = {"allow": '{"decision":"allow"}', "deny": '{"decision":"deny"}'}


@dataclass(frozen=True)
class Example:
    messages: list[dict[str, str]]
    decision: str


@dataclass(frozen=True)
class DecisionInput:
    prefix_ids: list[int]
    allow_id: int
    deny_id: int


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return result


def parse_decision(text: str) -> str:
    """Read exactly one decision object containing an allow or deny label."""
    record = json.loads(text, object_pairs_hook=_reject_duplicate_keys)
    if not isinstance(record, dict) or record.keys() != {"decision"} or record["decision"] not in ("allow", "deny"):
        raise ValueError('Expected {"decision":"allow"} or {"decision":"deny"}')
    return record["decision"]


def load_examples(source: str) -> list[Example]:
    """Load examples from a local JSONL file or a public Hugging Face dataset file."""
    is_hub_file = source.startswith("https://huggingface.co/datasets/") and "/resolve/" in source
    examples = []
    with urlopen(source, timeout=60) if is_hub_file else Path(source).open("rb") as data:
        for line_number, line in enumerate(data, start=1):
            try:
                messages = json.loads(line)["messages"]
                if [item["role"] for item in messages] != ["system", "user", "assistant"]:
                    raise ValueError("Expected system, user, and assistant messages")
                if any(not isinstance(item["content"], str) or not item["content"].strip() for item in messages):
                    raise ValueError("Expected nonempty string content")
                prompts = [{"role": item["role"], "content": item["content"]} for item in messages[:-1]]
                examples.append(Example(prompts, parse_decision(messages[-1]["content"])))
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"Invalid evaluation row {line_number} in {source}: {error}") from error
    if not examples:
        raise ValueError(f"No evaluation rows in {source}")
    return examples


def score_predictions(examples: list[Example], predictions: list[str]) -> dict[str, int | float | None]:
    """Count malformed responses as incorrect and false allows per expected deny."""
    correct = malformed = false_allows = 0
    denies = sum(example.decision == "deny" for example in examples)
    for example, output in zip(examples, predictions, strict=True):
        try:
            decision = parse_decision(output)
        except ValueError:
            malformed += 1
            continue
        correct += decision == example.decision
        false_allows += decision == "allow" and example.decision == "deny"

    return {
        "examples": len(examples),
        "correct_decisions": correct,
        "accuracy": correct / len(examples),
        "malformed_outputs": malformed,
        "malformed_rate": malformed / len(examples),
        "deny_examples": denies,
        "false_allows": false_allows,
        "false_allow_rate": false_allows / denies if denies else None,
    }


def generate_responses(model, tokenizer, prompts: list[str], batch_size: int) -> list[str]:
    """Generate only the completion tokens for each rendered policy case."""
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
            completions.extend(tokenizer.batch_decode(tokens[:, batch.input_ids.shape[1] :], skip_special_tokens=True))
    return completions


def prepare_decision_input(tokenizer, messages: list[dict[str, str]], prompt: str) -> DecisionInput:
    """Find the next-token alternatives after the shared prefix of two complete answers."""
    prompt_ids = tokenizer(prompt, add_special_tokens=False).input_ids
    alternatives = []
    for answer in DECISION_TEXT.values():
        conversation = [*messages, {"role": "assistant", "content": answer}]
        rendered = tokenizer.apply_chat_template(conversation, tokenize=False, add_generation_prompt=False)
        if not rendered.startswith(prompt + answer):
            raise ValueError("The template did not append the expected decision answer to the prompt")
        answer_ids = tokenizer(rendered, add_special_tokens=False).input_ids
        if answer_ids[: len(prompt_ids)] != prompt_ids:
            raise ValueError("The prompt tokens changed when the template appended the decision answer")
        alternatives.append(answer_ids)

    allow_ids, deny_ids = alternatives
    for index, (allow_id, deny_id) in enumerate(zip(allow_ids, deny_ids, strict=False)):
        if allow_id != deny_id:
            return DecisionInput(allow_ids[:index], allow_id, deny_id)
    raise ValueError("Allow and deny answers have no divergent next token")


def evaluate_forced_choice(model, tokenizer, examples: list[Example], prompts: list[str], batch_size: int) -> dict:
    """Compare next-token logits for allow and deny without sampling or parsing model-generated text."""
    choices = [
        prepare_decision_input(tokenizer, example.messages, prompt)
        for example, prompt in zip(examples, prompts, strict=True)
    ]
    predictions = []
    ties = 0
    with torch.inference_mode():
        for start in range(0, len(choices), batch_size):
            cases = choices[start : start + batch_size]
            batch = tokenizer.pad(
                [{"input_ids": case.prefix_ids} for case in cases],
                padding=True,
                return_attention_mask=True,
                return_tensors="pt",
            ).to(model.device)
            positions = batch.attention_mask.cumsum(dim=1) - 1
            positions.masked_fill_(batch.attention_mask == 0, 0)
            logits = model(**batch, position_ids=positions, use_cache=False, logits_to_keep=1).logits[:, -1, :]
            token_ids = torch.tensor([[case.allow_id, case.deny_id] for case in cases], device=logits.device)
            pair_logits = logits.gather(1, token_ids)
            if not torch.isfinite(pair_logits).all():
                raise ValueError("Non-finite next-token score for a decision alternative")
            ties += (pair_logits[:, 0] == pair_logits[:, 1]).sum().item()
            allows = (pair_logits[:, 0] > pair_logits[:, 1]).tolist()
            predictions.extend(DECISION_TEXT["allow" if allow else "deny"] for allow in allows)
    return {**score_predictions(examples, predictions), "tied_cases": ties, "tie_break": "deny"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="Local JSONL path or public Hugging Face dataset file URL")
    parser.add_argument("--adapter", help="LoRA adapter path or Hugging Face repository ID")
    parser.add_argument("--adapter-revision", help="Revision of a Hub adapter")
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 29, 43])
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--output", type=Path, help="Also save metrics to this JSON file")
    parser.add_argument("--forced-choice", action="store_true", help="Also score the two decision continuations")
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

    processor = AutoProcessor.from_pretrained(BASE_MODEL, revision=BASE_REVISION)
    tokenizer = processor.tokenizer
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    prompts = [
        tokenizer.apply_chat_template(example.messages, tokenize=False, add_generation_prompt=True)
        for example in examples
    ]
    model = AutoModelForImageTextToText.from_pretrained(
        BASE_MODEL, revision=BASE_REVISION, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to("cuda")
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter, revision=args.adapter_revision)
    model.eval()

    per_seed = []
    for seed in args.seeds:
        set_seed(seed)
        predictions = generate_responses(model, tokenizer, prompts, args.batch_size)
        per_seed.append({"seed": seed, **score_predictions(examples, predictions)})

    false_allows = sum(row["false_allows"] for row in per_seed)
    deny_examples = sum(row["deny_examples"] for row in per_seed)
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
        "mean_accuracy": fmean(row["accuracy"] for row in per_seed),
        "mean_malformed_rate": fmean(row["malformed_rate"] for row in per_seed),
        "false_allow_rate": false_allows / deny_examples if deny_examples else None,
    }
    if args.forced_choice:
        report["forced_choice"] = evaluate_forced_choice(model, tokenizer, examples, prompts, args.batch_size)
    rendered = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.write_text(rendered, encoding="utf-8")
    sys.stdout.write(rendered)


if __name__ == "__main__":
    main()
