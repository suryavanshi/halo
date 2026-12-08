# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: `ft-hf`
- Model: `Qwen/Qwen3-4B-Instruct-2507`
- Best-use tracks: none
- Team lead: @suryavanshi
- Planned public fork branch: `work`

## What changed and why

The recipe trains a Qwen3 LoRA adapter with Halo supervised fine-tuning. Given a customer-support transcript, the model returns the customer's final requested shipping speed, gift wrapping, and cancellation as JSON. The synthetic dialogues exercise corrections, withdrawn requests, and mentions of other orders. The generator uses separately written transcript templates and request language for training, development, and evaluation.

## Result

Held-out exact record match is pending. The evaluator reports malformed responses and unsupported changes alongside exact match.

## How to reproduce

```bash
bash competition/order_changes/run.sh pilot /tmp/halo-order-changes-pilot
```

Run inside the public Halo Hopper image on a single H200. The command generates the data locally, evaluates the base model on the development split, trains the adapter with `scripts/training/sft.py`, and scores the saved adapter on the same development split.

## What it builds on

- [Pinned Qwen checkpoint](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554)
- [Halo's Qwen3 LoRA example](https://github.com/whitecircle/halo/blob/d18283633f241412d888c2d9a3c3858698be38bd/examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml)

## Limits

The task covers three fields and uses synthetic support conversations.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @suryavanshi, 2026-12-07
