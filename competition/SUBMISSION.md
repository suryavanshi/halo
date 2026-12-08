# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: `ft-hf`
- Model: `Qwen/Qwen3-4B-Instruct-2507`
- Best-use tracks: none
- Team lead: @suryavanshi
- Branch of the public fork that holds the final code: `work`
- Writeup: [Hugging Face Space](https://huggingface.co/spaces/suryavanshi/halo-order-changes)
- X post: [Order changes from support chats](https://x.com/MSuryavansh/status/2130218989322477914)

## What changed and why

The recipe trains a Qwen3 LoRA adapter with Halo supervised fine-tuning. Given a customer-support transcript, the model returns the customer's final requested shipping speed, gift wrapping, and cancellation as JSON. The synthetic dialogues exercise corrections, withdrawn requests, and mentions of other orders. The generator uses separately written transcript templates and request language for training, development, and evaluation.

## Result

Held-out exact record match rose from **424/720 to 691/720** on one H200 across three evaluation seeds. Malformed responses fell from 3/720 to 0/720. Unsupported claims fell from 197/1,251 to 5/1,260 among fields whose reference was `null` in valid responses. [Per-seed results and logs](order_changes/artifacts/)

## How to reproduce

```bash
test_url=https://huggingface.co/datasets/suryavanshi/halo-order-changes/resolve/cc98e43ce3dc5f7d4968eaf7c21523d034287b7c/test.jsonl
python competition/order_changes/evaluate.py --data "$test_url"
python competition/order_changes/evaluate.py --data "$test_url" \
  --adapter suryavanshi/halo-order-changes \
  --adapter-revision a7ea4d859fb920aa660fbb4932b1c1fbea6c9f8d
```

Run inside the public Halo Hopper image on a single H200. To retrain, run `bash competition/order_changes/run.sh pilot /tmp/halo-order-changes-pilot`. This regenerates the splits, trains the adapter with `scripts/training/sft.py`, and scores both models on the development split.

## What it builds on

- [Pinned Qwen checkpoint](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554)
- [Halo's Qwen3 LoRA example](https://github.com/whitecircle/halo/blob/d18283633f241412d888c2d9a3c3858698be38bd/examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml)

## Limits

The task covers three fields and uses synthetic support conversations.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @suryavanshi, 2026-12-07
