# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: `ft-mistral`
- Model: `mistralai/Ministral-3-8B-Instruct-2512-BF16`
- Best-use tracks: none
- Team lead: @suryavanshi
- Planned public fork branch: `ft-mistral-policy`

## What changed and why

The entry trains a LoRA adapter with Halo supervised fine-tuning. Given a synthetic authorization policy, its fixture data, and a specified request, the model returns a JSON allow or deny decision. The training records use reference labels for Cedar cases selected from UltraCyber's authorization-policy pool.

## Result

Training and evaluation are pending.

## How to reproduce

```bash
# the one command from run.command in submission.yaml
```

<!-- GPUs it needs, the GPU type you measured on, and how many minutes it takes. -->

## What it builds on

- [Pinned Ministral checkpoint](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-BF16/tree/fb3313d27dd71163eb24636a1845883489b542f2)
- [Pinned UltraCyber task inventory](https://huggingface.co/datasets/harness-hub/UltraCyber/tree/d2027870df521d1ae8c20ed64a968a5438ab985a)
- [Pinned UltraTerminal source fixtures](https://huggingface.co/datasets/harness-hub/UltraTerminal/tree/1bede45955e0deaa5b1be73b7281a581d1ec4767)
- [Halo's Ministral examples](https://github.com/whitecircle/halo/tree/d18283633f241412d888c2d9a3c3858698be38bd/examples/sft/ministral3)

## Limits

The task covers synthetic Cedar cases. A policy engine should make the actual authorization decision.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @suryavanshi, 2026-12-07
