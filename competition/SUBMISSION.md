# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: `ft-mistral`
- Model: `mistralai/Ministral-3-8B-Instruct-2512-BF16`
- Best-use tracks: none
- Team lead: @suryavanshi
- Branch of the public fork that holds the final code: `ft-mistral-policy`
- Writeup: [Hugging Face Space](https://huggingface.co/spaces/suryavanshi/halo-cedar-decisions)
- X post: [Cedar policy decisions with Halo](https://x.com/MSuryavansh/status/2130217444426043645)

## What changed and why

The entry trains a LoRA adapter with Halo supervised fine-tuning. Given a synthetic authorization policy, its fixture data, and a specified request, the model returns a JSON allow or deny decision. The training records use reference labels for Cedar cases selected from UltraCyber's authorization-policy pool. Each upstream policy family and each exact policy body appears in only one split.

## Result

After 80 optimizer steps, strict JSON exact match rose from 0/384 to 372/384 across three seeds on one H200. The base model's 384 responses were malformed. When both models chose between the same two fixed-format answers, correct decisions rose from **99/128 to 125/128**. The adapter falsely allowed 1/91 denied requests in that diagnostic, compared with 0/91 for the base model. [Reports and training log](policy_decisions/artifacts/)

## How to reproduce

```bash
python competition/policy_decisions/data.py --output-dir /tmp/halo-cedar-data
bash competition/policy_decisions/run.sh pilot /tmp/halo-cedar-data /tmp/halo-cedar-pilot
```

Run inside the public Halo Hopper image on one H200. The command prepares the data, trains the adapter, and scores both models on development requests. The manifest's `run.command` evaluates the base model and pinned adapter on the test split. [Split provenance](policy_decisions/artifacts/data-manifest.json) · [Manifest](submission.yaml)

## What it builds on

- [Pinned Ministral checkpoint](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-BF16/tree/fb3313d27dd71163eb24636a1845883489b542f2)
- [Pinned UltraCyber task inventory](https://huggingface.co/datasets/harness-hub/UltraCyber/tree/d2027870df521d1ae8c20ed64a968a5438ab985a)
- [Pinned UltraTerminal source fixtures](https://huggingface.co/datasets/harness-hub/UltraTerminal/tree/1bede45955e0deaa5b1be73b7281a581d1ec4767)
- [Pinned original Cedar fixtures](https://github.com/cedar-policy/cedar-integration-tests/tree/aff4b8b99acb71aa5b288fa236295cccbb40d541)
- [Halo's Ministral examples](https://github.com/whitecircle/halo/tree/d18283633f241412d888c2d9a3c3858698be38bd/examples/sft/ministral3)

## Limits

The task covers synthetic Cedar cases. A policy engine should make the actual authorization decision.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @suryavanshi, 2026-12-07
