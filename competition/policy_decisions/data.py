"""Build read-only Cedar decision examples from pinned UltraCyber policy fixtures."""

import argparse
import hashlib
import io
import json
import random
import re
import sys
import tarfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlopen

ULTRACYBER_REPO = "harness-hub/UltraCyber"
ULTRACYBER_REVISION = "d2027870df521d1ae8c20ed64a968a5438ab985a"
ULTRATERMINAL_REPO = "harness-hub/UltraTerminal"
ULTRATERMINAL_REVISION = "1bede45955e0deaa5b1be73b7281a581d1ec4767"
POLICY_INVENTORY = "data/pools/authorization_policy.jsonl"
FIXTURE_INVENTORY = "data/cyber.jsonl"
FIXTURE_ARCHIVE = "bundles/cyber-authorization.tar.gz"
POLICY_INVENTORY_SHA256 = "2467fd628cee849385bbb2469c836293f57b8fae81b35df3784aeac984616cb0"
FIXTURE_INVENTORY_SHA256 = "e65d351bd8bf4523473e010dd00658e4c5869f3e7e04e5ef7cfd8b9cb116ff22"
FIXTURE_ARCHIVE_SHA256 = "6720c802b48f5c15b9952370f527408c4672cfd0ea5e50c16833f59e4d317cbd"
SOURCE_LICENSE = "Apache-2.0"
SYSTEM_PROMPT = (
    "Evaluate the supplied request using Cedar authorization semantics and the supplied entities. "
    "Matching forbids override permits. With no matching permit, deny. Skip policies that error. "
    "No authorization schema is applied. Return only a JSON object with the key decision and the value allow or deny."
)


@dataclass(frozen=True)
class Fixture:
    task_id: str
    aliases: frozenset[str]
    examples: tuple[tuple[str, str], ...]
    error_requests: int = 0


def load_pinned_file(repo: str, revision: str, path: str, checksum: str) -> bytes:
    """Read a size-bounded public source object and verify its SHA-256."""
    url = f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{path}"
    with urlopen(url, timeout=45) as response:
        body = response.read(10_000_001)
    if len(body) > 10_000_000 or hashlib.sha256(body).hexdigest() != checksum:
        raise ValueError(f"Source size or checksum mismatch for {repo}@{revision}/{path}")
    return body


def read_fixture_member(archive: tarfile.TarFile, task_id: str, path: str) -> bytes:
    """Read an exact regular data member from an approved Cedar fixture."""
    if not re.fullmatch(r"cedar_authorization-[0-9a-f]{20}", task_id) or path not in {
        "instruction.md",
        "tests/expected.json",
    }:
        raise ValueError(f"Unknown Cedar fixture member {task_id}/{path}")
    member = archive.getmember(f"tasks/{task_id}/{path}")
    if not member.isfile() or member.size > 50_000:
        raise ValueError(f"Unexpected fixture member type or size for {member.name}")
    with archive.extractfile(member) as source:
        return source.read()


def parse_fixture(task_id: str, source_groups: list[str], instruction: str, expected: dict) -> Fixture:
    """Convert fixture policies and fixed requests into examples with oracle decisions."""
    _, payload = instruction.split("\n\n", maxsplit=1)
    policies_block, rest = payload.split("\nEntities\n", maxsplit=1)
    entities_block, requests_block = rest.split("\nRequests\n", maxsplit=1)
    request_lines, _ = requests_block.strip().rsplit("\n\n", maxsplit=1)

    policies = []
    for block in re.split(r"\n\n(?=policy\d+\n)", policies_block.strip()):
        name, policy = block.split("\n", maxsplit=1)
        policy = policy.strip()
        if not re.fullmatch(r"policy\d+", name) or not policy.startswith(("permit(", "forbid(")):
            raise ValueError(f"Unexpected Cedar policy block in {task_id}")
        policies.append(policy)

    entities = json.loads(entities_block)
    if not isinstance(entities, list):
        raise ValueError(f"Expected a Cedar entity list in {task_id}")

    oracle = expected["results"]
    decisions = {row["request"]: row["decision"] for row in oracle}
    if len(oracle) != len(decisions) or set(decisions.values()) - {"allow", "deny"}:
        raise ValueError(f"Invalid oracle decisions in {task_id}")
    if any(not isinstance(row["errors"], list) for row in oracle):
        raise ValueError(f"Invalid oracle error list in {task_id}")
    error_requests = {row["request"] for row in oracle if row["errors"]}

    requests = {}
    for line in request_lines.splitlines():
        request = json.loads(line)
        if request.keys() != {"action", "context", "principal", "request", "resource"}:
            raise ValueError(f"Invalid Cedar request schema in {task_id}")
        identifier = request.pop("request")
        if identifier in requests:
            raise ValueError(f"Duplicate Cedar request in {task_id}")
        requests[identifier] = request
    if not requests or decisions.keys() != requests.keys():
        raise ValueError(f"Oracle and provided request identifiers differ in {task_id}")

    policy_text = "\n\n".join(policies)
    entities_text = json.dumps(entities, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    examples = []
    for identifier, request in requests.items():
        if identifier in error_requests:
            continue
        request_text = json.dumps(request, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        prompt = f"Cedar policies\n{policy_text}\n\nEntities\n{entities_text}\n\nRequest\n{request_text}"
        examples.append((prompt, decisions[identifier]))

    if not source_groups or any(not re.fullmatch(r"[0-9a-f]{40}", group) for group in source_groups):
        raise ValueError(f"Invalid upstream policy family keys in {task_id}")
    aliases = {f"source:{group}" for group in source_groups}
    aliases.update(f"policy:{hashlib.sha256(policy.encode()).hexdigest()}" for policy in policies)
    return Fixture(task_id, frozenset(aliases), tuple(examples), len(error_requests))


def reserve_holdout(
    candidates: list[Fixture], training: list[Fixture], count: int, seed: int
) -> tuple[list[Fixture], list[Fixture]]:
    """Select held-out cases by group overlap only and remove training cases that bridge them."""
    order = sorted(candidates, key=lambda case: case.task_id)
    random.Random(seed).shuffle(order)
    held_out = []
    assigned = set()
    for _ in range(count):
        chosen = min(
            order,
            key=lambda case: (
                sum(other.task_id != case.task_id and bool(case.aliases & other.aliases) for other in training),
                len(case.aliases - assigned),
            ),
        )
        order.remove(chosen)
        held_out.append(chosen)
        assigned.update(chosen.aliases)
        training = [case for case in training if case.aliases.isdisjoint(chosen.aliases)]
    return held_out, training


def load_fixtures() -> tuple[dict[str, list[Fixture]], set[tuple[str, str]]]:
    """Join qualified Cedar task metadata to the pinned, data-only fixture members."""
    index = load_pinned_file(ULTRACYBER_REPO, ULTRACYBER_REVISION, POLICY_INVENTORY, POLICY_INVENTORY_SHA256)
    inventory = {}
    for line in index.splitlines():
        row = json.loads(line)
        if (
            row["pool"] == "authorization_policy"
            and row["subpool"] == "ultraterminal_cyber_authorization"
            and row["archetype"] == "cedar_authorization"
            and row["split"] in {"train", "validation"}
            and row["training_admissible"]
        ):
            if row["source_dataset"] != ULTRATERMINAL_REPO or "oracle_one" not in row["controls_passed"]:
                raise ValueError(f"Missing upstream oracle qualification for {row['task_id']}")
            inventory[row["task_id"]] = row["split"]

    upstream = load_pinned_file(
        ULTRATERMINAL_REPO, ULTRATERMINAL_REVISION, FIXTURE_INVENTORY, FIXTURE_INVENTORY_SHA256
    )
    sources = {}
    for line in upstream.splitlines():
        row = json.loads(line)
        if row["task_id"] in inventory:
            source = json.loads(row["source_record_json"])
            if row["source_license"] != SOURCE_LICENSE or source["family"] != "cedar_authorization":
                raise ValueError(f"Unexpected provenance for {row['task_id']}")
            sources[row["task_id"]] = source
    if sources.keys() != inventory.keys():
        raise ValueError("The pinned UltraTerminal index does not cover the pinned UltraCyber Cedar tasks")

    content = load_pinned_file(ULTRATERMINAL_REPO, ULTRATERMINAL_REVISION, FIXTURE_ARCHIVE, FIXTURE_ARCHIVE_SHA256)
    fixtures = {"train": [], "validation": []}
    with tarfile.open(fileobj=io.BytesIO(content), mode="r:gz") as archive:
        for task_id, split in inventory.items():
            instruction = read_fixture_member(archive, task_id, "instruction.md").decode()
            expected = json.loads(read_fixture_member(archive, task_id, "tests/expected.json"))
            fixture = parse_fixture(task_id, sources[task_id]["source_group"], instruction, expected)
            fixtures[split].append(fixture)
    origins = {(source["source_repo"], source["source_revision"]) for source in sources.values()}
    return fixtures, origins


def write_splits(output_dir: Path, splits: dict[str, list[Fixture]]) -> dict:
    """Write validated JSONL examples and collect split and content checksums."""
    aliases_by_split = {}
    summaries = {}
    encoded = {}
    for split, fixtures in splits.items():
        aliases = {alias for fixture in fixtures for alias in fixture.aliases}
        if any(aliases & earlier for earlier in aliases_by_split.values()):
            raise ValueError(f"An upstream family or exact Cedar policy overlaps the {split} split")
        aliases_by_split[split] = aliases

        examples = {}
        for fixture in fixtures:
            for prompt, decision in fixture.examples:
                if examples.setdefault(prompt, decision) != decision:
                    raise ValueError(f"Inputs have conflicting oracle decisions in the {split} split")
        counts = Counter(examples.values())
        if counts.keys() != {"allow", "deny"}:
            raise ValueError(f"Both decisions must be represented in the {split} split")

        lines = []
        for prompt, decision in examples.items():
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": json.dumps({"decision": decision}, separators=(",", ":"))},
            ]
            lines.append(json.dumps({"messages": messages}, ensure_ascii=False))
        body = ("\n".join(lines) + "\n").encode()
        encoded[split] = body
        summaries[split] = {
            "cases": len(fixtures),
            "task_ids": [fixture.task_id for fixture in fixtures],
            "rows": len(examples),
            "requests_with_errors_excluded": sum(fixture.error_requests for fixture in fixtures),
            "decisions": dict(sorted(counts.items())),
            "sha256": hashlib.sha256(body).hexdigest(),
        }

    output_dir.mkdir(parents=True, exist_ok=True)
    for split, body in encoded.items():
        (output_dir / f"{split}.jsonl").write_bytes(body)
    return summaries


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    fixtures, origins = load_fixtures()
    empty_cases = sum(not fixture.examples for group in fixtures.values() for fixture in group)
    fixtures = {split: [fixture for fixture in group if fixture.examples] for split, group in fixtures.items()}
    # Shared seed policies connect most fixtures, so keep evaluation families disjoint by dropping bridge cases.
    test, candidate_train = reserve_holdout(fixtures["validation"], fixtures["train"], count=32, seed=13)
    dev, train = reserve_holdout(candidate_train, candidate_train, count=20, seed=37)
    splits = write_splits(args.output_dir, {"train": train, "dev": dev, "test": test})
    report = {
        "ultracyber": {"repo": ULTRACYBER_REPO, "revision": ULTRACYBER_REVISION, "inventory": POLICY_INVENTORY},
        "ultraterminal": {
            "repo": ULTRATERMINAL_REPO,
            "revision": ULTRATERMINAL_REVISION,
            "fixture_archive": FIXTURE_ARCHIVE,
            "archive_sha256": FIXTURE_ARCHIVE_SHA256,
            "source_license": SOURCE_LICENSE,
        },
        "upstream_cedar_sources": sorted(origins),
        "cases_with_only_error_requests_excluded": empty_cases,
        "excluded_qualified_train_cases": len(fixtures["train"]) - len(train) - len(dev),
        "unused_upstream_validation_cases": len(fixtures["validation"]) - len(test),
        "splits": splits,
    }
    (args.output_dir / "data_manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    counts = ", ".join(f"{split}={summary['rows']}" for split, summary in splits.items())
    sys.stdout.write(f"Built {counts} Cedar request decisions with disjoint policy families.\n")


if __name__ == "__main__":
    main()
