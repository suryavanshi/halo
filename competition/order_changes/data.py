"""Generate labeled, synthetic order-support conversations for LoRA SFT and evaluation."""

from __future__ import annotations

import argparse
import json
import random
import re
from itertools import combinations
from pathlib import Path
from typing import NamedTuple

PROMPT = (
    "Read the customer support transcript for the current order. "
    'Return only a JSON object with these keys: "shipping_speed", "gift_wrap", "cancel_order". '
    'Shipping is "standard", "express", "overnight", or null. '
    "Gift wrapping and cancellation are true, false, or null. "
    "Use false when the customer explicitly asks for no wrapping or to keep the order. "
    "Use null when no request on that field remains in effect. "
    "Use the customer’s final requests for each field on this order. "
    "Ignore quotes, questions, suggestions and other orders.\n\n"
)

SPLIT_DEFAULTS = {"train": (1200, 2319), "dev": (180, 6827), "test": (240, 9043)}

REQUESTS = {
    "train": {
        "shipping_speed": {
            "standard": ("Please switch me to standard shipping.", "Put this on the regular shipping service."),
            "express": ("Send it by express shipping, please.", "Please change the delivery to express."),
            "overnight": ("Ship it overnight, please.", "Please use the overnight delivery option."),
        },
        "gift_wrap": {
            True: ("Please gift-wrap this order.", "Add gift wrapping to the order."),
            False: ("Send it without gift wrap, please.", "Please take gift wrapping off this order."),
        },
        "cancel_order": {
            True: ("Please cancel this order in full.", "I need you to cancel the purchase."),
            False: ("Please keep the order active.", "Go ahead and fulfill the order. I want to keep it."),
        },
    },
    "dev": {
        "shipping_speed": {
            "standard": ("I'd like ordinary delivery for this one.", "Book the standard service for the parcel."),
            "express": (
                "Could you move this package onto the express tier?",
                "Select the express option at checkout.",
            ),
            "overnight": ("Book the next-morning service for me.", "Put the package on the overnight tier."),
        },
        "gift_wrap": {
            True: ("Can you make this a wrapped gift? Please add that.", "I'd like the gift presentation wrap added."),
            False: ("I want it unwrapped when it comes.", "Take the wrapping service out of the purchase."),
        },
        "cancel_order": {
            True: ("Go ahead and void the whole order.", "Stop fulfillment and cancel my purchase, please."),
            False: ("Keep the purchase in place and let it go through.", "Leave fulfillment active. I still want it."),
        },
    },
    "test": {
        "shipping_speed": {
            "standard": ("Set the shipment to the normal standard tier.", "Use your standard mail option for mine."),
            "express": ("Put mine on express instead.", "Mark this parcel for your express service."),
            "overnight": ("Make my parcel an overnight shipment.", "I'd like the next-day overnight option applied."),
        },
        "gift_wrap": {
            True: ("Could you put gift paper around everything in the box?", "Have the order wrapped as a present."),
            False: ("Just the shipping box, no decorative wrapping for mine.", "I don't want the gift-wrap add-on."),
        },
        "cancel_order": {
            True: ("Call off the entire purchase now, please.", "I'd like this order stopped and canceled."),
            False: ("Don't close this order. I want it processed.", "I'm asking you to keep my order open."),
        },
    },
}

WITHDRAWALS = {
    "train": {
        "shipping_speed": "Ignore my delivery request. I haven't chosen a speed.",
        "gift_wrap": "Disregard what I said about gift wrapping. I'm still deciding.",
        "cancel_order": "Ignore my earlier message about cancellation. I haven't decided whether to keep the order.",
    },
    "dev": {
        "shipping_speed": "Scratch that note about the shipping tier. No decision from me yet.",
        "gift_wrap": "I retract the note about gift paper. I haven't decided on wrapping.",
        "cancel_order": "Take back my note about whether this goes through. My decision is pending.",
    },
    "test": {
        "shipping_speed": "Please disregard the shipping line above. There is no delivery choice from me yet.",
        "gift_wrap": "Drop that instruction about presentation. I'm undecided about gift wrapping.",
        "cancel_order": "My message about the fate of the order was premature. Set that request aside while I decide.",
    },
}

ITEMS = {
    "train": (
        "desk lamp",
        "garden fork",
        "bread pan",
        "travel mug",
        "picnic blanket",
        "hiking poles",
        "tea towels",
        "tea kettle",
        "beach bag",
        "reading glasses",
        "photo frame",
        "wool socks",
        "floor mat",
        "tool roll",
    ),
    "dev": (
        "puzzle box",
        "woven basket",
        "paint brushes",
        "safety goggles",
        "shoe rack",
        "taper candles",
        "camera strap",
        "foam pillow",
        "pen holder",
        "phone stand",
        "rubber boots",
        "rice cooker",
    ),
    "test": (
        "camp stool",
        "folding fan",
        "bike light",
        "ladder shelf",
        "sewing kit",
        "soap dish",
        "coaster set",
        "dog brush",
        "tackle box",
        "yoga block",
        "paper lantern",
        "baking book",
        "rain jacket",
        "tea strainer",
    ),
}


class Change(NamedTuple):
    field: str
    value: str | bool | None
    text: str


class Scenario(NamedTuple):
    active: tuple[str, ...]
    transcript: str


SCENARIOS = {
    "train": (
        Scenario(
            ("first",),
            """Customer: I just checked out with a {item}. Is there still time to update it?
Agent: Yes. The parcel hasn't gone to the warehouse yet.
Customer: {first}
Agent: I have your note for that purchase.""",
        ),
        Scenario(
            ("first", "replacement"),
            """Customer: I put the {item} order through this morning. {first}
Agent: I'll wait until you confirm your request.
Customer: Hang on, I changed my mind. {replacement}
Agent: Understood.""",
        ),
        Scenario(
            ("first", "other"),
            """Agent: I've pulled up the purchase for the {item}. What would you like changed?
Customer: {first}
Agent: Anything else while I have the page up?
Customer: Yes. {other}""",
        ),
        Scenario(
            ("first", "withdrawal"),
            """Customer: About the {item} I bought last night: {first}
Agent: I can hold the update until you're ready.
Customer: {withdrawal}
Agent: Okay, I'll wait to hear back.""",
        ),
        Scenario(
            (),
            """Customer: I'm checking in on the {item}. What can still be changed?
Agent: An example of a change request would be “{first}”
Customer: Thanks, I only wanted to know what was possible. Has the receipt been sent?
Agent: Yes, the receipt is already available.""",
        ),
        Scenario(
            ("first", "other", "replacement"),
            """Customer: Can you find the {item} I ordered? {first}
Agent: I have the record open. Do you need anything else?
Customer: {other}
Agent: I have both notes here.
Customer: The second note still stands. Replace my first request with this: {replacement}""",
        ),
        Scenario(
            ("first", "other", "withdrawal"),
            """Agent: Your {item} order is in the queue. What should I pass on?
Customer: {first} {other}
Agent: I can send both to the warehouse team.
Customer: {withdrawal} My other request still applies.""",
        ),
        Scenario(
            ("first", "other", "third"),
            """Customer: I have the wrong settings on my {item} order.
Agent: Tell me everything you want on the updated order.
Customer: {first} {other} {third}
Agent: That's all on the ticket.""",
        ),
    ),
    "dev": (
        Scenario(
            ("first",),
            """Agent: This ticket was closed as a receipt question. The {item} hasn't been packed.
Customer: Could you reopen the ticket? There's a change I'd like to make.
Agent: I've reopened it.
Customer: {first}""",
        ),
        Scenario(
            ("first", "replacement"),
            """Agent: I can edit Sunday's order with the {item} in it.
Customer: Great, I read the email wrong. {first}
Agent: The original settings are in the order summary on the right.
Customer: I see them now. Update the same setting differently, please. {replacement}""",
        ),
        Scenario(
            ("first", "other"),
            """Customer: Has the {item} left the store? I still have a couple of updates.
Agent: It's been picked but the box is still here.
Customer: Okay. {first} {other}
Agent: I wrote those down. Did you also want the tracking number?
Customer: When you have it, thanks.""",
        ),
        Scenario(
            ("first", "withdrawal"),
            """Agent: The checkout team just sent me your ticket about the {item}.
Customer: {first}
Agent: Let me find where that goes on our form.
Customer: Before you submit the form, there's an update. {withdrawal}""",
        ),
        Scenario(
            (),
            """Customer: I'm comparing the {item} receipt with my old order for a {other_item}.
Agent: The old ticket records your instruction as “{first}”
Customer: Correct, that's the historical order. I only need a copy of today's receipt.
Agent: The printable copy is under Billing.""",
        ),
        Scenario(
            ("first", "replacement", "other"),
            """Customer: This is for the {item}. {first}
Customer: Actually, one correction before you read that: {replacement}
Agent: I'm now on the page. Anything else?
Customer: One more change, in addition to the corrected request. {other}""",
        ),
        Scenario(
            ("first", "other", "withdrawal"),
            """Agent: I can take your instructions here for the {item}.
Customer: {first}
Customer: Separately, {other}
Agent: I'll forward those once you're done.
Customer: {withdrawal} Apply only the separate instruction.""",
        ),
        Scenario(
            ("first", "other", "third"),
            """Agent: The {item} is the only thing in this purchase. Do I have it right?
Customer: That's the one. {first}
Agent: Would you like me to note that for the order desk?
Customer: Yes. I also have two more requests: {other} {third}""",
        ),
    ),
    "test": (
        Scenario(
            ("first",),
            """Agent: Are we talking about your {item} or the {other_item} you bought in spring?
Customer: The {item}, the one that's still processing.
Agent: I have it here. The spring order is archived.
Customer: I've got one request for the processing order. {first}""",
        ),
        Scenario(
            ("first", "replacement"),
            """Customer: I'm messaging from the order page for the {item}. {first}
Agent: I'm transferring you to the order desk. They'll see your message.
Order desk: I can see it. Are those instructions current?
Customer: No, discard that version. {replacement}
Order desk: Thanks for confirming.""",
        ),
        Scenario(
            ("first", "other"),
            """Customer: A coworker suggested I paste this for the {other_item}: “{replacement}”
Agent: Should I open the record for that item?
Customer: No, that's only what she suggested. Open my {item} purchase. {first} {other}
Agent: I'm on the correct order now.""",
        ),
        Scenario(
            ("first", "withdrawal"),
            """Agent: The {item} has been handed off to the order desk, but they haven't actioned anything.
Customer: {first}
Agent: They can see your chat as it comes in.
Customer: Quick follow-up before they take it. {withdrawal}""",
        ),
        Scenario(
            (),
            """Customer: If I type “{first}” for my {item}, will the checkout fees be recalculated?
Agent: The summary will show any updated charges before you confirm a request.
Customer: I'm only asking about the form. Where is the original receipt?
Agent: Look in the order details.""",
        ),
        Scenario(
            ("first", "other", "replacement"),
            """Agent: The {item} still shows as open on my screen.
Customer: I have two instructions. {first} {other}
Agent: I'll wait. It looks like you're still typing.
Customer: All the parts of that message are right except the first instruction. Use this for it: {replacement}""",
        ),
        Scenario(
            ("other", "first", "withdrawal"),
            """Customer: I need an update for the {item}. {other}
Agent: Seen. Any other instructions for that package?
Customer: {first}
Agent: Those are both in the transcript.
Customer: {withdrawal} Please go ahead with the first thing I asked for when I opened the chat.""",
        ),
        Scenario(
            ("first", "other", "third"),
            """Customer: My first chat about the {item} disconnected.
Agent: I don't have that transcript. Could you restate everything here?
Customer: Sure, here's the complete version. {first} {other}
Agent: I've added those to my notes.
Customer: Thanks. One more for the same order: {third}""",
        ),
    ),
}


def build_row(split: str, scenario: Scenario, rng: random.Random) -> tuple[str, dict]:
    """Render one dialogue and replay its active instructions into the gold record."""
    requests = REQUESTS[split]
    field, other_field, third_field = rng.sample(list(requests), 3)
    choices = {name: tuple(values) for name, values in requests.items()}
    if "third" in scenario.active:
        choices["cancel_order"] = (False,)
    first = rng.choice(choices[field])
    replacement = rng.choice([value for value in requests[field] if value != first])
    other = rng.choice(choices[other_field])
    third = rng.choice(choices[third_field])
    item, other_item = rng.sample(ITEMS[split], 2)
    changes = {
        "first": Change(field, first, rng.choice(requests[field][first])),
        "replacement": Change(field, replacement, rng.choice(requests[field][replacement])),
        "other": Change(other_field, other, rng.choice(requests[other_field][other])),
        "third": Change(third_field, third, rng.choice(requests[third_field][third])),
        "withdrawal": Change(field, None, WITHDRAWALS[split][field]),
    }
    transcript = scenario.transcript.format(
        item=item, other_item=other_item, **{name: change.text for name, change in changes.items()}
    )
    label: dict[str, str | bool | None] = dict.fromkeys(requests)
    for event in scenario.active:
        change = changes[event]
        label[change.field] = change.value
    return transcript, {
        "messages": [
            {"role": "user", "content": PROMPT + transcript},
            {"role": "assistant", "content": json.dumps(label, separators=(",", ":"))},
        ]
    }


def build_split(split: str, size: int, seed: int) -> dict[str, dict]:
    """Draw distinct transcripts with evenly distributed scenario families."""
    if size <= 0:
        raise ValueError(f"{split} size must be positive")
    rng = random.Random(seed)
    rows = {}
    families = SCENARIOS[split]
    for index in range(size):
        family = families[index % len(families)]
        for _ in range(1000):
            transcript, row = build_row(split, family, rng)
            if transcript not in rows:
                rows[transcript] = row
                break
        else:
            raise ValueError(f"Too many {split} rows requested for the available dialogue variations")
    shuffled = list(rows.items())
    rng.shuffle(shuffled)
    return dict(shuffled)


def verify_splits(splits: dict[str, dict[str, dict]]) -> float:
    """Reject cross-split exact matches and transcript 5-gram Jaccard similarity of 0.70 or higher."""
    ngrams = {}
    for split, rows in splits.items():
        ngrams[split] = []
        for transcript in rows:
            words = re.findall(r"\w+", transcript.lower())
            ngrams[split].append({tuple(words[index : index + 5]) for index in range(len(words) - 4)})
    closest = 0.0
    for left, right in combinations(splits, 2):
        if splits[left].keys() & splits[right].keys():
            raise ValueError(f"Exact transcript overlap between {left} and {right}")
        for left_ngrams in ngrams[left]:
            for right_ngrams in ngrams[right]:
                shared = len(left_ngrams & right_ngrams)
                if shared:
                    similarity = shared / (len(left_ngrams) + len(right_ngrams) - shared)
                    if similarity >= 0.70:
                        raise ValueError(f"Near-duplicate transcripts between {left} and {right}: {similarity:.3f}")
                    closest = max(closest, similarity)
    return closest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    for name, (size, seed) in SPLIT_DEFAULTS.items():
        parser.add_argument(f"--{name}-size", type=int, default=size)
        parser.add_argument(f"--{name}-seed", type=int, default=seed)
    args = parser.parse_args()
    splits = {
        split: build_split(split, getattr(args, f"{split}_size"), getattr(args, f"{split}_seed"))
        for split in SPLIT_DEFAULTS
    }
    highest_similarity = verify_splits(splits)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for split, rows in splits.items():
        path = args.output_dir / f"{split}.jsonl"
        with path.open("w", encoding="utf-8") as output:
            for row in rows.values():
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"{split}: {len(rows)} conversations in {path}")  # noqa: T201
    print(f"Maximum cross-split transcript 5-gram Jaccard similarity: {highest_similarity:.3f}")  # noqa: T201


if __name__ == "__main__":
    main()
