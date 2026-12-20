import hashlib
import json
import random
import re

from core.config import DATA_DIR, RAW_DIR, SEED

SKIP_EVENTS = {"O", "", "Amend_Action_Data"}
PRONOUNS = {"i", "me", "my", "you", "your", "we", "us", "our", "he", "him", "his", "she", "her", "they", "them", "their", "all", "everyone"}


def extract_args(words, labels):
    """BIO labels of one event instance -> list of [argument name, span text]."""
    args = []
    previous = None
    for word, label in zip(words, labels):
        if label == "O":
            previous = None
            continue
        role = label.split(":", 1)[1]
        name = role.replace("B-", "").replace("I-", "").strip()
        if "I-" in role and name == previous:
            args[-1][1] += " " + word
        else:
            args.append([name, word])
        previous = name
    return args


def first(args, *keys):
    """Text of the first argument whose name contains a key; keys are tried in order."""
    for key in keys:
        for name, text in args:
            if key.lower() in name.lower():
                return text
    return None


def when_of(args):
    """Date and time arguments joined, date first; None if neither exists."""
    parts = [first(args, "Date"), first(args, "Time")]
    return " ".join(part for part in parts if part) or None


def add_event(target, event_type, args):
    owner = " and ".join(text for name, text in args if "member" in name.lower()) or None
    task = None
    due = None
    if event_type == "Request_Action":
        task, due = first(args, "Description"), when_of(args)
    elif event_type == "Request_Data":
        task, due = first(args, "idString", "Data Type", "Data Value"), when_of(args)
    elif event_type in ("Request_Action_Data", "Request_Meeting_Data"):
        task = first(args, "Description", "Meeting Name", "Agenda")
    elif event_type == "Request_Meeting":
        what = first(args, "Meeting Name", "Agenda") or "meeting"
        target["meetings"].append({"what": what, "when": when_of(args), "change": False})
    elif event_type == "Amend_Meeting_Data":
        what = first(args, "Meeting Name", "Agenda") or "meeting"
        revised = [arg for arg in args if "revision" in arg[0].lower()]
        target["meetings"].append({"what": what, "when": when_of(revised) or when_of(args), "change": True})
    elif event_type == "Amend_Data":
        shared = first(args, "Revision", "idString", "Data Value", "Data Type")
        if shared:
            target["shared"].append(shared)
    elif event_type == "Deliver_Data":
        shared = first(args, "idString", "Data Value", "Data Type")
        if shared:
            target["shared"].append(shared)
    elif event_type in ("Deliver_Action_Data", "Deliver_Meeting_Data"):
        shared = first(args, "Description", "Meeting Name", "Agenda")
        if shared:
            target["shared"].append(shared)
    if task:
        target["asks"].append({"task": task, "owner": owner, "due": due})
    target["people"] += [text for name, text in args if "member" in name.lower() or "owner" in name.lower()]


def clean_people(spans):
    """De-duplicate case-insensitively and drop pronoun-only spans."""
    people = []
    seen = set()
    for span in spans:
        key = span.lower()
        if key not in PRONOUNS and key not in seen:
            seen.add(key)
            people.append(span)
    return people


def convert_email(words, turn_events):
    target = {"needs_reply": False, "asks": [], "meetings": [], "shared": [], "people": []}
    for event_type, event in turn_events.items():
        if event_type in SKIP_EVENTS:
            continue
        if event_type.startswith("Request"):
            target["needs_reply"] = True
        for labels in event["labels"]:
            assert len(labels) == len(words), "label/word length mismatch"
            add_event(target, event_type, extract_args(words, labels))
    target["people"] = clean_people(target["people"])
    return target


def convert_split(split):
    records = []
    for path in sorted((RAW_DIR / split).glob("*.json")):
        thread = json.loads(path.read_text(encoding="utf-8"))
        turns = list(thread["events"].values())
        assert len(turns) == len(thread["sentences"]), path.name
        for turn, (words, turn_events) in enumerate(zip(thread["sentences"], turns)):
            words = [" ".join(w) if isinstance(w, list) else w for w in words]  # a few MailEx items are lists like [""]
            text = " ".join(words).strip()
            if not text:  # empty placeholder email: nothing to simplify
                continue
            records.append({
                "id": f"{path.name}#{turn}",
                "thread_id": path.name,
                "email": text,
                "target": convert_email(words, turn_events),
            })
    return records


def text_hash(text):
    normalized = re.sub(r"\s+", " ", text.lower()).strip()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def drop_overlap(train, dev, test):
    """Remove train emails whose thread or normalized text also appears in dev or test."""
    held_out = dev + test
    threads = {r["thread_id"] for r in held_out}
    texts = {text_hash(r["email"]) for r in held_out}
    kept = [r for r in train if r["thread_id"] not in threads and text_hash(r["email"]) not in texts]
    dev_test = {text_hash(r["email"]) for r in dev} & {text_hash(r["email"]) for r in test}
    print(f"overlap: dropped {len(train) - len(kept)} train emails; dev/test shared texts: {len(dev_test)}")
    return kept


def write_jsonl(records, path):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def print_stats(name, records):
    targets = [r["target"] for r in records]
    asks = [ask for t in targets for ask in t["asks"]]
    empty = sum(not (t["asks"] or t["meetings"] or t["shared"]) for t in targets)
    print(
        f"{name}: {len(records)} emails | needs_reply {sum(t['needs_reply'] for t in targets)} | "
        f"asks {len(asks)} (with due {sum(a['due'] is not None for a in asks)}) | "
        f"meetings {sum(len(t['meetings']) for t in targets)} | "
        f"shared {sum(len(t['shared']) for t in targets)} | empty {empty}"
    )


def main():
    train, dev, test = convert_split("train"), convert_split("dev"), convert_split("test")
    train = drop_overlap(train, dev, test)
    random.Random(SEED).shuffle(train)
    for name, records in (("train", train), ("dev", dev), ("test", test)):
        write_jsonl(records, DATA_DIR / f"{name}.jsonl")
        print_stats(name, records)
    print("test.jsonl SHA-256:", hashlib.sha256((DATA_DIR / "test.jsonl").read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
