import argparse
import hashlib
import json
import re
import time
from collections import Counter
from pathlib import Path

from peft import PeftModel

from core.config import BASE_MODEL, DATA_DIR, RESULTS_DIR, TEST_SHA256
from core.infer import generate_hosted, generate_local, load_model, parse_answer
from core.prompt import target_to_json

MATCH_THRESHOLD = 0.5
BATCH_SIZE = 8
HOSTED_PAUSE = 60 / 14  # seconds between Gemini calls, to stay under 15 requests per minute


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]


def few_shot_examples():
    """Three fixed short train examples: one with an ask, one with a meeting, one with nothing to do."""
    summaries = {r["id"]: r["summary"] for r in read_jsonl(DATA_DIR / "train_summaries.jsonl")}
    train = [r for r in read_jsonl(DATA_DIR / "train.jsonl") if r["id"] in summaries and len(r["email"].split()) <= 80]
    ask = next(r for r in train if r["target"]["asks"])
    meeting = next(r for r in train if r["target"]["meetings"] and r is not ask)
    empty = next(r for r in train if not (r["target"]["asks"] or r["target"]["meetings"] or r["target"]["shared"]))
    return [(r["email"], target_to_json({"summary": summaries[r["id"]], **r["target"]})) for r in (ask, meeting, empty)]


def write_prediction(f, record, text, seconds):
    f.write(json.dumps({"id": record["id"], "text": text, "seconds": round(seconds, 3)}, ensure_ascii=False) + "\n")
    f.flush()


def predict(records, system, adapter, out_path):
    """Generate answers for the records not yet in out_path and append them one by one."""
    done = {p["id"] for p in read_jsonl(out_path)} if out_path.exists() else set()
    todo = [r for r in records if r["id"] not in done]
    print(f"{len(done)} cached, {len(todo)} to generate")
    if not todo:
        return
    with open(out_path, "a", encoding="utf-8", newline="\n") as f:
        if system == "hosted":
            for i, record in enumerate(todo, 1):
                start = time.perf_counter()
                text = generate_hosted(record["email"])
                write_prediction(f, record, text, time.perf_counter() - start)
                print(f"{i}/{len(todo)}", flush=True)
                time.sleep(HOSTED_PAUSE)
            return
        model, tokenizer = load_model(BASE_MODEL)
        if system == "tuned":
            model = PeftModel.from_pretrained(model, adapter)
        shots = few_shot_examples() if system == "base3" else ()
        for start_index in range(0, len(todo), BATCH_SIZE):
            batch = todo[start_index : start_index + BATCH_SIZE]
            start = time.perf_counter()
            texts = generate_local(model, tokenizer, [r["email"] for r in batch], shots)
            seconds = (time.perf_counter() - start) / len(batch)
            for record, text in zip(batch, texts):
                write_prediction(f, record, text, seconds)
            print(f"{start_index + len(batch)}/{len(todo)}", flush=True)


def norm(text):
    """Lowercase, replace punctuation by spaces, collapse whitespace; None becomes empty."""
    return " ".join(re.sub(r"[^\w\s]", " ", str(text or "").lower()).split())


def overlap_f1(a, b):
    a_tokens, b_tokens = norm(a).split(), norm(b).split()
    common = sum((Counter(a_tokens) & Counter(b_tokens)).values())
    if common == 0:
        return 0.0
    precision, recall = common / len(a_tokens), common / len(b_tokens)
    return 2 * precision * recall / (precision + recall)


def match(pred_texts, gold_texts):
    """Greedy one-to-one matching by token-overlap F1 >= threshold -> list of (pred index, gold index)."""
    pairs = sorted(
        ((overlap_f1(p, g), i, j) for i, p in enumerate(pred_texts) for j, g in enumerate(gold_texts)),
        reverse=True,
    )
    used_pred, used_gold, matches = set(), set(), []
    for score, i, j in pairs:
        if score >= MATCH_THRESHOLD and i not in used_pred and j not in used_gold:
            used_pred.add(i)
            used_gold.add(j)
            matches.append((i, j))
    return matches


def as_list(answer, key, kind):
    """A field of a model answer as a list of items of the expected type; anything else counts as empty."""
    value = answer.get(key)
    return [item for item in value if isinstance(item, kind)] if isinstance(value, list) else []


def add(counts, field, tp, n_pred, n_gold):
    counts[f"{field}_tp"] += tp
    counts[f"{field}_pred"] += n_pred
    counts[f"{field}_gold"] += n_gold


def prf(counts, field):
    tp, n_pred, n_gold = counts[f"{field}_tp"], counts[f"{field}_pred"], counts[f"{field}_gold"]
    precision = tp / n_pred if n_pred else 0.0
    recall = tp / n_gold if n_gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def score(records, preds):
    counts = Counter()
    for record in records:
        gold = record["target"]
        prediction = preds[record["id"]]
        answer = parse_answer(prediction["text"])
        counts["valid_json"] += answer is not None
        answer = answer or {}

        pred_asks = as_list(answer, "asks", dict)
        ask_matches = match([a.get("task") for a in pred_asks], [a["task"] for a in gold["asks"]])
        add(counts, "asks", len(ask_matches), len(pred_asks), len(gold["asks"]))
        for i, j in ask_matches:
            counts["owner_correct"] += norm(pred_asks[i].get("owner")) == norm(gold["asks"][j]["owner"])
            counts["due_correct"] += norm(pred_asks[i].get("due")) == norm(gold["asks"][j]["due"])

        pred_meetings = as_list(answer, "meetings", dict)
        meeting_matches = match([m.get("what") for m in pred_meetings], [m["what"] for m in gold["meetings"]])
        add(counts, "meetings", len(meeting_matches), len(pred_meetings), len(gold["meetings"]))

        pred_shared = as_list(answer, "shared", str)
        add(counts, "shared", len(match(pred_shared, gold["shared"])), len(pred_shared), len(gold["shared"]))

        pred_people = {norm(p) for p in as_list(answer, "people", str) if norm(p)}
        gold_people = {norm(p) for p in gold["people"]}
        add(counts, "people", len(pred_people & gold_people), len(pred_people), len(gold_people))

        counts["needs_reply_correct"] += (answer.get("needs_reply") is True) == gold["needs_reply"]
        if not gold["asks"]:
            counts["no_ask_emails"] += 1
            counts["invented_ask"] += len(pred_asks) > 0
        counts["answer_words"] += len(prediction["text"].split())
        counts["summary_words"] += len(str(answer.get("summary") or "").split())
        counts["seconds"] += prediction["seconds"]

    n = len(records)
    asks_p, asks_r, asks_f1 = prf(counts, "asks")
    metrics = {
        "emails": n,
        "asks_precision": asks_p,
        "asks_recall": asks_r,
        "asks_f1": asks_f1,
        "owner_acc": counts["owner_correct"] / max(counts["asks_tp"], 1),
        "due_em": counts["due_correct"] / max(counts["asks_tp"], 1),
        "meetings_f1": prf(counts, "meetings")[2],
        "shared_f1": prf(counts, "shared")[2],
        "people_f1": prf(counts, "people")[2],
        "needs_reply_acc": counts["needs_reply_correct"] / n,
        "invented_ask_rate": counts["invented_ask"] / max(counts["no_ask_emails"], 1),
        "valid_json": counts["valid_json"] / n,
        "answer_words": counts["answer_words"] / n,
        "summary_words": counts["summary_words"] / n,
        "seconds_per_email": counts["seconds"] / n,
    }
    return {key: round(value, 3) for key, value in metrics.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev", "test", "jargon_dev", "jargon_test"], required=True)
    parser.add_argument("--system", choices=["base0", "base3", "tuned", "hosted"], required=True)
    parser.add_argument("--adapter", help="checkpoint folder, needed for --system tuned")
    parser.add_argument("--limit", type=int, help="only the first N emails, e.g. to save Gemini calls")
    args = parser.parse_args()
    assert args.system != "tuned" or args.adapter, "--system tuned needs --adapter"

    path = DATA_DIR / f"{args.split}.jsonl"
    if args.split == "test":
        assert hashlib.sha256(path.read_bytes()).hexdigest() == TEST_SHA256, "test.jsonl changed: refusing to evaluate"
    records = read_jsonl(path)[: args.limit]
    name = Path(args.adapter).name if args.system == "tuned" else args.system
    RESULTS_DIR.mkdir(exist_ok=True)
    pred_path = RESULTS_DIR / f"{args.split}_{name}_preds.jsonl"

    predict(records, args.system, args.adapter, pred_path)
    preds = {p["id"]: p for p in read_jsonl(pred_path)}
    metrics = score(records, preds)
    (RESULTS_DIR / f"{args.split}_{name}_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
