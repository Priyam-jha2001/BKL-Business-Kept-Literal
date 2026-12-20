import argparse
import csv
import hashlib
import json
import random
import time

from google import genai
from google.genai import types

from core.config import DATA_DIR, HOSTED_MODEL, RESULTS_DIR, SEED, TEST_SHA256
from core.evaluate import HOSTED_PAUSE, read_jsonl
from core.infer import parse_answer

SYSTEMS = {"base3": "base3", "tuned": "n1000_seed0", "mixed": "n1000_seed0_jargon300", "hosted": "hosted"}
SHEET_SYSTEMS = ["base3", "tuned", "hosted"]  # the three systems in the human-rated dev sheet
SHEET = RESULTS_DIR / "judge_dev_sheet.csv"
JUDGE_PROMPT = """You check summaries of work emails.

Email:
{email}

Summary:
{summary}

Is every statement in the summary supported by the email? Reply with JSON: {{"supported": true}} or {{"supported": false}}."""


def summary_rows(split, records, systems):
    """One row per (email, system) with the summary that system wrote; rows without a summary are dropped."""
    rows = []
    for system in systems:
        preds = {p["id"]: p["text"] for p in read_jsonl(RESULTS_DIR / f"{split}_{SYSTEMS[system]}_preds.jsonl")}
        for record in records:
            answer = parse_answer(preds[record["id"]]) or {}
            rows.append({"id": record["id"], "system": system, "email": record["email"], "summary": str(answer.get("summary") or "")})
    return [row for row in rows if row["summary"]]


def judge(email, summary):
    client = genai.Client()
    response = client.models.generate_content(
        model=HOSTED_MODEL,
        contents=JUDGE_PROMPT.format(email=email, summary=summary),
        config=types.GenerateContentConfig(temperature=0, response_mime_type="application/json"),
    )
    return (parse_answer(response.text) or {}).get("supported") is True


def judge_rows(rows, out_path):
    """Judge every row not yet saved in out_path, then return {(id, system): supported}."""
    done = {(r["id"], r["system"]) for r in read_jsonl(out_path)} if out_path.exists() else set()
    with open(out_path, "a", encoding="utf-8", newline="\n") as f:
        for row in rows:
            if (row["id"], row["system"]) in done:
                continue
            supported = judge(row["email"], row["summary"])
            f.write(json.dumps({"id": row["id"], "system": row["system"], "supported": supported}) + "\n")
            f.flush()
            print(row["id"], row["system"], supported, flush=True)
            time.sleep(HOSTED_PAUSE)
    return {(r["id"], r["system"]): r["supported"] for r in read_jsonl(out_path)}


def write_sheet():
    rows = summary_rows("dev", read_jsonl(DATA_DIR / "dev.jsonl")[:10], SHEET_SYSTEMS)
    with open(SHEET, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "system", "email", "summary", "human"])
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, "human": ""})
    print(f"wrote {len(rows)} rows to {SHEET}")


def validate():
    with open(SHEET, encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["human"].strip().lower() in ("yes", "no")]
    verdicts = judge_rows(rows, RESULTS_DIR / "judge_dev_raw.jsonl")
    agree = sum((r["human"].strip().lower() == "yes") == verdicts[(r["id"], r["system"])] for r in rows)
    result = {"rated": len(rows), "agreement": round(agree / len(rows), 3)}
    (RESULTS_DIR / "judge_dev.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(result)


def judge_test():
    path = DATA_DIR / "test.jsonl"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == TEST_SHA256, "test.jsonl changed: refusing to evaluate"
    records = random.Random(SEED).sample(read_jsonl(path), 50)
    rows = summary_rows("test", records, SYSTEMS)
    verdicts = judge_rows(rows, RESULTS_DIR / "judge_test_raw.jsonl")
    result = {}
    for system in SYSTEMS:
        judged = [verdicts[(r["id"], r["system"])] for r in rows if r["system"] == system]
        result[system] = {"summaries": len(judged), "faithful_rate": round(sum(judged) / len(judged), 3)}
    (RESULTS_DIR / "judge_test.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["sheet", "validate", "test"])
    command = parser.parse_args().command
    {"sheet": write_sheet, "validate": validate, "test": judge_test}[command]()


if __name__ == "__main__":
    main()
