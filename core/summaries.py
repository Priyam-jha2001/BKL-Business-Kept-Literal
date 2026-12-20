import argparse
import json

from core.config import DATA_DIR, SUMMARY_MODEL
from core.infer import load_model

OUT_PATH = DATA_DIR / "train_summaries.jsonl"
BATCH_SIZE = 8
SYSTEM = "You write short, faithful plain-English summaries of work emails."
INSTRUCTION = (
    "Below is a work email and the facts already extracted from it. "
    "Write one or two plain-English sentences saying what the email really means for the reader: "
    "what is asked, of whom, by when, and what is shared. "
    "Write in the third person and call the reader you. Name the sender only if the email names them, otherwise say the sender. Never add names, dates or deadlines that are not in the email. "
    "Use only facts stated in the email. Do not add advice or opinions. Reply with the sentences only."
)


def build_messages(record):
    facts = json.dumps(record["target"], ensure_ascii=False)
    user = f"{INSTRUCTION}\n\nEmail:\n{record['email']}\n\nFacts:\n{facts}"
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def summarize_batch(model, tokenizer, records):
    prompts = [tokenizer.apply_chat_template(build_messages(r), add_generation_prompt=True, tokenize=False) for r in records]
    inputs = tokenizer(prompts, return_tensors="pt", padding=True).to("cuda")
    output = model.generate(**inputs, max_new_tokens=120, do_sample=False)
    new_tokens = output[:, inputs["input_ids"].shape[1]:]
    return [text.strip() for text in tokenizer.batch_decode(new_tokens, skip_special_tokens=True)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=1000)
    args = parser.parse_args()

    lines = (DATA_DIR / "train.jsonl").read_text(encoding="utf-8").splitlines()[: args.n]
    records = [json.loads(line) for line in lines]
    done = set()
    if OUT_PATH.exists():
        done = {json.loads(line)["id"] for line in OUT_PATH.read_text(encoding="utf-8").splitlines()}
    todo = [r for r in records if r["id"] not in done]
    print(f"{len(done)} already done, {len(todo)} to do")

    model, tokenizer = load_model(SUMMARY_MODEL)
    tokenizer.padding_side = "left"
    with open(OUT_PATH, "a", encoding="utf-8", newline="\n") as f:
        for start in range(0, len(todo), BATCH_SIZE):
            batch = todo[start : start + BATCH_SIZE]
            for record, summary in zip(batch, summarize_batch(model, tokenizer, batch)):
                f.write(json.dumps({"id": record["id"], "summary": summary}, ensure_ascii=False) + "\n")
            f.flush()
            print(f"{start + len(batch)}/{len(todo)}", flush=True)


if __name__ == "__main__":
    main()
