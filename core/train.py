import argparse
import json
import time

from datasets import Dataset
from peft import LoraConfig
from transformers import set_seed
from trl import SFTConfig, SFTTrainer

from core.config import (
    BASE_MODEL, BATCH_SIZE, CHECKPOINT_DIR, DATA_DIR, EPOCHS, GRAD_ACCUM,
    LEARNING_RATE, LORA_ALPHA, LORA_DROPOUT, LORA_R, MAX_LENGTH,
)
from core.infer import load_model
from core.prompt import build_messages, target_to_json


def to_example(email, target):
    return {
        "prompt": build_messages(email),
        "completion": [{"role": "assistant", "content": target_to_json(target)}],
    }


def load_examples(n):
    """First n MailEx training emails as prompt-completion pairs, with the 7B summaries added."""
    summaries = {}
    for line in (DATA_DIR / "train_summaries.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        summaries[row["id"]] = row["summary"]
    examples = []
    for line in (DATA_DIR / "train.jsonl").read_text(encoding="utf-8").splitlines()[:n]:
        record = json.loads(line)
        examples.append(to_example(record["email"], {"summary": summaries[record["id"]], **record["target"]}))
    return examples


def load_jargon_examples(k):
    """First k synthetic jargon emails; their targets already contain a summary."""
    lines = (DATA_DIR / "jargon_train.jsonl").read_text(encoding="utf-8").splitlines()[:k]
    return [to_example(record["email"], record["target"]) for record in map(json.loads, lines)]


def fits(example, tokenizer):
    text = tokenizer.apply_chat_template(example["prompt"] + example["completion"], tokenize=False)
    return len(tokenizer(text)["input_ids"]) <= MAX_LENGTH


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--jargon", type=int, default=0)
    parser.add_argument("--max_steps", type=int, default=-1)
    args = parser.parse_args()

    set_seed(args.seed)
    model, tokenizer = load_model(BASE_MODEL)
    examples = load_examples(args.n) + load_jargon_examples(args.jargon)
    kept = [e for e in examples if fits(e, tokenizer)]
    print(f"{len(kept)} of {len(examples)} examples fit in {MAX_LENGTH} tokens")

    name = f"n{args.n}_seed{args.seed}" + (f"_jargon{args.jargon}" if args.jargon else "")
    out_dir = CHECKPOINT_DIR / name
    config = SFTConfig(
        output_dir=str(out_dir),
        num_train_epochs=EPOCHS,
        max_steps=args.max_steps,
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM,
        learning_rate=LEARNING_RATE,
        max_length=MAX_LENGTH,
        completion_only_loss=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        bf16=True,
        logging_steps=10,
        save_strategy="no",
        report_to="none",
        seed=args.seed,
    )
    lora = LoraConfig(
        r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,
        target_modules="all-linear", task_type="CAUSAL_LM",
    )
    trainer = SFTTrainer(
        model=model, args=config, train_dataset=Dataset.from_list(kept),
        processing_class=tokenizer, peft_config=lora,
    )
    start = time.perf_counter()
    trainer.train()
    seconds = time.perf_counter() - start
    trainer.save_model(str(out_dir))
    info = {"n": args.n, "seed": args.seed, "jargon": args.jargon, "examples": len(kept), "train_seconds": round(seconds)}
    (out_dir / "train_info.json").write_text(json.dumps(info), encoding="utf-8")
    print(info)


if __name__ == "__main__":
    main()
