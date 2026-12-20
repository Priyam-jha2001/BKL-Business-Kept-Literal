import json
import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from core.config import RESULTS_DIR

COLUMNS = [
    ("asks_f1", "Asks F1"), ("owner_acc", "Owner acc."), ("due_em", "Due EM"),
    ("meetings_f1", "Meetings F1"), ("shared_f1", "Shared F1"), ("people_f1", "People F1"),
    ("needs_reply_acc", "needs_reply acc."), ("invented_ask_rate", "Invented-ask rate"),
    ("valid_json", "Valid JSON"), ("seconds_per_email", "s / email"),
]
SEEDS = ["n1000_seed0", "n1000_seed1", "n1000_seed2"]
CURVE_RUNS = [("base0", 0), ("n100_seed0", 100), ("n250_seed0", 250), ("n500_seed0", 500)]
MIXED = "n1000_seed0_jargon300"
HOSTED_LABEL = "Gemini 3.5 Flash Lite (hosted)"
JARGON_ROWS = [("Base 0-shot", "base0"), ("Base 3-shot", "base3"), ("Tuned, MailEx only (seed 0)", "n1000_seed0"),
               ("Tuned + 300 jargon (seed 0, served)", MIXED), (HOSTED_LABEL, "hosted")]
JUDGE_ROWS = [("Base 3-shot", "base3"), ("Tuned, MailEx only (seed 0)", "tuned"),
              ("Tuned + 300 jargon (seed 0, served)", "mixed"), (HOSTED_LABEL, "hosted")]
JUDGE_EMAILS = 50
TUNED_COLOR, HOSTED_COLOR = "#257de0", "#f47230"


def load(name, split="test"):
    return json.loads((RESULTS_DIR / f"{split}_{name}_metrics.json").read_text(encoding="utf-8"))


def mean_std(key):
    values = [load(name)[key] for name in SEEDS]
    return statistics.mean(values), statistics.stdev(values)


def row(label, cells):
    return f"| {label} | " + " | ".join(cells) + " |"


def header(labels):
    return [row("Model", labels), "|---" * (len(labels) + 1) + "|"]


def metric_row(label, name, split="test"):
    return row(label, [f"{load(name, split)[key]:.3f}" for key, _ in COLUMNS])


def mailex_table():
    lines = header([label for _, label in COLUMNS])
    lines += [metric_row("Base 0-shot", "base0"), metric_row("Base 3-shot", "base3")]
    tuned = [f"{mean:.3f} +/- {std:.3f}" for mean, std in (mean_std(key) for key, _ in COLUMNS)]
    lines.append(row("Tuned N=1,000 (3 seeds)", tuned))
    lines.append(metric_row("Tuned N=1,000 + 300 jargon (seed 0, served)", MIXED))
    lines.append(metric_row(HOSTED_LABEL, "hosted"))
    return "\n".join(lines)


def jargon_table():
    lines = header([label for _, label in COLUMNS])
    lines += [metric_row(label, name, "jargon_test") for label, name in JARGON_ROWS]
    return "\n".join(lines)


def judge_table():
    dev = json.loads((RESULTS_DIR / "judge_dev.json").read_text(encoding="utf-8"))
    test = json.loads((RESULTS_DIR / "judge_test.json").read_text(encoding="utf-8"))
    lines = [f"Judge agreement with {dev['rated']} human-rated dev summaries: {dev['agreement']:.3f}", ""]
    lines += header(["Summaries judged", "Faithful (of judged)", f"Faithful (of all {JUDGE_EMAILS} emails)"])
    for label, name in JUDGE_ROWS:
        result = test[name]
        faithful = round(result["faithful_rate"] * result["summaries"])
        lines.append(row(label, [str(result["summaries"]), f"{result['faithful_rate']:.3f}", f"{faithful / JUDGE_EMAILS:.3f}"]))
    return "\n".join(lines)


def plot_curve():
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, (key, label) in zip(axes, (("asks_f1", "Asks F1"), ("invented_ask_rate", "Invented-ask rate"))):
        sizes = [n for _, n in CURVE_RUNS] + [1000]
        mean, std = mean_std(key)
        values = [load(name)[key] for name, _ in CURVE_RUNS] + [mean]
        ax.plot(sizes, values, color=TUNED_COLOR, linewidth=2, marker="o", markersize=7, label="Qwen2.5-1.5B + LoRA")
        ax.errorbar([1000], [mean], yerr=[std], color=TUNED_COLOR, capsize=4, linewidth=2)
        ax.axhline(load("hosted")[key], color=HOSTED_COLOR, linewidth=2, linestyle="--", label="Gemini 3.5 Flash Lite")
        ax.set_xticks(sizes)
        ax.set_ylim(bottom=0)
        ax.set_xlabel("Training emails (0 = base model, zero-shot)", color="#666666")
        ax.set_ylabel(label, color="#666666")
        ax.set_title(f"{label} on the test set", color="#191919")
        ax.grid(axis="y", color="#e6e6e6", linewidth=1)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "curve_test.png", dpi=150)


def main():
    text = "\n\n".join([
        "## Locked MailEx test set (375 emails)", mailex_table(),
        "## Jargon probe (20 hand-written modern emails, AI-written labels)", jargon_table(),
        f"## Summary faithfulness (Gemini judge, {JUDGE_EMAILS} test emails)", judge_table(),
    ])
    (RESULTS_DIR / "results_tables.md").write_text(text + "\n", encoding="utf-8")
    print(text)
    plot_curve()
    print("wrote", RESULTS_DIR / "results_tables.md", "and", RESULTS_DIR / "curve_test.png")


if __name__ == "__main__":
    main()
