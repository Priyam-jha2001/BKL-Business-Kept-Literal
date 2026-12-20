import json
import time

from google.genai import errors

from core.config import DATA_DIR, RESULTS_DIR
from core.evaluate import HOSTED_PAUSE, read_jsonl
from core.infer import hosted_response

N_EMAILS = 20
PRICE_INPUT = 0.30   # USD per 1M input tokens, gemini-3.5-flash-lite paid tier, checked 20 Dec 2026
PRICE_OUTPUT = 2.50  # USD per 1M output tokens, thinking tokens are billed as output


def main():
    totals = {"input_tokens": 0, "output_tokens": 0, "thinking_tokens": 0, "seconds": 0.0}
    measured = 0
    for record in read_jsonl(DATA_DIR / "dev.jsonl")[:N_EMAILS]:
        start = time.perf_counter()
        try:
            response = hosted_response(record["email"])
        except errors.ServerError as error:
            print("skipped (server overloaded):", error.code)
            time.sleep(30)
            continue
        totals["seconds"] += time.perf_counter() - start
        usage = response.usage_metadata
        totals["input_tokens"] += usage.prompt_token_count or 0
        totals["output_tokens"] += usage.candidates_token_count or 0
        totals["thinking_tokens"] += usage.thoughts_token_count or 0
        measured += 1
        print(f"{measured} measured", flush=True)
        time.sleep(HOSTED_PAUSE)
    assert measured > 0, "no request succeeded: try again later"
    mean = {key: value / measured for key, value in totals.items()}
    usd_per_email = (mean["input_tokens"] * PRICE_INPUT + (mean["output_tokens"] + mean["thinking_tokens"]) * PRICE_OUTPUT) / 1_000_000
    result = {"emails_measured": measured, **{key: round(value, 2) for key, value in mean.items()}}
    result["usd_per_1000_emails_paid_tier"] = round(usd_per_email * 1000, 3)
    (RESULTS_DIR / "cost_hosted.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
