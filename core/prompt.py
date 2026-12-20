import json

SYSTEM_PROMPT = """Read the work email and return exactly one JSON object with these keys, in this order:
summary: one or two plain-English sentences saying what the email really means for the reader, in the third person, calling the reader you.
needs_reply: true if the email asks the reader for anything, otherwise false.
asks: a list of {"task", "owner", "due"}, one for each request for action or information.
meetings: a list of {"what", "when", "change"}, one for each meeting request (change false) or change to a meeting (change true).
shared: a list of things delivered or confirmed in this email.
people: a list of people named as involved.
Copy task, owner, due, what, when, shared and people as short text spans from the email. Use null when owner, due or when is not stated. Use empty lists when there is nothing. Never invent anything. Output only the JSON."""

KEY_ORDER = ["summary", "needs_reply", "asks", "meetings", "shared", "people"]


def build_messages(email, shots=()):
    """System prompt, optional few-shot (email, answer) pairs, then the email."""
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for shot_email, shot_answer in shots:
        messages.append({"role": "user", "content": shot_email})
        messages.append({"role": "assistant", "content": shot_answer})
    messages.append({"role": "user", "content": email})
    return messages


def target_to_json(target):
    return json.dumps({key: target[key] for key in KEY_ORDER}, ensure_ascii=False)
