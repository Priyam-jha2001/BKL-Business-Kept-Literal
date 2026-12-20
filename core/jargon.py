import json
import random

from core.config import DATA_DIR, SEED

N_EMAILS = 300
NAMES = ["Priya", "Daniel", "Markus", "Sara", "Lena", "Jonas", "Aisha", "Mateo",
         "Hana", "Lukas", "Fatima", "Oscar", "Elif", "Noor", "Felix", "Chiara"]
THINGS = ["the vendor deck", "the Q3 roadmap", "the budget slides", "the onboarding doc", "the pricing proposal",
          "the survey results", "the launch plan", "the hiring plan", "the client renewal", "the OKR draft"]
DOCS = ["last quarter's numbers", "the latest org chart", "the updated timeline", "the meeting notes",
        "the competitor analysis", "the draft contract"]
MEETINGS = ["1:1", "weekly sync", "standup", "roadmap review", "QBR prep"]
TIMES = ["Monday at 10am", "Tuesday at 2pm", "Wednesday at 11am", "Thursday at 9:30am", "Friday at 3pm"]
DUES = [("before Thursday's sync", "before Thursday's sync"), ("by EOD", "by the end of today"),
        ("by EOW", "by the end of the week"), ("ASAP", "as soon as possible"), ("by Monday", "by Monday")]
ASKS = [  # (jargon sentence, task span copied into the label, plain meaning for the summary)
    ("Could you take a first pass at {thing}{due}?", "take a first pass at {thing}", "draft {thing}"),
    ("Can you loop in {other} on {thing}{due}?", "loop in {other} on {thing}", "involve {other} in {thing}"),
    ("Would be great if you could put together a quick one-pager on {thing}{due}.",
     "put together a quick one-pager on {thing}", "write a one-page summary of {thing}"),
    ("Can you double-click on {thing} and flag any blockers{due}?", "double-click on {thing} and flag any blockers",
     "look closely at {thing} and report any problems"),
    ("Please ping me with your bandwidth for {thing}{due}.", "ping me with your bandwidth for {thing}",
     "say how much time you have for {thing}"),
    ("Could you socialize {thing} with the team{due}?", "socialize {thing} with the team", "share {thing} with the team"),
    ("Can you action the feedback on {thing}{due}?", "action the feedback on {thing}", "make the requested changes to {thing}"),
    ("Can you get {other} to sign off on {thing}{due}?", "get {other} to sign off on {thing}",
     "get approval for {thing} from {other}"),
    ("Mind taking point on {thing}{due}?", "taking point on {thing}", "take responsibility for {thing}"),
    ("Can you close the loop with {other} on {thing}{due}?", "close the loop with {other} on {thing}",
     "follow up with {other} to finish {thing}"),
]
OPENERS = ["Hope you're well!", "Just circling back on {thing}.", "Quick one:", "Touching base on {thing}."]
SHARES = ["I've dropped {doc} in the shared drive for visibility.", "FYI, attaching {doc} so we're all on the same page.",
          "Sharing {doc} ahead of time so we're aligned."]
FILLERS = ["No pressure if you're swamped, happy to take it offline.", "Let's not boil the ocean here.",
           "Just want to make sure we're all rowing in the same direction.", "Appreciate you!",
           "Happy to jump on a quick call if easier.", "Let's keep the momentum going."]
SIGNOFFS = ["Best,", "Thanks!", "Cheers,", "Thx,"]


def make_ask(rng, owner, sender):
    sentence, span, plain = rng.choice(ASKS)
    other = rng.choice([name for name in NAMES if name not in (owner, sender)])
    thing = rng.choice(THINGS)
    due, plain_due = rng.choice(DUES + [(None, None)] * 3)
    text = sentence.format(thing=thing, other=other, due=f" {due}" if due else "")
    task = span.format(thing=thing, other=other)
    clause = "asks you to " + plain.format(thing=thing, other=other) + (f" {plain_due}" if due else "")
    people = [other] if "{other}" in sentence else []
    return text, {"task": task, "owner": owner, "due": due}, clause, people


def make_meeting(rng):
    meeting = rng.choice(MEETINGS)
    old, new = rng.sample(TIMES, 2)
    kind = rng.choice(["push", "moves", "request"])
    if kind == "push":
        return (f"Also, can we push our {meeting} from {old} to {new}?",
                {"what": meeting, "when": new, "change": True}, f"wants to move your {meeting} to {new}", True)
    if kind == "moves":
        return (f"Heads-up: our {meeting} moves from {old} to {new}.",
                {"what": meeting, "when": new, "change": True}, f"says your {meeting} moves to {new}", False)
    thing = rng.choice(THINGS)
    return (f"Can we grab 30 minutes on {new} to sync on {thing}?",
            {"what": f"sync on {thing}", "when": new, "change": False}, f"wants to meet on {new} to sync on {thing}", True)


def join_clauses(clauses):
    return clauses[0] if len(clauses) == 1 else ", ".join(clauses[:-1]) + " and " + clauses[-1]


def make_email(rng):
    owner, sender = rng.sample(NAMES, 2)
    parts = [f"Hi {owner},", rng.choice(OPENERS).format(thing=rng.choice(THINGS))]
    asks, meetings, shared, people, clauses = [], [], [], [owner], []
    needs_reply = False
    for _ in range(rng.choice([0, 1, 1, 2])):
        text, ask, clause, others = make_ask(rng, owner, sender)
        parts.append(text)
        asks.append(ask)
        clauses.append(clause)
        people += others
        needs_reply = True
    if rng.random() < 0.4:
        text, meeting, clause, is_request = make_meeting(rng)
        parts.append(text)
        meetings.append(meeting)
        clauses.append(clause)
        needs_reply = needs_reply or is_request
    if rng.random() < 0.4:
        doc = rng.choice(DOCS)
        parts.append(rng.choice(SHARES).format(doc=doc))
        shared.append(doc)
        clauses.append(f"shares {doc}")
    parts += [rng.choice(FILLERS), f"{rng.choice(SIGNOFFS)} {sender}"]
    if clauses:
        summary = f"{sender} {join_clauses(clauses)}."
    else:
        summary = f"{sender} sends a short friendly note."
    if not needs_reply:
        summary += " Nothing is needed from you."
    target = {"summary": summary, "needs_reply": needs_reply, "asks": asks, "meetings": meetings,
              "shared": shared, "people": list(dict.fromkeys(people + [sender]))}
    return " ".join(parts), target


def main():
    rng = random.Random(SEED)
    with open(DATA_DIR / "jargon_train.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for i in range(N_EMAILS):
            email, target = make_email(rng)
            record = {"id": f"jargon_train#{i}", "thread_id": f"jargon_train#{i}", "email": email, "target": target}
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            if i < 2:
                print(email, "\n", json.dumps(target, indent=2), "\n")
    print(f"wrote {N_EMAILS} synthetic jargon emails")


if __name__ == "__main__":
    main()
