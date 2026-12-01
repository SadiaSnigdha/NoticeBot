"""Build the 50-notice corpus and its manually authored answer key."""

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent

organizations = [
    "Northwind Grid", "Contoso Cloud", "Blue Harbor Bank", "Fabrikam Transit",
    "Adventure Works Energy", "Tailspin Health", "Woodgrove Data", "Proseware Telecom",
]
jurisdictions = [
    "Ontario", "California", "Texas", "New York", "British Columbia",
    "Quebec", "Washington", "Illinois",
]
types = ["compliance", "rate_change", "service_outage", "privacy", "safety"]

corpus = []
answer_key = {}

for index in range(1, 51):
    org = organizations[(index - 1) % len(organizations)]
    jurisdiction = jurisdictions[(index - 1) % len(jurisdictions)]
    notice_type = types[(index - 1) % len(types)]
    notice_id = f"DN-{index:03d}"
    effective_day = (index % 28) + 1
    effective_date = f"2026-{((index - 1) % 12) + 1:02d}-{effective_day:02d}"
    has_deadline = index % 4 != 0
    deadline_month = ((index - 1) % 12) + 1
    deadline = f"2026-{deadline_month:02d}-{effective_day:02d}" if has_deadline else None
    penalty = None if index % 5 == 0 else float((index * 125) + 75)
    currency = "USD" if penalty is not None and index % 3 else ("EUR" if penalty is not None else None)
    if penalty is not None and index % 11 == 0:
        currency = "GBP"
    elif penalty is not None and index % 13 == 0:
        currency = "CAD"
    action = {
        "compliance": "Submit the completed compliance report",
        "rate_change": "Review the revised tariff and update customer billing",
        "service_outage": "Follow the outage advisory and report affected services",
        "privacy": "Notify affected customers and update the privacy register",
        "safety": "Suspend affected operations and complete the safety inspection",
    }[notice_type]
    contact_email = f"notices{index:03d}@{org.lower().replace(' ', '')}.example"

    penalty_text = (
        f" A penalty of {penalty:,.2f} {currency} may apply."
        if penalty is not None
        else " No monetary penalty is specified."
    )
    deadline_text = f" The response deadline is {deadline}." if deadline else " No response deadline is stated."
    text = (
        f"{notice_id} is a {notice_type.replace('_', ' ')} notice issued by {org} "
        f"for {jurisdiction}. It takes effect on {effective_date}.{deadline_text}"
        f"{penalty_text} Required action: {action}. "
        f"Questions may be sent to {contact_email}."
    )

    corpus.append({"notice_id": notice_id, "text": text})
    answer_key[notice_id] = {
        "schema_version": 1,
        "notice_id": notice_id,
        "notice_type": notice_type,
        "organization": org,
        "jurisdiction": jurisdiction,
        "effective_date": effective_date,
        "deadline": deadline,
        "action_required": action,
        "penalty_amount": penalty,
        "currency": currency,
        "contact_email": contact_email,
    }


(ROOT / "data").mkdir(exist_ok=True)
(ROOT / "data" / "corpus.json").write_text(
    json.dumps(corpus, indent=2), encoding="utf-8"
)
(ROOT / "data" / "answer_key.json").write_text(
    json.dumps(answer_key, indent=2), encoding="utf-8"
)
print("Created 50 notices and an answer key.")
