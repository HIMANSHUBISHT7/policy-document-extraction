from __future__ import annotations

import json


SYSTEM_PROMPT = """
You are an insurance document intelligence extraction engine.

Extract only information supported by the supplied evidence.
Never infer that an unmentioned benefit is not covered.
Use `not_stated` when the document does not provide evidence.
Use `not_covered` only when the document explicitly excludes or says not covered.
Use `waived_off` only when the document explicitly says waived/waived off.
Preserve monetary limits, percentages, day counts, counts and conditions.
Do not confuse current-policy premium with previous-year inception premium.
Do not classify a broker/intermediary as a TPA unless the evidence identifies it as TPA
or claims administrator.
Normalize dates to YYYY-MM-DD and monetary amounts to numeric INR values.
Return JSON only.
"""


def make_extraction_prompt(evidence: dict, schema: dict) -> str:
    return (
        "Extract the QMS fields from the following evidence.\n\n"
        "EVIDENCE:\n"
        f"{json.dumps(evidence, ensure_ascii=False, indent=2)}\n\n"
        "TARGET SCHEMA:\n"
        f"{json.dumps(schema, ensure_ascii=False, indent=2)}\n\n"
        "Return an object matching the target schema as closely as possible."
    )
