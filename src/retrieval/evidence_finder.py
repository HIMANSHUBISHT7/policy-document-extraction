from __future__ import annotations

import re
from collections import defaultdict
from typing import Iterable


FIELD_TERMS = {
    "insurer": ["insurance company", "insurer", "general insurance", "health insurance"],
    "tpa": ["tpa", "third party administrator", "claims administrator", "claims servicing"],
    "policy_period": ["policy period", "period of insurance", "commencement date", "expiry date"],
    "premium": ["premium", "gross premium", "net premium", "total premium"],
    "family_structure": ["family structure", "employee", "spouse", "children", "parents"],
    "sum_insured": ["sum insured", "aggregate sum insured", "capital sum insured", "si"],
    "employees": ["employees", "primary members", "insured members"],
    "room_rent": ["room rent", "room rent/day", "hospital accommodation"],
    "icu": ["icu", "intensive care"],
    "pre_hospitalization": ["pre hospitalization", "pre-hospitalization", "pre hospitalization medical"],
    "post_hospitalization": ["post hospitalization", "post-hospitalization", "post hospitalization medical"],
    "maternity": ["maternity", "normal delivery", "c-section", "c section", "lscs", "new born"],
    "waiting": ["waiting period", "30 days", "pre-existing", "ped", "first year", "second year"],
    "day_care": ["day care", "daycare"],
    "opd": ["opd", "outpatient"],
    "teleconsultation": ["teleconsultation", "econsultation", "tele consultation"],
    "pharmacy": ["pharmacy discount", "pharmacy"],
    "domiciliary": ["domiciliary"],
    "health_checkup": ["health check", "annual health check"],
    "modern_treatment": ["modern treatment", "robotic surgery", "cyberknife"],
    "bariatric": ["bariatric"],
    "psychiatric": ["psychiatric", "mental illness"],
    "ayush": ["ayush"],
    "lgbtq": ["lgbtq", "same sex"],
    "live_in": ["live-in", "live in partner"],
    "organ_donor": ["organ donor", "donor expenses"],
    "infertility": ["infertility", "male sterility"],
    "surrogacy": ["surrogacy", "surrogate"],
    "ambulance": ["ambulance", "air ambulance"],
    "buffer": ["corporate buffer", "corporate floater", "buffer"],
    "capping": ["disease wise capping", "disease-wise capping", "sub-limit", "sublimit"],
}


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def rank_pages(pages: Iterable[dict], field: str, top_k: int = 5) -> list[dict]:
    terms = FIELD_TERMS.get(field, [field])
    term_tokens = set().union(*(_tokens(t) for t in terms))
    ranked = []

    for page in pages:
        text = page.get("text", "")
        tokens = _tokens(text)
        exact_hits = sum(text.lower().count(t.lower()) for t in terms)
        token_hits = len(tokens & term_tokens)
        score = exact_hits * 3 + token_hits
        if score:
            ranked.append({
                "file_name": page["file_name"],
                "page_number": page["page_number"],
                "score": score,
                "text": text,
                "blocks": page.get("blocks", []),
                "tables": page.get("tables", []),
            })

    return sorted(ranked, key=lambda x: x["score"], reverse=True)[:top_k]


def build_evidence_context(pages: list[dict], fields: list[str], top_k: int = 4) -> dict[str, list[dict]]:
    return {field: rank_pages(pages, field, top_k) for field in fields}
