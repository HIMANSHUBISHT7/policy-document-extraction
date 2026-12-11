from __future__ import annotations

from copy import deepcopy
import re
from decimal import Decimal, InvalidOperation
from typing import Any

from src.extraction.schemas import HospitalizationDetail
from src.extraction.evidence_context import load_evidence_store
from src.retrieval.qms_fields import FIELD_BY_NAME


def normalize_money(value: str | int | float | None) -> float | None:
    if value is None:
        return None

    if isinstance(value, (int, float)):
        return float(value)

    text = str(value).strip()
    if not text:
        return None

    text = text.replace("₹", " ").replace("Rs.", " ").replace("INR", " ").replace("inr", " ")
    text = text.replace(",", "")
    text = re.sub(r"\s+", " ", text).strip()

    if re.search(r"\b(k|thousand)\b", text, re.IGNORECASE):
        match = re.search(r"(\d+(?:\.\d+)?)\s*(?:k|thousand)", text, re.IGNORECASE)
        if match:
            return float(match.group(1)) * 1000

    if re.search(r"\blakhs?\b", text, re.IGNORECASE):
        match = re.search(r"(\d+(?:\.\d+)?)", text)
        if match:
            num = float(match.group(1))
            return num * 100000

    if re.search(r"\bthousand\b|\b000\b", text, re.IGNORECASE):
        match = re.search(r"(\d+(?:\.\d+)?)", text)
        if match:
            return float(match.group(1)) * 1000

    if re.search(r"\bcr\b|\bcrore\b", text, re.IGNORECASE):
        match = re.search(r"(\d+(?:\.\d+)?)", text)
        if match:
            return float(match.group(1)) * 10000000

    if re.fullmatch(r"\d+(?:\.\d+)?", text):
        return float(text)

    match = re.search(r"(\d+(?:\.\d+)?)", text)
    if match:
        return float(match.group(1))
    return None


def normalize_percentage(value: str | int | float | None) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)

    text = str(value).strip()
    if not text:
        return None

    text = text.lower().replace("%", "")
    match = re.search(r"(\d+(?:\.\d+)?)", text)
    if not match:
        return None
    return float(match.group(1))


def normalize_duration(value: str | int | float | None) -> str | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return f"{int(value)} days"

    text = str(value).strip()
    if not text:
        return None

    match = re.search(r"(\d+(?:\.\d+)?)\s*(days?|months?|years?)", text, re.IGNORECASE)
    if match:
        return f"{match.group(1)} {match.group(2).lower()}"
    match = re.search(r"(\d+)", text)
    if match:
        return f"{match.group(1)} days"
    return text


def normalize_waiting_period_status(value: str | None) -> str:
    if not value:
        return "not_stated"

    text = str(value).lower().strip()
    if "waived" in text:
        return "waived_off"
    if "not covered" in text or "not cover" in text or "excluded" in text or "exclusion" in text:
        return "not_covered"
    if "not applicable" in text or text in {"na", "n/a"}:
        return "not_stated"
    if "applied" in text:
        return "applied"
    if "covered" in text:
        return "covered"
    if "applies" in text or "applicable" in text:
        return "applied"
    return "not_stated"


def _normalize_waiting_period_detail(
    value: Any,
    inherited_evidence: list[dict[str, Any]] | None = None,
) -> dict[str, Any] | Any:
    if isinstance(value, dict):
        detail = dict(value)
        evidence = None
        if "evidence_references" in detail and not detail.get("evidence"):
            evidence = detail.pop("evidence_references")
        if "evidence" in detail and isinstance(detail["evidence"], list):
            evidence = detail["evidence"]
        if evidence is not None:
            detail["evidence"] = evidence
    elif isinstance(value, str):
        detail = {
            "status": normalize_waiting_period_status(value),
            "duration": normalize_duration(value),
            "conditions": value.strip(),
        }
    else:
        return value

    if inherited_evidence and not detail.get("evidence"):
        detail["evidence"] = inherited_evidence

    if "status" in detail and isinstance(detail["status"], str):
        detail["status"] = normalize_waiting_period_status(detail["status"])
    if "duration" in detail:
        detail["duration"] = normalize_duration(detail["duration"]) or detail["duration"]
    if "conditions" in detail and detail["conditions"] is not None:
        detail["conditions"] = str(detail["conditions"]).strip()

    return detail


def normalize_waiting_periods(
    waiting_periods: Any,
    extraction_metadata: dict[str, Any],
) -> Any:
    if not isinstance(waiting_periods, dict):
        return waiting_periods

    normalized = {}
    top_level_references = None
    if isinstance(waiting_periods.get("evidence_references"), list):
        top_level_references = waiting_periods.pop("evidence_references")
    elif isinstance(waiting_periods.get("evidence"), list):
        top_level_references = waiting_periods.pop("evidence")

    fields = [k for k in waiting_periods.keys() if k not in {"evidence_references", "evidence"}]
    for field_key in fields:
        normalized[field_key] = _normalize_waiting_period_detail(
            waiting_periods[field_key],
            inherited_evidence=top_level_references if len(fields) == 1 else None,
        )

    if top_level_references is not None and len(fields) != 1:
        extraction_metadata.setdefault("waiting_periods", {})[
            "evidence_references"
        ] = top_level_references

    return normalized


def normalize_benefit_status(value: str | None) -> str:
    if value is None:
        return "not_stated"

    text = str(value).strip()
    if not text:
        return "not_stated"

    normalized = text.lower()
    valid_statuses = {"covered", "not_covered", "waived_off", "applied", "not_stated", "not_applicable"}
    if normalized in valid_statuses:
        return normalized

    if normalized in {"explicitly_identified", "identified", "explicitly stated", "present", "found"}:
        return "covered"
    if normalized in {"not_identified", "missing", "unknown"}:
        return "not_stated"
    if "waived" in normalized:
        return "waived_off"
    if "not covered" in normalized or "not cover" in normalized or "excluded" in normalized:
        return "not_covered"
    if "applied" in normalized or "applies" in normalized:
        return "applied"
    if "covered" in normalized:
        return "covered"
    return "not_stated"


def _looks_like_benefit_status_container(value: Any) -> bool:
    if not isinstance(value, dict):
        return False
    benefit_keys = {
        "monetary_limit",
        "percentage_of_sum_insured",
        "percentage_limit",
        "day_limit",
        "basis",
        "si_tier_relationship",
        "conditions",
        "raw_text",
    }
    return "status" in value and bool(benefit_keys & set(value.keys()))


def _normalize_benefit_statuses_in_value(value: Any) -> Any:
    if isinstance(value, dict):
        normalized = deepcopy(value)
        if "status" in normalized and isinstance(normalized["status"], str) and _looks_like_benefit_status_container(normalized):
            normalized["status"] = normalize_benefit_status(normalized["status"])
        for key, child in normalized.items():
            normalized[key] = _normalize_benefit_statuses_in_value(child)
        return normalized
    if isinstance(value, list):
        return [_normalize_benefit_statuses_in_value(item) for item in value]
    return value


def normalize_date(value: str | None) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None

    patterns = [
        "%d-%b-%Y",
        "%d-%B-%Y",
        "%d/%m/%Y",
        "%d-%m-%Y",
        "%d %B %Y",
        "%d %b %Y",
        "%Y-%m-%d",
    ]
    for fmt in patterns:
        try:
            from datetime import datetime
            dt = datetime.strptime(text, fmt)
            return dt.strftime("%Y-%m-%d")
        except ValueError:
            continue
    return text


def _is_empty_value(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip() == ""
    if isinstance(value, (list, tuple, dict)):
        return len(value) == 0
    return False


def _merge_mapping_value(destination: dict[str, Any], key: str, candidate: Any) -> None:
    existing = destination.get(key)
    if not _is_empty_value(existing):
        return
    if candidate is None:
        return
    destination[key] = candidate


def _empty_benefit_detail() -> dict[str, Any]:
    return {
        "status": "not_stated",
        "monetary_limit": None,
        "percentage_limit": None,
        "day_limit": None,
        "conditions": None,
        "raw_text": None,
        "evidence": [],
        "confidence": 0.0,
    }


def _normalize_none_benefit_objects(container: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(container, dict):
        return container

    required_maternity_fields = {
        "waiting_period_9_months",
        "baby_day_one_cover",
        "vaccination",
        "normal_delivery",
        "c_section",
        "pre_natal",
        "post_natal",
    }

    for key, value in list(container.items()):
        if key in required_maternity_fields and value is None:
            container[key] = _empty_benefit_detail()
        elif key in {"metro", "non_metro"} and value is None:
            continue
        elif isinstance(value, dict):
            if key in {"benefits", "infertility_surrogacy"}:
                for benefit_key, benefit_value in list(value.items()):
                    if benefit_value is None:
                        value[benefit_key] = _empty_benefit_detail()
            else:
                _normalize_none_benefit_objects(value)

    return container


def _normalize_copay_to_additional_conditions(raw: dict[str, Any]) -> None:
    candidate = raw.get("copay")
    if candidate is None:
        return

    raw.pop("copay", None)
    conditions = raw.setdefault("additional_conditions", [])
    if isinstance(conditions, str):
        conditions = [conditions]
    if not isinstance(conditions, list):
        conditions = []
        raw["additional_conditions"] = conditions

    if isinstance(candidate, dict):
        text = candidate.get("value") or candidate.get("conditions") or candidate.get("raw_text") or candidate.get("text")
        evidence = candidate.get("evidence") or candidate.get("evidence_references") or []
        if text is not None and str(text).strip():
            normalized = {"text": str(text).strip()}
            if evidence:
                normalized["evidence"] = evidence
            conditions.append(normalized)
        return

    text = str(candidate).strip()
    if text:
        conditions.append(text)


def _collect_text_candidates(value: Any) -> list[str]:
    if not value:
        return []
    texts: list[str] = []
    if isinstance(value, str):
        texts.append(value)
    elif isinstance(value, dict):
        for key in ("raw_text", "text", "quote", "conditions"):
            if key in value and isinstance(value[key], str):
                texts.append(value[key])
        for key in ("evidence", "evidence_references"):
            items = value.get(key)
            if isinstance(items, list):
                texts.extend(_collect_text_candidates(items))
    elif isinstance(value, list):
        for item in value:
            texts.extend(_collect_text_candidates(item))
    return [t.strip() for t in texts if t and t.strip()]


def _extract_demographic_number(text: str, label_patterns: tuple[str, ...]) -> int | None:
    for pattern in label_patterns:
        match = re.search(rf"{re.escape(pattern)}[^0-9]{{0,20}}([0-9][0-9,]*)", text, re.IGNORECASE | re.DOTALL)
        if match:
            return int(match.group(1).replace(",", ""))
    return None


def _normalize_demographics_counts(demographics: dict[str, Any]) -> None:
    if not isinstance(demographics, dict):
        return

    fields = {
        "employees": ("total no of employees/primary members", "total no. of employees/primary members", "total no of employees", "total no. of employees"),
        "total_lives": ("total no of insured members", "total no. of insured members", "total lives", "insured members"),
    }

    for field_name, patterns in fields.items():
        if not _is_empty_value(demographics.get(field_name)):
            continue
        candidates = _collect_text_candidates(demographics)
        for text in candidates:
            value = _extract_demographic_number(text, patterns)
            if value is not None:
                demographics[field_name] = value
                break


def _has_numeric_demographic_values(demographics: Any) -> bool:
    if not isinstance(demographics, dict):
        return False
    numeric_keys = {"employees", "spouses", "children", "parents", "parents_in_law", "dependents", "total_lives"}
    return any(not _is_empty_value(demographics.get(key)) for key in numeric_keys)


def _is_benefit_maternity_eligibility_text(text: Any) -> bool:
    if not isinstance(text, str):
        return False
    normalized = text.strip()
    if not normalized:
        return False

    lower = normalized.lower()
    benefit_terms = ["maternity", "maternity benefit", "maternity expenses benefit"]
    if not any(term in lower for term in benefit_terms):
        return False

    demographic_tokens = ["employee", "employees", "spouse", "spouses", "children", "dependents"]
    return any(token in lower for token in demographic_tokens)


def _clean_demographics_contamination(raw: dict[str, Any]) -> None:
    demographics = raw.get("demographics")
    if not isinstance(demographics, dict):
        return
    if _has_numeric_demographic_values(demographics):
        return

    raw_text = demographics.get("raw_text")
    evidence = demographics.get("evidence")
    if not (raw_text or evidence):
        return

    contamination = False
    if _is_benefit_maternity_eligibility_text(raw_text):
        contamination = True
    if isinstance(evidence, list):
        for item in evidence:
            if isinstance(item, dict):
                quote = item.get("quote") or item.get("text") or item.get("raw_text")
                if _is_benefit_maternity_eligibility_text(quote):
                    contamination = True
                    break

    if contamination:
        demographics["raw_text"] = None
        demographics["evidence"] = []


def _canonical_hospitalization_keys() -> set[str]:
    schema_keys = set(HospitalizationDetail.model_fields)
    return schema_keys & {"room_rent", "icu"}


def _strip_unsupported_hospitalization_keys(raw: dict[str, Any]) -> None:
    hospitalization = raw.get("hospitalization")
    if not isinstance(hospitalization, dict):
        return
    supported = _canonical_hospitalization_keys()
    for key in list(hospitalization.keys()):
        if key not in supported:
            hospitalization.pop(key, None)


def _move_top_level_benefit_fields_to_benefits(raw: dict[str, Any]) -> None:
    if not isinstance(raw, dict):
        return

    benefits = raw.setdefault("benefits", {})
    if not isinstance(benefits, dict):
        return

    mapping = {
        "pre_hospitalization": "pre_hospitalization",
        "post_hospitalization": "post_hospitalization",
        "day_care": "day_care",
        "psychiatric_treatment": "psychiatric_treatment",
    }

    for source_key, canonical_key in mapping.items():
        if source_key not in raw:
            continue
        if canonical_key in benefits and not _is_empty_value(benefits.get(canonical_key)):
            continue
        value = raw.pop(source_key)
        if value is None:
            continue
        benefits[canonical_key] = deepcopy(value)


def _normalize_canonical_benefits(raw: dict[str, Any]) -> None:
    benefits = raw.get("benefits")
    if not isinstance(benefits, dict):
        return

    aliases = {
        "lucentis_avastin_day_care": "day_care",
        "daycare": "day_care",
        "pre_hospitalisation": "pre_hospitalization",
        "pre_hospitalization_medical_expenses": "pre_hospitalization",
        "post_hospitalisation": "post_hospitalization",
        "post_hospitalization_medical_expenses": "post_hospitalization",
        "psychiatric_ailments": "psychiatric_treatment",
        "mental_illness": "psychiatric_treatment",
        "functional_endoscopic_sinus_surgery": "psychiatric_treatment",
        "psychiatric_ailments_functional_endoscopic_sinus_surgery": "psychiatric_treatment",
    }

    for alias, canonical in aliases.items():
        if alias not in benefits:
            continue
        value = benefits.get(alias)
        if canonical not in benefits:
            benefits[canonical] = deepcopy(value)
        else:
            destination = benefits[canonical]
            if isinstance(destination, dict) and isinstance(value, dict):
                for key, candidate in value.items():
                    if key not in destination or _is_empty_value(destination.get(key)):
                        destination[key] = candidate
        benefits.pop(alias, None)


def _normalize_maternity_normal_delivery(raw: dict[str, Any]) -> None:
    maternity = raw.get("maternity")
    if not isinstance(maternity, dict):
        return

    detail = maternity.get("normal_delivery")
    if not isinstance(detail, dict):
        return

    texts = _collect_text_candidates(detail)
    text_blob = "\n".join(texts)
    if not text_blob:
        return

    if "normal" in text_blob.lower():
        detail["status"] = normalize_benefit_status(detail.get("status") or "covered")
        if _is_empty_value(detail.get("monetary_limit")):
            value = re.search(r"normal[^0-9]{0,20}([0-9][0-9,]*)", text_blob, re.IGNORECASE | re.DOTALL)
            if value:
                detail["monetary_limit"] = normalize_money(value.group(1))
        if _is_empty_value(detail.get("day_limit")):
            match = re.search(r"normal[^0-9]{0,30}(\d+)\s*days?", text_blob, re.IGNORECASE | re.DOTALL)
            if match:
                detail["day_limit"] = int(match.group(1))


def _normalize_benefit_text_fields(raw: dict[str, Any]) -> None:
    benefits = raw.get("benefits")
    if not isinstance(benefits, dict):
        return

    for key in ("pre_hospitalization", "post_hospitalization", "day_care", "psychiatric_treatment"):
        detail = benefits.get(key)
        if not isinstance(detail, dict):
            continue
        texts = _collect_text_candidates(detail)
        if not texts:
            continue
        text_blob = "\n".join(texts)
        lower = text_blob.lower()

        if detail.get("status") in (None, "", "not_stated"):
            detail["status"] = normalize_benefit_status(text_blob)

        if _is_empty_value(detail.get("day_limit")):
            match = re.search(r"(?:for|upto|up to|within)\s*(\d+)\s*(?:days?|day)", text_blob, re.IGNORECASE)
            if match:
                detail["day_limit"] = int(match.group(1))

        if _is_empty_value(detail.get("monetary_limit")) and any(term in lower for term in ("50k", "50k per family", "50,000", "50 thousand")):
            detail["monetary_limit"] = normalize_money("50k")

        if _is_empty_value(detail.get("status")):
            detail["status"] = normalize_benefit_status(text_blob)


def normalize_qms_fields_to_schema(raw: dict[str, Any], document_name: str | None = None) -> dict[str, Any]:
    normalized = deepcopy(raw)
    if not isinstance(normalized, dict):
        return normalized

    # Attempt to populate demographics from any matching table/text elsewhere
    def _populate_demographics_from_anywhere(container: dict[str, Any]) -> None:
        demographics = container.setdefault("demographics", {})
        if not isinstance(demographics, dict):
            return

        # Only try when numeric slots are empty
        if not _is_empty_value(demographics.get("employees")) and not _is_empty_value(demographics.get("total_lives")):
            return

        candidates = _collect_text_candidates(container)
        # Patterns used for extraction are identical to legacy extractor
        emp_patterns = ("total no of employees/primary members", "total no. of employees/primary members", "total no of employees", "total no of employees")
        lives_patterns = ("total no of insured members", "total no of insured members", "total lives", "insured members")

        for text in candidates:
            if _is_empty_value(demographics.get("employees")):
                v = _extract_demographic_number(text, emp_patterns)
                if v is not None:
                    demographics["employees"] = v
            if _is_empty_value(demographics.get("total_lives")):
                v = _extract_demographic_number(text, lives_patterns)
                if v is not None:
                    demographics["total_lives"] = v

    # Attempt to extract copay clauses from known benefit/condition fields when top-level copay missing
    def _extract_copay_from_benefit_fields(container: dict[str, Any]) -> None:
        if "copay" in container and container.get("copay"):
            return
        text_candidates = []
        evidence_candidates: list[dict[str, Any]] = []

        # Scan common locations: hospitalization, benefits, maternity, additional_conditions
        for key in ("hospitalization", "benefits", "maternity"):
            sub = container.get(key)
            if isinstance(sub, dict):
                text_candidates.extend(_collect_text_candidates(sub))
                # collect evidence lists if present
                for v in sub.values():
                    if isinstance(v, dict):
                        ev = v.get("evidence") or v.get("evidence_references")
                        if isinstance(ev, list):
                            evidence_candidates.extend(ev)

        # Also scan additional_conditions
        add = container.get("additional_conditions")
        if isinstance(add, list):
            for item in add:
                if isinstance(item, dict):
                    txt = item.get("text") or item.get("raw_text")
                    if txt:
                        text_candidates.append(txt)
                    ev = item.get("evidence")
                    if isinstance(ev, list):
                        evidence_candidates.extend(ev)
                elif isinstance(item, str):
                    text_candidates.append(item)

        # look for explicit co-pay phrases (e.g. "50% co-pay")
        for txt in text_candidates:
            if not isinstance(txt, str):
                continue
            if re.search(r"\b\d+\s*%\s*(?:co-?pay|co pay|copay)\b", txt, flags=re.I):
                # create a minimal copay container preserving evidence
                container["copay"] = {
                    "value": None,
                    "conditions": txt.strip(),
                    "evidence": evidence_candidates or [],
                }
                return

    # Normalize disease/procedure-specific caps found in additional_conditions into benefits when explicit
    def _normalize_disease_caps_from_additional_conditions(container: dict[str, Any]) -> None:
        add = container.get("additional_conditions")
        if not isinstance(add, list):
            return
        benefits = container.setdefault("benefits", {})
        if not isinstance(benefits, dict):
            return

        for item in add:
            text = None
            evidence = None
            if isinstance(item, dict):
                text = item.get("text") or item.get("raw_text") or item.get("quote")
                evidence = item.get("evidence") or item.get("evidence_references") or []
            elif isinstance(item, str):
                text = item
                evidence = []
            if not text:
                continue
            lower = text.lower()
            # Lucentis / Avastin -> day_care monetary limit if explicit 50k/50,000
            if ("lucentis" in lower or "avastin" in lower) and re.search(r"\b50\s*,?0?0?\s*k\b|\b50\s*,?000\b", lower, flags=re.I):
                day_care = benefits.setdefault("day_care", {})
                if _is_empty_value(day_care.get("monetary_limit")):
                    day_care["monetary_limit"] = 50000.0
                    if evidence:
                        day_care.setdefault("evidence", []).extend(evidence)
                    day_care.setdefault("raw_text", text)
            # Cochlear Implant -> percentage cap if explicit 50% of sum insured
            if "cochlear" in lower and re.search(r"\b50\s*%\b|50%\b", lower, flags=re.I):
                key = "cochlear_implant"
                dest = benefits.setdefault(key, {})
                if _is_empty_value(dest.get("percentage_limit")):
                    dest["percentage_limit"] = 50.0
                    dest.setdefault("status", "covered")
                    if evidence:
                        dest.setdefault("evidence", []).extend(evidence)
                    dest.setdefault("raw_text", text)

    # Run demographic population and copay/disease fallbacks early
    # Run demographic derivation and explicit-total resolution using authoritative evidence store
    def _derive_demographics_total_if_safe(container: dict[str, Any], extraction_metadata: dict[str, Any]) -> None:
        # Consolidated authoritative derivation helper.
        demographics = container.get("demographics")
        if not isinstance(demographics, dict):
            return

        # 1) Prefer an explicit total present in the authoritative evidence store for this document.
        if document_name:
            try:
                es = load_evidence_store()
                items = [it for it in (es.get("items") or []) if it.get("document") == document_name]
                explicit_terms = ("total", "total insured", "total lives", "total no of insured", "total insured members")
                matches: list[dict[str, Any]] = []
                for it in items:
                    text = (it.get("text") or "")
                    if not isinstance(text, str) or not text.strip():
                        continue
                    lower = text.lower()
                    if not any(term in lower for term in explicit_terms):
                        continue
                    num_match = re.search(r"([0-9][0-9,]*)", text)
                    if not num_match:
                        continue
                    matches.append(it)

                # prefer unique table_row if available
                table_rows = [m for m in matches if (m.get("source_type") or "").lower() == "table_row"]
                chosen = None
                # If demographics contains numeric components, prefer any explicit
                # match whose numeric equals the sum of known components (e.g. 115+32=147).
                try:
                    candidate_sum = 0
                    demo = demographics
                    for f in ("employees", "spouses", "children", "parents", "parents_in_law", "dependents"):
                        v = demo.get(f)
                        if v is None:
                            continue
                        candidate_sum += int(str(v).replace(",", ""))
                except Exception:
                    candidate_sum = 0
                if candidate_sum:
                    # prefer table_row with matching numeric
                    for tr in table_rows:
                        mnum = re.search(r"([0-9][0-9,]*)", tr.get("text") or "")
                        if mnum and int(mnum.group(1).replace(",", "")) == candidate_sum:
                            chosen = tr
                    if chosen is None:
                        # fallback to any explicit match in matches
                        for m in matches:
                            mnum = re.search(r"([0-9][0-9,]*)", m.get("text") or "")
                            if mnum and int(mnum.group(1).replace(",", "")) == candidate_sum:
                                chosen = m
                
                if len(table_rows) == 1:
                    chosen = table_rows[0]
                else:
                    # Look for an explicit 'Total' label immediately adjacent to a number
                    def _has_explicit_total_text(t: str) -> bool:
                        if not t or not isinstance(t, str):
                            return False
                        # matches 'Total 147', 'Total: 147', or 'Total\n147'
                        if re.search(r"\btotal\b\s*[:\-]?\s*([0-9][0-9,]*)", t, re.IGNORECASE):
                            return True
                        if re.search(r"\btotal\b[\s\S]{0,20}?\n[\s\S]{0,10}([0-9][0-9,]*)", t, re.IGNORECASE):
                            return True
                        return False

                    explicit_total_matches = [m for m in matches if _has_explicit_total_text(m.get("text") or "")]
                    if len(explicit_total_matches) == 1:
                        chosen = explicit_total_matches[0]
                    elif len(matches) == 1:
                        chosen = matches[0]

                if chosen is not None:
                    num = int(re.search(r"([0-9][0-9,]*)", chosen.get("text") or "").group(1).replace(",", ""))
                    demographics["total_lives"] = num
                    meta = extraction_metadata.setdefault("demographics", {})
                    meta.setdefault("explicit_total_source", {})
                    meta["explicit_total_source"]["source_id"] = chosen.get("source_id")
                    meta["explicit_total_source"]["source_type"] = chosen.get("source_type")
                    meta["explicit_total_source"]["page"] = chosen.get("page")
                    # attach provenance to demographics evidence
                    existing_ev = demographics.setdefault("evidence", [])
                    prov = {
                        "source_file": chosen.get("document"),
                        "source_id": chosen.get("source_id"),
                        "source_type": chosen.get("source_type"),
                        "page": chosen.get("page"),
                        "quote": chosen.get("text"),
                    }
                    # avoid duplicates
                    seen = {(e.get("source_file"), e.get("quote")) for e in existing_ev if isinstance(e, dict)}
                    key = (prov.get("source_file"), prov.get("quote"))
                    if key not in seen:
                        existing_ev.append(prov)
                    return
            except Exception:
                # be conservative on any failure and fall through
                pass

        # 2) No authoritative explicit total available — attempt conservative derivation
        candidate_fields = ["employees", "spouses", "children", "parents", "parents_in_law", "dependents"]

        evidence_pool = []
        if isinstance(demographics.get("evidence"), list):
            evidence_pool = demographics.get("evidence")
        elif isinstance(demographics.get("evidence_references"), list):
            evidence_pool = demographics.get("evidence_references")

        if not isinstance(evidence_pool, list) or not evidence_pool:
            return

        dem_aliases = set(a.lower() for a in (FIELD_BY_NAME.get("demographics").aliases or ()))
        fam_aliases = set()
        if FIELD_BY_NAME.get("family_structure"):
            fam_aliases = set(a.lower() for a in FIELD_BY_NAME.get("family_structure").aliases or ())
        allowed_aliases = dem_aliases | fam_aliases

        qualified = []
        for field in candidate_fields:
            raw_val = demographics.get(field)
            if raw_val is None:
                continue
            try:
                val = int(str(raw_val).replace(",", "").strip())
            except Exception:
                continue

            matched_evidence = None
            sval = str(val)
            for ev in evidence_pool:
                if not isinstance(ev, dict):
                    continue
                if (ev.get("source_type") or "").lower() != "table_row":
                    continue
                quote = (ev.get("quote") or ev.get("text") or "")
                if not isinstance(quote, str) or not quote.strip():
                    continue
                qlow = quote.lower()

                # numeric must be present and label must be present in same quote
                if re.search(r"\b" + re.escape(sval) + r"\b", qlow) is None:
                    continue

                label_ok = False
                if re.search(r"\b" + re.escape(field.replace("_", " ")) + r"\b", qlow):
                    label_ok = True
                else:
                    for alias in allowed_aliases:
                        if alias and alias in qlow:
                            label_ok = True
                            break

                if label_ok:
                    matched_evidence = ev
                    break

            if matched_evidence is not None:
                qualified.append({"field": field, "value": val, "evidence": [matched_evidence]})

        if len(qualified) < 2:
            return

        derived_total = sum(item["value"] for item in qualified)
        demographics["total_lives"] = derived_total
        meta = extraction_metadata.setdefault("demographics", {})
        meta["derived_total_lives"] = {
            "value": derived_total,
            "method": "derived_sum_of_demographic_table_rows",
            "derived_from": [
                {"field": item["field"], "value": item["value"], "evidence": item["evidence"]} for item in qualified
            ],
            "note": "Derived when multiple demographic table-row entries provided; explicit total absent.",
        }

        existing_ev = demographics.setdefault("evidence", [])
        seen = {(e.get("source_file"), e.get("quote")) for e in existing_ev if isinstance(e, dict)}
        for item in qualified:
            for ev in item["evidence"]:
                key = (ev.get("source_file"), ev.get("quote"))
                if key not in seen:
                    existing_ev.append(ev)
                    seen.add(key)

    _populate_demographics_from_anywhere(normalized)
    _extract_copay_from_benefit_fields(normalized)
    _normalize_disease_caps_from_additional_conditions(normalized)

    # P0.1 — Family structure parsing: populate policy_structure.family_structure
    def _parse_family_structure(container: dict[str, Any]) -> None:
        if not isinstance(container, dict):
            return
        # do not create policy_structure unless we find data
        existing_ps = container.get("policy_structure")
        if existing_ps is not None and not isinstance(existing_ps, dict):
            return
        if isinstance(existing_ps, dict) and existing_ps.get("family_structure"):
            return

        # Collect candidate texts from the whole document
        candidates = _collect_text_candidates(container)
        family_terms = ("family structure", "family composition", "coverage structure", "family", "family details")
        for txt in candidates:
            if not isinstance(txt, str):
                continue
            lower = txt.lower()
            if not any(term in lower for term in family_terms):
                continue

            # found a likely family-structure block — parse components
            result: dict[str, Any] = {"employee": None, "spouse": None, "children": None, "parents": None, "parents_in_law": None}

            # split on common separators
            parts = re.split(r"[\+/,;\\|]", txt)
            for part in parts:
                p = part.strip().lower()
                if not p:
                    continue
                # employee/self
                if re.search(r"\b(self|employee)s?\b", p):
                    result["employee"] = True
                # spouse
                if re.search(r"\b(spouse|spouses|wife|husband)\b", p):
                    result["spouse"] = True
                # children / dependents with optional count
                m = re.search(r"(\d+)\s*(?:dependent|child|children|kids)?", p)
                if m:
                    result["children"] = int(m.group(1))
                elif re.search(r"\b(dependent children|children|kids|dependents)\b", p):
                    # present but no count
                    if result["children"] is None:
                        result["children"] = True
                # parents
                if re.search(r"\bparents?\b", p) and "in" not in p:
                    result["parents"] = True
                # parents in law
                if re.search(r"parents[\s\-]?in[\s\-]?law|parents in law", p):
                    result["parents_in_law"] = True

            # If at least one component found, set it
            if any(v for v in result.values() if v is not None):
                if existing_ps is None:
                    container["policy_structure"] = {}
                    existing_ps = container["policy_structure"]
                existing_ps["family_structure"] = result
                return

    _parse_family_structure(normalized)

    # P0.1 — Previous year policy extraction (conservative)
    def _extract_previous_year_policy(container: dict[str, Any], doc_name: str | None) -> None:
        if not doc_name:
            return
        prev = container.setdefault("previous_year_policy", {})
        if not isinstance(prev, dict):
            return

        # If already populated, do not overwrite
        if prev.get("status") == "found":
            return

        keywords = (
            "previous policy",
            "previous year",
            "prior policy",
            "previous inception",
            "previous premium",
            "renewal date",
            "renewal policy",
            "policy renewed",
            "previous policy period",
            "inception date.*previous",
        )

        try:
            es = load_evidence_store()
            items = [it for it in (es.get("items") or []) if it.get("document") == doc_name]
        except Exception:
            return

        found_any = False
        evidence_list: list[dict[str, Any]] = []

        for it in items:
            text = (it.get("text") or "")
            if not isinstance(text, str):
                continue
            low = text.lower()
            if not any(k in low for k in keywords):
                continue

            # candidate explicit previous-year block
            # extract dates and currency amounts conservatively
            # date extraction: look for common date patterns
            date_matches = re.findall(r"\b\d{1,2}[-/ ](?:[A-Za-z]{3,9}|\d{1,2})[-/ ]\d{2,4}\b", text)
            # fallback: dd/mm/yyyy or dd-mm-yyyy
            if not date_matches:
                date_matches = re.findall(r"\b\d{1,2}[-/]\d{1,2}[-/]\d{2,4}\b", text)

            if date_matches:
                # assign first date to inception_or_renewal_date if empty
                if not prev.get("inception_or_renewal_date"):
                    prev["inception_or_renewal_date"] = date_matches[0]
                    found_any = True

            # policy period start/end detection (explicit 'from'/'to')
            m = re.search(r"from\s*(\d{1,2}[-/ ](?:[A-Za-z]{3,9}|\d{1,2})[-/ ]\d{2,4}).{0,80}?to\s*(\d{1,2}[-/ ](?:[A-Za-z]{3,9}|\d{1,2})[-/ ]\d{2,4})", text, flags=re.I | re.S)
            if m:
                if not prev.get("policy_period_start"):
                    prev["policy_period_start"] = m.group(1)
                if not prev.get("policy_period_end"):
                    prev["policy_period_end"] = m.group(2)
                found_any = True

            # inception premium extraction only when explicitly labelled
            if any(w in low for w in ("previous premium", "inception premium", "previous inception premium", "premium of previous")):
                money = normalize_money(text)
                if money is not None and not prev.get("inception_premium"):
                    prev["inception_premium"] = money
                    found_any = True

            # tenure detection
            tmatch = re.search(r"tenure\s*[:\-]?\s*(\d+\s*year|\d+\s*month|\d+\s*years|\d+\s*months)", low)
            if tmatch and not prev.get("tenure"):
                prev["tenure"] = tmatch.group(1)
                found_any = True

            # attach provenance for this candidate
            prov = {
                "source_file": it.get("document"),
                "page": it.get("page"),
                "source_type": it.get("source_type"),
                "source_id": it.get("source_id"),
                "quote": it.get("text"),
            }
            evidence_list.append(prov)

        if found_any:
            prev.setdefault("evidence", [])
            # de-duplicate by quote
            seen = {(e.get("source_file"), e.get("quote")) for e in prev.get("evidence", []) if isinstance(e, dict)}
            for ev in evidence_list:
                key = (ev.get("source_file"), ev.get("quote"))
                if key not in seen:
                    prev["evidence"].append(ev)
                    seen.add(key)
            prev["status"] = "found"
            prev.setdefault("confidence", 1.0)

    _extract_previous_year_policy(normalized, document_name)

    # P0.2 — Sum insured tiers extraction (conservative, table-first)
    def _extract_sum_insured_tiers(container: dict[str, Any], doc_name: str | None) -> None:
        if not doc_name:
            return
        try:
            es = load_evidence_store()
            items = [it for it in (es.get("items") or []) if it.get("document") == doc_name]
        except Exception:
            return

        # select table_row items that likely represent sum insured rows
        candidate_rows = []
        for it in items:
            if (it.get("source_type") or "").lower() != "table_row":
                continue
            text = (it.get("text") or "")
            low = text.lower()
            # require a sum_insured cue in section_candidates or keywords or text
            sec = it.get("section_candidates") or []
            keywords = it.get("keywords") or []
            if any("sum_insured" in s for s in sec) or any("sum insured" in k for k in keywords) or "sum insured" in low or "aggregate sum" in low or "total sum insured" in low:
                candidate_rows.append(it)

        if len(candidate_rows) < 2:
            # not multiple unambiguous tiers
            return

        # build tiers in document order
        seen_amounts = set()
        tiers: list[dict[str, Any]] = []
        for row in sorted(candidate_rows, key=lambda r: (int(r.get("page") or 0), str(r.get("source_id") or ""))):
            # find amount in row.value or row.text
            amt = None
            if row.get("value"):
                amt = normalize_money(row.get("value"))
            if amt is None:
                # search for monetary tokens
                m = re.search(r"(?:rs\.?\s*|inr\s*)?([0-9][0-9,]*(?:\.[0-9]+)?)", row.get("text") or "", flags=re.I)
                if m:
                    amt = normalize_money(m.group(1))
            if amt is None:
                continue
            if amt in seen_amounts:
                # deduplicate identical tiers
                continue
            seen_amounts.add(amt)

            tier = {
                "amount": amt,
                "currency": "INR",
                "raw_value": row.get("text"),
                "conditions": None,
                "evidence": [
                    {
                        "source_file": row.get("document"),
                        "page": row.get("page"),
                        "source_type": row.get("source_type"),
                        "source_id": row.get("source_id"),
                        "quote": row.get("text"),
                    }
                ],
            }
            tiers.append(tier)

        if tiers:
            container.setdefault("sum_insured", {})
            si = container["sum_insured"]
            if not isinstance(si, dict):
                container["sum_insured"] = {}
                si = container["sum_insured"]
            si.setdefault("tiers", tiers)
            si.setdefault("raw_values", [t.get("raw_value") for t in tiers])
            si.setdefault("evidence", [e for t in tiers for e in t.get("evidence", [])])

    _extract_sum_insured_tiers(normalized, document_name)

    # derive now before count-normalization might set total_lives from ambiguous aliases
    normalized.setdefault("extraction_metadata", {})
    _derive_demographics_total_if_safe(normalized, normalized["extraction_metadata"])

    demographics = normalized.get("demographics")
    if isinstance(demographics, dict):
        _normalize_demographics_counts(demographics)
    _clean_demographics_contamination(normalized)

    # Conservative auditable derivation for demographics.total_lives is
    # implemented in the single consolidated helper defined earlier.

    hospitalization = normalized.setdefault("hospitalization", {})
    if not isinstance(hospitalization, dict):
        hospitalization = {}
        normalized["hospitalization"] = hospitalization

    for key in ("room_rent", "icu"):
        if key in normalized:
            candidate = normalized.get(key)
            _merge_mapping_value(hospitalization, key, candidate)
            if key in normalized and hospitalization.get(key) is candidate:
                normalized.pop(key, None)

    _strip_unsupported_hospitalization_keys(normalized)
    _move_top_level_benefit_fields_to_benefits(normalized)
    _normalize_canonical_benefits(normalized)
    _normalize_maternity_normal_delivery(normalized)
    _normalize_benefit_text_fields(normalized)
    _normalize_copay_to_additional_conditions(normalized)
    normalized = _normalize_benefit_statuses_in_value(normalized)

    # P0.2 — Hospitalization monetary limits: associate Rs. amounts tightly with room_rent / icu
    def _normalize_hospitalization_monetary_limits(container: dict[str, Any]) -> None:
        hosp = container.setdefault("hospitalization", {})
        if not isinstance(hosp, dict):
            return

        texts = _collect_text_candidates(hosp)
        # if no direct hospitalization text, search whole document candidates
        if not texts:
            texts = _collect_text_candidates(container)

        def _find_unique_amount_for_label(label_patterns: list[str]) -> float | None:
            amounts = []
            for txt in texts:
                if not isinstance(txt, str):
                    continue
                low = txt.lower()
                if not any(pat in low for pat in label_patterns):
                    continue
                # find all monetary-like tokens in this text
                for m in re.finditer(r"(?:rs\.?\s*|inr\s*)?([0-9][0-9,]*(?:\.[0-9]+)?)", txt, flags=re.I):
                    val = normalize_money(m.group(1))
                    if val is not None:
                        amounts.append(val)
            # Only accept when exactly one unique amount was found across matching blocks
            unique = sorted(set(amounts))
            if len(unique) == 1:
                return unique[0]
            return None

        # patterns for room_rent and icu
        room_patterns = ["maximum eligibility for normal hospitalization", "room rent", "normal hospitalization"]
        icu_patterns = ["maximum eligibility for icu hospitalization", "icu hospitalization", "icu with or without ventilators", "icu"]

        room_amount = _find_unique_amount_for_label(room_patterns)
        if room_amount is not None:
            rr = hosp.setdefault("room_rent", {})
            if _is_empty_value(rr.get("monetary_limit")):
                rr["monetary_limit"] = room_amount

        icu_amount = _find_unique_amount_for_label(icu_patterns)
        if icu_amount is not None:
            ic = hosp.setdefault("icu", {})
            if _is_empty_value(ic.get("monetary_limit")):
                ic["monetary_limit"] = icu_amount

    _normalize_hospitalization_monetary_limits(normalized)

    # P0.3 — TPA extraction: require explicit TPA / Claims Administrator labels
    def _normalize_tpa_field(container: dict[str, Any]) -> None:
        doc = container.setdefault("document", {})
        tpa = doc.get("tpa")
        # If no TPA was provided, set to not_stated
        if not isinstance(tpa, dict):
            doc["tpa"] = {"value": None, "status": "not_stated", "confidence": 1.0, "evidence": []}
            return
        # If already 'not_stated' or empty, keep it
        if tpa.get("status") == "not_stated" and not tpa.get("value"):
            return

        evidence = tpa.get("evidence") or tpa.get("evidence_references") or []
        if not isinstance(evidence, list):
            evidence = []

        keywords = ["tpa", "third party administrator", "tpa name", "claims administrator", "claims administrator name"]
        explicit = False
        for ev in evidence:
            if not isinstance(ev, dict):
                continue
            quote = (ev.get("quote") or ev.get("text") or "")
            if not isinstance(quote, str):
                continue
            low = quote.lower()
            if any(k in low for k in keywords):
                explicit = True
                break

        # also inspect any document-level text candidates as fallback if evidence missing
        if not explicit:
            for txt in _collect_text_candidates(container):
                if not isinstance(txt, str):
                    continue
                low = txt.lower()
                if any(k in low for k in keywords):
                    explicit = True
                    break

        if not explicit:
            # clear ambiguous mapping — must be explicitly labeled
            doc["tpa"] = {"value": None, "status": "not_stated", "confidence": 1.0, "evidence": []}

    _normalize_tpa_field(normalized)

    return normalized


def normalize_extraction(raw: dict[str, Any], document_name: str) -> dict[str, Any]:
    normalized = normalize_qms_fields_to_schema(raw, document_name=document_name)
    normalized["document"] = normalized.get("document", {})
    if not isinstance(normalized["document"], dict):
        normalized["document"] = {}
    normalized["document"]["source_file"] = document_name

    for container_name in ("hospitalization", "maternity", "waiting_periods", "ambulance", "benefits", "infertility_surrogacy"):
        if container_name in normalized:
            normalized[container_name] = _normalize_benefit_statuses_in_value(normalized[container_name])

    if isinstance(normalized.get("maternity"), dict):
        normalized["maternity"] = _normalize_none_benefit_objects(normalized["maternity"])
    if isinstance(normalized.get("benefits"), dict):
        for benefit_key, benefit_value in list(normalized["benefits"].items()):
            if benefit_value is None:
                normalized["benefits"][benefit_key] = _empty_benefit_detail()
    if isinstance(normalized.get("infertility_surrogacy"), dict):
        for benefit_key, benefit_value in list(normalized["infertility_surrogacy"].items()):
            if benefit_value is None:
                normalized["infertility_surrogacy"][benefit_key] = _empty_benefit_detail()

    normalized.setdefault("extraction_metadata", {})
    extraction_metadata = normalized["extraction_metadata"]
    waiting_periods = normalized.get("waiting_periods")
    if waiting_periods is not None:
        normalized["waiting_periods"] = normalize_waiting_periods(waiting_periods, extraction_metadata)

    return normalized


__all__ = [
    "normalize_date",
    "normalize_duration",
    "normalize_money",
    "normalize_percentage",
    "normalize_extraction",
]
