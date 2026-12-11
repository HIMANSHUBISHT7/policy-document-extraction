from __future__ import annotations

from typing import Any

from pydantic import ValidationError

from src.schema.qms_schema import GMCOutput


def validate_output(data: dict[str, Any]) -> GMCOutput:
    return GMCOutput.model_validate(data)


def sanity_checks(data: GMCOutput) -> list[str]:
    issues: list[str] = []

    demo = data.demographics
    if demo.employees is not None and demo.total_lives is not None:
        if demo.total_lives < demo.employees:
            issues.append("total_lives is less than employees")

    period = data.policy.current_policy_period
    if period.start_date and period.end_date and period.start_date > period.end_date:
        issues.append("current policy start_date is after end_date")

    for field_name in ["room_rent", "icu"]:
        benefit = getattr(data.hospitalization, field_name)
        if benefit.percentage_of_sum_insured is not None:
            if not 0 <= benefit.percentage_of_sum_insured <= 100:
                issues.append(f"{field_name} percentage outside 0-100")

    return issues
