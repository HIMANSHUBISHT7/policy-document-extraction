from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

BenefitStatus = Literal[
    "covered",
    "not_covered",
    "waived_off",
    "applied",
    "not_stated",
    "not_applicable",
]

DocumentStatus = Literal["explicitly_identified", "not_stated", "uncertain"]


class EvidenceReference(BaseModel):
    source_file: str
    page: int | None = None
    source_type: str | None = None
    source_id: str | None = None
    quote: str


class DocumentEntity(BaseModel):
    value: str | None = None
    status: DocumentStatus = "not_stated"
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    evidence: list[EvidenceReference] = Field(default_factory=list)


class DocumentSummary(BaseModel):
    source_file: str
    insurer: DocumentEntity = Field(default_factory=DocumentEntity)
    tpa: DocumentEntity = Field(default_factory=DocumentEntity)
    product_type: str | None = None


class PreviousYearPolicy(BaseModel):
    inception_or_renewal_date: str | None = None
    policy_period_start: str | None = None
    policy_period_end: str | None = None
    tenure: str | None = None
    inception_premium: float | None = None
    status: Literal["found", "not_stated"] = "not_stated"
    evidence: list[EvidenceReference] = Field(default_factory=list)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)


class FamilyStructure(BaseModel):
    employee: str | None = None
    spouse: str | None = None
    children: str | None = None
    parents: str | None = None
    parents_in_law: str | None = None
    other: str | None = None
    raw_text: str | None = None
    evidence: list[EvidenceReference] = Field(default_factory=list)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)


class SumInsuredTier(BaseModel):
    amount: float | None = None
    currency: str | None = None
    raw_value: str | None = None
    conditions: str | None = None
    evidence: list[EvidenceReference] = Field(default_factory=list)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)


class SumInsuredValue(BaseModel):
    tiers: list[SumInsuredTier] = Field(default_factory=list)
    currency: str | None = None
    raw_values: list[str] = Field(default_factory=list)
    conditions: str | None = None
    evidence: list[EvidenceReference] = Field(default_factory=list)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)


class Demographics(BaseModel):
    employees: int | None = None
    spouses: int | None = None
    children: int | None = None
    parents: int | None = None
    parents_in_law: int | None = None
    dependents: int | None = None
    total_lives: int | None = None
    raw_text: str | None = None
    evidence: list[EvidenceReference] = Field(default_factory=list)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)


class CoverageDetail(BaseModel):
    status: BenefitStatus = "not_stated"
    percentage_of_sum_insured: float | None = None
    monetary_limit: float | None = None
    basis: str | None = None
    si_tier_relationship: str | None = None
    conditions: str | None = None
    raw_text: str | None = None
    evidence: list[EvidenceReference] = Field(default_factory=list)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)


class BenefitDetail(BaseModel):
    status: BenefitStatus = "not_stated"
    monetary_limit: float | None = None
    percentage_limit: float | None = None
    day_limit: int | None = None
    conditions: str | None = None
    raw_text: str | None = None
    evidence: list[EvidenceReference] = Field(default_factory=list)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)


class HospitalizationDetail(BaseModel):
    room_rent: CoverageDetail = Field(default_factory=CoverageDetail)
    icu: CoverageDetail = Field(default_factory=CoverageDetail)
    modern_treatments: CoverageDetail = Field(default_factory=CoverageDetail)
    model_config = ConfigDict(extra="allow")

    @model_validator(mode="before")
    @classmethod
    def coerce_legacy_hospitalization_fields(cls, values: Any) -> Any:
        if not isinstance(values, dict):
            return values

        for key, value in list(values.items()):
            if key in {"room_rent", "icu", "modern_treatments"}:
                continue
            if isinstance(value, dict):
                values[key] = CoverageDetail.model_validate(value)
        return values


class MaternityDetail(BaseModel):
    waiting_period_9_months: BenefitDetail = Field(default_factory=BenefitDetail)
    baby_day_one_cover: BenefitDetail = Field(default_factory=BenefitDetail)
    vaccination: BenefitDetail = Field(default_factory=BenefitDetail)
    normal_delivery: BenefitDetail = Field(default_factory=BenefitDetail)
    c_section: BenefitDetail = Field(default_factory=BenefitDetail)
    metro: BenefitDetail | None = None
    non_metro: BenefitDetail | None = None
    pre_natal: BenefitDetail = Field(default_factory=BenefitDetail)
    post_natal: BenefitDetail = Field(default_factory=BenefitDetail)
    conditions: str | None = None
    evidence: list[EvidenceReference] = Field(default_factory=list)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)


class WaitingPeriodDetail(BaseModel):
    status: Literal["applied", "waived_off", "not_covered", "covered", "not_stated"] = "not_stated"
    duration: str | None = None
    conditions: str | None = None
    evidence: list[EvidenceReference] = Field(default_factory=list)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)


class PolicyOverview(BaseModel):
    document: DocumentSummary
    policy: dict[str, Any] = Field(default_factory=dict)
    previous_year_policy: PreviousYearPolicy = Field(default_factory=PreviousYearPolicy)
    policy_structure: dict[str, Any] = Field(default_factory=dict)
    demographics: Demographics = Field(default_factory=Demographics)
    hospitalization: HospitalizationDetail = Field(default_factory=HospitalizationDetail)
    maternity: MaternityDetail = Field(default_factory=MaternityDetail)
    waiting_periods: dict[str, WaitingPeriodDetail] = Field(default_factory=dict)
    benefits: dict[str, BenefitDetail] = Field(default_factory=dict)
    infertility_surrogacy: dict[str, BenefitDetail] = Field(default_factory=dict)
    ambulance: dict[str, CoverageDetail] = Field(default_factory=dict)
    buffer_and_waivers: dict[str, Any] = Field(default_factory=dict)
    additional_conditions: list[str] = Field(default_factory=list)
    extraction_metadata: dict[str, Any] = Field(default_factory=dict)


class AmbulanceDetail(BaseModel):
    status: BenefitStatus = "not_stated"
    monetary_limit: float | None = None
    percentage: float | None = None
    basis: str | None = None
    conditions: str | None = None
    raw_text: str | None = None
    evidence: list[EvidenceReference] = Field(default_factory=list)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)


class AdditionalCondition(BaseModel):
    text: str
    evidence: list[EvidenceReference] = Field(default_factory=list)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)


class GMCExtraction(BaseModel):
    document: DocumentSummary
    policy: dict[str, Any] = Field(default_factory=dict)
    previous_year_policy: PreviousYearPolicy = Field(default_factory=PreviousYearPolicy)
    policy_structure: dict[str, Any] = Field(default_factory=dict)
    demographics: Demographics = Field(default_factory=Demographics)
    hospitalization: HospitalizationDetail = Field(default_factory=HospitalizationDetail)
    maternity: MaternityDetail = Field(default_factory=MaternityDetail)
    waiting_periods: dict[str, WaitingPeriodDetail] = Field(default_factory=dict)
    benefits: dict[str, BenefitDetail] = Field(default_factory=dict)
    infertility_surrogacy: dict[str, BenefitDetail] = Field(default_factory=dict)
    ambulance: dict[str, AmbulanceDetail] = Field(default_factory=dict)
    buffer_and_waivers: dict[str, Any] = Field(default_factory=dict)
    additional_conditions: list[AdditionalCondition | str] = Field(default_factory=list)
    extraction_metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("additional_conditions")
    @classmethod
    def validate_additional_condition_values(cls, value: list[AdditionalCondition | str]) -> list[AdditionalCondition | str]:
        return value


__all__ = [
    "AdditionalCondition",
    "AmbulanceDetail",
    "BenefitDetail",
    "BenefitStatus",
    "CoverageDetail",
    "Demographics",
    "DocumentEntity",
    "DocumentSummary",
    "EvidenceReference",
    "FamilyStructure",
    "GMCExtraction",
    "HospitalizationDetail",
    "MaternityDetail",
    "PolicyOverview",
    "PreviousYearPolicy",
    "SumInsuredTier",
    "SumInsuredValue",
    "WaitingPeriodDetail",
]
