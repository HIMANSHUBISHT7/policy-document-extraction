from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


Status = Literal[
    "covered",
    "not_covered",
    "waived_off",
    "applied",
    "not_stated",
    "not_applicable",
]


class DocumentParty(BaseModel):
    name: str | None = None
    status: Status = "not_stated"
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)


class DocumentMetadata(BaseModel):
    file_name: str
    document_type: str = "unknown"
    processing_status: str = "pending"
    insurer: DocumentParty = Field(default_factory=DocumentParty)
    tpa: DocumentParty = Field(default_factory=DocumentParty)


class DateRange(BaseModel):
    start_date: str | None = None
    end_date: str | None = None
    tenure: str | None = None


class PreviousYear(BaseModel):
    inception_date: str | None = None
    policy_period_start: str | None = None
    policy_period_end: str | None = None
    tenure: str | None = None
    inception_premium: float | None = None
    status: Status = "not_stated"


class Policy(BaseModel):
    policy_number: str | None = None
    policyholder_name: str | None = None
    current_policy_period: DateRange = Field(default_factory=DateRange)
    previous_year: PreviousYear = Field(default_factory=PreviousYear)
    current_premium: float | None = None
    currency: str = "INR"


class PolicyStructure(BaseModel):
    family_structure: list[str] = Field(default_factory=list)
    sum_insured_tiers: list[float] = Field(default_factory=list)


class Demographics(BaseModel):
    employees: int | None = None
    spouses: int | None = None
    children: int | None = None
    parents: int | None = None
    parents_in_law: int | None = None
    total_lives: int | None = None


class Benefit(BaseModel):
    status: Status = "not_stated"
    limit: dict[str, Any] | None = None
    conditions: str | None = None


class HospitalizationBenefit(Benefit):
    percentage_of_sum_insured: float | None = None
    maximum_amount: float | None = None
    basis: str | None = None
    days: int | None = None


class MaternitySection(BaseModel):
    nine_month_waiting_period: Benefit = Field(default_factory=Benefit)
    baby_day_one_cover: Benefit = Field(default_factory=Benefit)
    vaccination: Benefit = Field(default_factory=Benefit)
    normal_delivery: Benefit = Field(default_factory=Benefit)
    c_section: Benefit = Field(default_factory=Benefit)


class WaitingPeriods(BaseModel):
    initial_30_day: Benefit = Field(default_factory=lambda: Benefit(conditions="30 days"))
    first_second_year: Benefit = Field(default_factory=Benefit)
    pre_existing_disease: Benefit = Field(default_factory=Benefit)


class Hospitalization(BaseModel):
    room_rent: HospitalizationBenefit = Field(default_factory=HospitalizationBenefit)
    icu: HospitalizationBenefit = Field(default_factory=HospitalizationBenefit)
    pre_hospitalization: HospitalizationBenefit = Field(default_factory=HospitalizationBenefit)
    post_hospitalization: HospitalizationBenefit = Field(default_factory=HospitalizationBenefit)


class GMCOutput(BaseModel):
    document: DocumentMetadata
    policy: Policy
    policy_structure: PolicyStructure = Field(default_factory=PolicyStructure)
    demographics: Demographics = Field(default_factory=Demographics)
    hospitalization: Hospitalization = Field(default_factory=Hospitalization)
    maternity: MaternitySection = Field(default_factory=MaternitySection)
    waiting_periods: WaitingPeriods = Field(default_factory=WaitingPeriods)
    benefits: dict[str, Benefit] = Field(default_factory=dict)
    infertility_and_surrogacy: dict[str, Benefit] = Field(default_factory=dict)
    ambulance: dict[str, Benefit] = Field(default_factory=dict)
    buffer_and_waivers: dict[str, Any] = Field(default_factory=dict)
