"""Data schemas for HireFlow project."""

from pydantic import BaseModel, Field, EmailStr
from typing import List, Optional, Union


class ExperienceItem(BaseModel):
    role: str = Field(..., description="Job title")
    company: str = Field(..., description="Company name")
    start_year: Optional[int] = Field(None, description="Start year")
    end_year: Optional[Union[int, str]] = Field(None, description="End year or Present")


class EducationItem(BaseModel):
    degree: str = Field(..., description="Degree name")
    institution: str = Field(..., description="University or institute")
    year_range: Optional[str] = Field(None, description="Year range")


class Resume(BaseModel):
    # Identity
    candidate_id: Optional[str] = Field(None, description="Unique ID for candidate")
    name: str = Field(..., description="Candidate full name")
    email: Optional[EmailStr] = Field(None, description="Candidate email")
    phone: Optional[str] = Field(None, description="Candidate phone")
    location: Optional[str] = Field(None, description="Candidate location")

    # Professional snapshot
    role: str = Field(..., description="Current or most recent role")
    current_company: Optional[str] = Field(
        None, description="Current or most recent company"
    )
    experience: Optional[int] = Field(
        None, description="Total years of professional experience"
    )
    skills: List[str] = Field(default_factory=list, description="List of skills")

    # experience_history: List[ExperienceItem] = Field(default_factory=list)
    # education: List[EducationItem] = Field(default_factory=list)

    # Raw resume text (NOT for evaluation)
    text: str = Field(..., description="Raw text of resume")


class CandidateEvaluation(BaseModel):
    rank: int
    candidate_id: str
    name: str
    match_score: int
    strengths: List[str]
    gaps: List[str]
    recommendation: str
    summary: str


class GenerationResult(BaseModel):
    job_id: str
    candidates: List[CandidateEvaluation]


class JobDescription(BaseModel):
    jd_id: str = Field(..., description="Unique ID for job posting")
    title: str = Field(..., description="Job title")
    text: str = Field(..., description="Full job description text")

    required_skills: List[str] = Field(
        default_factory=list, description="Required skills"
    )
    optional_skills: List[str] = Field(
        default_factory=list, description="Optional skills"
    )
    min_experience: Optional[int] = Field(
        None, description="Minimum years of experience required"
    )
    location: Optional[str] = Field(None, description="Job location")


class CandidateEvaluation(BaseModel):
    candidate_id: str
    fit_score: int = Field(..., ge=0, le=100, description="Fit score (0-100)")
    strengths: List[str]
    gaps: List[str]
    risks: List[str] = Field(default_factory=list)
    summary: str

    evidence: Optional[dict] = Field(default_factory=dict)
