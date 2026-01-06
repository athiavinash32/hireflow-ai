ROLE_TAXONOMY = {
    "frontend_engineer": [
        "frontend engineer",
        "front-end engineer",
        "frontend developer",
        "react developer",
        "angular developer" "ui engineer",
    ],
    "backend_engineer": [
        "backend engineer",
        "java developer",
        "node developer",
        "software engineer",
    ],
    "data_scientist": ["data scientist", "ml engineer", "machine learning engineer"],
    "data_engineer": ["data engineer", "big data engineer"],
    "devops_engineer": ["devops engineer", "site reliability engineer", "sre"],
    "genai_engineer": [
        "genai engineer",
        "generative ai engineer",
        "llm engineer",
        "ai engineer",
        "prompt engineer",
        "rag engineer",
    ],
}


def normalize_role(role: str | None) -> str | None:
    if not role:
        return None
    role = role.lower()
    for canonical, variants in ROLE_TAXONOMY.items():
        if any(v in role for v in variants):
            return canonical
    return None


def infer_domain(role_normalized: str | None) -> str | None:
    if not role_normalized:
        return None
    return role_normalized.split("_")[0]


def infer_seniority(role: str | None, experience: int | None) -> str | None:
    if not role and experience is None:
        return None

    role = (role or "").lower()

    if "lead" in role or "principal" in role:
        return "lead"
    if "senior" in role or (experience and experience >= 6):
        return "senior"
    if experience is not None and experience <= 2:
        return "junior"
    return "mid"
