"""Job function from the title, with the ATS department/team as a fallback.

The title's head segment (before the first ", ", " - ", "(" or ":") names the role;
the rest is usually the team: "Recruiter - Engineering" is recruiting and
"Software Engineer, Sales Platform" is engineering. So rules run on the head first,
then on the whole title, then on the department.

Within a segment the rules run in order and the first match wins. The order
resolves overlaps: recruiting and sales come before engineering ("Sales
Engineer"), design and marketing before product ("Product Designer",
"Product Marketing Manager"), and data_ml before engineering ("ML Engineer").

"Solutions Architect / Engineer / Consultant" is customer-facing presales at most
companies: sales, unless the department says engineering (and not field/sales
engineering).
"""

from __future__ import annotations

import re

FUNCTIONS = ("engineering", "data_ml", "product", "design", "recruiting",
             "sales", "marketing", "ops", "support", "other")


def _rx(*alternatives: str) -> re.Pattern[str]:
    return re.compile(r"(?<![\w-])(?:" + "|".join(alternatives) + r")(?![\w-])", re.I)


_RULES: list[tuple[str, re.Pattern[str]]] = [
    ("recruiting", _rx(r"recruit\w*", r"talent acquisition", r"sourcer", r"sourcing specialist",
                       r"talent partner", r"campus hiring", r"hiring coordinator")),
    ("sales", _rx(r"sales\w*", r"account executive", r"account manager", r"account director",
                  r"business development", r"bdr", r"sdr", r"pre-?sales", r"partnerships?",
                  r"channel partner", r"inside sales", r"key account", r"relationship manager",
                  r"revenue operations", r"deal desk", r"field engineer\w*", r"forward deployed")),
    ("support", _rx(r"support", r"customer success", r"customer experience", r"customer service",
                    r"help ?desk", r"service desk", r"technical account manager", r"implementation",
                    r"onboarding specialist", r"escalation")),
    ("marketing", _rx(r"marketing", r"marketer", r"growth marketer", r"seo", r"sem", r"content",
                      r"copywriter", r"brand", r"communications", r"public relations", r"pr",
                      r"social media", r"community manager", r"developer relations", r"devrel",
                      r"developer advocate", r"evangelist", r"events?")),
    ("design", _rx(r"designer", r"design", r"ux", r"ui/ux", r"ux/ui", r"user research\w*",
                   r"illustrator", r"motion graphics", r"creative director")),
    ("product", _rx(r"product manager", r"product management", r"product owner", r"product lead",
                    r"head of product", r"vp,? product", r"product director", r"director,? product",
                    r"product analyst", r"product operations", r"apm", r"technical program manager",
                    r"tpm", r"program manager")),
    ("data_ml", _rx(r"data scien\w*", r"data engineer\w*", r"data analyst", r"data analytics",
                    r"data platform", r"analytics engineer", r"analytics", r"business intelligence",
                    r"bi (?:analyst|engineer|developer)", r"machine learning", r"deep learning", r"ml",
                    r"mlops", r"ml ops", r"nlp", r"computer vision", r"research scientist",
                    r"applied scientist", r"statistician", r"quant\w*", r"llm",
                    r"(?:ai|ai/ml|gen ?ai|generative ai) (?:engineer|research\w*|scientist|specialist|developer)",
                    r"applied ai", r"ai researcher")),
    ("engineering", _rx(r"engineer\w*", r"developer", r"(?:software|web|app|application|game|product) development", r"sde\s*[-\d]*\w*", r"swe",
                        r"sdet", r"programmer", r"devops", r"devsecops", r"sre",
                        r"site reliability", r"architect", r"front-?end", r"back-?end",
                        r"full[- ]?stack", r"mobile", r"android", r"ios", r"firmware", r"embedded",
                        r"cto", r"tech lead", r"technical lead", r"qa", r"quality assurance",
                        r"test automation", r"security", r"infrastructure", r"platform",
                        r"r&d", r"technology", r"software", r"coder")),
    ("ops", _rx(r"operations", r"ops", r"finance", r"financial", r"accountant", r"accounting",
                r"accounts payable", r"payroll", r"tax", r"audit\w*", r"controller", r"treasury",
                r"legal", r"counsel", r"paralegal", r"compliance", r"risk", r"procurement",
                r"people", r"hr", r"hrbp", r"human resources", r"people partner",
                r"learning (?:&|and) development", r"l&d", r"executive assistant", r"assistant",
                r"office manager", r"admin\w*", r"facilities", r"workplace", r"chief of staff",
                r"business analyst", r"strategy", r"g&a", r"supply chain", r"logistics")),
]

# Department names that say nothing in a title but are clear as a department.
_DEPARTMENT_ONLY: list[tuple[str, re.Pattern[str]]] = [
    ("recruiting", _rx(r"talent", r"hiring")),
    ("data_ml", _rx(r"data", r"ai", r"ai/ml", r"research")),
    ("engineering", _rx(r"tech", r"product (?:&|and) engineering", r"eng")),
]

_SOLUTIONS = _rx(r"solutions? (?:architect|engineer|consultant)", r"solution architect")
_ENG_DEPARTMENT = _rx(r"engineering", r"r&d", r"research (?:&|and) development", r"technology",
                      r"product development", r"software")
_FIELD_DEPARTMENT = _rx(r"field", r"sales", r"pre-?sales", r"customer\w*", r"go[- ]to[- ]market", r"gtm")

_HEAD_SPLIT = re.compile(r"\s*[,(:|/]\s*|\s+[-–—]\s*|\s*[–—]\s+|-\s+")


def _match(text: str, rules: list[tuple[str, re.Pattern[str]]] = _RULES) -> str | None:
    for function, pattern in rules:
        if pattern.search(text):
            return function
    return None


def job_function(title: str | None, department: str | None = None) -> str:
    title = (title or "").strip()
    department = (department or "").strip()
    if _SOLUTIONS.search(title):
        engineering_dept = bool(_ENG_DEPARTMENT.search(department)) and not _FIELD_DEPARTMENT.search(department)
        return "engineering" if engineering_dept else "sales"
    head = _HEAD_SPLIT.split(title, maxsplit=1)[0]
    for text in (head, title):
        if text and (found := _match(text)):
            return found
    if department:
        return _match(department) or _match(department, _DEPARTMENT_ONLY) or "other"
    return "other"
