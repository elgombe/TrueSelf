"""Combine check scores into approve / reject / refer with plain-language reasons."""

PASS, FAIL, BORDERLINE, UNAVAILABLE = "pass", "fail", "borderline", "unavailable"

CHECKS = ("liveness", "antispoof", "deepfake", "match")
LOWER_IS_BETTER = {"deepfake"}

LABELS = {
    "liveness": "Liveness check",
    "antispoof": "Anti-spoofing check",
    "deepfake": "Deepfake check",
    "match": "Face match with ID",
}

MESSAGES = {
    ("liveness", PASS): "The customer completed the head-movement check.",
    ("liveness", FAIL): "The head-movement check failed: the requested movements were not seen.",
    ("liveness", BORDERLINE): "The head-movement check was only partly completed.",
    ("antispoof", PASS): "The selfie shows a live person, not a photo, screen or mask.",
    ("antispoof", FAIL): "The selfie looks like a photo, screen replay or mask rather than a live person.",
    ("antispoof", BORDERLINE): "The anti-spoofing result was inconclusive.",
    ("deepfake", PASS): "No signs of face-swapping or AI generation were found.",
    ("deepfake", FAIL): "The selfie shows signs of face-swapping or AI generation.",
    ("deepfake", BORDERLINE): "The deepfake result was inconclusive.",
    ("match", PASS): "The selfie matches the portrait on the ID document.",
    ("match", FAIL): "The selfie does not match the portrait on the ID document.",
    ("match", BORDERLINE): "The similarity between the selfie and the ID portrait was inconclusive.",
}


def _grade(check, score, t):
    if score is None:
        return UNAVAILABLE
    if check in LOWER_IS_BETTER:
        if score <= t["approve"]:
            return PASS
        return FAIL if score >= t["reject"] else BORDERLINE
    if score >= t["approve"]:
        return PASS
    return FAIL if score <= t["reject"] else BORDERLINE


def decide(scores, thresholds, quality_issues, notes=None):
    """Return (decision, reasons). Reasons are dicts for the audit report.

    notes: optional {check: [extra messages]} explaining a check's result.
    """
    notes = notes or {}
    reasons = []
    grades = {}
    for check in CHECKS:
        grade = _grade(check, scores.get(check), thresholds[check])
        grades[check] = grade
        message = MESSAGES.get(
            (check, grade), f"{LABELS[check]} could not be run, so it needs manual review."
        )
        reasons.append({"check": check, "result": grade, "message": message})
        for note in notes.get(check, []):
            reasons.append({"check": check, "result": grade, "message": note})

    for issue in quality_issues:
        reasons.append({"check": "quality", "result": BORDERLINE, "message": issue})

    if FAIL in grades.values():
        decision = "reject"
    elif all(g == PASS for g in grades.values()) and not quality_issues:
        decision = "approve"
    else:
        decision = "refer"
    return decision, reasons
