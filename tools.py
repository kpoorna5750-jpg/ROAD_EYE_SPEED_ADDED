import math
from typing import Any, Dict, Optional


ISSUE_TYPES = ("Pothole", "Crack", "Flooding", "Debris", "Other")
SEVERITY_TO_RISK = {"Low": "Low", "Medium": "Medium", "High": "High"}


def _validate_coordinate(
    value: Optional[float],
    name: str,
    minimum: float,
    maximum: float,
) -> Optional[float]:
    if value is None:
        return None
    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not minimum <= value <= maximum
        or not math.isfinite(value)
    ):
        raise ValueError("{} must be between {} and {}.".format(name, minimum, maximum))
    return float(value)


def assess_road_risk(
    issue_type: str,
    severity: str,
    location_label: str,
    lat: Optional[float] = None,
    lon: Optional[float] = None,
) -> Dict[str, Any]:
    """Map a reported hazard's severity to a deterministic advisory risk level."""
    if not isinstance(issue_type, str) or issue_type not in ISSUE_TYPES:
        raise ValueError("Issue type must be one of: {}.".format(", ".join(ISSUE_TYPES)))
    if not isinstance(severity, str):
        raise ValueError("Severity must be Low, Medium, or High.")

    canonical_severity = severity.strip().title()
    if canonical_severity not in SEVERITY_TO_RISK:
        raise ValueError("Severity must be Low, Medium, or High.")
    if not isinstance(location_label, str) or not location_label.strip():
        raise ValueError("Location is required.")

    latitude = _validate_coordinate(lat, "Latitude", -90, 90)
    longitude = _validate_coordinate(lon, "Longitude", -180, 180)

    return {
        "issue_type": issue_type,
        "severity": canonical_severity,
        "risk_level": SEVERITY_TO_RISK[canonical_severity],
        "location_label": location_label.strip(),
        "lat": latitude,
        "lon": longitude,
        "advisory": (
            "This risk estimate is advisory and is not a guarantee of road safety."
        ),
    }
