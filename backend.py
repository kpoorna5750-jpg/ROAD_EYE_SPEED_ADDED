import json
import math
from typing import Any, Dict, List, Mapping, Optional

import ai
import db
import rag
import tools


ISSUE_TYPES = ("Pothole", "Crack", "Flooding", "Debris", "Other")
SEVERITIES = ("Low", "Medium", "High")
REPORT_STATUSES = ("Open", "In Review", "Resolved")


def create_road_report(report_data: Mapping[str, Any]) -> int:
    """Validate a road report and persist it, returning its database ID."""
    issue_type = report_data.get("issue_type")
    severity = report_data.get("severity")
    location = report_data.get("location")

    if not isinstance(issue_type, str) or issue_type not in ISSUE_TYPES:
        raise ValueError(f"Issue type must be one of: {', '.join(ISSUE_TYPES)}.")
    if not isinstance(severity, str) or severity not in SEVERITIES:
        raise ValueError(f"Severity must be one of: {', '.join(SEVERITIES)}.")
    if not isinstance(location, str) or not location.strip():
        raise ValueError("Location is required.")

    latitude = report_data.get("latitude")
    longitude = report_data.get("longitude")
    if (latitude is None) != (longitude is None):
        raise ValueError("Latitude and longitude must both be provided.")
    if latitude is not None:
        if (
            not isinstance(latitude, (int, float))
            or isinstance(latitude, bool)
            or not -90 <= latitude <= 90
            or not math.isfinite(latitude)
        ):
            raise ValueError("Latitude must be between -90 and 90.")
        if (
            not isinstance(longitude, (int, float))
            or isinstance(longitude, bool)
            or not -180 <= longitude <= 180
            or not math.isfinite(longitude)
        ):
            raise ValueError("Longitude must be between -180 and 180.")

    validated_report = dict(report_data)
    validated_report["issue_type"] = issue_type
    validated_report["severity"] = severity
    validated_report["location"] = location.strip()
    validated_report["description"] = str(report_data.get("description", "")).strip()
    validated_report["latitude"] = latitude
    validated_report["longitude"] = longitude
    status = report_data.get("status", "Open")
    if status not in REPORT_STATUSES:
        raise ValueError(
            f"Status must be one of: {', '.join(REPORT_STATUSES)}."
        )
    validated_report["status"] = status

    image_data = report_data.get("image_data")
    if image_data is not None and not isinstance(image_data, bytes):
        raise ValueError("Image data must be provided as bytes.")
    validated_report["image_data"] = image_data

    return db.save_report(validated_report)


def get_road_reports() -> List[Dict[str, Any]]:
    """Return all saved road reports."""
    return db.get_all_reports()


def update_road_report_status(report_id: int, status: str) -> None:
    """Update a saved report's workflow status."""
    db.update_report_status(report_id, status)


def delete_road_report(report_id: int) -> None:
    """Delete a saved road report."""
    db.delete_report(report_id)


def ask_assistant(
    question: str,
    conversation_history: Optional[List[Dict[str, str]]] = None,
) -> str:
    """Answer with retrieved guidance and execute requested risk-tool calls."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("A non-empty question is required.")

    normalized_question = question.strip()
    retrieved_chunks = rag.search_knowledge_base(normalized_question, top_k=3)
    messages = ai.build_road_safety_messages(
        normalized_question,
        retrieved_chunks,
        conversation_history,
    )

    maximum_tool_rounds = 3
    risk_assessed = False
    for tool_round in range(maximum_tool_rounds + 1):
        response = ai.create_road_safety_completion(messages)
        assistant_message = response.choices[0].message
        tool_calls = assistant_message.tool_calls or []
        if not tool_calls:
            answer = assistant_message.content
            if not answer or not answer.strip():
                raise RuntimeError("Gemini returned an empty answer.")
            if risk_assessed and "not a guarantee of road safety" not in answer.lower():
                answer = "{}\n\nAdvisory: This risk estimate is advisory and not a guarantee of road safety.".format(
                    answer.strip()
                )
            return answer.strip()
        if tool_round == maximum_tool_rounds:
            raise RuntimeError("Gemini exceeded the maximum number of tool calls.")

        messages.append(
            {
                "role": "assistant",
                "content": assistant_message.content or "",
                "tool_calls": [
                    {
                        "id": tool_call.id,
                        "type": "function",
                        "function": {
                            "name": tool_call.function.name,
                            "arguments": tool_call.function.arguments,
                        },
                    }
                    for tool_call in tool_calls
                ],
            }
        )

        for tool_call in tool_calls:
            if tool_call.function.name != "assess_road_risk":
                raise RuntimeError(
                    "Gemini requested an unsupported tool: {}".format(
                        tool_call.function.name
                    )
                )
            try:
                arguments = json.loads(tool_call.function.arguments)
            except (TypeError, json.JSONDecodeError):
                result = {"error": "The tool arguments were not valid JSON."}
            else:
                if not isinstance(arguments, dict):
                    result = {"error": "The tool arguments must be a JSON object."}
                else:
                    try:
                        result = tools.assess_road_risk(**arguments)
                        risk_assessed = True
                    except (TypeError, ValueError) as error:
                        result = {"error": str(error)}

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": json.dumps(result),
                }
            )

    raise RuntimeError("Gemini did not return a final answer.")
