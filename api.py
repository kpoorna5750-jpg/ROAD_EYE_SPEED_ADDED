from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from openai import APITimeoutError, OpenAIError
from pydantic import BaseModel

from backend import create_road_report, get_road_reports
from db import init_db


app = FastAPI(title="Identify Dangerous Roads API")


class RoadReportRequest(BaseModel):
    issue_type: str
    severity: str
    location: str
    description: str = ""
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    status: str = "Open"


@app.on_event("startup")
def startup() -> None:
    init_db()


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.get("/reports")
def list_reports() -> List[Dict[str, Any]]:
    return get_road_reports()


@app.post("/reports", status_code=201)
def create_report(report: RoadReportRequest) -> Dict[str, int]:
    try:
        report_id = create_road_report(report.dict())
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error))
    return {"id": report_id}


@app.exception_handler(APITimeoutError)
async def ai_timeout_handler(
    request: Request,
    error: APITimeoutError,
) -> JSONResponse:
    return JSONResponse(
        status_code=504,
        content={"detail": "The AI service timed out. Please try again."},
    )


@app.exception_handler(OpenAIError)
async def ai_error_handler(
    request: Request,
    error: OpenAIError,
) -> JSONResponse:
    return JSONResponse(
        status_code=503,
        content={"detail": "The AI service is unavailable. Please try again later."},
    )
