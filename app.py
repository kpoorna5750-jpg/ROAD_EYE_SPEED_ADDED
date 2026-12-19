import hashlib
import html
import json
import math
import os
from collections import Counter
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="ROAD_EYE | AI Road Safety",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

try:
    secret_api_key = st.secrets.get("GEMINI_API_KEY")
except FileNotFoundError:
    secret_api_key = None

if secret_api_key:
    os.environ["GEMINI_API_KEY"] = secret_api_key
from dotenv import load_dotenv
from openai import (
    APIConnectionError,
    APITimeoutError,
    AuthenticationError,
    OpenAIError,
)

from ai import analyze_road_image, test_ai_connection
from backend import (
    ISSUE_TYPES,
    REPORT_STATUSES,
    SEVERITIES,
    ask_assistant,
    create_road_report,
    delete_road_report,
    get_road_reports,
    update_road_report_status,
)
from db import create_chat_session, get_chat_messages, init_db, save_chat_message


load_dotenv(dotenv_path=Path(__file__).with_name(".env"))
init_db()


def apply_theme() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&display=swap');

        :root {
            --navy: #07182e;
            --navy-soft: #10294a;
            --orange: #ff7a00;
            --orange-soft: #fff1e6;
            --white: #ffffff;
            --surface: #f4f7fb;
            --ink: #12233f;
            --muted: #64748b;
            --border: #dde5ef;
            --success: #16a36a;
            --warning: #e9a23b;
            --danger: #dc3545;
        }

        html, body, [class*="css"] {
            font-family: "Manrope", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
        }

        .stApp {
            background: var(--surface);
            color: var(--ink);
        }

         [data-testid="stToolbar"], #MainMenu, footer {
            visibility: hidden;
        }

        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #07182e 0%, #0c203a 100%);
            border-right: 1px solid rgba(255,255,255,.08);
        }[data-testid="stSidebar"] {
    display: block !important;
    visibility: visible !important;
    width: 250px !important;
    min-width: 250px !important;
}

        [data-testid="stSidebar"] * {
            color: #dbe8f7;
        }

        [data-testid="stSidebar"] [data-testid="stRadio"] label {
            border-radius: 12px;
            padding: 8px 10px;
            margin: 2px 0;
        }

        [data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
            background: rgba(255,255,255,.08);
        }

        [data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"] {
            background: transparent;
        }

        [data-testid="stSidebar"] [role="radiogroup"] {
            gap: 3px;
        }

        [data-testid="stSidebar"] [data-testid="stRadio"] svg {
            stroke: #ff7a00;
        }

        .block-container {
            max-width: 1280px;
            padding-top: 2.2rem;
            padding-bottom: 4rem;
            animation: fadeIn .35s ease-out;
        }

        @keyframes fadeIn {
            from { opacity: 0; transform: translateY(8px); }
            to { opacity: 1; transform: translateY(0); }
        }

        h1, h2, h3 {
            color: var(--ink);
            letter-spacing: -.035em;
        }

        h1 {
            font-size: clamp(2.1rem, 4vw, 3.35rem);
            font-weight: 800;
        }

        h2 {
            font-size: clamp(1.55rem, 2.5vw, 2.15rem);
            font-weight: 800;
        }

        h3 {
            font-size: 1.15rem;
            font-weight: 750;
        }

        p, li, label, .stMarkdown {
            color: #334155;
        }

        .road-eye-brand {
            display: flex;
            align-items: center;
            gap: 12px;
            padding: 8px 4px 18px;
        }

        .road-eye-logo {
            width: 46px;
            height: 46px;
            display: grid;
            place-items: center;
            border-radius: 14px;
            background: var(--orange);
            color: white;
            font-size: 24px;
            box-shadow: 0 8px 24px rgba(255,122,0,.28);
        }

        .road-eye-brand strong {
            display: block;
            font-size: 1.2rem;
            letter-spacing: .08em;
            color: white;
        }

        .road-eye-brand span {
            display: block;
            color: #91a7c2;
            font-size: .72rem;
            letter-spacing: .08em;
            text-transform: uppercase;
        }

        .hero-card {
            position: relative;
            overflow: hidden;
            min-height: 390px;
            border-radius: 28px;
            padding: clamp(34px, 6vw, 72px);
            background:
                radial-gradient(circle at 82% 18%, rgba(255,122,0,.24), transparent 28%),
                linear-gradient(135deg, #07182e 0%, #10294a 68%, #173a64 100%);
            box-shadow: 0 24px 60px rgba(7,24,46,.18);
        }

        .hero-card:after {
            content: "";
            position: absolute;
            width: 330px;
            height: 330px;
            right: -70px;
            bottom: -180px;
            border: 34px solid rgba(255,255,255,.08);
            border-radius: 50%;
        }

        .hero-kicker {
            display: inline-flex;
            align-items: center;
            gap: 8px;
            border: 1px solid rgba(255,255,255,.16);
            border-radius: 999px;
            padding: 8px 14px;
            color: #ffbd84;
            background: rgba(255,255,255,.07);
            font-size: .78rem;
            font-weight: 700;
            letter-spacing: .08em;
            text-transform: uppercase;
        }

        .hero-card h1 {
            max-width: 760px;
            margin: 22px 0 14px;
            color: white;
        }

        .hero-card p {
            max-width: 660px;
            color: #c9d7e8;
            font-size: 1.08rem;
            line-height: 1.75;
        }

        .hero-accent {
            color: #ff963f;
        }

        .road-illustration {
            position: absolute;
            right: 6%;
            bottom: 8%;
            width: 210px;
            height: 150px;
            border-radius: 45% 45% 18px 18px;
            background: linear-gradient(155deg, #1d3858, #0b2038);
            border: 1px solid rgba(255,255,255,.13);
            box-shadow: 0 18px 44px rgba(0,0,0,.22);
        }

        .road-illustration:before {
            content: "";
            position: absolute;
            left: 50%;
            top: 22px;
            width: 4px;
            height: 105px;
            background: repeating-linear-gradient(
                to bottom,
                #ffad70 0,
                #ffad70 16px,
                transparent 16px,
                transparent 27px
            );
            transform: translateX(-50%);
        }

        .road-illustration:after {
            content: "!";
            position: absolute;
            top: 24px;
            left: 26px;
            width: 42px;
            height: 42px;
            display: grid;
            place-items: center;
            border-radius: 50%;
            background: var(--orange);
            color: white;
            font-size: 1.4rem;
            font-weight: 800;
        }

        .surface-card {
            background: white;
            border: 1px solid var(--border);
            border-radius: 20px;
            padding: 22px;
            box-shadow: 0 10px 28px rgba(15, 40, 72, .06);
        }

        .metric-card {
            background: white;
            border: 1px solid var(--border);
            border-radius: 18px;
            padding: 22px;
            min-height: 128px;
            box-shadow: 0 8px 26px rgba(15,40,72,.055);
            transition: transform .22s ease, box-shadow .22s ease;
        }

        .metric-card:hover {
            transform: translateY(-3px);
            box-shadow: 0 14px 34px rgba(15,40,72,.10);
        }

        .metric-card .metric-icon {
            width: 40px;
            height: 40px;
            display: grid;
            place-items: center;
            border-radius: 12px;
            background: var(--orange-soft);
            color: var(--orange);
            font-size: 20px;
            margin-bottom: 13px;
        }

        .metric-card .metric-value {
            color: var(--ink);
            font-size: 1.9rem;
            font-weight: 800;
            line-height: 1;
        }

        .metric-card .metric-label {
            color: var(--muted);
            font-size: .85rem;
            font-weight: 600;
            margin-top: 8px;
        }

        .feature-card {
            min-height: 190px;
            background: white;
            border: 1px solid var(--border);
            border-radius: 20px;
            padding: 24px;
            box-shadow: 0 8px 26px rgba(15,40,72,.055);
        }

        .feature-card .feature-icon {
            width: 44px;
            height: 44px;
            display: grid;
            place-items: center;
            border-radius: 14px;
            background: var(--navy);
            color: white;
            font-size: 21px;
            margin-bottom: 14px;
        }

        .feature-card h3 {
            margin: 0 0 8px;
        }

        .feature-card p {
            color: var(--muted);
            line-height: 1.65;
            margin: 0;
        }

        .status-pill {
            display: inline-flex;
            align-items: center;
            border-radius: 999px;
            padding: 5px 11px;
            font-size: .78rem;
            font-weight: 750;
        }

        .status-open { background: #fff1e6; color: #b64d00; }
        .status-in-review { background: #eaf2ff; color: #1e5db5; }
        .status-resolved { background: #def8e9; color: #087a49; }
        .status-low { background: #def8e9; color: #087a49; }
        .status-medium { background: #fff1d6; color: #9a6400; }
        .status-high { background: #ffe0e3; color: #b42335; }

        [data-testid="stMetric"] {
            background: white;
            border: 1px solid var(--border);
            border-radius: 18px;
            padding: 18px;
            box-shadow: 0 8px 26px rgba(15,40,72,.055);
        }

        [data-testid="stMetric"] label {
            color: var(--muted);
            font-weight: 650;
        }

        [data-testid="stMetric"] [data-testid="stMetricValue"] {
            color: var(--ink);
            font-weight: 800;
        }

        .stButton > button, .stDownloadButton > button {
            border-radius: 12px;
            min-height: 44px;
            padding: 0 18px;
            font-weight: 700;
            border: 1px solid var(--border);
            transition: all .18s ease;
        }

        .stButton > button[kind="primary"], .stDownloadButton > button {
            background: var(--orange);
            color: white;
            border-color: var(--orange);
            box-shadow: 0 8px 18px rgba(255,122,0,.22);
        }

        .stButton > button:hover, .stDownloadButton > button:hover {
            transform: translateY(-1px);
            border-color: var(--orange);
        }

        [data-testid="stFileUploader"] {
            border: 1px dashed #91a5c1;
            border-radius: 18px;
            background: white;
            padding: 8px;
        }

        [data-testid="stDataFrame"], [data-testid="stTable"] {
            border: 1px solid var(--border);
            border-radius: 16px;
            overflow: hidden;
        }

        [data-testid="stExpander"] {
            border: 1px solid var(--border);
            border-radius: 16px;
            background: white;
            box-shadow: 0 6px 18px rgba(15,40,72,.04);
        }

        [data-testid="stChatMessage"] {
            border: 1px solid var(--border);
            border-radius: 16px;
            background: white;
        }

        [data-testid="stAlert"] {
            border-radius: 14px;
        }

        @media (max-width: 768px) {
            .block-container {
                padding: 1.2rem 1rem 3rem;
            }
            .hero-card {
                min-height: 450px;
                padding: 32px 24px;
            }
            .road-illustration {
                right: 12%;
                bottom: 5%;
                opacity: .8;
            }
            .metric-card {
                min-height: 112px;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_metric_card(value: int, label: str, icon: str) -> None:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-icon">{icon}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-label">{html.escape(label)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(kicker: str, title: str, description: str) -> None:
    st.markdown(
        f"""
        <div style="margin-bottom:22px;">
            <div class="hero-kicker" style="color:#b64d00;background:#fff1e6;border-color:#ffd0aa;">
                {html.escape(kicker)}
            </div>
            <h1 style="margin:14px 0 8px;">{html.escape(title)}</h1>
            <p style="max-width:760px;color:#64748b;font-size:1.02rem;">
                {html.escape(description)}
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def show_ai_error(action: str, error: Exception) -> None:
    if isinstance(error, (APITimeoutError, TimeoutError)):
        message = "The AI request timed out. Please try again."
    elif isinstance(error, AuthenticationError):
        message = "The Gemini API key was rejected. Check your GEMINI_API_KEY setting."
    elif isinstance(error, ValueError) and "GEMINI_API_KEY" in str(error):
        message = "The Gemini API key is missing. Add GEMINI_API_KEY to your .env file."
    elif isinstance(error, APIConnectionError):
        message = "Could not connect to the AI service. Check your connection and try again."
    elif isinstance(error, OpenAIError):
        message = "The AI service is unavailable. Please try again later."
    else:
        message = "The AI could not complete {}. Please try again.".format(action)
    st.error(message)


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    radius = 6371.0
    lat1_r, lat2_r = math.radians(lat1), math.radians(lat2)
    delta_lat = math.radians(lat2 - lat1)
    delta_lon = math.radians(lon2 - lon1)
    value = (
        math.sin(delta_lat / 2) ** 2
        + math.cos(lat1_r) * math.cos(lat2_r) * math.sin(delta_lon / 2) ** 2
    )
    return radius * 2 * math.asin(math.sqrt(value))


def parse_optional_coordinate(value: str, label: str) -> float | None:
    if not value.strip():
        return None
    try:
        coordinate = float(value)
    except ValueError as error:
        raise ValueError(f"{label} must be a number.") from error
    return coordinate


def rerun_app() -> None:
    rerun = getattr(st, "rerun", None)
    if rerun is not None:
        rerun()
    else:
        st.experimental_rerun()


def filter_reports(
    reports: list[dict],
    search: str,
    issue_type: str,
    severity: str,
    status: str,
) -> list[dict]:
    query = search.strip().lower()
    filtered = []
    for report in reports:
        searchable = " ".join(
            [
                str(report.get("location", "")),
                str(report.get("description", "")),
                str(report.get("issue_type", "")),
            ]
        ).lower()
        if query and query not in searchable:
            continue
        if issue_type != "All" and report["issue_type"] != issue_type:
            continue
        if severity != "All" and report["severity"] != severity:
            continue
        if status != "All" and report.get("status", "Open") != status:
            continue
        filtered.append(report)
    return filtered


def render_landing(reports: list[dict]) -> None:
    st.markdown(
        """
        <div class="hero-card">
            <div class="hero-kicker">AI-powered road intelligence</div>
            <h1>See the Danger.<br><span class="hero-accent">Secure the Journey.</span></h1>
            <p>
                ROAD_EYE helps people identify visible road hazards, organize reports,
                and make safer travel decisions with transparent AI-assisted analysis.
            </p>
            <div class="road-illustration"></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2, _ = st.columns([1, 1, 2])
    with col1:
        if st.button("Get Started", type="primary", use_container_width=True):
            st.session_state["requested_page"] = "Detect Road"
            rerun_app()
    with col2:
        if st.button("Explore Features", use_container_width=True):
            st.session_state["requested_page"] = "Dashboard"
            rerun_app()

    st.write("")
    dangerous_roads = sum(
        report["severity"] in ("Medium", "High") for report in reports
    )
    potholes = sum(report["issue_type"] == "Pothole" for report in reports)
    analyzed_images = len(st.session_state.get("analysis_history", []))
    metric_columns = st.columns(4)
    with metric_columns[0]:
        render_metric_card(len(reports), "Saved road reports", "📍")
    with metric_columns[1]:
        render_metric_card(dangerous_roads, "Medium / high severity", "⚠")
    with metric_columns[2]:
        render_metric_card(potholes, "Potholes recorded", "◉")
    with metric_columns[3]:
        render_metric_card(analyzed_images, "Images analyzed this session", "AI")

    st.write("")
    st.subheader("Built for faster, clearer road safety action")
    feature_columns = st.columns(3)
    features = [
        ("◉", "AI road detection", "Upload a road image and receive a provisional hazard classification, severity, and uncertainty."),
        ("⌖", "Location intelligence", "Save optional coordinates, view report markers, and explore nearby reported hazards."),
        ("✓", "Structured reporting", "Search, filter, download, and manage reports through a clear workflow."),
    ]
    for column, (icon, title, description) in zip(feature_columns, features):
        with column:
            st.markdown(
                f"""
                <div class="feature-card">
                    <div class="feature-icon">{icon}</div>
                    <h3>{html.escape(title)}</h3>
                    <p>{html.escape(description)}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_dashboard(reports: list[dict]) -> None:
    render_page_header(
        "Overview",
        "Road safety dashboard",
        "A live summary of the reports currently stored in ROAD_EYE.",
    )

    dangerous_roads = sum(
        report["severity"] in ("Medium", "High") for report in reports
    )
    potholes = sum(report["issue_type"] == "Pothole" for report in reports)
    analyzed_images = len(st.session_state.get("analysis_history", []))
    metric_columns = st.columns(4)
    metric_data = [
        ("Total reports", len(reports)),
        ("Dangerous reports", dangerous_roads),
        ("Potholes", potholes),
        ("Analyzed this session", analyzed_images),
    ]
    for column, (label, value) in zip(metric_columns, metric_data):
        with column:
            st.metric(label, value)

    st.write("")
    chart_columns = st.columns(2)
    issue_counts = Counter(report["issue_type"] for report in reports)
    severity_counts = Counter(report["severity"] for report in reports)
    with chart_columns[0]:
        st.subheader("Hazard types")
        if issue_counts:
            issue_frame = pd.DataFrame(
                [{"Issue type": key, "Reports": value} for key, value in issue_counts.items()]
            ).set_index("Issue type")
            st.bar_chart(issue_frame)
        else:
            st.info("No report data available for hazard chart.")
    with chart_columns[1]:
        st.subheader("Severity distribution")
        if severity_counts:
            severity_frame = pd.DataFrame(
                [{"Severity": key, "Reports": value} for key, value in severity_counts.items()]
            ).set_index("Severity")
            st.bar_chart(severity_frame)
        else:
            st.info("No report data available for severity chart.")

    st.subheader("Recent activity")
    if reports:
        activity = [
            {
                "Report": f"#{report['id']}",
                "Hazard": report["issue_type"],
                "Severity": report["severity"],
                "Location": report["location"],
                "Date": report["created_at"],
            }
            for report in reports[:8]
        ]
        st.dataframe(
            pd.DataFrame(activity),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("Saved reports will appear here.")


def render_detection(reports: list[dict]) -> None:
    render_page_header(
        "Road condition detection",
        "Analyze a road image",
        "Upload a JPG or PNG. Gemini will classify visible hazards and provide a provisional severity and uncertainty score.",
    )

    uploaded_image = st.file_uploader(
        "Drag and drop or browse for a road image",
        type=["jpg", "jpeg", "png"],
        key="road_image_upload",
    )

    image_bytes = uploaded_image.getvalue() if uploaded_image else None
    image_digest = (
        hashlib.sha256(image_bytes).hexdigest() if image_bytes is not None else None
    )
    if image_digest != st.session_state.get("road_image_digest"):
        st.session_state["road_image_analysis"] = None

    if uploaded_image:
        preview_column, action_column = st.columns([3, 2])
        with preview_column:
            st.image(
                uploaded_image,
                caption="Uploaded road image",
                use_container_width=True,
            )
        with action_column:
            st.markdown(
                '<div class="surface-card"><strong>Analysis readiness</strong><br>'
                '<span style="color:#64748b;">The uploaded file is ready for AI analysis.</span></div>',
                unsafe_allow_html=True,
            )
            analyze_label = (
                "Analyze Again"
                if st.session_state.get("road_image_analysis")
                else "Analyze Road"
            )
            if st.button(analyze_label, type="primary", use_container_width=True):
                try:
                    with st.spinner("Analyzing road condition..."):
                        analysis = analyze_road_image(image_bytes)
                except (OpenAIError, RuntimeError, ValueError) as error:
                    show_ai_error("image analysis", error)
                else:
                    st.session_state["road_image_digest"] = image_digest
                    st.session_state["road_image_analysis"] = analysis
                    history = st.session_state.setdefault("analysis_history", [])
                    history.insert(
                        0,
                        {
                            "timestamp": datetime.now().isoformat(timespec="minutes"),
                            **analysis,
                        },
                    )
                    st.session_state["analysis_history"] = history[:10]

    analysis = st.session_state.get("road_image_analysis")
    if analysis:
        st.write("")
        st.subheader("Detection result")
        confidence = max(0.0, min(1.0, 1 - analysis["uncertainty"]))
        result_columns = st.columns(5)
        result_columns[0].metric("Hazard", analysis["issue_type"])
        result_columns[1].metric("Road risk level", analysis["severity"])
        result_columns[2].metric("Confidence", f"{confidence:.0%}")
        result_columns[3].metric("Uncertainty", f"{analysis['uncertainty']:.0%}")
        result_columns[4].metric(
            "Recommended speed",
            f"{analysis['recommended_speed_kmh']} km/h",
        )
        st.progress(confidence)
        st.write(analysis["description"])
        st.info(analysis["speed_explanation"])
        st.caption(
            "AI-based safety suggestion only. Image analysis cannot determine "
            "the legal speed limit, traffic, weather, or other real-time factors. "
            "Travellers must follow posted speed limits and traffic rules."
        )
        st.caption(
            "Confidence is calculated from the model's uncertainty score. "
            "The model does not return object coordinates, so no hazard box is drawn."
        )
        st.download_button(
            "Download detection JSON",
            data=json.dumps(analysis, indent=2),
            file_name="road_eye_detection.json",
            mime="application/json",
        )

    st.write("")
    st.subheader("Save a road report")
    with st.form("road_report_form", clear_on_submit=True):
        issue_type = st.selectbox(
            "Issue type",
            ISSUE_TYPES,
            index=ISSUE_TYPES.index(
                st.session_state.get("report_issue_type", ISSUE_TYPES[0])
            ),
            key="report_issue_type",
        )
        severity = st.selectbox(
            "Severity",
            SEVERITIES,
            index=SEVERITIES.index(
                st.session_state.get("report_severity", SEVERITIES[0])
            ),
            key="report_severity",
        )
        location = st.text_input("Location")
        description = st.text_area(
            "Description",
            key="report_description",
        )
        coordinate_columns = st.columns(2)
        with coordinate_columns[0]:
            latitude_text = st.text_input("Latitude (optional)")
        with coordinate_columns[1]:
            longitude_text = st.text_input("Longitude (optional)")
        submitted = st.form_submit_button("Save report", type="primary")

    if submitted:
        try:
            latitude = parse_optional_coordinate(latitude_text, "Latitude")
            longitude = parse_optional_coordinate(longitude_text, "Longitude")
            create_road_report(
                {
                    "issue_type": issue_type,
                    "severity": severity,
                    "location": location,
                    "description": description,
                    "latitude": latitude,
                    "longitude": longitude,
                    "status": "Open",
                    "image_data": image_bytes,
                }
            )
        except ValueError as error:
            st.error(str(error))
        else:
            st.success("Road report saved.")
            rerun_app()

    if st.session_state.get("analysis_history"):
        st.subheader("Recent detection history")
        history_frame = pd.DataFrame(st.session_state["analysis_history"])
        st.dataframe(
            history_frame[
                [
                    "timestamp",
                    "issue_type",
                    "severity",
                    "recommended_speed_kmh",
                    "uncertainty",
                    "description",
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )


def render_reports(reports: list[dict]) -> None:
    render_page_header(
        "Reports",
        "Road report library",
        "Search, filter, review, and download the reports currently stored in ROAD_EYE.",
    )

    filter_columns = st.columns([2, 1, 1, 1])
    with filter_columns[0]:
        search = st.text_input("Search location or description")
    with filter_columns[1]:
        issue_filter = st.selectbox("Hazard", ["All", *ISSUE_TYPES])
    with filter_columns[2]:
        severity_filter = st.selectbox("Severity", ["All", *SEVERITIES])
    with filter_columns[3]:
        status_filter = st.selectbox("Status", ["All", *REPORT_STATUSES])

    filtered = filter_reports(
        reports,
        search,
        issue_filter,
        severity_filter,
        status_filter,
    )
    st.caption(f"{len(filtered)} of {len(reports)} reports shown")

    export_frame = pd.DataFrame(filtered)
    if not export_frame.empty:
        export_frame = export_frame.drop(columns=["image_data"], errors="ignore")
        st.download_button(
            "Download filtered CSV",
            data=export_frame.to_csv(index=False),
            file_name="road_eye_reports.csv",
            mime="text/csv",
        )

    if not filtered:
        st.info("No reports match the selected filters.")
        return

    for report in filtered:
        status = report.get("status", "Open")
        with st.expander(
            f"#{report['id']} · {report['issue_type']} · {report['location']}"
        ):
            detail_columns = st.columns([2, 1])
            with detail_columns[0]:
                st.write(report["description"] or "No description provided.")
                st.caption(
                    f"Saved {report['created_at']} · "
                    f"Severity: {report['severity']} · Status: {status}"
                )
                if report.get("latitude") is not None:
                    st.caption(
                        f"Coordinates: {report['latitude']}, {report['longitude']}"
                    )
            with detail_columns[1]:
                st.markdown(
                    f'<span class="status-pill status-{status.lower().replace(" ", "-")}">'
                    f"{html.escape(status)}</span>",
                    unsafe_allow_html=True,
                )
                st.markdown(
                    f'<span class="status-pill status-{report["severity"].lower()}">'
                    f"{html.escape(report['severity'])}</span>",
                    unsafe_allow_html=True,
                )
            if report.get("image_data"):
                st.image(
                    report["image_data"],
                    caption=f"Road image for report #{report['id']}",
                    use_container_width=True,
                )


def render_map(reports: list[dict]) -> None:
    render_page_header(
        "Location intelligence",
        "Reported hazard map",
        "View saved report coordinates and explore nearby reports. Coordinates are shown only when they were supplied.",
    )

    mapped_reports = [
        report
        for report in reports
        if report.get("latitude") is not None and report.get("longitude") is not None
    ]
    if not mapped_reports:
        st.info("No reports currently have saved coordinates.")
        return

    map_frame = pd.DataFrame(
        [
            {
                "latitude": report["latitude"],
                "longitude": report["longitude"],
            }
            for report in mapped_reports
        ]
    )
    st.map(map_frame, latitude="latitude", longitude="longitude")

    selected_id = st.selectbox(
        "Select a report",
        [report["id"] for report in mapped_reports],
        format_func=lambda report_id: (
            f"#{report_id} · "
            f"{next(r['issue_type'] for r in mapped_reports if r['id'] == report_id)} · "
            f"{next(r['location'] for r in mapped_reports if r['id'] == report_id)}"
        ),
    )
    selected = next(report for report in mapped_reports if report["id"] == selected_id)
    st.subheader("Selected report")
    selected_columns = st.columns(3)
    selected_columns[0].metric("Hazard", selected["issue_type"])
    selected_columns[1].metric("Severity", selected["severity"])
    selected_columns[2].metric("Status", selected.get("status", "Open"))
    st.write(selected["description"] or "No description provided.")
    st.caption(f"{selected['location']} · {selected['created_at']}")

    radius_km = st.slider("Nearby radius (km)", 1, 50, 10)
    nearby = [
        report
        for report in mapped_reports
        if report["id"] != selected["id"]
        and haversine_km(
            selected["latitude"],
            selected["longitude"],
            report["latitude"],
            report["longitude"],
        )
        <= radius_km
    ]
    st.subheader("Nearby reports")
    if nearby:
        nearby_frame = pd.DataFrame(
            [
                {
                    "Report": f"#{report['id']}",
                    "Hazard": report["issue_type"],
                    "Severity": report["severity"],
                    "Location": report["location"],
                    "Distance (km)": round(
                        haversine_km(
                            selected["latitude"],
                            selected["longitude"],
                            report["latitude"],
                            report["longitude"],
                        ),
                        1,
                    ),
                }
                for report in nearby
            ]
        )
        st.dataframe(nearby_frame, use_container_width=True, hide_index=True)
    else:
        st.info("No other coordinate-backed reports are within this radius.")


def render_assistant() -> None:
    render_page_header(
        "Road safety AI",
        "Ask ROAD_EYE",
        "Ask road-safety questions grounded in the project knowledge base.",
    )

    if "chat_session_id" not in st.session_state:
        st.session_state["chat_session_id"] = create_chat_session()
    session_id = st.session_state["chat_session_id"]
    chat_messages = get_chat_messages(session_id)

    for chat_message in chat_messages:
        with st.chat_message(chat_message["role"]):
            st.markdown(chat_message["content"])

    question = st.text_input(
        "Ask a road-safety question",
        key="assistant_question",
    )
    submitted = st.button("Ask ROAD_EYE", type="primary")
    if submitted and question.strip():
        history = [
            {"role": message["role"], "content": message["content"]}
            for message in chat_messages
        ]
        save_chat_message(session_id, "user", question)
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            try:
                with st.spinner("Preparing an answer..."):
                    answer = ask_assistant(question, history)
            except (OpenAIError, RuntimeError, ValueError) as error:
                show_ai_error("your assistant request", error)
            else:
                save_chat_message(session_id, "assistant", answer)
                st.markdown(answer)


def render_tips() -> None:
    render_page_header(
        "Safety guidance",
        "Road safety tips",
        "Practical reminders for responding to visible road hazards.",
    )
    tips = [
        ("Slow down", "Reduce speed and increase following distance near damaged surfaces."),
        ("Avoid sudden steering", "Do not make abrupt movements that could put you or nearby drivers at risk."),
        ("Use hazard lights carefully", "Use appropriate warning signals when it is safe and lawful."),
        ("Report urgent hazards", "For immediate danger, contact local emergency services or the responsible road authority."),
        ("Do not inspect from traffic", "Never stand in a live lane to photograph or examine a hazard."),
        ("Use verified guidance", "ROAD_EYE output is advisory and does not replace official road information."),
    ]
    tip_columns = st.columns(2)
    for index, (title, description) in enumerate(tips):
        with tip_columns[index % 2]:
            with st.expander(title):
                st.write(description)


def render_admin(reports: list[dict]) -> None:
    render_page_header(
        "Prototype administration",
        "Manage road reports",
        "Update report workflow status or remove reports. This prototype does not include authentication.",
    )
    st.warning(
        "Admin controls are available in this prototype without authentication. "
        "Use them only in a trusted environment."
    )

    if not reports:
        st.info("No reports to manage.")
        return

    for report in reports:
        with st.expander(
            f"#{report['id']} · {report['issue_type']} · {report['location']}"
        ):
            current_status = report.get("status", "Open")
            new_status = st.selectbox(
                "Workflow status",
                REPORT_STATUSES,
                index=REPORT_STATUSES.index(current_status),
                key=f"status_{report['id']}",
            )
            if new_status != current_status:
                try:
                    update_road_report_status(report["id"], new_status)
                except ValueError as error:
                    st.error(str(error))
                else:
                    st.success("Report status updated.")
                    rerun_app()

            confirm_key = f"confirm_delete_{report['id']}"
            confirmed = st.checkbox(
                "Confirm deletion",
                key=confirm_key,
            )
            if st.button("Delete report", key=f"delete_{report['id']}"):
                if not confirmed:
                    st.warning("Confirm deletion before removing this report.")
                else:
                    try:
                        delete_road_report(report["id"])
                    except ValueError as error:
                        st.error(str(error))
                    else:
                        st.success("Report deleted.")
                        rerun_app()


def render_about() -> None:
    render_page_header(
        "About",
        "About ROAD_EYE",
        "A transparent AI-assisted road safety reporting prototype.",
    )
    st.write(
        "ROAD_EYE collects road-hazard reports, uses Gemini for provisional image "
        "classification and road-safety responses, and stores reports in a local "
        "SQLite database."
    )
    st.warning(
        "AI output is provisional and may be incomplete or incorrect. It is not "
        "an official road inspection or a guarantee of road safety."
    )
    st.write(
        "For emergencies, contact local emergency services or the responsible "
        "road authority. Do not use this app for urgent road closures or immediate danger."
    )


def main() -> None:
    apply_theme()

    requested_page = st.session_state.pop("requested_page", None)
    if requested_page:
        st.session_state["nav_page"] = requested_page

    st.sidebar.markdown(
        """
        <div class="road-eye-brand">
            <div class="road-eye-logo">E</div>
            <div>
                <strong>ROAD_EYE</strong>
                <span>AI road safety</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    navigation_options = [
        "Home",
        "Dashboard",
        "Detect Road",
        "Reports",
        "Map",
        "Road Safety AI",
        "Safety Tips",
        "Admin",
        "About",
    ]
    page = st.sidebar.radio(
        "Navigation",
        navigation_options,
        key="nav_page",
        label_visibility="collapsed",
    )

    st.sidebar.write("")
    st.sidebar.caption("Local database • Gemini AI")
    st.sidebar.caption("Prototype interface")

    reports = get_road_reports()

    if page == "Home":
        render_landing(reports)
    elif page == "Dashboard":
        render_dashboard(reports)
    elif page == "Detect Road":
        render_detection(reports)
    elif page == "Reports":
        render_reports(reports)
    elif page == "Map":
        render_map(reports)
    elif page == "Road Safety AI":
        render_assistant()
    elif page == "Safety Tips":
        render_tips()
    elif page == "Admin":
        render_admin(reports)
    elif page == "About":
        render_about()


if __name__ == "__main__":
    main()
