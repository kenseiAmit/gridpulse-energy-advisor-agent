"""
Deterministic offline pytest suite for GridPulse Energy Advisor Agent.
Verifies SQLAlchemy persistence, all 7 tools, multi-day ROI normalization,
offline RAG retrieval, LangGraph StateGraph routing, and evaluation telemetry
without requiring external API keys or network calls.
"""
import json
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, List

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agent import Agent, GRIDPULSE_SYSTEM_PROMPT
from evaluator import (
    ResponseJudgeScores,
    TEST_CASES,
    VALID_GRIDPULSE_TOOLS,
    evaluate_response,
    evaluate_tool_usage,
    generate_evaluation_report,
)
from models.energy import DatabaseManager
from seed_database import seed_energy_database
from tools import (
    TOOL_KIT,
    _parse_flexible_date,
    calculate_energy_savings,
    get_electricity_prices,
    get_recent_energy_summary,
    get_weather_forecast,
    query_energy_usage,
    query_solar_generation,
    search_energy_tips,
)


# ---------------------------------------------------------------------------
# 1. Database Layer & Deterministic Seeding Tests
# ---------------------------------------------------------------------------

def test_shipped_sqlite_database_has_expected_telemetry():
    db_path = REPO_ROOT / "data" / "energy_data.db"
    assert db_path.exists(), "Pre-seeded SQLite database should exist"
    mgr = DatabaseManager(str(db_path))
    recent_usage = mgr.get_recent_usage(24)
    recent_solar = mgr.get_recent_generation(24)
    assert len(recent_usage) > 0
    assert len(recent_solar) > 0


def test_database_manager_crud_and_seed(tmp_path):
    temp_db = tmp_path / "test_energy.db"
    counts = seed_energy_database(str(temp_db), days=3)
    assert counts["usage_records"] > 50
    assert counts["solar_records"] > 10

    mgr = DatabaseManager(str(temp_db))
    now = datetime.now().replace(minute=0, second=0, microsecond=0)
    added_u = mgr.add_usage_record(now, 12.5, "EV", "Test EV", 1.125)
    added_s = mgr.add_generation_record(now, 4.2, "sunny", 22.0, 760.0)
    assert added_u.id is not None
    assert added_s.id is not None

    usage_rows = mgr.get_usage_by_date_range(now - timedelta(hours=1), now + timedelta(hours=1))
    assert any(r.device_name == "Test EV" for r in usage_rows)


# ---------------------------------------------------------------------------
# 2. Flexible Temporal Parsing Tests
# ---------------------------------------------------------------------------

def test_parse_flexible_date_variants():
    ref = datetime(2026, 5, 4, 10, 30)  # Monday
    assert _parse_flexible_date("today", ref).strftime("%Y-%m-%d") == "2026-05-04"
    assert _parse_flexible_date("tomorrow", ref).strftime("%Y-%m-%d") == "2026-05-05"
    assert _parse_flexible_date("yesterday", ref).strftime("%Y-%m-%d") == "2026-05-03"
    assert _parse_flexible_date("wednesday", ref).strftime("%Y-%m-%d") == "2026-05-06"
    # Same weekday resolves to +7 days ahead
    assert _parse_flexible_date("monday", ref).strftime("%Y-%m-%d") == "2026-05-11"
    assert _parse_flexible_date("2026-08-15", ref).strftime("%Y-%m-%d") == "2026-08-15"


# ---------------------------------------------------------------------------
# 3. Weather Forecast & Solar Irradiance Tool Tests
# ---------------------------------------------------------------------------

def test_weather_forecast_determinism_and_bounds():
    res1 = get_weather_forecast.invoke({"location": "San Francisco, CA", "days": 3})
    res2 = get_weather_forecast.invoke({"location": "San Francisco, CA", "days": 3})
    assert "error" not in res1
    assert res1["forecast_days"] == 3
    assert len(res1["daily_summary"]) == 3
    assert len(res1["hourly"]) == 72
    assert res1["daily_summary"] == res2["daily_summary"]

    # Nighttime solar irradiance must be strictly 0.0
    night_hours = [h for h in res1["hourly"] if h["hour"] in (0, 2, 4, 21, 23)]
    assert all(h["solar_irradiance"] == 0.0 and h["estimated_solar_kwh"] == 0.0 for h in night_hours)
    # Midday solar irradiance must be strictly positive
    noon_hours = [h for h in res1["hourly"] if h["hour"] == 12]
    assert all(h["solar_irradiance"] > 0.0 for h in noon_hours)


def test_weather_forecast_clamps_days_and_adapts_to_climate():
    clamped = get_weather_forecast.invoke({"location": "Phoenix, AZ", "days": 99})
    assert clamped["forecast_days"] == 7
    cool = get_weather_forecast.invoke({"location": "Seattle, WA", "days": 1})
    assert clamped["daily_summary"][0]["temp_max_c"] > cool["daily_summary"][0]["temp_max_c"]


# ---------------------------------------------------------------------------
# 4. Dynamic Time-of-Use Electricity Pricing Tool Tests
# ---------------------------------------------------------------------------

def test_electricity_prices_tou_invariants():
    weekday = get_electricity_prices.invoke({"date": "2026-05-06"})  # Wednesday
    weekend = get_electricity_prices.invoke({"date": "2026-05-09"})  # Saturday
    assert weekday["is_weekend"] is False
    assert weekend["is_weekend"] is True
    assert len(weekday["hourly_rates"]) == 24

    summary = weekday["summary"]
    assert summary["avg_peak_rate"] > summary["avg_mid_peak_rate"] > summary["avg_off_peak_rate"]

    # Off-peak hours (22:00 - 05:59) must have 0.0 demand charge
    off_peak = [r for r in weekday["hourly_rates"] if r["period"] == "off_peak"]
    assert len(off_peak) == 8
    assert all(r["demand_charge"] == 0.0 for r in off_peak)


# ---------------------------------------------------------------------------
# 5. SQLite Query & Context-Window Cap Tests
# ---------------------------------------------------------------------------

def test_query_energy_usage_and_solar_generation_truncation():
    usage = query_energy_usage.invoke({"start_date": "2020-01-01", "end_date": "2030-01-01"})
    assert usage["total_records"] > 2000
    assert usage["records_truncated"] is True
    assert len(usage["records"]) == 72
    assert "EV (Tesla Model 3)" in usage["device_breakdown"]
    assert set(usage["period_breakdown"].keys()) == {"peak_16_22", "daytime_06_16", "off_peak_22_06"}

    ev_only = query_energy_usage.invoke({"start_date": "2020-01-01", "end_date": "2030-01-01", "device_type": "EV"})
    assert ev_only["total_records"] > 0
    assert all(r["device_type"] == "EV" for r in ev_only["records"])

    solar = query_solar_generation.invoke({"start_date": "2020-01-01", "end_date": "2030-01-01"})
    assert solar["total_records"] > 300
    assert solar["records_truncated"] is True
    assert len(solar["records"]) == 72
    assert 12 in solar["hourly_average_kwh"] or "12" in solar["hourly_average_kwh"]


def test_recent_energy_summary_structure():
    summary = get_recent_energy_summary.invoke({"hours": 24})
    assert summary["time_period_hours"] == 24
    assert summary["usage"]["total_consumption_kwh"] > 0
    assert "EV" in summary["usage"]["device_breakdown"]
    assert summary["generation"]["solar_offset_percentage"] >= 0.0


# ---------------------------------------------------------------------------
# 6. Offline RAG Retrieval & Multi-Day ROI Calculator Tests
# ---------------------------------------------------------------------------

def test_search_energy_tips_offline_fallback(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    res = search_energy_tips.invoke({"query": "thermostat pre-cooling afternoon peak", "max_results": 3})
    assert "error" not in res
    assert res["total_results"] == 3
    sources = [tip["source"] for tip in res["tips"]]
    assert any("hvac" in s or "tip_" in s for s in sources)


def test_calculate_energy_savings_tou_shift_and_multiday_scaling():
    # Single-day TOU rate shift (same kWh, peak $0.28 -> solar $0.00)
    shift = calculate_energy_savings.invoke(
        {
            "device_type": "EV",
            "current_usage_kwh": 15.0,
            "optimized_usage_kwh": 15.0,
            "price_per_kwh": 0.28,
            "optimized_price_per_kwh": 0.0,
            "period_days": 1,
        }
    )
    assert shift["savings_usd"] == 4.2
    assert shift["daily_savings_usd"] == 4.2
    assert shift["annual_savings_usd"] == round(4.2 * 365, 2)
    assert shift["daily_co2_reduction_kg"] == 6.0  # 15 kWh shifted to solar * 0.40

    # 14-day cumulative usage must normalize daily & annual savings by 14
    two_week = calculate_energy_savings.invoke(
        {
            "device_type": "EV + HVAC",
            "current_usage_kwh": 280.0,
            "optimized_usage_kwh": 210.0,
            "price_per_kwh": 0.20,
            "period_days": 14,
        }
    )
    assert two_week["savings_kwh"] == 70.0
    assert two_week["savings_usd"] == 14.0
    assert two_week["daily_savings_usd"] == 1.0
    assert two_week["annual_savings_usd"] == 365.0


# ---------------------------------------------------------------------------
# 7. Compiled LangGraph StateGraph End-to-End Offline Tests
# ---------------------------------------------------------------------------

class DeterministicToolCallingLLM:
    """Offline mock LLM driving real LangGraph prepare_context -> agent -> tools -> agent -> END."""

    def __init__(self):
        self.calls = 0

    def bind_tools(self, tools):
        return self

    def invoke(self, messages: List[Any]) -> AIMessage:
        self.calls += 1
        # Verify prepare_context injected Upcoming 7-Day Calendar
        sys_texts = "\n".join(str(m.content) for m in messages if hasattr(m, "content"))
        assert "Upcoming 7-Day Calendar:" in sys_texts

        has_tool_result = any(getattr(m, "type", "") == "tool" for m in messages)
        if not has_tool_result:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_prices_1",
                        "name": "get_electricity_prices",
                        "args": {"date": "tomorrow"},
                    },
                    {
                        "id": "call_savings_1",
                        "name": "calculate_energy_savings",
                        "args": {
                            "device_type": "Dishwasher",
                            "current_usage_kwh": 1.5,
                            "optimized_usage_kwh": 1.5,
                            "price_per_kwh": 0.27,
                            "optimized_price_per_kwh": 0.09,
                            "period_days": 1,
                        },
                    },
                ],
            )
        return AIMessage(
            content=(
                "Run your dishwasher between 10:00 PM and 6:00 AM during super off-peak ($0.09/kWh vs $0.27/kWh peak) "
                "to save $0.27 per cycle ($98.55/year)."
            )
        )


def test_langgraph_agent_full_tool_loop_offline():
    mock_llm = DeterministicToolCallingLLM()
    advisor = Agent(instructions=GRIDPULSE_SYSTEM_PROMPT, llm=mock_llm)
    assert set(advisor.get_agent_tools()) == VALID_GRIDPULSE_TOOLS

    result = advisor.invoke(
        question="How much can I save by running my dishwasher during off-peak hours?",
        context="Location: Austin, TX",
    )
    assert result.get("error") is None
    assert "Austin, TX" in result["temporal_context"]
    assert "$98.55/year" in result["messages"][-1].content
    assert mock_llm.calls == 2


def test_langgraph_agent_empty_question_and_llm_error_handling():
    advisor = Agent(llm=DeterministicToolCallingLLM())
    empty_res = advisor.invoke("   ")
    assert empty_res["error"] == "Empty question provided"

    class FailingLLM:
        def bind_tools(self, tools):
            return self

        def invoke(self, messages):
            raise RuntimeError("Simulated upstream timeout")

    err_agent = Agent(llm=FailingLLM())
    err_res = err_agent.invoke("When should I charge my EV?")
    assert "Simulated upstream timeout" in err_res["error"]
    assert "temporary error" in err_res["messages"][-1].content


# ---------------------------------------------------------------------------
# 8. Evaluator & Published Metrics Verification Tests
# ---------------------------------------------------------------------------

def test_evaluate_tool_usage_scoring_and_penalties():
    ai_call = AIMessage(
        content="",
        tool_calls=[
            {"id": "1", "name": "get_electricity_prices", "args": {"date": "today"}},
            {"id": "2", "name": "search_energy_tips", "args": {"query": "dishwasher"}},
            {"id": "3", "name": "calculate_energy_savings", "args": {"device_type": "Dishwasher"}},
        ],
    )
    msgs = [
        HumanMessage(content="Dishwasher savings?"),
        ai_call,
        ToolMessage(content='{"summary": {}}', name="get_electricity_prices", tool_call_id="1"),
        ToolMessage(content='{"tips": []}', name="search_energy_tips", tool_call_id="2"),
        ToolMessage(content='{"savings_usd": 0.27}', name="calculate_energy_savings", tool_call_id="3"),
        AIMessage(content="Save $0.27/load."),
    ]
    score = evaluate_tool_usage(msgs, ["get_electricity_prices", "search_energy_tips"])
    assert score["tool_completeness"] == 1.0
    assert score["tool_appropriateness"] >= 0.98
    assert score["extra_supporting_tools"] == ["calculate_energy_savings"]


def test_evaluate_response_and_report_aggregation():
    class MockJudge:
        def invoke(self, prompt: str) -> ResponseJudgeScores:
            return ResponseJudgeScores(
                accuracy=5,
                relevance=5,
                completeness=5,
                usefulness=4,
                strengths=["Exact TOU windows and USD ROI"],
                weaknesses=["None"],
                feedback="Strong quantitative recommendation.",
            )

    ai_call = AIMessage(
        content="",
        tool_calls=[{"id": "1", "name": "search_energy_tips", "args": {"query": "winter"}}],
    )
    sample_results = [
        {
            "test_id": "seasonal_smart_home_12",
            "category": "Seasonal Automation",
            "question": TEST_CASES[-1]["question"],
            "expected_tools": ["search_energy_tips"],
            "expected_response": TEST_CASES[-1]["expected_response"],
            "response": {
                "messages": [
                    HumanMessage(content=TEST_CASES[-1]["question"]),
                    ai_call,
                    ToolMessage(content='{"tips": []}', name="search_energy_tips", tool_call_id="1"),
                    AIMessage(content="Set winter thermostat to 68F home / 62F asleep and save $180/yr."),
                ]
            },
        }
    ]
    report = generate_evaluation_report(sample_results, judge=MockJudge())
    assert report["summary_metrics"]["pass_rate"] == 1.0
    assert report["summary_metrics"]["overall_combined_score"] >= 0.95


def test_published_metrics_artifacts_integrity():
    assert len(TEST_CASES) == 12
    metrics_path = REPO_ROOT / "docs" / "metrics" / "evaluation_summary_metrics.json"
    data = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert data["ablation_benchmark"]["v2_optimized"]["pass_rate_pct"] == 100.0
    assert data["ablation_benchmark"]["v2_optimized"]["overall_combined_pct"] == 95.8
