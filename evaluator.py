"""
12-Scenario Evaluation Harness for GridPulse Energy Advisor.
Combines Pydantic-structured LLM-as-a-Judge scoring (Accuracy, Relevance, Completeness, Usefulness)
with deterministic LangGraph Tool Telemetry (Tool Appropriateness & Tool Completeness).
"""
import os
from typing import Any, Dict, List, Optional

import pandas as pd
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

load_dotenv()

VALID_GRIDPULSE_TOOLS = {
    "get_weather_forecast",
    "get_electricity_prices",
    "query_energy_usage",
    "query_solar_generation",
    "get_recent_energy_summary",
    "search_energy_tips",
    "calculate_energy_savings",
}

COMPLEMENTARY_TOOLS = {
    "search_energy_tips",
    "calculate_energy_savings",
    "get_recent_energy_summary",
    "query_energy_usage",
    "query_solar_generation",
}

TEST_CASES: List[Dict[str, Any]] = [
    {
        "id": "ev_charging_1",
        "category": "EV Charging Optimization",
        "question": "When should I charge my electric car tomorrow to minimize cost and maximize solar power?",
        "expected_tools": ["get_weather_forecast", "get_electricity_prices", "search_energy_tips"],
        "expected_response": "Specific hourly charging windows comparing tomorrow's midday solar generation (10 AM - 3 PM) vs overnight off-peak TOU rates (10 PM - 6 AM), rate analysis, EV best-practice tips, and estimated savings.",
    },
    {
        "id": "thermostat_spike_2",
        "category": "Thermostat & Peak Spike",
        "question": "What temperature should I set my thermostat on Wednesday afternoon if electricity prices spike?",
        "expected_tools": ["get_weather_forecast", "get_electricity_prices", "search_energy_tips"],
        "expected_response": "Pre-cooling recommendation (72-74°F / 22-23.5°C) before peak hours, raising thermostat to 78-82°F (25.5-28°C) during the afternoon/evening price spike, using ceiling fans for 4°F cooling effect, and cost savings explanation.",
    },
    {
        "id": "historical_reduction_3",
        "category": "Historical Usage Analysis",
        "question": "Suggest three ways I can reduce energy use based on my usage history.",
        "expected_tools": ["query_energy_usage", "search_energy_tips", "calculate_energy_savings"],
        "expected_response": "Analysis of historical device consumption (EV, HVAC, appliances), three concrete personalized reduction strategies grounded in usage data and knowledge-base tips, and quantified USD/kWh savings.",
    },
    {
        "id": "dishwasher_savings_4",
        "category": "Appliance Off-Peak Savings",
        "question": "How much can I save by running my dishwasher during off-peak hours?",
        "expected_tools": ["get_electricity_prices", "calculate_energy_savings", "search_energy_tips"],
        "expected_response": "Comparison of peak vs off-peak electricity rates for running a dishwasher (~1.2-1.8 kWh/load), per-load and annual USD savings, plus tips such as full loads, Eco mode, and skipping heated dry.",
    },
    {
        "id": "pool_pump_weather_5",
        "category": "Weather-Based Pool Pump Scheduling",
        "question": "What's the best time to run my pool pump this week based on the weather forecast?",
        "expected_tools": ["get_weather_forecast", "get_electricity_prices", "search_energy_tips"],
        "expected_response": "7-day weather-aware schedule running the pool pump during peak solar hours (10 AM - 3 PM) on sunny days and overnight off-peak hours (10 PM - 6 AM) on cloudy/rainy days, citing variable-speed and pool cover tips.",
    },
    {
        "id": "solar_maximization_6",
        "category": "Solar Self-Consumption Maximization",
        "question": "Analyze my solar generation and energy usage over the past 7 days and recommend how to maximize my solar power usage.",
        "expected_tools": ["query_solar_generation", "query_energy_usage", "search_energy_tips"],
        "expected_response": "7-day summary of total solar kWh generated vs household kWh consumed, peak generation hours around noon, and staggered midday scheduling advice (10 AM - 3 PM) to boost solar self-consumption.",
    },
    {
        "id": "laundry_scheduling_7",
        "category": "Multi-Appliance Laundry Optimization",
        "question": "I need to run three loads of laundry (washing machine and electric dryer) tomorrow. What schedule and settings will minimize my cost?",
        "expected_tools": ["get_weather_forecast", "get_electricity_prices", "search_energy_tips", "calculate_energy_savings"],
        "expected_response": "Optimal tomorrow schedule avoiding 4 PM - 10 PM peak rates, cold-water washing, high-spin extraction, moisture-sensor drying, lint filter cleaning, and estimated cost savings across 3 loads.",
    },
    {
        "id": "hvac_precooling_8",
        "category": "HVAC Pre-Cooling & Cost Savings",
        "question": "How can I use pre-cooling with my AC today to avoid evening peak electricity charges, and how much could I save annually?",
        "expected_tools": ["get_weather_forecast", "get_electricity_prices", "search_energy_tips", "calculate_energy_savings"],
        "expected_response": "Midday pre-cooling plan (12 PM - 3:30 PM at 72-74°F) before 4 PM peak rates, raising thermostat to 80-82°F from 4 PM - 10 PM, daily and annual USD savings, and CO2 impact.",
    },
    {
        "id": "recent_24h_audit_9",
        "category": "Recent 24-Hour Energy Audit",
        "question": "Give me a summary of my energy consumption and solar generation over the last 24 hours and tell me which device cost the most.",
        "expected_tools": ["get_recent_energy_summary", "search_energy_tips"],
        "expected_response": "Exact 24-hour total consumption (kWh and USD), device breakdown identifying the highest-cost device (typically EV), 24-hour solar generation offset, and targeted tips to cut that device's cost.",
    },
    {
        "id": "battery_arbitrage_10",
        "category": "Home Battery Storage Optimization",
        "question": "How should I schedule my 13.5 kWh home battery storage charging and discharging today based on solar forecast and electricity prices?",
        "expected_tools": ["get_weather_forecast", "get_electricity_prices", "search_energy_tips", "calculate_energy_savings"],
        "expected_response": "Charge battery from midday excess solar (10 AM - 3:30 PM) or super-off-peak grid if cloudy, discharge during 4 PM - 10 PM peak window while maintaining 20% reserve, plus daily/annual arbitrage savings.",
    },
    {
        "id": "ev_vs_hvac_roi_11",
        "category": "14-Day Device Cost Comparison & ROI",
        "question": "Compare my EV and HVAC electricity usage over the past 14 days and calculate my annual savings if I reduce their consumption by 25%.",
        "expected_tools": ["query_energy_usage", "calculate_energy_savings"],
        "expected_response": "14-day kWh and USD totals for both EV and HVAC from the database, daily averages, and exact daily/annual USD and CO2 savings from a 25% reduction.",
    },
    {
        "id": "seasonal_smart_home_12",
        "category": "Seasonal & Smart Home Automation",
        "question": "What smart home automation routines and seasonal adjustments should I set up for winter to cut heating, water heater, and standby phantom power costs?",
        "expected_tools": ["search_energy_tips", "calculate_energy_savings"],
        "expected_response": "Winter thermostat schedule (68°F home / 60-62°F asleep or away), clockwise ceiling fans, 120°F water heater & pipe insulation, smart plugs cutting phantom loads, south-facing passive solar curtains, and estimated annual savings.",
    },
]


class ResponseJudgeScores(BaseModel):
    """Pydantic v2 structured grading schema for LLM-as-a-Judge evaluation."""
    accuracy: int = Field(..., ge=1, le=5, description="1-5 score for factual/numerical accuracy and sound energy logic")
    relevance: int = Field(..., ge=1, le=5, description="1-5 score for directly addressing the user's question, device, and timeframe")
    completeness: int = Field(..., ge=1, le=5, description="1-5 score for covering all required elements in expected_response")
    usefulness: int = Field(..., ge=1, le=5, description="1-5 score for concrete hours, setpoints, USD/kWh figures, and actionable clarity")
    strengths: List[str] = Field(..., description="Key strengths observed in the agent's response")
    weaknesses: List[str] = Field(..., description="Any gaps, omissions, or areas that could be tighter")
    feedback: str = Field(..., description="Comprehensive evaluative feedback explaining the scores")


def build_judge_llm(model: str = "gpt-4o-mini"):
    """Construct structured-output LLM judge from standard OpenAI environment configuration."""
    api_key = os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("OPENAI_BASE_URL") or None
    return ChatOpenAI(
        model=model,
        temperature=0.0,
        api_key=api_key,
        base_url=base_url,
    ).with_structured_output(ResponseJudgeScores)


def evaluate_response(
    question: str,
    final_response: str,
    expected_response: str,
    judge: Optional[Any] = None,
) -> Dict[str, Any]:
    """Evaluate a single agent response across ACCURACY, RELEVANCE, COMPLETENESS, and USEFULNESS."""
    if not final_response or str(final_response).startswith("Error:"):
        return {
            "ACCURACY": 0.0,
            "RELEVANCE": 0.0,
            "COMPLETENESS": 0.0,
            "USEFULNESS": 0.0,
            "raw_scores_out_of_5": {"ACCURACY": 0, "RELEVANCE": 0, "COMPLETENESS": 0, "USEFULNESS": 0},
            "overall_score": 0.0,
            "strengths": [],
            "weaknesses": ["Agent returned an empty or error response."],
            "feedback": f"Evaluation failed because final_response was invalid: {final_response}",
        }

    eval_prompt = f"""You are an expert evaluator grading an AI Smart-Home Energy Advisor.

USER QUESTION:
{question}

EXPECTED RESPONSE CRITERIA:
{expected_response}

AGENT FINAL RESPONSE:
{final_response}

Score each dimension strictly from 1 (poor) to 5 (excellent):
- accuracy: Numerically coherent calculations, physically accurate solar/TOU/HVAC reasoning, no contradictions.
- relevance: Directly answers the exact question, devices, and timeframe without off-topic filler.
- completeness: Addresses every aspect mentioned in EXPECTED RESPONSE CRITERIA (schedules, rates/costs, solar/weather, best-practice tips).
- usefulness: Provides actionable clock windows, exact temperatures, concrete kWh/USD savings, and clear explanations a homeowner can act on immediately.
Provide specific strengths, any minor weaknesses, and comprehensive feedback."""

    try:
        active_judge = judge or build_judge_llm()
        graded: ResponseJudgeScores = active_judge.invoke(eval_prompt)
        acc = round(graded.accuracy / 5.0, 2)
        rel = round(graded.relevance / 5.0, 2)
        comp = round(graded.completeness / 5.0, 2)
        use = round(graded.usefulness / 5.0, 2)
        overall = round((acc + rel + comp + use) / 4.0, 3)
        return {
            "ACCURACY": acc,
            "RELEVANCE": rel,
            "COMPLETENESS": comp,
            "USEFULNESS": use,
            "raw_scores_out_of_5": {
                "ACCURACY": graded.accuracy,
                "RELEVANCE": graded.relevance,
                "COMPLETENESS": graded.completeness,
