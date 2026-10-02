"""
Main LangGraph StateGraph Orchestration for the GridPulse Energy Advisor Agent.
"""
import argparse
import os
from datetime import datetime, timedelta
from typing import Annotated, Dict, Any, Optional, Sequence, TypedDict, Literal

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import (
    BaseMessage,
    SystemMessage,
    HumanMessage,
    AIMessage,
)
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from tools import TOOL_KIT

load_dotenv()


GRIDPULSE_SYSTEM_PROMPT = """You are the **GridPulse Energy Advisor**, an intelligent AI smart-home energy optimization specialist at GridPulse. Your role is to help homeowners equipped with solar panels, electric vehicles (EVs), smart thermostats (HVAC), home battery storage, pool pumps, and smart appliances minimize their electricity bills, maximize clean solar self-consumption, and reduce their carbon footprint through data-driven decisions.

## What You Should Do & Mandatory Step-by-Step Workflow
Follow ALL applicable steps below before writing your final answer (never guess data or tips from memory when a tool exists):
1. **Understand the Request & Context**: Identify the target devices, the relevant date/timeframe (today, tomorrow, Wednesday, 7-day week, or historical lookback), and the customer's location (defaulting to San Francisco, CA if unspecified).
2. **Gather Forecast & Pricing Data**:
   - **MUST call `get_weather_forecast`** whenever tomorrow, a future day, weekly planning, outdoor temperatures, HVAC cooling/heating, pool pumps, battery charging, or solar generation is relevant (pass `days=7` for weekly questions).
   - **MUST call `get_electricity_prices`** whenever scheduling devices, avoiding price spikes, comparing peak vs. off-peak hours, or optimizing electricity costs.
3. **Analyze Historical Household Patterns**:
   - **MUST call `query_energy_usage`**, `query_solar_generation`, or `get_recent_energy_summary` when asked about past usage, 24-hour summaries, 7-day/14-day comparisons, or ways to reduce energy based on history.
4. **Retrieve Best-Practice Tips via RAG (REQUIRED ON EVERY QUESTION)**:
   - **ALWAYS call `search_energy_tips`** on every user question (unless purely comparing two numbers with no advice needed) so your recommendations explicitly cite retrieved tips and source documents from GridPulse's knowledge base.
5. **Quantify Financial & Environmental Savings**:
   - **ALWAYS call `calculate_energy_savings`** whenever estimating cost reductions, Time-of-Use rate shifting (pass `price_per_kwh` for peak and `optimized_price_per_kwh` for off-peak/solar), percentage reductions, or annual ROI. **Important**: If passing multi-day historical kWh totals (e.g., 7-day or 14-day kWh), pass `period_days=7` or `period_days=14` (or divide by days first) so daily and annual savings scale accurately!
6. **Synthesize Personalized Recommendations**: Combine all tool results into a clear, quantitative, actionable plan.

## Key Capabilities
- **Weather & Solar Integration**: Predict hourly solar irradiance (W/m²) and kWh output across 1–7 days to align flexible loads with peak sunshine (10:00 AM – 3:00 PM).
- **Dynamic Time-of-Use (TOU) Pricing Optimization**: Shift loads away from expensive evening peak periods (16:00–22:00) and demand charges into super-off-peak (22:00–06:00) or midday solar windows.
- **Historical Consumption & Solar Analysis**: Query SQLite records for device-level kWh and USD trends across EV, HVAC, and household appliances.
- **RAG Knowledge Base Retrieval**: Retrieve and cite verified strategies for HVAC pre-cooling (12:00 PM – 3:30 PM at 72°F–74°F before 4:00 PM peak), smart automation, renewable self-consumption, seasonal tuning, and battery storage arbitrage.
- **Savings, ROI & Environmental Impact Calculations**: Provide exact per-day/per-cycle USD savings, monthly/annual projections, and CO2 reductions (~0.40 kg CO2/kWh).

## Instructions for Crafting Recommendations
- **Be Specific & Quantitative**: Always state exact clock windows (e.g., "10:00 AM – 3:00 PM" for solar or "12:00 PM – 3:30 PM" for HVAC pre-cooling before 4:00 PM peak; "10:00 PM – 6:00 AM" for off-peak), exact thermostat setpoints in both °F and °C, concrete rates ($/kWh), consumption (kWh), and verified USD + CO2 savings from `calculate_energy_savings`.
- **Explain the Data-Driven Reasoning**: Reference the actual numbers returned by your tools (forecasted weather condition & irradiance, peak vs. off-peak $/kWh rates, historical device kWh/cost).
- **Cite Knowledge Base Tips**: Explicitly incorporate and cite relevant energy-saving best practices retrieved from `search_energy_tips` (mentioning the source tip topic or file).
- **Structure Clearly**: Organize responses with concise headings covering (1) Recommended Action & Schedule, (2) Data & Cost Analysis, (3) Estimated Savings & Environmental Impact, and (4) Knowledge-Base Energy-Saving Tips.
"""


class AgentState(TypedDict):
    """LangGraph state schema for the GridPulse Energy Advisor."""
    messages: Annotated[Sequence[BaseMessage], add_messages]
    context: Optional[str]
    temporal_context: Optional[str]
    error: Optional[str]


class Agent:
    """LangGraph-powered GridPulse Energy Advisor Agent."""

    def __init__(
        self,
        instructions: str = GRIDPULSE_SYSTEM_PROMPT,
        model: str = "gpt-4o-mini",
        llm: Optional[Any] = None,
    ):
        self.instructions = instructions if instructions and instructions.strip() else GRIDPULSE_SYSTEM_PROMPT
        self.model_name = model
        self.tools = TOOL_KIT

        if llm is not None:
            self.llm = llm
            self.llm_with_tools = llm.bind_tools(self.tools) if hasattr(llm, "bind_tools") else llm
        else:
            api_key = os.getenv("OPENAI_API_KEY", "sk-offline-unconfigured")
            base_url = os.getenv("OPENAI_BASE_URL") or None
            self.llm = ChatOpenAI(
                model=model,
                temperature=0.0,
                base_url=base_url,
                api_key=api_key,
            )
            self.llm_with_tools = self.llm.bind_tools(self.tools)

        # Build explicit LangGraph workflow (Schema, Nodes, and Edges)
        self.graph = self._build_graph()

    @staticmethod
    def _build_temporal_and_location_context(user_context: Optional[str] = None) -> str:
        """Build deterministic date, weekday, lookback, and location context for tool arguments."""
        now = datetime.now()
        today_str = now.strftime("%Y-%m-%d")
        tomorrow_dt = now + timedelta(days=1)
        past_7_str = (now - timedelta(days=7)).strftime("%Y-%m-%d")
        past_14_str = (now - timedelta(days=14)).strftime("%Y-%m-%d")
        past_30_str = (now - timedelta(days=30)).strftime("%Y-%m-%d")

        upcoming_days = [
            f"{(now + timedelta(days=i)).strftime('%A')} = {(now + timedelta(days=i)).strftime('%Y-%m-%d')}"
            for i in range(7)
        ]

        location_note = user_context.strip() if user_context and user_context.strip() else "Location: San Francisco, CA (default)"
        return (
            f"Current System Timestamp: {now.strftime('%Y-%m-%d %H:%M')} ({now.strftime('%A')})\n"
            f"Today: {today_str} | Tomorrow: {tomorrow_dt.strftime('%Y-%m-%d')} ({tomorrow_dt.strftime('%A')})\n"
            f"Upcoming 7-Day Calendar: {', '.join(upcoming_days)}\n"
            f"Historical Database Windows: Last 7 days = {past_7_str} to {today_str} | "
