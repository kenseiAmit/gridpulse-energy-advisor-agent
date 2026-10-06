# Architectural Case Study — GridPulse Energy Advisor Agent

## 1. Problem Statement & Operational Context

Residential homes equipped with rooftop solar photovoltaics (PV), Level-2 electric vehicle (EV) chargers, smart HVAC thermostats, home battery storage, and variable-speed pool pumps face a recurring multi-variable scheduling conflict:
1. **Evening Tariff Collision**: Unmanaged household EV charging and appliance loads naturally cluster between **18:00 and 21:00**, colliding directly with utility Time-of-Use (TOU) peak pricing (`$0.24–$0.28/kWh` plus demand charges) right after solar PV production drops to zero at `18:00`.
2. **Temporal & Multi-Day Calculation Drift in LLM Agents**: Standard single-prompt tool-calling agents frequently hallucinate relative weekday dates (*"Wednesday afternoon"*), overflow context windows when querying 30 days of hourly meter records, or miscalculate annual ROI by treating 7-day or 14-day cumulative kWh totals as single-day figures (`7x–14x` inflation).

---

## 2. Key Architectural Decisions

### A. Dedicated `prepare_context` Graph Node (`START -> prepare_context -> agent`)
Rather than asking the LLM to infer relative dates from a bare timestamp, `Agent._prepare_context_node` deterministically computes and injects:
- Exact ISO dates for `today` and `tomorrow`
- A 7-day weekday-to-ISO lookup table (`Monday = YYYY-MM-DD`, ...)
- Exact `7-day`, `14-day`, and `30-day` historical SQLite query windows
- Default vs. user-supplied geographic climate context

This eliminated relative-date tool argument errors across all 12 benchmark scenarios.

### B. Bounded SQLite Aggregations (`tools.py`)
`query_energy_usage` and `query_solar_generation` compute **exact full-range aggregations** (`device_breakdown`, TOU `period_breakdown`, `weather_breakdown`, and `hourly_average_kwh`) across all matching rows (`2,208` usage records and `400` solar records) while capping raw returned rows at `72`. The LLM receives 100% mathematical precision over 14–30 day lookbacks without saturating prompt tokens.

### C. Eval-Driven Iteration (`v1 Baseline` → `v2 Production`)
We paired a Pydantic-structured `ResponseJudgeScores` **LLM-as-a-Judge** (`Accuracy`, `Relevance`, `Completeness`, `Usefulness`) with a deterministic **Tool Telemetry Scorer** (`Tool Appropriateness` and `Tool Completeness`).

Inspecting the **v1 Baseline (`88.2%` combined, `83.3%` pass rate)** surfaced two concrete failure modes:
1. **Multi-Day ROI Annualization Drift (`ev_vs_hvac_roi_11`, `historical_reduction_3`)**: When `query_energy_usage` returned 7-day or 14-day kWh totals, passing those totals into a 1-day savings calculator inflated annual projections. Adding `period_days` normalization (`daily_savings_usd = savings_usd / max(1, period_days)`) raised Response Accuracy from **90.0% to 98.3% (+8.3 pp)**.
2. **Optional RAG Skipping (`hvac_precooling_8`)**: On quantitative questions, the LLM sometimes relied on parametric HVAC heuristics instead of retrieving GridPulse's domain guides (`61.8%` tool recall). Enforcing mandatory `search_energy_tips` retrieval and source-file citation lifted `hvac_precooling_8` from `69.4%` to **`99.8%` (`+30.4 pp`)**, Tool Completeness from **61.8% to 86.8% (+25.0 pp)**, and overall Pass Rate to **100.0% (12/12)**.
