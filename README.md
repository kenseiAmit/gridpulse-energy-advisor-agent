<div align="center">
  <img src="assets/hero-banner.svg" alt="GridPulse Energy Advisor Agent Banner" width="100%" />

  <p align="center">
    <a href="https://github.com/kenseiAmit/gridpulse-energy-advisor-agent/actions/workflows/ci.yml"><img src="https://github.com/kenseiAmit/gridpulse-energy-advisor-agent/actions/workflows/ci.yml/badge.svg" alt="CI Suite" /></a>
    <img src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white" alt="Python 3.12" />
    <img src="https://img.shields.io/badge/Orchestration-LangGraph_StateGraph-1C3C3C" alt="LangGraph" />
    <img src="https://img.shields.io/badge/RAG-ChromaDB_Vector_Store-FF6F00" alt="ChromaDB" />
    <img src="https://img.shields.io/badge/Telemetry-SQLite_%2B_LLM_Judge-10B981" alt="SQLite + Judge" />
    <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="MIT License" /></a>
  </p>
</div>

**GridPulse Energy Advisor** is an autonomous smart-home energy optimization agent built with **LangGraph**, **LangChain**, **ChromaDB**, and **SQLAlchemy (SQLite)**. It helps residential solar PV, electric vehicle (EV), smart thermostat (HVAC), home battery storage, and smart-appliance owners minimize electricity bills and carbon emissions through quantitative **Time-of-Use (TOU) load shifting**, **hourly solar irradiance forecasting**, and **citation-grounded Retrieval-Augmented Generation (RAG)**.

Validated on a 12-scenario evaluation suite combining a Pydantic-structured **LLM-as-a-Judge** with deterministic **LangGraph Tool Telemetry**, eval-driven engineering iteration improved scenario pass rate from **83.3% (10/12)** to **100.0% (12/12)**, combined evaluation score from **88.2%** to **95.8% (+7.6 pp)**, and tool recall from **61.8%** to **86.8% (+25.0 pp)**.

---

## Enterprise Cloud Architecture Blueprint

![GridPulse Energy Advisor Enterprise Architecture Blueprint](docs/images/architecture_blueprint.png)

---

## Live Execution Trace

<p align="center">
  <img src="assets/live-demo.svg" alt="GridPulse CLI Execution Trace" width="100%" />
</p>

---

## Key Engineering Highlights

- **Explicit LangGraph `StateGraph` Orchestration ([agent.py](agent.py))**: Implements a deterministic `START -> prepare_context -> agent <-> tools -> END` topology (`recursion_limit=25`, `ToolNode(..., handle_tool_errors=True)`). The `prepare_context` node pre-computes ISO dates, a 7-day weekday calendar table, and 7d/14d/30d SQLite lookback windows so the LLM never hallucinates relative dates.
- **7-Tool Multi-Modal Smart-Home Suite ([tools.py](tools.py))**: Unifies SHA-256 deterministic 1–7 day weather & solar irradiance (`W/m²` + kWh) forecasts, dynamic TOU electricity tariffs (`off_peak` `22:00–06:00` ~`$0.09/kWh` `$0` demand charge vs. `peak` `16:00–22:00` ~`$0.28/kWh`), bounded SQLite device/solar analytics (`2,208` usage + `400` solar records with 72-row raw context protection), ChromaDB RAG over `8` domain guides (`30` chunks), and a `period_days`-normalized ROI & CO2 calculator (`0.40 kg CO2/kWh`).
- **Eval-Driven Engineering Iteration (`88.2%` → `95.8%`, [evaluator.py](evaluator.py))**: Diagnosed v1 baseline failure modes—multi-day kWh annualization drift and skipped RAG retrieval—and resolved them via `period_days` ROI normalization and mandatory knowledge-base citation policies, achieving **100.0% scenario pass rate** and **98.3% response accuracy**.
- **Air-Gapped Testability & CI Gate ([tests/test_gridpulse_advisor.py](tests/test_gridpulse_advisor.py))**: Dependency-injected `Agent(llm=...)` and offline lexical RAG fallback enable full end-to-end `StateGraph` + SQLite + tool telemetry verification in GitHub Actions without external API keys.

---

## LangGraph StateGraph Topology

```mermaid
flowchart LR
    User(["Homeowner Query + Location Context"]) --> START((START))
    START --> ContextNode["prepare_context Node\n(7-Day Calendar + Lookback Grounding)"]
    ContextNode --> AgentNode["agent Node\n(ChatOpenAI gpt-4o-mini + System Policy)"]
    AgentNode --> Router{"_should_continue"}
    Router -- "tool_calls" --> ToolNode["tools Node\n(Parallel ToolNode + Error Guard)"]

    subgraph ToolSuite["7-Tool Smart-Home Integration Layer"]
        T1["get_weather_forecast"]
        T2["get_electricity_prices"]
        T3["query_energy_usage (SQLite)"]
        T4["query_solar_generation (SQLite)"]
        T5["get_recent_energy_summary"]
        T6["search_energy_tips (ChromaDB RAG)"]
        T7["calculate_energy_savings (ROI + CO2)"]
    end

    ToolNode --> ToolSuite
    ToolSuite --> AgentNode
    Router -- "final_answer" --> END((END))
```

---

## Empirical Ablation Benchmark (`v1 Baseline` vs. `v2 Production`)

| Evaluation Dimension | v1 Baseline | v2 Optimized | Improvement |
| :--- | :---: | :---: | :---: |
| **Scenario Pass Rate (`>= 80%`)** | 83.3% (10/12) | **100.0% (12/12)** | **+16.7 pp** |
| **Overall Combined Score** | 88.2% | **95.8%** | **+7.6 pp** |
| **Response Accuracy** | 90.0% | **98.3%** | **+8.3 pp** |
| **Response Relevance** | 98.3% | **100.0%** | **+1.7 pp** |
| **Response Completeness** | 90.0% | **96.7%** | **+6.7 pp** |
| **Response Usefulness** | 91.7% | **95.0%** | **+3.3 pp** |
| **Tool Appropriateness** | 98.6% | **98.4%** | -0.2 pp |
| **Tool Completeness (Recall)** | 61.8% | **86.8%** | **+25.0 pp** |

![Eval-Driven Ablation Comparison](docs/images/01_eval_ablation_comparison.png)

![12-Scenario Multi-Dimensional Scorecard](docs/images/02_scenario_scorecard_heatmap.png)

---

## 24-Hour Smart-Home Load, Solar PV Curve & TOU Tariff Profile

Analysis of the `2,208` hourly `EnergyUsage` rows and `400` `SolarGeneration` rows in SQLite illustrates the core residential optimization arbitrage: unoptimized EV charging spikes at **18:00–21:00** right on top of `$0.24–$0.28/kWh` peak tariffs. GridPulse shifts flexible loads into the **10:00–15:00** solar self-consumption bell curve or **22:00–06:00** super-off-peak window (`$0.09/kWh`, `$0` demand charge).

![24-Hour Energy, Solar & TOU Profile](docs/images/03_energy_solar_tou_profile.png)

---

## 7-Tool Multi-Modal Integration Contract

| Tool | Backing Store / Engine | Key Contract & Guardrails |
| :--- | :--- | :--- |
| `get_weather_forecast` | Deterministic Diurnal + PV Model | 1–7 day hourly temp (`°C`/`°F`), condition, irradiance (`W/m²`), & ~6 kW PV kWh estimate |
| `get_electricity_prices` | Dynamic TOU Tariff Engine | Hourly `off_peak` (`$0` demand charge), `mid_peak`, and `peak` rates + weekday/weekend adjustment |
| `query_energy_usage` | SQLite (`energy_usage` · 2,208 rows) | Full-range `device_breakdown` & TOU `period_breakdown` with 72-record raw context cap |
| `query_solar_generation` | SQLite (`solar_generation` · 400 rows) | Full-range `weather_breakdown` & `hourly_average_kwh` profile with 72-record cap |
| `get_recent_energy_summary` | SQLite Dual-Table Join | Last-N-hour net grid kWh, solar offset %, dominant weather, and per-device cost |
| `search_energy_tips` | ChromaDB (`8` guides · `30` chunks) | `RecursiveCharacterTextSplitter(1000, 200)` semantic retrieval + offline lexical fallback |
| `calculate_energy_savings` | Financial & CO2 Arbitrage Engine | Dual-rate TOU shifting, `period_days` multi-day ROI normalization, and `0.40 kg CO2/kWh` math |

---

## Repository Structure

```text
gridpulse-energy-advisor-agent/
├── agent.py                          # LangGraph StateGraph orchestration & CLI entrypoint
├── tools.py                          # 7-tool smart-home forecasting, SQLite, RAG & ROI suite
├── evaluator.py                      # 12-scenario LLM-as-a-Judge + deterministic tool scorer
├── seed_database.py                  # Deterministic 30-day SQLite telemetry generator
├── models/
│   ├── __init__.py
│   └── energy.py                     # SQLAlchemy ORM models (EnergyUsage, SolarGeneration)
├── data/
│   ├── energy_data.db                # Pre-seeded 2,608-record SQLite database
│   └── documents/                    # 8 curated residential energy optimization guides
├── notebooks/
│   ├── 01_db_setup.ipynb             # SQLite schema & telemetry seeding walkthrough
│   ├── 02_rag_setup.ipynb            # ChromaDB chunking, embedding & retrieval walkthrough
│   └── 03_run_and_evaluate.ipynb     # End-to-end 12-scenario execution & evaluation report
├── docs/
│   ├── CASE_STUDY.md                 # Architectural decisions & ablation root-cause analysis
│   ├── SAMPLE_CONVERSATIONS.md       # Verbatim multi-tool agent traces
│   ├── images/                       # Retina architecture blueprint & empirical benchmark charts
│   └── metrics/                      # Raw JSON & CSV evaluation scorecards
└── tests/
    └── test_gridpulse_advisor.py       # Deterministic offline pytest suite (zero API keys needed)
```

---

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Run the full offline test suite (no API key required)
pytest tests/ -v

# Run live interactive queries with OpenAI
cp .env.example .env   # Set OPENAI_API_KEY
python agent.py --question "When should I charge my electric car tomorrow to minimize cost and maximize solar power?" --context "Location: San Francisco, CA"
```

---

## Author & License

**Amit Kumar** ([@kenseiAmit](https://github.com/kenseiAmit)) · [Portfolio](https://kenseiamit.github.io) · [LinkedIn](https://www.linkedin.com/in/kenseiamit/)

Released under the [MIT License](LICENSE).
