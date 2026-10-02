"""
Tools for the GridPulse Energy Advisor LangGraph Agent.
"""
import os
import glob
import math
import hashlib
import random
from collections import Counter
from datetime import datetime, timedelta
from typing import Dict, Any, Optional

from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from models.energy import DatabaseManager

load_dotenv()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def _resolve_data_path(relative_path: str) -> str:
    """Resolve data paths reliably regardless of current working directory."""
    if os.path.exists(relative_path):
        return relative_path
    candidate = os.path.join(BASE_DIR, relative_path)
    if os.path.exists(os.path.dirname(candidate)) or not os.path.exists("data"):
        return candidate
    return relative_path


def _deterministic_rng(*parts: str) -> random.Random:
    """Create a deterministic local RNG seeded via SHA-256 without mutating global random state."""
    digest = hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()
    return random.Random(int(digest[:16], 16))


def _parse_flexible_date(date_str: Optional[str], reference_now: Optional[datetime] = None) -> datetime:
    """Parse YYYY-MM-DD, 'today', 'tomorrow', 'yesterday', or weekday names into a datetime."""
    now = reference_now or datetime.now()
    if not date_str or str(date_str).strip().lower() in ("today", "now", ""):
        return now
    cleaned = str(date_str).strip().lower()
    if cleaned == "tomorrow":
        return now + timedelta(days=1)
    if cleaned == "yesterday":
        return now - timedelta(days=1)

    weekdays = [
        "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"
    ]
    if cleaned in weekdays:
        target_wd = weekdays.index(cleaned)
        days_ahead = (target_wd - now.weekday()) % 7
        if days_ahead == 0:
            days_ahead = 7
        return now + timedelta(days=days_ahead)

    return datetime.strptime(str(date_str).strip()[:10], "%Y-%m-%d")


# Initialize database manager
db_manager = DatabaseManager(_resolve_data_path("data/energy_data.db"))


@tool
def get_weather_forecast(location: str, days: int = 3) -> Dict[str, Any]:
    """
    Get weather forecast for a specific location and number of days.

    Args:
        location (str): Location to get weather for (e.g., "San Francisco, CA")
        days (int): Number of days to forecast (1-7)

    Returns:
        Dict[str, Any]: Weather forecast data including temperature, conditions,
        daily solar summary, and hourly solar irradiance predictions.
    """
    try:
        clean_location = (location or "San Francisco, CA").strip() or "San Francisco, CA"
        forecast_days = max(1, min(int(days), 7))

        # Location-aware baseline temperature (°C) and sun probability
        loc_lower = clean_location.lower()
        if any(city in loc_lower for city in ["phoenix", "las vegas", "miami", "austin", "dallas"]):
            base_temp_c = 27.0
            condition_weights = [("sunny", 0.55), ("partly_cloudy", 0.25), ("cloudy", 0.13), ("rainy", 0.07)]
        elif any(city in loc_lower for city in ["seattle", "portland", "london", "chicago", "boston"]):
            base_temp_c = 15.0
            condition_weights = [("sunny", 0.30), ("partly_cloudy", 0.30), ("cloudy", 0.25), ("rainy", 0.15)]
        else:
            # Default mild sunny coastal climate (e.g., San Francisco, CA)
            base_temp_c = 19.5
            condition_weights = [("sunny", 0.45), ("partly_cloudy", 0.30), ("cloudy", 0.17), ("rainy", 0.08)]

        condition_irradiance_multiplier = {
            "sunny": 1.0,
            "partly_cloudy": 0.62,
            "cloudy": 0.28,
            "rainy": 0.12,
        }
        condition_humidity_base = {
            "sunny": 48,
            "partly_cloudy": 58,
            "cloudy": 72,
            "rainy": 86,
        }

        now = datetime.now()
        current_hour = now.hour
        hourly_forecast = []
        daily_summary = []

        conditions_list = [c for c, _ in condition_weights]
        weights_list = [w for _, w in condition_weights]

        for day_idx in range(forecast_days):
            target_date = now + timedelta(days=day_idx)
            date_str = target_date.strftime("%Y-%m-%d")
            day_name = target_date.strftime("%A")
            rng = _deterministic_rng(clean_location.lower(), date_str)

            daily_condition = rng.choices(conditions_list, weights=weights_list, k=1)[0]
            daily_temp_offset = rng.uniform(-3.0, 3.5)
            irr_mult = condition_irradiance_multiplier[daily_condition]

            day_temps = []
            day_irradiances = []
            day_solar_kwh = 0.0

            for hour in range(24):
                # Smooth diurnal temperature wave peaking around 14:00-15:00
                diurnal_wave = -4.5 * math.cos(2 * math.pi * (hour - 4) / 24.0)
                temp_c = round(base_temp_c + daily_temp_offset + diurnal_wave + rng.uniform(-0.6, 0.6), 1)

                # Hourly condition can vary slightly around daily condition
                if daily_condition == "sunny" and hour in (7, 8, 17, 18) and rng.random() < 0.25:
                    hour_cond = "partly_cloudy"
                elif daily_condition == "partly_cloudy" and 11 <= hour <= 15 and rng.random() < 0.35:
                    hour_cond = "sunny"
                else:
                    hour_cond = daily_condition

                hour_irr_mult = condition_irradiance_multiplier[hour_cond]

                # Solar irradiance bell curve between 06:00 and 18:00 (W/m²)
                if 6 <= hour <= 18:
                    solar_angle = math.sin(math.pi * (hour - 6) / 12.0)
                    solar_irradiance = round(max(0.0, 880.0 * solar_angle * hour_irr_mult * rng.uniform(0.93, 1.05)), 1)
                    # Estimate kWh for a typical ~6 kW residential array (~0.0058 kWh per W/m²)
                    est_hour_kwh = round(solar_irradiance * 0.0058, 2)
                else:
                    solar_irradiance = 0.0
                    est_hour_kwh = 0.0

                humidity = int(min(98, max(25, condition_humidity_base[hour_cond] - diurnal_wave * 1.8 + rng.uniform(-4, 4))))
                wind_speed = round(max(3.0, 12.0 + (4.0 if 13 <= hour <= 18 else 0.0) + rng.uniform(-4.0, 6.0)), 1)

                day_temps.append(temp_c)
                if solar_irradiance > 0:
                    day_irradiances.append(solar_irradiance)
                day_solar_kwh += est_hour_kwh

                hourly_forecast.append({
                    "date": date_str,
                    "day_of_week": day_name,
                    "hour": hour,
                    "temperature_c": temp_c,
                    "temperature_f": round(temp_c * 9 / 5 + 32, 1),
                    "condition": hour_cond,
                    "solar_irradiance": solar_irradiance,
                    "estimated_solar_kwh": est_hour_kwh,
                    "humidity": humidity,
                    "wind_speed": wind_speed,
                })

            daily_summary.append({
                "date": date_str,
                "day_of_week": day_name,
                "dominant_condition": daily_condition,
                "temp_min_c": min(day_temps),
                "temp_max_c": max(day_temps),
                "temp_max_f": round(max(day_temps) * 9 / 5 + 32, 1),
                "peak_solar_window": "10:00-15:00" if irr_mult >= 0.5 else "11:00-14:00",
                "peak_solar_irradiance_wm2": max(day_irradiances) if day_irradiances else 0.0,
                "estimated_daily_solar_kwh": round(day_solar_kwh, 2),
            })

        current_entry = hourly_forecast[min(current_hour, len(hourly_forecast) - 1)]
        current_weather = {
            "temperature_c": current_entry["temperature_c"],
            "temperature_f": current_entry["temperature_f"],
            "condition": current_entry["condition"],
            "solar_irradiance": current_entry["solar_irradiance"],
            "humidity": current_entry["humidity"],
            "wind_speed": current_entry["wind_speed"],
        }

        return {
            "location": clean_location,
            "reference_date": now.strftime("%Y-%m-%d"),
            "forecast_days": forecast_days,
            "current": current_weather,
            "daily_summary": daily_summary,
            "hourly": hourly_forecast,
        }
    except Exception as e:
        return {"error": f"Failed to get weather forecast: {str(e)}"}


@tool
def get_electricity_prices(date: str = None) -> Dict[str, Any]:
    """
    Get electricity prices for a specific date or current day.

    Args:
        date (str): Date in YYYY-MM-DD format, 'today', 'tomorrow', or weekday name (defaults to today)

    Returns:
        Dict[str, Any]: Electricity pricing data with Time-of-Use (TOU) hourly rates and demand charges.
    """
    try:
        target_dt = _parse_flexible_date(date)
        date_str = target_dt.strftime("%Y-%m-%d")
        day_name = target_dt.strftime("%A")
        is_weekend = target_dt.weekday() >= 5

        rng = _deterministic_rng("electricity_tou", date_str)

        # Base price per kWh with slight daily market variation and weekend discount
        base_price = 0.12 * rng.uniform(0.96, 1.05) * (0.90 if is_weekend else 1.0)

        hourly_rates = []
        for hour in range(24):
            # Off-peak: 22:00 - 05:59 (demand_charge = 0)
            if hour < 6 or hour >= 22:
                period = "off_peak"
                weight = 0.75 if (hour <= 4 or hour == 23) else 0.82
                demand_charge = 0.0
            # Mid-peak / daytime solar shoulder: 06:00 - 15:59
            elif 6 <= hour < 16:
                period = "mid_peak"
                weight = 1.02 if 10 <= hour <= 14 else 1.20
                demand_charge = round(0.02 * (0.5 if is_weekend else 1.0), 3)
            # Peak hours: 16:00 - 21:59 (evening grid demand spike)
            else:
                period = "peak"
                weight = 2.30 if 17 <= hour <= 20 else 1.95
                demand_charge = round(0.05 * (0.6 if is_weekend else 1.0), 3)

            rate = round(base_price * weight, 4)
            hourly_rates.append({
                "hour": hour,
                "rate": rate,
                "period": period,
                "demand_charge": demand_charge,
            })

        rates_only = [r["rate"] for r in hourly_rates]
        off_peak_rates = [r["rate"] for r in hourly_rates if r["period"] == "off_peak"]
        mid_peak_rates = [r["rate"] for r in hourly_rates if r["period"] == "mid_peak"]
        peak_rates = [r["rate"] for r in hourly_rates if r["period"] == "peak"]

        return {
            "date": date_str,
            "day_of_week": day_name,
            "is_weekend": is_weekend,
            "pricing_type": "time_of_use",
            "currency": "USD",
            "unit": "per_kWh",
            "summary": {
                "off_peak_window": "22:00-06:00",
                "mid_peak_window": "06:00-16:00",
                "peak_window": "16:00-22:00",
                "avg_off_peak_rate": round(sum(off_peak_rates) / len(off_peak_rates), 4),
                "avg_mid_peak_rate": round(sum(mid_peak_rates) / len(mid_peak_rates), 4),
                "avg_peak_rate": round(sum(peak_rates) / len(peak_rates), 4),
                "min_rate": min(rates_only),
                "max_rate": max(rates_only),
            },
            "hourly_rates": hourly_rates,
        }
    except Exception as e:
        return {"error": f"Failed to get electricity prices: {str(e)}"}


@tool
def query_energy_usage(start_date: str, end_date: str, device_type: str = None) -> Dict[str, Any]:
    """
    Query energy usage data from the database for a specific date range.

    Args:
        start_date (str): Start date in YYYY-MM-DD format
        end_date (str): End date in YYYY-MM-DD format
        device_type (str): Optional device type or device name filter (e.g., "EV", "HVAC", "appliance", "Dishwasher")

    Returns:
        Dict[str, Any]: Energy usage data with consumption details and breakdown by device and time period
    """
    try:
        start_dt = _parse_flexible_date(start_date).replace(hour=0, minute=0, second=0, microsecond=0)
        end_dt = _parse_flexible_date(end_date).replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(days=1)

        records = db_manager.get_usage_by_date_range(start_dt, end_dt)

        if device_type:
            dt_filter = device_type.strip().lower()
            records = [
                r for r in records
                if (r.device_type and dt_filter in r.device_type.lower())
                or (r.device_name and dt_filter in r.device_name.lower())
            ]

        device_breakdown: Dict[str, Dict[str, Any]] = {}
        period_breakdown = {
            "peak_16_22": {"consumption_kwh": 0.0, "cost_usd": 0.0, "records": 0},
            "daytime_06_16": {"consumption_kwh": 0.0, "cost_usd": 0.0, "records": 0},
            "off_peak_22_06": {"consumption_kwh": 0.0, "cost_usd": 0.0, "records": 0},
        }

        for r in records:
            key = f"{r.device_type or 'unknown'} ({r.device_name or 'unnamed'})"
            if key not in device_breakdown:
                device_breakdown[key] = {"consumption_kwh": 0.0, "cost_usd": 0.0, "records": 0}
            device_breakdown[key]["consumption_kwh"] += r.consumption_kwh
            device_breakdown[key]["cost_usd"] += r.cost_usd or 0.0
            device_breakdown[key]["records"] += 1

            hr = r.timestamp.hour
            if 16 <= hr < 22:
                bucket = "peak_16_22"
            elif 6 <= hr < 16:
                bucket = "daytime_06_16"
            else:
                bucket = "off_peak_22_06"
            period_breakdown[bucket]["consumption_kwh"] += r.consumption_kwh
            period_breakdown[bucket]["cost_usd"] += r.cost_usd or 0.0
            period_breakdown[bucket]["records"] += 1

        for stats in device_breakdown.values():
            stats["avg_kwh_per_record"] = round(stats["consumption_kwh"] / max(1, stats["records"]), 2)
            stats["consumption_kwh"] = round(stats["consumption_kwh"], 2)
            stats["cost_usd"] = round(stats["cost_usd"], 2)

        for pstats in period_breakdown.values():
            pstats["consumption_kwh"] = round(pstats["consumption_kwh"], 2)
            pstats["cost_usd"] = round(pstats["cost_usd"], 2)

        max_raw = 72
        displayed_records = records[-max_raw:] if len(records) > max_raw else records

        return {
            "start_date": start_dt.strftime("%Y-%m-%d"),
            "end_date": (end_dt - timedelta(days=1)).strftime("%Y-%m-%d"),
            "device_type": device_type,
            "total_records": len(records),
            "total_consumption_kwh": round(sum(r.consumption_kwh for r in records), 2),
            "total_cost_usd": round(sum(r.cost_usd or 0 for r in records), 2),
            "device_breakdown": device_breakdown,
            "period_breakdown": period_breakdown,
            "records_truncated": len(records) > max_raw,
            "records": [
                {
                    "timestamp": record.timestamp.isoformat(),
                    "consumption_kwh": round(record.consumption_kwh, 3),
                    "device_type": record.device_type,
                    "device_name": record.device_name,
                    "cost_usd": round(record.cost_usd or 0.0, 4),
                }
                for record in displayed_records
            ],
        }
    except Exception as e:
        return {"error": f"Failed to query energy usage: {str(e)}"}


@tool
def query_solar_generation(start_date: str, end_date: str) -> Dict[str, Any]:
    """
    Query solar generation data from the database for a specific date range.

    Args:
        start_date (str): Start date in YYYY-MM-DD format
        end_date (str): End date in YYYY-MM-DD format

    Returns:
        Dict[str, Any]: Solar generation data with production details, weather breakdown, and hourly profile
    """
    try:
        start_dt = _parse_flexible_date(start_date).replace(hour=0, minute=0, second=0, microsecond=0)
        end_dt = _parse_flexible_date(end_date).replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(days=1)

        records = db_manager.get_generation_by_date_range(start_dt, end_dt)
        num_days = max(1, (end_dt - start_dt).days)
        total_gen = sum(r.generation_kwh for r in records)

        weather_breakdown: Dict[str, Dict[str, Any]] = {}
        hourly_totals: Dict[int, list] = {}
        for r in records:
            w = r.weather_condition or "unknown"
            if w not in weather_breakdown:
                weather_breakdown[w] = {"generation_kwh": 0.0, "records": 0}
            weather_breakdown[w]["generation_kwh"] += r.generation_kwh
            weather_breakdown[w]["records"] += 1
            hourly_totals.setdefault(r.timestamp.hour, []).append(r.generation_kwh)

        for wstats in weather_breakdown.values():
            wstats["generation_kwh"] = round(wstats["generation_kwh"], 2)

        hourly_average_kwh = {
            hr: round(sum(vals) / len(vals), 2)
            for hr, vals in sorted(hourly_totals.items())
        }

        max_raw = 72
        displayed_records = records[-max_raw:] if len(records) > max_raw else records

        return {
            "start_date": start_dt.strftime("%Y-%m-%d"),
            "end_date": (end_dt - timedelta(days=1)).strftime("%Y-%m-%d"),
            "total_records": len(records),
            "total_generation_kwh": round(total_gen, 2),
            "average_daily_generation": round(total_gen / num_days, 2),
            "weather_breakdown": weather_breakdown,
            "hourly_average_kwh": hourly_average_kwh,
            "records_truncated": len(records) > max_raw,
            "records": [
                {
                    "timestamp": record.timestamp.isoformat(),
                    "generation_kwh": round(record.generation_kwh, 3),
                    "weather_condition": record.weather_condition,
                    "temperature_c": round(record.temperature_c or 0.0, 1),
                    "solar_irradiance": round(record.solar_irradiance or 0.0, 1),
                }
                for record in displayed_records
            ],
        }
    except Exception as e:
        return {"error": f"Failed to query solar generation: {str(e)}"}


@tool
def get_recent_energy_summary(hours: int = 24) -> Dict[str, Any]:
    """
    Get a summary of recent energy usage and solar generation.

    Args:
        hours (int): Number of hours to look back (default 24)

    Returns:
        Dict[str, Any]: Summary of recent energy consumption, costs, device breakdown, and solar production
    """
    try:
        hours = max(1, int(hours))
        usage_records = db_manager.get_recent_usage(hours)
        generation_records = db_manager.get_recent_generation(hours)

        total_usage_kwh = round(sum(r.consumption_kwh for r in usage_records), 2)
        total_cost_usd = round(sum(r.cost_usd or 0 for r in usage_records), 2)
        total_gen_kwh = round(sum(r.generation_kwh for r in generation_records), 2)

        if generation_records:
            weather_counts = Counter(r.weather_condition for r in generation_records if r.weather_condition)
            dominant_weather = weather_counts.most_common(1)[0][0] if weather_counts else "sunny"
        else:
            dominant_weather = "unknown"

        summary: Dict[str, Any] = {
            "time_period_hours": hours,
            "usage": {
                "total_consumption_kwh": total_usage_kwh,
                "total_cost_usd": total_cost_usd,
                "device_breakdown": {},
            },
            "generation": {
                "total_generation_kwh": total_gen_kwh,
                "net_grid_kwh": round(max(0.0, total_usage_kwh - total_gen_kwh), 2),
                "solar_offset_percentage": round((total_gen_kwh / total_usage_kwh) * 100, 1) if total_usage_kwh > 0 else 0.0,
                "average_weather": dominant_weather,
            },
        }

        for record in usage_records:
            device = record.device_type or "unknown"
            if device not in summary["usage"]["device_breakdown"]:
                summary["usage"]["device_breakdown"][device] = {
                    "consumption_kwh": 0.0,
                    "cost_usd": 0.0,
                    "records": 0,
                }
            summary["usage"]["device_breakdown"][device]["consumption_kwh"] += record.consumption_kwh
            summary["usage"]["device_breakdown"][device]["cost_usd"] += record.cost_usd or 0.0
            summary["usage"]["device_breakdown"][device]["records"] += 1

        for device_data in summary["usage"]["device_breakdown"].values():
            device_data["consumption_kwh"] = round(device_data["consumption_kwh"], 2)
            device_data["cost_usd"] = round(device_data["cost_usd"], 2)

        return summary
    except Exception as e:
        return {"error": f"Failed to get recent energy summary: {str(e)}"}


def _load_knowledge_chunks(docs_directory: str):
    """Load and chunk curated domain documents with RecursiveCharacterTextSplitter(1000, 200)."""
    documents = []
    doc_paths = sorted(glob.glob(os.path.join(docs_directory, "*.txt")))
    for doc_path in doc_paths:
        if os.path.exists(doc_path):
            loader = TextLoader(doc_path, encoding="utf-8")
            documents.extend(loader.load())

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n\n", "\n", " ", ""],
    )
    return text_splitter.split_documents(documents)


@tool
def search_energy_tips(query: str, max_results: int = 5) -> Dict[str, Any]:
    """
    Search for energy-saving tips and best practices using RAG (ChromaDB vector store).
    Falls back to deterministic lexical BM25-style chunk scoring if OPENAI_API_KEY is absent.

    Args:
        query (str): Search query for energy tips
        max_results (int): Maximum number of results to return (default 5)

    Returns:
        Dict[str, Any]: Relevant energy tips, sources, and relevance rankings
    """
    try:
        persist_directory = _resolve_data_path("data/vectorstore")
        docs_directory = _resolve_data_path("data/documents")
        k = max(1, min(int(max_results), 10))
        api_key = os.getenv("OPENAI_API_KEY")
        base_url = os.getenv("OPENAI_BASE_URL") or None

        if api_key:
            os.makedirs(persist_directory, exist_ok=True)
            embeddings = OpenAIEmbeddings(api_key=api_key, base_url=base_url)
            chroma_db_file = os.path.join(persist_directory, "chroma.sqlite3")
            vectorstore = None

            if os.path.exists(chroma_db_file):
                existing_store = Chroma(
                    persist_directory=persist_directory,
                    embedding_function=embeddings,
                )
                if existing_store._collection.count() > 0:
                    vectorstore = existing_store

            if vectorstore is None:
                splits = _load_knowledge_chunks(docs_directory)
                vectorstore = Chroma.from_documents(
                    documents=splits,
                    embedding=embeddings,
                    persist_directory=persist_directory,
                )

            docs = vectorstore.similarity_search(query, k=k)
        else:
            # Deterministic offline lexical fallback for local CI & air-gapped testing
            splits = _load_knowledge_chunks(docs_directory)
            terms = [t.lower() for t in str(query).replace("-", " ").split() if len(t) > 2]
            scored = []
            for idx, chunk in enumerate(splits):
                haystack = (chunk.page_content + " " + os.path.basename(chunk.metadata.get("source", ""))).lower()
                score = sum(haystack.count(term) for term in terms)
                scored.append((score, -idx, chunk))
            scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
            docs = [item[2] for item in scored[:k]]

        results = {
            "query": query,
            "total_results": len(docs),
            "tips": [],
        }

        for i, doc in enumerate(docs):
            raw_source = doc.metadata.get("source", "unknown")
            clean_source = os.path.basename(raw_source) if raw_source != "unknown" else "unknown"
            results["tips"].append({
                "rank": i + 1,
                "content": doc.page_content,
                "source": clean_source,
                "relevance_score": "high" if i < 2 else "medium" if i < 4 else "low",
            })

        return results
    except Exception as e:
        return {"error": f"Failed to search energy tips: {str(e)}"}


@tool
def calculate_energy_savings(
    device_type: str,
    current_usage_kwh: float,
    optimized_usage_kwh: float,
    price_per_kwh: float = 0.12,
    optimized_price_per_kwh: Optional[float] = None,
    period_days: int = 1,
) -> Dict[str, Any]:
    """
    Calculate potential energy, cost, annual ROI, and CO2 environmental savings from optimization.
    Supports both efficiency optimization (reducing kWh) and Time-of-Use / solar rate shifting
    (by supplying optimized_price_per_kwh alongside price_per_kwh).

    Args:
        device_type (str): Type of device being optimized (e.g., "EV", "HVAC", "Dishwasher")
        current_usage_kwh (float): Current energy usage in kWh over period_days (default 1 day)
        optimized_usage_kwh (float): Optimized energy usage in kWh over period_days (default 1 day)
        price_per_kwh (float): Current or baseline electricity rate per kWh in USD (default 0.12)
        optimized_price_per_kwh (float, optional): New electricity rate per kWh after shifting to
            off-peak or solar hours (defaults to price_per_kwh if None)
        period_days (int, optional): Number of days represented by current_usage_kwh (default 1;
            pass 7 or 14 if passing a 7-day or 14-day total so annual projections scale accurately)

    Returns:
        Dict[str, Any]: Detailed kWh, USD cost, percentage, annual ROI, and CO2 emissions savings
    """
    try:
        current_usage_kwh = float(current_usage_kwh)
        optimized_usage_kwh = float(optimized_usage_kwh)
        price_per_kwh = float(price_per_kwh)
        effective_opt_price = float(optimized_price_per_kwh) if optimized_price_per_kwh is not None else price_per_kwh
        days_span = max(1, int(period_days))

        savings_kwh = current_usage_kwh - optimized_usage_kwh
        current_cost_usd = current_usage_kwh * price_per_kwh
        optimized_cost_usd = optimized_usage_kwh * effective_opt_price
        savings_usd = current_cost_usd - optimized_cost_usd
        daily_savings_usd = savings_usd / days_span

        if savings_kwh > 0 and current_usage_kwh > 0:
            savings_percentage = (savings_kwh / current_usage_kwh) * 100.0
        elif current_cost_usd > 0:
            savings_percentage = (savings_usd / current_cost_usd) * 100.0
        else:
            savings_percentage = 0.0

        # Environmental impact: ~0.40 kg CO2 avoided per kWh conserved (or shifted to clean solar)
        solar_shifted_kwh = optimized_usage_kwh if (optimized_price_per_kwh is not None and effective_opt_price <= 0.02) else 0.0
        clean_kwh_delta = (max(0.0, savings_kwh) + solar_shifted_kwh) / days_span
        daily_co2_saved_kg = clean_kwh_delta * 0.40

        return {
            "device_type": device_type,
            "period_days": days_span,
            "current_usage_kwh": round(current_usage_kwh, 2),
            "optimized_usage_kwh": round(optimized_usage_kwh, 2),
            "savings_kwh": round(savings_kwh, 2),
            "current_cost_usd": round(current_cost_usd, 2),
            "optimized_cost_usd": round(optimized_cost_usd, 2),
            "savings_usd": round(savings_usd, 2),
            "daily_savings_usd": round(daily_savings_usd, 2),
            "savings_percentage": round(savings_percentage, 1),
            "price_per_kwh": round(price_per_kwh, 4),
            "optimized_price_per_kwh": round(effective_opt_price, 4),
            "monthly_savings_usd": round(daily_savings_usd * 30, 2),
            "annual_savings_usd": round(daily_savings_usd * 365, 2),
            "daily_co2_reduction_kg": round(daily_co2_saved_kg, 2),
            "annual_co2_reduction_kg": round(daily_co2_saved_kg * 365, 1),
        }
    except Exception as e:
        return {"error": f"Failed to calculate energy savings: {str(e)}"}


TOOL_KIT = [
    get_weather_forecast,
    get_electricity_prices,
    query_energy_usage,
    query_solar_generation,
    get_recent_energy_summary,
    search_energy_tips,
    calculate_energy_savings,
]
