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

