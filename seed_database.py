"""
Deterministic SQLite database seeding utility for GridPulse Energy Advisor.
Generates 30 days of hourly device consumption (EV, HVAC, appliances) and solar PV production.
"""
import random
from datetime import datetime, timedelta
from typing import Dict

from models.energy import DatabaseManager, EnergyUsage, SolarGeneration


def seed_energy_database(db_path: str = "data/energy_data.db", days: int = 30) -> Dict[str, int]:
    """Initialize and deterministically populate SQLite tables with hourly smart-home telemetry."""
    db_manager = DatabaseManager(db_path)
    db_manager.create_tables()

    session = db_manager.get_session()
    try:
        session.query(EnergyUsage).delete()
        session.query(SolarGeneration).delete()
        session.commit()
    finally:
        session.close()

    rng_usage = random.Random(42)
    device_types = {
        "EV": {"base_kwh": 10.0, "variation": 5.0, "peak_hours": [18, 19, 20, 21]},
        "HVAC": {"base_kwh": 2.0, "variation": 1.0, "peak_hours": [12, 13, 14, 15, 16, 17]},
        "appliance": {"base_kwh": 1.5, "variation": 0.5, "peak_hours": [19, 20, 21, 22]},
    }

    now = datetime.now()
    start_date = now - timedelta(days=days)
    usage_count = 0

    session = db_manager.get_session()
    try:
        batch = []
        for day in range(days + 1):
            current_date = start_date + timedelta(days=day)
            for hour in range(24):
                timestamp = current_date.replace(hour=hour, minute=0, second=0, microsecond=0)
                if timestamp > now:
                    continue

                for device_type, config in device_types.items():
                    variation = rng_usage.uniform(-config["variation"], config["variation"])
                    peak_multiplier = 1.5 if hour in config["peak_hours"] else 0.8
                    consumption = round(max(0.0, (config["base_kwh"] + variation) * peak_multiplier), 3)

                    price_per_kwh = 0.24 if hour in [17, 18, 19, 20, 21] else (0.14 if 6 <= hour < 17 else 0.09)
                    cost = round(consumption * price_per_kwh, 4)

                    device_names = {
                        "EV": "Tesla Model 3",
                        "HVAC": "Main AC Unit",
                        "appliance": rng_usage.choice(["Dishwasher", "Washing Machine", "Dryer"]),
                    }

                    batch.append(
                        EnergyUsage(
                            timestamp=timestamp,
                            consumption_kwh=consumption,
                            device_type=device_type,
                            device_name=device_names[device_type],
                            cost_usd=cost,
                        )
                    )
                    usage_count += 1

        session.bulk_save_objects(batch)
