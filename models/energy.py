"""
Energy data models for GridPulse Energy Advisor.
"""
import os
from datetime import datetime, timedelta
from typing import Optional
from sqlalchemy import Column, Integer, Float, DateTime, String, create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

Base = declarative_base()


class EnergyUsage(Base):
    """Model for hourly device-level energy consumption records."""
    __tablename__ = "energy_usage"

    id = Column(Integer, primary_key=True)
    timestamp = Column(DateTime, nullable=False, index=True)
    consumption_kwh = Column(Float, nullable=False)
    device_type = Column(String(50), nullable=True)  # e.g., "EV", "HVAC", "appliance"
    device_name = Column(String(100), nullable=True)  # e.g., "Tesla Model 3", "Main AC Unit"
    cost_usd = Column(Float, nullable=True)  # Tariff-adjusted cost at time of usage

    def __repr__(self):
        return f"<EnergyUsage(timestamp={self.timestamp}, consumption={self.consumption_kwh}kWh, device={self.device_name})>"


class SolarGeneration(Base):
    """Model for hourly residential solar PV generation records."""
    __tablename__ = "solar_generation"

    id = Column(Integer, primary_key=True)
    timestamp = Column(DateTime, nullable=False, index=True)
    generation_kwh = Column(Float, nullable=False)
    weather_condition = Column(String(50), nullable=True)  # e.g., "sunny", "cloudy", "rainy"
    temperature_c = Column(Float, nullable=True)
    solar_irradiance = Column(Float, nullable=True)  # W/m²

    def __repr__(self):
        return f"<SolarGeneration(timestamp={self.timestamp}, generation={self.generation_kwh}kWh, weather={self.weather_condition})>"


class DatabaseManager:
    """SQLite database manager for GridPulse energy consumption and solar generation telemetry."""

    def __init__(self, db_path: str = "data/energy_data.db"):
        self.db_path = db_path
        db_dir = os.path.dirname(self.db_path)
        if db_dir:
            os.makedirs(db_dir, exist_ok=True)
        self.engine = create_engine(f"sqlite:///{self.db_path}")
        self.SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=self.engine)

    def create_tables(self):
        """Create all tables if they do not exist."""
        Base.metadata.create_all(bind=self.engine)

    def get_session(self):
        """Open a new SQLAlchemy session."""
        return self.SessionLocal()

    def add_usage_record(
        self,
        timestamp: datetime,
        consumption_kwh: float,
        device_type: Optional[str] = None,
        device_name: Optional[str] = None,
        cost_usd: Optional[float] = None,
    ):
        """Insert a single energy usage record."""
        session = self.get_session()
        try:
            record = EnergyUsage(
                timestamp=timestamp,
                consumption_kwh=consumption_kwh,
                device_type=device_type,
                device_name=device_name,
                cost_usd=cost_usd,
            )
            session.add(record)
            session.commit()
            session.refresh(record)
            return record
        finally:
            session.close()

    def add_generation_record(
        self,
        timestamp: datetime,
        generation_kwh: float,
        weather_condition: Optional[str] = None,
        temperature_c: Optional[float] = None,
        solar_irradiance: Optional[float] = None,
    ):
        """Insert a single solar generation record."""
        session = self.get_session()
        try:
            record = SolarGeneration(
                timestamp=timestamp,
                generation_kwh=generation_kwh,
                weather_condition=weather_condition,
                temperature_c=temperature_c,
                solar_irradiance=solar_irradiance,
            )
            session.add(record)
            session.commit()
            session.refresh(record)
            return record
        finally:
            session.close()

    def get_usage_by_date_range(self, start_date: datetime, end_date: datetime):
        """Query energy usage records within an inclusive timestamp range."""
        session = self.get_session()
        try:
            return (
                session.query(EnergyUsage)
                .filter(
                    EnergyUsage.timestamp >= start_date,
                    EnergyUsage.timestamp <= end_date,
                )
                .order_by(EnergyUsage.timestamp)
                .all()
            )
        finally:
            session.close()

    def get_generation_by_date_range(self, start_date: datetime, end_date: datetime):
        """Query solar generation records within an inclusive timestamp range."""
        session = self.get_session()
        try:
            return (
                session.query(SolarGeneration)
                .filter(
                    SolarGeneration.timestamp >= start_date,
                    SolarGeneration.timestamp <= end_date,
                )
                .order_by(SolarGeneration.timestamp)
                .all()
            )
        finally:
            session.close()

    def get_recent_usage(self, hours: int = 24):
        """Query usage records anchored to the latest recorded timestamp (or wall clock if empty)."""
        session = self.get_session()
        try:
            latest = session.query(EnergyUsage.timestamp).order_by(EnergyUsage.timestamp.desc()).first()
        finally:
            session.close()
        end_time = latest[0] if latest and latest[0] else datetime.now()
        start_time = end_time - timedelta(hours=hours)
        return self.get_usage_by_date_range(start_time, end_time)

    def get_recent_generation(self, hours: int = 24):
        """Query solar generation records anchored to the latest recorded timestamp (or wall clock if empty)."""
        session = self.get_session()
        try:
            latest = session.query(SolarGeneration.timestamp).order_by(SolarGeneration.timestamp.desc()).first()
        finally:
            session.close()
        end_time = latest[0] if latest and latest[0] else datetime.now()
        start_time = end_time - timedelta(hours=hours)
        return self.get_generation_by_date_range(start_time, end_time)
