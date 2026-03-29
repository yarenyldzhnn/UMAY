from sqlalchemy import create_engine, Column, Integer, Float, DateTime
from sqlalchemy.orm import declarative_base, sessionmaker
import datetime

SQLALCHEMY_DATABASE_URL = "sqlite:///./space_weather.db"

# connect_args={"check_same_thread": False} is needed for SQLite in FastAPI
engine = create_engine(
    SQLALCHEMY_DATABASE_URL, connect_args={"check_same_thread": False}
)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

Base = declarative_base()

class SpaceWeatherData(Base):
    __tablename__ = "space_weather_data"

    id = Column(Integer, primary_key=True, index=True)
    timestamp = Column(DateTime, default=datetime.datetime.utcnow)
    solar_wind_speed = Column(Float, nullable=True) 
    bz_magnetfield = Column(Float, nullable=True)
    kp_index = Column(Float, nullable=True)

# Create tables if they don't exist
Base.metadata.create_all(bind=engine)

def get_db():
    """
    Dependency to get the database session for FastAPI endpoints.
    """
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
