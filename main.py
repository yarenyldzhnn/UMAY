from fastapi import FastAPI, Depends, HTTPException
import uvicorn

from sqlalchemy.orm import Session
import httpx
import asyncio
from datetime import datetime
import logging
import os
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import RedirectResponse

from database import engine, Base, get_db, SpaceWeatherData, SessionLocal
from ml_utils import predict_kp_index

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Space Weather Early Warning System")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows all origins, you can restrict it in production (e.g., ["http://localhost:5173"])
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serves the frontend React App
if os.path.isdir("frontend"):
    app.mount("/frontend", StaticFiles(directory="frontend", html=True), name="frontend")
else:
    logger.warning("Frontend directory not found. Static files won't be served.")


async def fetch_space_weather_data(db: Session):
    """
    Fetches real-time space weather data from NOAA SWPC APIs for Kp-index, 
    solar wind speed, and Bz magnetic field. NASA DONKI data can be similarly
    added here if a CME endpoint is required.
    """
    logger.info(f"[{datetime.utcnow()}] Fetching space weather data...")
    
    solar_wind_speed = None
    bz_magnetfield = None
    kp_index = None
    
    async with httpx.AsyncClient() as client:
        # 1. Fetch NOAA Kp Index
        try:
            # Expected Format: [ ["time_tag", "Kp"], ... ]
            response = await client.get("https://services.swpc.noaa.gov/products/noaa-planetary-k-index.json", timeout=10)
            if response.status_code == 200:
                data = response.json()
                if len(data) > 1:
                    latest = data[-1]
                    kp_index = float(latest[1])
        except Exception as e:
            logger.error(f"Error fetching Kp index: {e}")
            
        # 2. Fetch NOAA Solar Wind Plasma (for speed)
        try:
            # Expected Format: [ ["time_tag", "density", "speed", "temperature"], ... ]
            response = await client.get("https://services.swpc.noaa.gov/products/solar-wind/plasma-1-day.json", timeout=10)
            if response.status_code == 200:
                data = response.json()
                if len(data) > 1:
                    for item in reversed(data[1:]):
                        if item[2] is not None:
                            solar_wind_speed = float(item[2])
                            break
        except Exception as e:
            logger.error(f"Error fetching solar wind plasma: {e}")
            
        # 3. Fetch NOAA Solar Wind Mag (for Bz)
        try:
            # Expected Format: [ ["time_tag", "bx_gsm", "by_gsm", "bz_gsm", "lon_gsm", "lat_gsm", "bt"], ... ]
            response = await client.get("https://services.swpc.noaa.gov/products/solar-wind/mag-1-day.json", timeout=10)
            if response.status_code == 200:
                data = response.json()
                if len(data) > 1:
                    for item in reversed(data[1:]):
                        if item[3] is not None:
                            bz_magnetfield = float(item[3])
                            break
        except Exception as e:
            logger.error(f"Error fetching solar wind mag: {e}")
            
    # Save the fetched data to SQLite Database
    new_data = SpaceWeatherData(
        solar_wind_speed=solar_wind_speed,
        bz_magnetfield=bz_magnetfield,
        kp_index=kp_index
    )
    db.add(new_data)
    try:
        db.commit()
        logger.info(f"[{datetime.utcnow()}] Database Updated: Kp={kp_index}, Speed={solar_wind_speed}, Bz={bz_magnetfield}")
    except Exception as e:
        logger.error(f"Database error during commit: {e}")
        db.rollback()

async def background_data_fetcher():
    """ Runs indefinitely and fetches space weather data every 10 minutes (600 seconds). """
    while True:
        db = SessionLocal()
        try:
            await fetch_space_weather_data(db)
        except Exception as e:
            logger.error(f"Background task failed: {e}")
        finally:
            db.close()
            
        # Wait 1 minute for faster hackathon demo (originally 10 mins)
        await asyncio.sleep(60)

@app.on_event("startup")
async def startup_event():
    """ 
    Start the background task when the application starts.
    Note: @app.on_event is deprecated in newer FastAPI versions in favor of
    lifespan context managers. But it's used here as explicitly requested.
    """
    logger.info("Initializing Space Weather App...")
    asyncio.create_task(background_data_fetcher())

@app.get("/")
def read_root():
    """Ana sayfayı doğrudan arayüze yönlendirir (tarayıcıda / açıldığında UI görünsün)."""
    return RedirectResponse(url="/frontend/")

@app.get("/api/current-status")
def get_current_status(db: Session = Depends(get_db)):
    """ Returns the last 144 records (approx 24 hours if checking every 10 min) """
    records = db.query(SpaceWeatherData).order_by(SpaceWeatherData.timestamp.desc()).limit(144).all()
    # Reverse to return chronologically
    records.reverse()
    return records

@app.get("/api/cme-alerts")
async def get_cme_alerts():
    """ Fetches the latest Coronal Mass Ejection (CME) from NASA DONKI API """
    from datetime import timedelta
    start_date = (datetime.utcnow() - timedelta(days=30)).strftime("%Y-%m-%d")
    url = f"https://api.nasa.gov/DONKI/CME?startDate={start_date}&api_key=DEMO_KEY"
    
    async with httpx.AsyncClient() as client:
        try:
            response = await client.get(url, timeout=10)
            if response.status_code == 200:
                data = response.json()
                if data and len(data) > 0:
                    latest_cme = data[-1]
                    analysis = latest_cme.get("cmeAnalyses", [{}])[-1] if latest_cme.get("cmeAnalyses") else {}
                    return {
                        "active": True,
                        "time": latest_cme.get("startTime", "Bilinmiyor"),
                        "speed": analysis.get("speed", "Bilinmiyor"),
                        "type": analysis.get("type", "Bilinmiyor"),
                        "note": latest_cme.get("note", "")[:100] + "..."
                    }
            return {"active": False, "status": "No recent CMEs"}
        except Exception as e:
            logger.error(f"Error fetching DONKI CME: {e}")
            return {"active": False, "error": str(e)}

@app.get("/api/active-regions")
async def get_active_regions():
    """Fetches real-time Solar Region Summary (SRS) from NOAA text file."""
    url = "https://services.swpc.noaa.gov/text/srs.txt"
    async with httpx.AsyncClient() as client:
        try:
            response = await client.get(url, timeout=10)
            if response.status_code == 200:
                lines = response.text.split('\n')
                regions = []
                in_section = False
                for line in lines:
                    if line.startswith("I.  Regions"):
                        in_section = True
                        continue
                    if in_section and line.startswith("IA."):
                        break
                    
                    if in_section and line.strip() and not line.startswith("Nmbr"):
                        parts = line.split()
                        if len(parts) >= 8:
                            try:
                                ar_id = "AR" + parts[0]
                                loc = parts[1] # e.g. S17W55
                                
                                lat_sign = 1 if loc[0] == 'N' else -1
                                lat = int(loc[1:3]) * lat_sign
                                
                                lng_sign = 1 if loc[3] == 'W' else -1
                                lng = int(loc[4:6]) * lng_sign
                                
                                area = int(parts[3])
                                size = min(max(area / 15, 4), 16) # normalize size
                                
                                mag_type = parts[7]
                                color = "text-yellow-500"
                                bg = "bg-yellow-500"
                                if "Beta-Gamma" in mag_type:
                                    color = "text-orange-500"
                                    bg = "bg-orange-500"
                                if "Delta" in mag_type:
                                    color = "text-red-500"
                                    bg = "bg-red-500"
                                    
                                regions.append({
                                    "id": ar_id,
                                    "lat": lat,
                                    "lng": lng,
                                    "color": color,
                                    "bg": bg,
                                    "size": size,
                                    "mag_type": mag_type
                                })
                            except Exception as e:
                                continue # skip malformed lines
                                
                return sorted(regions, key=lambda x: x['size'], reverse=True)
        except Exception as e:
            logger.error(f"Error fetching active regions: {e}")
            return []
    return []

@app.get("/api/predict-storm")
def predict_storm(db: Session = Depends(get_db)):
    """
    Retrieves the most recent space weather data and predicts the probability 
    of a geomagnetic storm (Kp > 4.0) in 3 hours. Returns a MOCK prediction 
    if 'storm_model.pkl' doesn't exist.
    """
    # Fetch the most recent dataset
    latest_data = db.query(SpaceWeatherData).order_by(SpaceWeatherData.timestamp.desc()).first()
    
    if not latest_data:
        raise HTTPException(
            status_code=404, 
            detail="No data available yet. Please wait for the background worker to fetch initial data."
        )
    
    # Run through the ML module
    predicted_kp = predict_kp_index(
        solar_wind_speed=latest_data.solar_wind_speed,
        bz_magnetfield=latest_data.bz_magnetfield,
        current_kp=latest_data.kp_index
    )
    
    # A G1 geomagnetic storm is considered to start when Kp > 4.0
    is_geomagnetic_storm = predicted_kp > 4.0
    
    return {
        "current_conditions": {
            "timestamp": latest_data.timestamp,
            "solar_wind_speed": latest_data.solar_wind_speed,
            "bz_magnetfield": latest_data.bz_magnetfield,
            "kp_index": latest_data.kp_index
        },
        "prediction_in_3_hours": {
            "mock_prediction_active": True if os.path.exists("storm_model.pkl") is False else False,
            "predicted_kp_index": predicted_kp,
            "storm_warning": is_geomagnetic_storm
        }
    }

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8080, reload=True)
