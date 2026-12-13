import sys
from datetime import datetime, timezone
from pathlib import Path

# Tambahkan folder 'backend' ke sys.path agar 'from app...' terbaca oleh Vercel
BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from app.routes.forecast import router as forecast_router

app = FastAPI(
    title="MULTI POWER PLANT SIMULATOR",
    description=(
        "Web-based engineering simulator for "
        "PLTA, PLTD, and PLTS power generation systems with JST forecasting."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "*",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://127.0.0.1:8000",
        "http://localhost:8000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(forecast_router)

PLANT_DATA = [
    {
        "id": "PLTA",
        "name": "Pembangkit Listrik Tenaga Air",
        "description": "Hydroelectric Power Plant",
        "status": "available",
        "simulation_engine": "Python JST",
    },
    {
        "id": "PLTD",
        "name": "Pembangkit Listrik Tenaga Diesel",
        "description": "Diesel Power Plant",
        "status": "available",
        "simulation_engine": "Python JST",
    },
    {
        "id": "PLTS",
        "name": "Pembangkit Listrik Tenaga Surya",
        "description": "Solar Power Plant",
        "status": "available",
        "simulation_engine": "Python JST",
    },
]

FRONTEND_DIR = Path(__file__).resolve().parents[2] / "frontend"


@app.get("/")
def root():
    frontend_file = FRONTEND_DIR / "index.html"
    if frontend_file.exists():
        return FileResponse(frontend_file)
    return {
        "project": "MULTI POWER PLANT SIMULATOR",
        "version": "1.0.0",
        "message": "MPS Backend is running",
        "documentation": "/docs",
    }


@app.get("/api/health")
def health_check():
    return {
        "status": "healthy",
        "project": "MPS",
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@app.get("/api/plants")
def get_plants():
    return {
        "total": len(PLANT_DATA),
        "plants": PLANT_DATA,
    }


@app.get("/api/plants/{plant_id}")
def get_plant(plant_id: str):
    for plant in PLANT_DATA:
        if plant["id"] == plant_id.upper():
            return plant

    raise HTTPException(
        status_code=404,
        detail=f"Plant '{plant_id}' not found",
    )


@app.get("/{filename}.jpg")
def get_frontend_images(filename: str):
    img_path = FRONTEND_DIR / f"{filename}.jpg"
    if img_path.exists():
        return FileResponse(img_path)
    raise HTTPException(status_code=404, detail="Image not found")
