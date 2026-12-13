from typing import List
from fastapi import APIRouter

from app.schemas.forecast import (
    ForecastRequest,
    ForecastResponse,
    PresetScenario,
)
from app.services.jst_forecast_service import get_presets, run_forecast_simulation

router = APIRouter(prefix="/api/forecast", tags=["Forecasting JST"])


@router.get("/presets", response_model=List[PresetScenario])
def list_presets():
    return get_presets()


@router.post("/run", response_model=ForecastResponse)
def execute_forecast(payload: ForecastRequest):
    return run_forecast_simulation(payload)