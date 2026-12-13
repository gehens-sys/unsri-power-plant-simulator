from typing import List, Literal, Optional
from pydantic import BaseModel, Field

ForecastMode = Literal["plts", "conventional", "integrated"]


class ForecastRequest(BaseModel):
    mode: ForecastMode = Field(
        default="integrated",
        description="Mode simulasi peramalan JST: plts | conventional | integrated",
    )
    steps: int = Field(
        default=12,
        ge=4,
        le=48,
        description="Jumlah langkah waktu simulasi (4 sampai 48)",
    )
    irradiance: float = Field(
        default=880.0,
        ge=0.0,
        le=1200.0,
        description="Iradiasi matahari (W/m2)",
    )
    temperature: float = Field(
        default=31.0,
        ge=0.0,
        le=60.0,
        description="Suhu lingkungan/panel surya (C)",
    )
    water_flow: float = Field(
        default=55.0,
        ge=0.0,
        le=500.0,
        description="Debit air PLTA (m3/s)",
    )
    fuel_rate: float = Field(
        default=110.0,
        ge=0.0,
        le=1000.0,
        description="Konsumsi bahan bakar PLTD (L/jam)",
    )
    load_demand: float = Field(
        default=620.0,
        ge=0.0,
        le=5000.0,
        description="Kebutuhan beban sistem (kW)",
    )
    preset_name: Optional[str] = Field(
        default="Cuaca Cerah & Beban Normal",
        description="Nama skenario pengujian",
    )


class ForecastPoint(BaseModel):
    step: int
    label: str
    actual_kw: float
    predicted_kw: float
    error_kw: float
    plts_kw: float
    plta_kw: float
    pltd_kw: float
    load_kw: float


class PresetScenario(BaseModel):
    id: str
    name: str
    mode: ForecastMode
    irradiance: float
    temperature: float
    water_flow: float
    fuel_rate: float
    load_demand: float
    steps: int


class ForecastResponse(BaseModel):
    mode: ForecastMode
    preset_name: str
    model_name: str
    mse: float
    mae: float
    rmse: float
    accuracy_pct: float
    avg_actual_kw: float
    avg_predicted_kw: float
    avg_load_kw: float
    balance_status: str
    points: List[ForecastPoint]