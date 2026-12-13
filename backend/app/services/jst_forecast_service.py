from typing import List
import numpy as np

from app.schemas.forecast import (
    ForecastPoint,
    ForecastRequest,
    ForecastResponse,
    PresetScenario,
)


class SimpleJSTForecaster:
    """Model Jaringan Syaraf Tiruan (MLP 1 hidden layer, aktivasi Tanh + Backpropagation) berbasis NumPy."""

    def __init__(self, input_dim: int = 4, hidden_dim: int = 8, seed: int = 42):
        rng = np.random.default_rng(seed)
        self.w1 = rng.normal(0.0, 0.35, size=(input_dim, hidden_dim))
        self.b1 = np.zeros((1, hidden_dim), dtype=float)
        self.w2 = rng.normal(0.0, 0.35, size=(hidden_dim, 1))
        self.b2 = np.zeros((1, 1), dtype=float)
        self._train_model(lr=0.03, epochs=450)

    @staticmethod
    def _tanh(x: np.ndarray) -> np.ndarray:
        return np.tanh(x)

    @staticmethod
    def _dtanh(a: np.ndarray) -> np.ndarray:
        return 1.0 - np.square(a)

    def _forward(self, x: np.ndarray):
        z1 = x @ self.w1 + self.b1
        a1 = self._tanh(z1)
        y_hat = a1 @ self.w2 + self.b2
        return y_hat, a1

    def _train_model(self, lr: float = 0.03, epochs: int = 450) -> None:
        rng = np.random.default_rng(101)
        x_train = rng.uniform(0.0, 1.0, size=(200, self.w1.shape[0]))
        y_train = (
            0.97
            + 0.05 * x_train[:, 0:1]
            - 0.03 * np.square(x_train[:, 1:2] - 0.5)
            + 0.04 * x_train[:, 2:3]
            + 0.02 * x_train[:, 3:4]
        )
        n = max(len(x_train), 1)
        for _ in range(epochs):
            y_hat, a1 = self._forward(x_train)
            err = y_hat - y_train

            grad_w2 = (a1.T @ err) / n
            grad_b2 = np.mean(err, axis=0, keepdims=True)
            da1 = err @ self.w2.T
            dz1 = da1 * self._dtanh(a1)
            grad_w1 = (x_train.T @ dz1) / n
            grad_b1 = np.mean(dz1, axis=0, keepdims=True)

            self.w2 -= lr * grad_w2
            self.b2 -= lr * grad_b2
            self.w1 -= lr * grad_w1
            self.b1 -= lr * grad_b1

    def predict_ratio(self, x_norm: np.ndarray) -> np.ndarray:
        y_hat, _ = self._forward(x_norm)
        return np.clip(y_hat, 0.88, 1.12)


_FORECASTER = SimpleJSTForecaster()


def get_presets() -> List[PresetScenario]:
    return [
        PresetScenario(
            id="cerah_optimal",
            name="Cuaca Cerah & Beban Normal",
            mode="integrated",
            irradiance=880.0,
            temperature=31.0,
            water_flow=55.0,
            fuel_rate=110.0,
            load_demand=620.0,
            steps=12,
        ),
        PresetScenario(
            id="awan_fluktuatif",
            name="PLTS Berawan / Fluktuatif",
            mode="plts",
            irradiance=460.0,
            temperature=28.0,
            water_flow=50.0,
            fuel_rate=140.0,
            load_demand=600.0,
            steps=12,
        ),
        PresetScenario(
            id="beban_puncak",
            name="Beban Puncak & Penopang PLTA-PLTD",
            mode="conventional",
            irradiance=600.0,
            temperature=33.0,
            water_flow=75.0,
            fuel_rate=210.0,
            load_demand=850.0,
            steps=12,
        ),
    ]


def run_forecast_simulation(req: ForecastRequest) -> ForecastResponse:
    phase = np.linspace(0.0, np.pi, req.steps)

    irr_series = np.clip(req.irradiance * (0.65 + 0.35 * np.sin(phase)), 0.0, 1200.0)
    temp_series = np.clip(req.temperature + 3.0 * np.sin(phase - 0.4), 15.0, 55.0)
    flow_series = np.clip(req.water_flow * (0.85 + 0.15 * np.cos(phase * 0.5)), 0.0, 500.0)
    fuel_series = np.clip(req.fuel_rate * (0.80 + 0.20 * np.sin(phase * 0.7 + 0.3)), 0.0, 1000.0)
    load_series = np.clip(req.load_demand * (0.82 + 0.22 * np.sin(phase - 0.2)), 50.0, 5000.0)

    temp_derating = np.maximum(0.75, 1.0 - 0.004 * np.maximum(0.0, temp_series - 25.0))
    plts_base = 0.38 * irr_series * temp_derating
    plta_base = 5.2 * flow_series
    pltd_base = 1.65 * fuel_series

    if req.mode == "plts":
        actual_series = plts_base
    elif req.mode == "conventional":
        actual_series = plta_base + pltd_base
    else:
        actual_series = plts_base + plta_base + pltd_base

    x_feat = np.column_stack([
        irr_series / 1000.0,
        temp_series / 50.0,
        np.clip((flow_series + fuel_series) / 400.0, 0.0, 1.5),
        np.clip(load_series / 1000.0, 0.0, 1.5),
    ])
    ratio = _FORECASTER.predict_ratio(x_feat).flatten()
    predicted_series = np.maximum(0.0, actual_series * ratio)

    points: List[ForecastPoint] = []
    for i in range(req.steps):
        act_val = round(float(actual_series[i]), 2)
        pred_val = round(float(predicted_series[i]), 2)
        err_val = round(abs(act_val - pred_val), 2)
        points.append(
            ForecastPoint(
                step=i + 1,
                label=f"T-{i + 1:02d}",
                actual_kw=act_val,
                predicted_kw=pred_val,
                error_kw=err_val,
                plts_kw=round(float(plts_base[i]), 2),
                plta_kw=round(float(plta_base[i]), 2),
                pltd_kw=round(float(pltd_base[i]), 2),
                load_kw=round(float(load_series[i]), 2),
            )
        )

    actual_arr = np.array([p.actual_kw for p in points], dtype=float)
    pred_arr = np.array([p.predicted_kw for p in points], dtype=float)
    diff_arr = actual_arr - pred_arr

    mse = round(float(np.mean(np.square(diff_arr))), 3)
    mae = round(float(np.mean(np.abs(diff_arr))), 3)
    rmse = round(float(np.sqrt(np.mean(np.square(diff_arr)))), 3)

    valid_mask = actual_arr > 0.01
    if np.any(valid_mask):
        mape = float(np.mean(np.abs(diff_arr[valid_mask]) / actual_arr[valid_mask]))
        accuracy_pct = round(float(np.clip((1.0 - mape) * 100.0, 0.0, 100.0)), 2)
    else:
        accuracy_pct = 0.0

    avg_actual = round(float(np.mean(actual_arr)), 2)
    avg_pred = round(float(np.mean(pred_arr)), 2)
    avg_load = round(float(np.mean(load_series)), 2)

    if req.mode == "integrated":
        balance_status = "Surplus Daya" if avg_pred >= avg_load else "Defisit Daya (Perlu Tambahan Unit)"
    elif req.mode == "plts":
        balance_status = f"Peramalan PLTS Aktif ({avg_pred} kW)"
    else:
        balance_status = f"Peramalan PLTA & PLTD Aktif ({avg_pred} kW)"

    return ForecastResponse(
        mode=req.mode,
        preset_name=req.preset_name or "Custom Scenario",
        model_name="JST MLP (4-8-1, Tanh + Backpropagation)",
        mse=mse,
        mae=mae,
        rmse=rmse,
        accuracy_pct=accuracy_pct,
        avg_actual_kw=avg_actual,
        avg_predicted_kw=avg_pred,
        avg_load_kw=avg_load,
        balance_status=balance_status,
        points=points,
    )