"""LSTM forecaster with sklearn MLPRegressor fallback."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import MinMaxScaler

logger = logging.getLogger(__name__)

WINDOW = 24
HIDDEN = 48
EPOCHS_LSTM = 120
LR = 0.01
MLP_HIDDEN = (64, 32)


def _build_xy(series_scaled: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
    x_list, y_list = [], []
    for t in range(window, len(series_scaled)):
        x_list.append(series_scaled[t - window : t])
        y_list.append(series_scaled[t])
    if not x_list:
        return np.empty((0, window)), np.empty((0,))
    return np.stack(x_list, axis=0), np.asarray(y_list, dtype=float)


def _window_size(n_train: int) -> int:
    return min(WINDOW, max(4, n_train // 3))


@dataclass
class _TorchPack:
    model: Any


def _train_lstm(x_tr: np.ndarray, y_tr: np.ndarray, *, seed: int) -> _TorchPack:
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)
    np.random.seed(seed)

    class LSTMNet(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lstm = nn.LSTM(1, HIDDEN, batch_first=True)
            self.fc = nn.Linear(HIDDEN, 1)

        def forward(self, x: Any) -> Any:
            o, _ = self.lstm(x)
            return self.fc(o[:, -1, :])

    model = LSTMNet()
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.MSELoss()
    x_t = torch.from_numpy(x_tr[:, :, np.newaxis].astype(np.float32))
    y_t = torch.from_numpy(y_tr[:, np.newaxis].astype(np.float32))
    model.train()
    for _ in range(EPOCHS_LSTM):
        opt.zero_grad()
        pred = model(x_t)
        loss = loss_fn(pred, y_t)
        loss.backward()
        opt.step()
    model.eval()
    return _TorchPack(model=model)


def _train_mlp(x_tr: np.ndarray, y_tr: np.ndarray, *, seed: int) -> MLPRegressor:
    mlp = MLPRegressor(
        hidden_layer_sizes=MLP_HIDDEN,
        max_iter=500,
        random_state=seed,
        early_stopping=True,
    )
    mlp.fit(x_tr, y_tr)
    return mlp


def _naive_forecast(
    y: pd.Series,
    train: pd.Series,
    test: pd.Series,
    last: float,
) -> tuple[pd.DataFrame, np.ndarray]:
    rows: list[dict[str, Any]] = []
    for t in train.index:
        rows.append(
            {
                "ts": t,
                "y_actual": float(y.loc[t]),
                "y_predicted": last,
                "split": "train",
            }
        )
    pred = np.full(len(test), last)
    for k, t in enumerate(test.index):
        rows.append(
            {
                "ts": t,
                "y_actual": float(y.loc[t]),
                "y_predicted": float(pred[k]),
                "split": "test",
            }
        )
    return pd.DataFrame(rows), pred


def forecast_train_test(
    y: pd.Series,
    train: pd.Series,
    test: pd.Series,
    *,
    seed: int = 42,
) -> tuple[pd.DataFrame, np.ndarray, str]:
    """Min–max scaled iterative test forecast; one-step fitted values using past lags."""
    scaler = MinMaxScaler()
    train_v = train.values.astype(float).reshape(-1, 1)
    scaler.fit(train_v)
    train_scaled = scaler.transform(train_v).ravel()
    y_scaled = scaler.transform(y.values.astype(float).reshape(-1, 1)).ravel()

    n_train = len(train_scaled)
    window = _window_size(n_train)
    x_tr, y_tr = _build_xy(train_scaled, window)
    test_len = len(test)

    if len(y_tr) < 2:
        last = float(train.iloc[-1])
        df, arr = _naive_forecast(y, train, test, last)
        return df, arr, "mlp"

    predict_one_step: Callable[[np.ndarray], np.ndarray]
    backend: str

    torch_ok = False
    pack: _TorchPack | None = None
    try:
        if len(y_tr) >= 4:
            pack = _train_lstm(x_tr, y_tr, seed=seed)
            torch_ok = True
    except ImportError:
        logger.info("PyTorch not installed; using MLPRegressor for sequence forecast.")
    except Exception as e:  # noqa: BLE001
        logger.warning("LSTM training failed (%s); using MLPRegressor.", e)

    if torch_ok and pack is not None:
        import torch as T

        def predict_one_step(xb: np.ndarray) -> np.ndarray:
            xt = T.from_numpy(xb[:, :, np.newaxis].astype(np.float32))
            with T.no_grad():
                return pack.model(xt).numpy().ravel()

        backend = "lstm"
    else:
        mlp = _train_mlp(x_tr, y_tr, seed=seed)

        def predict_one_step(xb: np.ndarray) -> np.ndarray:
            return mlp.predict(xb)

        backend = "mlp"

    n = len(y_scaled)
    fitted_scaled = np.full(n, np.nan)
    for t in range(window, n):
        win = y_scaled[t - window : t].reshape(1, -1)
        fitted_scaled[t] = predict_one_step(win)[0]

    buf = list(y_scaled[n_train - window : n_train])
    test_pred_scaled = np.zeros(test_len)
    for k in range(test_len):
        xin = np.asarray(buf[-window:], dtype=float).reshape(1, -1)
        p = predict_one_step(xin)[0]
        test_pred_scaled[k] = p
        buf.append(p)

    test_pred = scaler.inverse_transform(test_pred_scaled.reshape(-1, 1)).ravel()

    rows: list[dict[str, Any]] = []
    for t in train.index:
        i = y.index.get_loc(t)
        ya = float(y.loc[t])
        if np.isfinite(fitted_scaled[i]):
            yp = float(scaler.inverse_transform(np.array([[fitted_scaled[i]]]))[0, 0])
        else:
            yp = ya
        rows.append({"ts": t, "y_actual": ya, "y_predicted": yp, "split": "train"})
    for k, t in enumerate(test.index):
        rows.append(
            {
                "ts": t,
                "y_actual": float(y.loc[t]),
                "y_predicted": float(test_pred[k]),
                "split": "test",
            }
        )

    return pd.DataFrame(rows), test_pred, backend
