import pandas as pd
import numpy as np
from prophet import Prophet
from datetime import timedelta
from scipy.stats import poisson

from app.repositories.stock_repo import fetch_stock_movements


# =========================================================
# HELPERS BÁSICOS
# =========================================================

def _to_datetime(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["FECHA"] = pd.to_datetime(df["FECHA"], errors="coerce")
    df = df.dropna(subset=["FECHA", "COD_PRODUCTO"])
    return df


def _daily_demand(df: pd.DataFrame) -> pd.DataFrame:
    df = _to_datetime(df)

    df["SALIDAS"] = pd.to_numeric(df["SALIDAS"], errors="coerce").fillna(0).clip(lower=0)

    daily = (
        df.groupby(["COD_PRODUCTO", "FECHA"], as_index=False)["SALIDAS"]
        .sum()
        .rename(columns={"SALIDAS": "DEMANDA"})
    )
    return daily


def _stock_actual_por_producto(df: pd.DataFrame) -> pd.Series:
    df = _to_datetime(df)
    df["INV_FINAL"] = pd.to_numeric(df["INV_FINAL"], errors="coerce").fillna(0).clip(lower=0)

    last = (
        df.sort_values(["COD_PRODUCTO", "FECHA"])
          .groupby("COD_PRODUCTO")["INV_FINAL"]
          .last()
    )
    return last


# =========================================================
# PROMEDIO 30 DÍAS
# =========================================================

def _promedio_30d_from_series(d: pd.DataFrame) -> float:
    if d.empty:
        return 0.0

    d = d.sort_values("FECHA")
    full = d.set_index("FECHA").asfreq("D", fill_value=0)

    roll30 = full["DEMANDA"].rolling(30).sum().dropna()

    if roll30.empty:
        return float(full["DEMANDA"].sum())

    # Promedio de últimos 6 meses
    return float(roll30.tail(6).mean())


# =========================================================
# PROPHET 30 DÍAS
# =========================================================

def _prophet_30d_forecast(
    d: pd.DataFrame,
    cutoff: pd.Timestamp | None = None
) -> float:

    if d.empty:
        return 0.0

    d = d.sort_values("FECHA")
    full = d.set_index("FECHA").asfreq("D", fill_value=0).reset_index()
    full.columns = ["ds", "y"]

    if cutoff is not None:
        full = full[full["ds"] <= cutoff]

    # mínimo 3 meses
    if full.shape[0] < 90:
        return 0.0

    m = Prophet(
        daily_seasonality=True,
        weekly_seasonality=True,
        yearly_seasonality=False
    )

    m.fit(full)

    future = m.make_future_dataframe(periods=30, freq="D")
    fcst = m.predict(future)

    last_ds = full["ds"].max()
    future_30 = fcst[fcst["ds"] > last_ds].head(30)

    return float(future_30["yhat"].clip(lower=0).sum())


# =========================================================
# FUNCIÓN PRINCIPAL — PEDIDO 30 DÍAS HÍBRIDO
# =========================================================

def pedido_recomendado_30_dias_hibrido(df_kardex: pd.DataFrame) -> pd.DataFrame:

    if df_kardex is None or df_kardex.empty:
        return pd.DataFrame(columns=[
            "COD_PRODUCTO",
            "MODELO_ELEGIDO",
            "CONSUMO_PROMEDIO_30_DIAS",
            "STOCK_ACTUAL",
            "PEDIDO_RECOMENDADO_30_DIAS"
        ])

    daily = _daily_demand(df_kardex)
    stock_actual = _stock_actual_por_producto(df_kardex)

    max_fecha = daily["FECHA"].max()
    cutoff = max_fecha - pd.Timedelta(days=30)

    resultados = []

    for cod, d in daily.groupby("COD_PRODUCTO"):

        d = d[["FECHA", "DEMANDA"]].copy()

        # REAL últimos 30 días
        real_30 = float(
            d[(d["FECHA"] > cutoff) & (d["FECHA"] <= max_fecha)]["DEMANDA"].sum()
        )

        # Entrenamiento histórico
        d_train = d[d["FECHA"] <= cutoff].copy()

        # Promedio
        pred_prom = _promedio_30d_from_series(d_train)

        # Prophet
        try:
            pred_prophet = _prophet_30d_forecast(d, cutoff=cutoff)
        except Exception:
            pred_prophet = 0.0

        err_prom = abs(real_30 - pred_prom)
        err_prop = abs(real_30 - pred_prophet) if pred_prophet > 0 else np.inf

        modelo = "PROMEDIO" if err_prom <= err_prop else "PROPHET"

        # Predicción final
        if modelo == "PROPHET":
            consumo_final = _prophet_30d_forecast(d)
            if consumo_final <= 0:
                consumo_final = _promedio_30d_from_series(d)
                modelo = "PROMEDIO"
        else:
            consumo_final = _promedio_30d_from_series(d)

        stock = float(stock_actual.get(cod, 0))
        pedido = max(0.0, consumo_final - stock)

        resultados.append({
            "COD_PRODUCTO": cod,

            "CONSUMO_PROMEDIO_30_DIAS": int(round(consumo_final)),
            "STOCK_ACTUAL": int(round(stock)),
            "PEDIDO_RECOMENDADO_30_DIAS": int(round(pedido)),
        })

    out = (
        pd.DataFrame(resultados)
          .sort_values("CONSUMO_PROMEDIO_30_DIAS", ascending=False)
          .reset_index(drop=True)
    )

    return out


# =========================================================
# RIESGO DE QUIEBRE (NO SE TOCA)
# =========================================================

def riesgo_quiebre_stock():

    df = fetch_stock_movements()

    if df.empty:
        return {"productos": []}

    fecha_max = df["FECHA"].max()
    fecha_min = fecha_max - pd.Timedelta(days=180)
    df = df[df["FECHA"] >= fecha_min]

    result = []
    hoy = pd.Timestamp.today().normalize()

    for producto_id, grp in df.groupby("PRODUCTO_ID"):

        stock_actual = grp["STOCK_ACTUAL"].iloc[-1]
        stock_min = grp["STOCK_MINIMO"].iloc[0]
        codigo = grp["CODIGO"].iloc[0]
        nombre = grp["PRODUCTO"].iloc[0]

        dias = max((grp["FECHA"].max() - grp["FECHA"].min()).days, 1)
        consumo_diario = grp["CANTIDAD"].sum() / dias

        dias_cobertura = int(stock_actual / consumo_diario) if consumo_diario > 0 else 999

        consumo_simulado = poisson.rvs(mu=consumo_diario, size=30).sum()
        prob_quiebre = min(consumo_simulado / max(stock_actual, 1), 1)

        if prob_quiebre >= 0.7:
            riesgo = "ALTO"
        elif prob_quiebre >= 0.4:
            riesgo = "MEDIO"
        else:
            riesgo = "BAJO"

        fecha_quiebre = hoy + timedelta(days=dias_cobertura)

        result.append({
            "PRODUCTO_ID": int(producto_id),
            "CODIGO": codigo,
            "PRODUCTO": nombre,
            "STOCK_ACTUAL": int(stock_actual),
            "STOCK_MINIMO": int(stock_min),
            "CONSUMO_DIARIO": round(consumo_diario, 2),
            "DIAS_COBERTURA": dias_cobertura,
            "PROB_QUIEBRE": f"{int(prob_quiebre * 100)}%",
            "RIESGO": riesgo,
            "FECHA_ESTIMADA_QUIEBRE": fecha_quiebre.strftime("%Y-%m-%d")
        })

    return {"productos": result}
