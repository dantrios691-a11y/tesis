import pandas as pd
import numpy as np
from prophet import Prophet
from datetime import timedelta
from app.repositories.stock_repo import fetch_stock_movements
from scipy.stats import poisson


def pedido_recomendado_15_dias(df: pd.DataFrame) -> pd.DataFrame:
    # 1) Asegurar fecha válida
    df["FECHA"] = pd.to_datetime(df["FECHA"], errors="coerce")
    df = df.dropna(subset=["FECHA"])

    # 2) Normalizar salidas
    df["SALIDAS"] = df["SALIDAS"].fillna(0)

    # 3) Consumo quincenal: sumar por quincena y promediar
    df["QUINCENA"] = df["FECHA"].dt.to_period("2W").astype(str)

    consumo_quincenal = (
        df.groupby(["COD_PRODUCTO", "QUINCENA"])["SALIDAS"]
          .sum()
          .reset_index()
    )

    promedio = (
        consumo_quincenal.groupby("COD_PRODUCTO")["SALIDAS"]
        .mean()
        .reset_index()
        .rename(columns={"SALIDAS": "CONSUMO_QUINCENAL_PROM"})
    )

    # 4) Stock actual: último INV_FINAL por producto
    stock_actual = (
        df.sort_values("FECHA")
          .groupby("COD_PRODUCTO")
          .tail(1)[["COD_PRODUCTO", "INV_FINAL"]]
          .rename(columns={"INV_FINAL": "STOCK_ACTUAL"})
    )

    # 5) Crear out (aquí recién existe)
    out = promedio.merge(stock_actual, on="COD_PRODUCTO", how="left")

    # 6) Regla: no tomar negativos
    out["STOCK_ACTUAL"] = out["STOCK_ACTUAL"].fillna(0)
    out["STOCK_ACTUAL"] = out["STOCK_ACTUAL"].clip(lower=0)

    # 7) Pedido recomendado
    out["PEDIDO_RECOMENDADO_15_DIAS"] = (out["CONSUMO_QUINCENAL_PROM"] - out["STOCK_ACTUAL"]).clip(lower=0)

    # 8) Redondeo
    out["CONSUMO_QUINCENAL_PROM"] = out["CONSUMO_QUINCENAL_PROM"].round(0).astype(int)
    out["PEDIDO_RECOMENDADO_15_DIAS"] = out["PEDIDO_RECOMENDADO_15_DIAS"].round(0).astype(int)

    return out.sort_values("PEDIDO_RECOMENDADO_15_DIAS", ascending=False)








# -----------------------------
# Helpers
# -----------------------------
def _to_datetime(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["FECHA"] = pd.to_datetime(df["FECHA"], errors="coerce")
    df = df.dropna(subset=["FECHA", "COD_PRODUCTO"])
    return df


def _daily_demand(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convierte kardex a consumo diario por producto.
    Se usa SALIDAS como demanda (no puede ser negativa).
    """
    df = _to_datetime(df)

    # Asegurar columnas numéricas
    for c in ["SALIDAS", "INV_FINAL"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    df["SALIDAS"] = df["SALIDAS"].fillna(0)
    df["SALIDAS"] = df["SALIDAS"].clip(lower=0)  # regla: no negativos

    daily = (
        df.groupby(["COD_PRODUCTO", "FECHA"], as_index=False)["SALIDAS"]
        .sum()
        .rename(columns={"SALIDAS": "DEMANDA"})
    )
    return daily


def _stock_actual_por_producto(df: pd.DataFrame) -> pd.Series:
    df = _to_datetime(df)
    df["INV_FINAL"] = pd.to_numeric(df["INV_FINAL"], errors="coerce")
    df = df.sort_values(["COD_PRODUCTO", "FECHA"])
    last = df.groupby("COD_PRODUCTO")["INV_FINAL"].last().fillna(0)
    last = last.clip(lower=0)  # regla: stock no negativo
    return last


def _promedio_15d_from_series(d: pd.DataFrame) -> float:
    """
    d: dataframe con columnas FECHA, DEMANDA (solo 1 producto)
    Calcula promedio de sumas en ventanas de 15 días (histórico).
    """
    if d.empty:
        return 0.0

    d = d.sort_values("FECHA")
    # Serie diaria completa (rellenar días faltantes con 0)
    full = d.set_index("FECHA").asfreq("D", fill_value=0)
    roll15 = full["DEMANDA"].rolling(15).sum().dropna()

    if roll15.empty:
        return float(full["DEMANDA"].sum())

    # Promedio de las últimas 8 ventanas (ajustable)
    return float(roll15.tail(8).mean())


def _prophet_15d_forecast(d: pd.DataFrame, cutoff: pd.Timestamp | None = None) -> float:
    """
    d: dataframe con columnas FECHA, DEMANDA (solo 1 producto)
    cutoff: si se envía, entrena hasta cutoff (inclusive) y pronostica 15 días después.
    Devuelve suma yhat de 15 días.
    """
    if d.empty:
        return 0.0

    d = d.sort_values("FECHA")
    full = d.set_index("FECHA").asfreq("D", fill_value=0).reset_index()
    full.columns = ["ds", "y"]

    if cutoff is not None:
        full = full[full["ds"] <= cutoff]

    # Si hay muy pocos días, Prophet no es buena idea
    if full.shape[0] < 45:
        return 0.0

    m = Prophet(
        daily_seasonality=True,
        weekly_seasonality=True,
        yearly_seasonality=False
    )
    m.fit(full)

    future = m.make_future_dataframe(periods=15, freq="D")
    fcst = m.predict(future)

    # Tomar SOLO los 15 días futuros
    last_ds = full["ds"].max()
    future_15 = fcst[fcst["ds"] > last_ds].head(15)

    yhat_sum = future_15["yhat"].clip(lower=0).sum()
    return float(yhat_sum)


# -----------------------------
# FUNCIÓN PRINCIPAL (HÍBRIDO)
# -----------------------------
def pedido_recomendado_15_dias_hibrido(df_kardex: pd.DataFrame) -> pd.DataFrame:
    """
    Opción 1:
    - Backtest: entreno hasta (max_fecha - 15 días) y comparo predicción vs REAL últimos 15 días
    - Elijo el modelo con menor error absoluto
    - Luego genero pronóstico final 15 días con el modelo elegido (usando TODO el historial)
    """
    if df_kardex is None or df_kardex.empty:
        return pd.DataFrame(columns=[
            "COD_PRODUCTO", "MODELO_ELEGIDO",
            "REAL_ULT_15D", "PRED_PROM_15D", "PRED_PROPHET_15D",
            "CONSUMO_FINAL_15_DIAS", "STOCK_ACTUAL", "PEDIDO_RECOMENDADO_15_DIAS"
        ])

    daily = _daily_demand(df_kardex)
    stock_actual = _stock_actual_por_producto(df_kardex)

    max_fecha = daily["FECHA"].max()
    cutoff = max_fecha - pd.Timedelta(days=15)

    resultados = []

    for cod, d in daily.groupby("COD_PRODUCTO"):
        d = d[["FECHA", "DEMANDA"]].copy()

        # REAL últimos 15 días
        real_15 = float(
            d[(d["FECHA"] > cutoff) & (d["FECHA"] <= max_fecha)]["DEMANDA"].sum()
        )

        # Promedio (solo usando historial <= cutoff)
        d_train = d[d["FECHA"] <= cutoff].copy()
        pred_prom = _promedio_15d_from_series(d_train)

        # Prophet (solo usando historial <= cutoff)
        try:
            pred_prophet = _prophet_15d_forecast(d, cutoff=cutoff)
        except Exception:
            pred_prophet = 0.0  # fallback

        err_prom = abs(real_15 - pred_prom)
        err_prop = abs(real_15 - pred_prophet) if pred_prophet > 0 else np.inf

        modelo = "PROMEDIO" if err_prom <= err_prop else "PROPHET"

        # Pronóstico final 15 días (usando TODO el historial)
        if modelo == "PROPHET":
            try:
                consumo_final = _prophet_15d_forecast(d, cutoff=None)
                if consumo_final <= 0:
                    consumo_final = _promedio_15d_from_series(d)
                    modelo = "PROMEDIO"
            except Exception:
                consumo_final = _promedio_15d_from_series(d)
                modelo = "PROMEDIO"
        else:
            consumo_final = _promedio_15d_from_series(d)

        stock = float(stock_actual.get(cod, 0))
        pedido = max(0.0, consumo_final - stock)

        resultados.append({
            "COD_PRODUCTO": cod,
            "MODELO_ELEGIDO": modelo,
            "REAL_ULT_15D": round(real_15),
            "PRED_PROM_15D": round(pred_prom),
            "PRED_PROPHET_15D": (None if np.isinf(err_prop) else round(pred_prophet)),
            "CONSUMO_FINAL_15_DIAS": round(consumo_final),
            "STOCK_ACTUAL": round(stock),
            "PEDIDO_RECOMENDADO_15_DIAS": round(pedido),
        })

    out = pd.DataFrame(resultados)

    # Ordenar por pedido recomendado desc
    out = out.sort_values("PEDIDO_RECOMENDADO_15_DIAS", ascending=False).reset_index(drop=True)
    return out
import pandas as pd
import numpy as np
from prophet import Prophet


def _build_15d_series(df: pd.DataFrame, anchor: pd.Timestamp) -> pd.DataFrame:
    """
    Convierte registros diarios a serie por bloques de 15 días anclados al inicio real (anchor).
    Retorna columnas: COD_PRODUCTO, ds (inicio bloque), y (consumo bloque 15d)
    """
    d = df.copy()
    d["FECHA"] = pd.to_datetime(d["FECHA"], errors="coerce")
    d = d.dropna(subset=["FECHA", "COD_PRODUCTO"])

    d["SALIDAS"] = pd.to_numeric(d["SALIDAS"], errors="coerce").fillna(0).clip(lower=0)

    # Bloques de 15 días anclados al inicio real
    days_from_anchor = (d["FECHA"].dt.normalize() - anchor).dt.days
    d["ds"] = anchor + (days_from_anchor // 15) * pd.Timedelta(days=15)

    series_15d = (
        d.groupby(["COD_PRODUCTO", "ds"], as_index=False)["SALIDAS"]
         .sum()
         .rename(columns={"SALIDAS": "y"})
         .sort_values(["COD_PRODUCTO", "ds"])
    )
    return series_15d


def _promedio_15d(series_prod: pd.DataFrame, k: int = 6) -> float:
    """Promedio de últimas k quincenas (15D)."""
    if series_prod.empty:
        return 0.0
    return float(series_prod["y"].tail(k).mean())


def _prophet_pred_1step(series_prod: pd.DataFrame) -> float | None:
    """
    Entrena Prophet sobre la serie (ds, y) y predice 1 bloque 15D hacia adelante.
    Devuelve yhat (>=0). Si no hay datos suficientes, devuelve None.
    """
    if series_prod.shape[0] < 12:  # mínimo ~12 periodos (180 días) para ser medianamente estable
        return None

    s = series_prod[["ds", "y"]].copy()
    s["ds"] = pd.to_datetime(s["ds"])
    s["y"] = pd.to_numeric(s["y"], errors="coerce").fillna(0).clip(lower=0)

    m = Prophet(daily_seasonality=False, weekly_seasonality=False, yearly_seasonality=True)
    m.fit(s)

    future = m.make_future_dataframe(periods=1, freq="15D")
    fcst = m.predict(future)
    yhat = float(fcst.iloc[-1]["yhat"])
    return float(max(0.0, yhat))


def pedido_recomendado_15_dias_hibrido_15d(
    df_full: pd.DataFrame,
    df_train: pd.DataFrame,
    anchor: pd.Timestamp,
    safety_factor: float = 1.20
) -> pd.DataFrame:
    """
    Híbrido opción 1:
    - Serie en periodos de 15 días (anclada al inicio real)
    - Backtest: predigo el último periodo real y comparo error Promedio vs Prophet
    - Elijo el mejor por producto
    - Predigo el siguiente periodo (15D) y calculo pedido con safety_factor
    """
    # Stock actual (del FULL, para que sea el stock más reciente real)
    f = df_full.copy()
    f["FECHA"] = pd.to_datetime(f["FECHA"], errors="coerce")
    f = f.dropna(subset=["FECHA", "COD_PRODUCTO"])
    f["INV_FINAL"] = pd.to_numeric(f["INV_FINAL"], errors="coerce").fillna(0).clip(lower=0)

    stock_actual = (
        f.sort_values(["COD_PRODUCTO", "FECHA"])
         .groupby("COD_PRODUCTO")["INV_FINAL"]
         .last()
         .rename("STOCK_ACTUAL")
    )

    # Serie 15D sobre df_train (que ya viene filtrado a TODO o 365 días)
    series_15d = _build_15d_series(df_train, anchor)

    resultados = []

    for cod, s in series_15d.groupby("COD_PRODUCTO"):
        s = s.sort_values("ds").reset_index(drop=True)

        if s.shape[0] < 2:
            consumo_final = _promedio_15d(s, k=1)
            stock = float(stock_actual.get(cod, 0.0))
            pedido = max(0.0, (consumo_final * safety_factor) - stock)
            resultados.append({
                "COD_PRODUCTO": cod,
                "CONSUMO_PROMEDIO_15_DIAS": int(round(consumo_final)),
                "STOCK_ACTUAL": int(round(stock)),
                "PEDIDO_RECOMENDADO_15_DIAS": int(round(pedido)),
            })
            continue

        # Backtest: último periodo como "real"
        last_ds = s["ds"].max()
        real_last = float(s.loc[s["ds"] == last_ds, "y"].iloc[0])

        train_bt = s[s["ds"] < last_ds].copy()

        pred_prom_bt = _promedio_15d(train_bt, k=6)
        pred_prophet_bt = _prophet_pred_1step(train_bt)

        err_prom = abs(real_last - pred_prom_bt)
        err_prop = abs(real_last - pred_prophet_bt) if pred_prophet_bt is not None else np.inf

        use_prophet = (pred_prophet_bt is not None) and (err_prop < err_prom)

        # Predicción final (siguiente periodo)
        if use_prophet:
            pred_next = _prophet_pred_1step(s)
            if pred_next is None:
                pred_next = _promedio_15d(s, k=6)
        else:
            pred_next = _promedio_15d(s, k=6)

        consumo_final = float(max(0.0, pred_next))
        stock = float(stock_actual.get(cod, 0.0))
        pedido = max(0.0, (consumo_final * safety_factor) - stock)

        resultados.append({
            "COD_PRODUCTO": cod,
            "CONSUMO_PROMEDIO_15_DIAS": int(round(consumo_final)),
            "STOCK_ACTUAL": int(round(stock)),
            "PEDIDO_RECOMENDADO_15_DIAS": int(round(pedido)),
        })

    out = pd.DataFrame(resultados).sort_values("PEDIDO_RECOMENDADO_15_DIAS", ascending=False).reset_index(drop=True)
    return out



def riesgo_quiebre_stock():
    df = fetch_stock_movements(limit=500000)

    if df.empty:
        return {"productos": []}

    # Solo últimos 180 días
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

        # Simulación Poisson (30 días)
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