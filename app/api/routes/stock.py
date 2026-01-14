from fastapi import APIRouter
import pandas as pd

# Repositorios
from app.repositories.stock_repo import fetch_kardex_ml
from app.repositories.model_run_repo import get_model_run, upsert_model_run

# Servicios
from app.services.stock_service import (
  
    pedido_recomendado_15_dias_hibrido_15d,
    riesgo_quiebre_stock
)

router = APIRouter()

# =========================================================



# =========================================================
# 3️⃣ Pedido recomendado híbrido (ML + estadística)
# =========================================================
@router.get("/pedido-15-dias-hibrido")
def pedido_15_dias_hibrido():
    modelo = "stock_15d_hibrido"

    # 1) Data completa
    df_full = fetch_kardex_ml(limit=500000)
    df_full["FECHA"] = pd.to_datetime(df_full["FECHA"], errors="coerce")
    df_full = df_full.dropna(subset=["FECHA", "COD_PRODUCTO"])

    fecha_fin = df_full["FECHA"].max().normalize()
    fecha_inicio_total = df_full["FECHA"].min().normalize()
    anchor = fecha_inicio_total

    # 2) Estado del modelo
    state = get_model_run(modelo)

    if (state is None) or int(state.get("is_bootstrap_done", 0)) == 0:
        df_train = df_full.copy()
        inicio_entrenado = fecha_inicio_total.date()
        fin_entrenado = fecha_fin.date()
        mensaje = "Entrenamiento inicial (todo el historial)"
        notes = "BOOTSTRAP"
        is_bootstrap_done = 1
    else:
        fecha_inicio_730 = (fecha_fin - pd.Timedelta(days=360)).normalize()
        df_train = df_full[df_full["FECHA"] >= fecha_inicio_730].copy()
        inicio_entrenado = fecha_inicio_730.date()
        fin_entrenado = fecha_fin.date()
        mensaje = "Entrenamiento incremental (últimos 360 días)"
        notes = "UPDATE_730"
        is_bootstrap_done = 1

    # 3) Ejecutar modelo
    result = pedido_recomendado_15_dias_hibrido_15d(
        df_full=df_full,
        df_train=df_train,
        anchor=anchor,
        safety_factor=1.20
    )

    # 4) Guardar estado
    upsert_model_run(
        modelo=modelo,
        is_bootstrap_done=is_bootstrap_done,
        last_train_start=inicio_entrenado,
        last_train_end=fin_entrenado,
        status="SUCCESS",
        notes=notes
    )

    return {
        "mensaje": mensaje,
        "rango_entrenado": {
            "inicio": str(inicio_entrenado),
            "fin": str(fin_entrenado)
        },
        "data": result.to_dict(orient="records")
    }


# =========================================================
# 4️⃣ Riesgo de quiebre de stock (Poisson / simulación)
# =========================================================
@router.get("/riesgo-quiebre")
def quiebre_stock():
    return riesgo_quiebre_stock()
