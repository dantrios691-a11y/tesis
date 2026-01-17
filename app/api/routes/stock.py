from fastapi import APIRouter
import pandas as pd

# Repositorios
from app.repositories.stock_repo import fetch_kardex_ml
from app.repositories.model_run_repo import get_model_run, upsert_model_run

# Servicios
from app.services.stock_service import (
  
   pedido_recomendado_30_dias_hibrido,
    riesgo_quiebre_stock
)

router = APIRouter()

# =========================================================



# =========================================================
# 3️⃣ Pedido recomendado híbrido (ML + estadística)
# =========================================================
@router.get("/pedido-30-dias-hibrido")
def pedido_30_dias_hibrido():
    modelo = "stock_30d_hibrido"

    # 🔹 1) Definir rango (360 días)
    fecha_fin = pd.Timestamp.today().normalize()
    fecha_inicio_total = fecha_fin - pd.Timedelta(days=360)

    # 🔹 2) Traer data filtrada (SIN limit)
    df_full = fetch_kardex_ml(
        fecha_inicio=str(fecha_inicio_total.date()),
        fecha_fin=str(fecha_fin.date())
    )

    df_full["FECHA"] = pd.to_datetime(df_full["FECHA"], errors="coerce")
    df_full = df_full.dropna(subset=["FECHA", "COD_PRODUCTO"])

    if df_full.empty:
        return {
            "mensaje": "No hay datos suficientes para calcular el pedido",
            "total_productos": 0,
            "data": []
        }

    # 🔹 3) Estado del modelo (solo informativo ahora)
    state = get_model_run(modelo)

    if (state is None) or int(state.get("is_bootstrap_done", 0)) == 0:
        mensaje = "Entrenamiento inicial (360 días)"
        notes = "BOOTSTRAP"
        is_bootstrap_done = 1
        inicio_entrenado = fecha_inicio_total.date()
    else:
        mensaje = "Entrenamiento incremental (360 días)"
        notes = "UPDATE_360"
        is_bootstrap_done = 1
        inicio_entrenado = fecha_inicio_total.date()

    fin_entrenado = fecha_fin.date()

    # 🔹 4) Ejecutar modelo (30 DÍAS)
    result = pedido_recomendado_30_dias_hibrido(df_full)

    # 🔹 5) Guardar estado del modelo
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
        "total_productos": len(result),
        "data": result.to_dict(orient="records")
    }


# =========================================================
# 4️⃣ Riesgo de quiebre de stock (Poisson / simulación)
# =========================================================
@router.get("/riesgo-quiebre")
def quiebre_stock():
    return riesgo_quiebre_stock()
