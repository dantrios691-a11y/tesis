import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from app.repositories.personalized_products_repo import fetch_personalized_sales


# =========================================================
# CONFIGURACIÓN
# =========================================================
HORIZON_DAYS = 25          # horizonte de recompra
MIN_PROB = 0.75            # solo productos con alta probabilidad


def get_productos_personalizados_ml(days: int = 365):
    # =====================================================
    # 1️⃣ CARGA DE DATOS
    # =====================================================
    df = fetch_personalized_sales(days=days)

    if df.empty:
        return []

    df["FECHA"] = pd.to_datetime(df["FECHA"])
    hoy = pd.Timestamp.today().normalize()

    # =====================================================
    # 2️⃣ ORDENAR Y CREAR TARGET (RECOMPRA <= 25 DÍAS)
    # =====================================================
    df = df.sort_values(["CLIENTE_ID", "PRODUCTO_ID", "FECHA"])

    df["NEXT_FECHA"] = (
        df.groupby(["CLIENTE_ID", "PRODUCTO_ID"])["FECHA"]
        .shift(-1)
    )

    df["TARGET_RECOMPRA"] = (
        (df["NEXT_FECHA"] - df["FECHA"]).dt.days <= HORIZON_DAYS
    ).fillna(False).astype(int)

    # =====================================================
    # 3️⃣ FEATURES (CLIENTE + PRODUCTO)
    # =====================================================
    features = (
        df.groupby(
            ["CLIENTE_ID", "NOMBRE_CLIENTE", "PRODUCTO_ID", "CODIGO", "PRODUCTO"]
        )
        .agg(
            FRECUENCIA=("FECHA", "count"),
            CANTIDAD_PROMEDIO=("CANTIDAD", "mean"),
            DESV_CANTIDAD=("CANTIDAD", "std"),
            ULTIMA_COMPRA=("FECHA", "max"),
            DIAS_DESDE_ULTIMA=("FECHA", lambda x: (hoy - x.max()).days),
            DIAS_PROM_ENTRE_COMPRAS=("FECHA", lambda x: x.sort_values().diff().dt.days.mean())
        )
        .fillna(0)
        .reset_index()
    )

    # =====================================================
    # 4️⃣ UNIR TARGET
    # =====================================================
    target = (
        df.groupby(["CLIENTE_ID", "PRODUCTO_ID"])["TARGET_RECOMPRA"]
        .max()
        .reset_index()
    )

    data = features.merge(
        target,
        on=["CLIENTE_ID", "PRODUCTO_ID"],
        how="left"
    )

    # =====================================================
    # 5️⃣ ENTRENAR MODELO
    # =====================================================
    X = data[
        [
            "FRECUENCIA",
            "CANTIDAD_PROMEDIO",
            "DESV_CANTIDAD",
            "DIAS_DESDE_ULTIMA",
            "DIAS_PROM_ENTRE_COMPRAS"
        ]
    ]

    y = data["TARGET_RECOMPRA"]

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            class_weight="balanced",
            max_iter=1000
        ))
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    pipeline.fit(X_train, y_train)

    # =====================================================
    # 6️⃣ PROBABILIDAD REAL
    # =====================================================
    data["PROB_DEMANDA"] = pipeline.predict_proba(X)[:, 1]

    # =====================================================
    # 7️⃣ FILTRAR SOLO PRODUCTOS RECIENTES Y PROBABLES
    # =====================================================
    data = data[
        (data["PROB_DEMANDA"] >= MIN_PROB) &
        (data["DIAS_DESDE_ULTIMA"] <= HORIZON_DAYS)
    ]

    # =====================================================
    # 8️⃣ FECHA PROBABLE DE PRÓXIMA COMPRA
    # =====================================================
    data["FECHA_PROBABLE_COMPRA"] = (
        data["ULTIMA_COMPRA"] +
        pd.to_timedelta(
            data["DIAS_PROM_ENTRE_COMPRAS"].round().clip(1, HORIZON_DAYS),
            unit="D"
        )
    )

    # =====================================================
    # 9️⃣ ARMAR RESPUESTA FINAL (API READY)
    # =====================================================
    result = []

    for cliente_id, g in data.groupby("CLIENTE_ID"):
        productos = []

        for _, r in g.iterrows():
            productos.append({
                "PRODUCTO_ID": int(r["PRODUCTO_ID"]),
                "CODIGO": r["CODIGO"],
                "PRODUCTO": r["PRODUCTO"],
                "FECHA_ULTIMA_COMPRA": r["ULTIMA_COMPRA"].date().isoformat(),
                "FECHA_PROBABLE_PROX_COMPRA": r["FECHA_PROBABLE_COMPRA"].date().isoformat(),
                "PROBABILIDAD_DEMANDA": f"{int(round(r['PROB_DEMANDA'] * 100))}%",
                "CANTIDAD_SUGERIDA": int(round(r["CANTIDAD_PROMEDIO"]))
            })

        result.append({
            "CLIENTE_ID": int(cliente_id),
            "NOMBRE_CLIENTE": g["NOMBRE_CLIENTE"].iloc[0],
            "PRODUCTOS_PERSONALIZADOS_A_PREPARAR": productos
        })

    return result
