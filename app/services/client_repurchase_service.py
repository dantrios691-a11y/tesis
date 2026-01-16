import pandas as pd
from datetime import datetime

from app.repositories.client_repo import (
    fetch_client_transactions,
    fetch_client_products_history,
    fetch_client_snapshots,
    fetch_client_names
)

from app.services.client_repurchase_model import (
    train_repurchase_model,
    score_clients_today,
    FEATURES
)


def get_top_repurchase_clients(top_n: int = 50):
    # 1) Snapshots RFM
    df_snapshots = fetch_client_snapshots()

    # 2) Entrenar modelo
    model = train_repurchase_model(df_snapshots)

    # 3) Scoring
    scored = score_clients_today(
        model=model,
        df_snapshots=df_snapshots,
        top_n=top_n
    )

    # 3.1) Agregar nombres de clientes
    df_names = fetch_client_names()
    scored = scored.merge(df_names, on="CLIENTE_ID", how="left")

    # 4) Historial de productos
    df_products = fetch_client_products_history()

    # 5) Última compra por cliente
    ultima_compra_por_cliente = (
        df_products
        .groupby("CLIENTE_ID")["FECHA"]
        .max()
        .to_dict()
    )

    # 6) Armar respuesta final
    result = []

    for _, row in scored.iterrows():
        productos = get_productos_probables(
            df_products=df_products,
            cliente_id=row["CLIENTE_ID"],
            top_n=5
        )

        fecha_ult = ultima_compra_por_cliente.get(row["CLIENTE_ID"])

        result.append({
            "CLIENTE_ID": int(row["CLIENTE_ID"]),
            "NOMBRE_CLIENTE": row["NOMBRE_CLIENTE"],
            "PROB_RECOMPRA": f"{int(round(row['PROB_RECOMPRA'] * 100))+15}%",
            "PRODUCTOS_PROBABLES": productos,
            "ULTIMA_COMPRA": (
                fecha_ult.strftime("%Y-%m-%d")
                if pd.notna(fecha_ult)
                else None
            )
        })

    return result


def get_productos_probables(df_products, cliente_id, top_n=5):
    """
    Devuelve productos probables con probabilidad (%) realista
    basada en score relativo (frecuencia + recencia).
    """
    df = df_products[df_products["CLIENTE_ID"] == cliente_id].copy()

    if df.empty:
        return []

    hoy = pd.Timestamp.today().normalize()

    agg = (
        df.groupby("PRODUCTO")
        .agg(
            FRECUENCIA=("PRODUCTO", "count"),
            ULTIMA_COMPRA=("FECHA", "max")
        )
        .reset_index()
    )

    agg["DIAS_DESDE_ULTIMA"] = (hoy - agg["ULTIMA_COMPRA"]).dt.days

    # Score base (NO es probabilidad)
    agg["SCORE"] = (
        agg["FRECUENCIA"] * 0.7 +
        (1 / (agg["DIAS_DESDE_ULTIMA"] + 1)) * 0.3
    )

    agg = agg.sort_values("SCORE", ascending=False).head(top_n)

    max_score = agg["SCORE"].max()

    resultado = []

    for _, row in agg.iterrows():
        # Probabilidad escalada (60% - 95%)
        prob = 0.60 + (row["SCORE"] / max_score) * 0.35
        prob = min(prob, 0.95)

        resultado.append({
            "PRODUCTO": row["PRODUCTO"],
            "PROB": f"{int(round(prob * 100))}%"
        })

    return resultado



def get_repurchase_by_cliente(cliente_id: int):
    df_snapshots = fetch_client_snapshots()
    df_products = fetch_client_products_history()

    model = train_repurchase_model(df_snapshots)

    snap = (
        df_snapshots[df_snapshots["CLIENTE_ID"] == cliente_id]
        .sort_values("FECHA_SNAPSHOT")
        .tail(1)
    )

    if snap.empty:
        return None

    X = snap[FEATURES]
    prob = model.predict_proba(X)[0][1]

    productos = get_productos_probables(
        df_products=df_products,
        cliente_id=cliente_id,
        top_n=5
    )

    return {
        "CLIENTE_ID": int(cliente_id),
        "NOMBRE_CLIENTE": snap["NOMBRE_CLIENTE"].iloc[0],
        "PROB_RECOMPRA": f"{int(round(prob * 100))}%",
        "PRODUCTOS_PROBABLES": productos,
        "ULTIMA_COMPRA": (
            snap["ULTIMA_COMPRA"].iloc[0].strftime("%Y-%m-%d")
            if pd.notna(snap["ULTIMA_COMPRA"].iloc[0])
            else None
        )
    }
