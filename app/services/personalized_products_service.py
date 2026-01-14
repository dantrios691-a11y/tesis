import pandas as pd
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules

from app.repositories.personalized_products_repo import (
    fetch_personalized_sales
)

def productos_personalizados_a_preparar(cliente_id: int, top_n: int = 5):
    df = fetch_personalized_sales()

    # -----------------------------
    # 1) Datos del cliente
    # -----------------------------
    df_cliente = df[df["CLIENTE_ID"] == cliente_id]

    if df_cliente.empty:
        return {
            "CLIENTE_ID": cliente_id,
            "NOMBRE_CLIENTE": None,
            "PRODUCTOS_PERSONALIZADOS_A_PREPARAR": []
        }

    nombre_cliente = df_cliente["NOMBRE_CLIENTE"].iloc[0]
    productos_cliente = df_cliente["PRODUCTO"].unique().tolist()

    # -----------------------------
    # 2) Transacciones empresa
    # -----------------------------
    transactions = (
        df.groupby("VENTA_ID")["PRODUCTO"]
          .apply(list)
          .tolist()
    )

    te = TransactionEncoder()
    te_ary = te.fit(transactions).transform(transactions)
    basket = pd.DataFrame(te_ary, columns=te.columns_)

    # -----------------------------
    # 3) Apriori
    # -----------------------------
    frequent_itemsets = apriori(
        basket,
        min_support=0.02,
        use_colnames=True
    )

    rules = association_rules(
        frequent_itemsets,
        metric="confidence",
        min_threshold=0.6
    ).sort_values(["confidence", "lift"], ascending=False)

    # -----------------------------
    # 4) Filtrar reglas del cliente
    # -----------------------------
    productos_finales = []

    for _, r in rules.iterrows():
        antecedentes = list(r["antecedents"])
        consecuentes = list(r["consequents"])

        if any(p in productos_cliente for p in antecedentes):
            for prod in consecuentes:
                df_prod = df[df["PRODUCTO"] == prod]

                cantidad_sugerida = int(df_prod["CANTIDAD"].mean())

                productos_finales.append({
                    "PRODUCTO": prod,
                    "PROBABILIDAD_DEMANDA": f"{int(round(r['confidence'] * 100))}%",
                    "CANTIDAD_SUGERIDA": cantidad_sugerida
                })

    productos_finales = (
        pd.DataFrame(productos_finales)
        .drop_duplicates("PRODUCTO")
        .head(top_n)
        .to_dict(orient="records")
    )

    # -----------------------------
    # 5) Respuesta final
    # -----------------------------
    return {
        "CLIENTE_ID": int(cliente_id),
        "NOMBRE_CLIENTE": nombre_cliente,
        "PRODUCTOS_PERSONALIZADOS_A_PREPARAR": productos_finales
    }
import pandas as pd
from app.repositories.personalized_products_repo import fetch_personalized_sales


def get_top_personalized_products(
    top_clientes: int = 20,
    top_productos: int = 5,
    days: int = 365
):
    df = fetch_personalized_sales(days=days)

    if df.empty:
        return []

    hoy = pd.Timestamp.today().normalize()

    # ============================
    # 1️⃣ Métricas base
    # ============================
    agg = (
        df.groupby(
            ["CLIENTE_ID", "NOMBRE_CLIENTE", "PRODUCTO_ID", "CODIGO", "PRODUCTO"]
        )
        .agg(
            FRECUENCIA=("PRODUCTO_ID", "count"),
            CANTIDAD_PROMEDIO=("CANTIDAD", "mean"),
            ULTIMA_COMPRA=("FECHA", "max")
        )
        .reset_index()
    )

    agg["DIAS_DESDE_ULTIMA"] = (hoy - agg["ULTIMA_COMPRA"]).dt.days

    # ============================
    # 2️⃣ Score de demanda
    # ============================
    agg["SCORE"] = (
        agg["FRECUENCIA"] * 0.6 +
        (1 / (agg["DIAS_DESDE_ULTIMA"] + 1)) * 0.4
    )

    # ============================
    # 3️⃣ Normalizar por cliente
    # ============================
    agg["PROB"] = (
        agg.groupby("CLIENTE_ID")["SCORE"]
        .transform(lambda x: x / x.sum())
    )

    # ============================
    # 4️⃣ Top productos por cliente
    # ============================
    agg = agg.sort_values(
        ["CLIENTE_ID", "PROB"],
        ascending=[True, False]
    )

    agg = agg.groupby("CLIENTE_ID").head(top_productos)

    # ============================
    # 5️⃣ Top clientes
    # ============================
    clientes_rank = (
        agg.groupby("CLIENTE_ID")["FRECUENCIA"]
        .sum()
        .sort_values(ascending=False)
        .head(top_clientes)
        .index
    )

    agg = agg[agg["CLIENTE_ID"].isin(clientes_rank)]

    # ============================
    # 6️⃣ Armar respuesta final
    # ============================
    result = []

    for cliente_id, data_cliente in agg.groupby("CLIENTE_ID"):
        productos = []

        for _, row in data_cliente.iterrows():
            productos.append({
                "PRODUCTO_ID": int(row["PRODUCTO_ID"]),
                "CODIGO": row["CODIGO"],
                "PRODUCTO": row["PRODUCTO"],
                "PROBABILIDAD_DEMANDA": f"{int(round(row['PROB'] * 100))}%",
                "CANTIDAD_SUGERIDA": int(round(row["CANTIDAD_PROMEDIO"]))
            })

        result.append({
            "CLIENTE_ID": int(cliente_id),
            "NOMBRE_CLIENTE": data_cliente["NOMBRE_CLIENTE"].iloc[0],
            "PRODUCTOS_PERSONALIZADOS_A_PREPARAR": productos
        })

    return result
