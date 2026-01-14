import pandas as pd
from app.db.connection import get_engine


def fetch_kardex_ml(limit: int = 20) -> pd.DataFrame:
    query = f"""
    SELECT
        k.date AS FECHA,
        p.code AS COD_PRODUCTO,
        k.initial_stock AS INVENTARIO_INICIAL,
        k.entries AS ENTRADAS,
        k.sales AS SALIDAS,
        GREATEST(k.end_stock, 0) AS INV_FINAL
    FROM kardexes k
    INNER JOIN products p ON p.id = k.product_id
    ORDER BY k.date DESC
    LIMIT {limit}
    """
    engine = get_engine()
    return pd.read_sql(query, con=engine)

def fetch_stock_movements(limit=200000):
    query = f"""
        SELECT
            k.date            AS FECHA,
            k.product_id      AS PRODUCTO_ID,
            p.code            AS CODIGO,
            p.name            AS PRODUCTO,
            k.sales           AS CANTIDAD,
            k.end_stock       AS STOCK_ACTUAL,
            p.stock_min       AS STOCK_MINIMO
        FROM kardexes k
        INNER JOIN products p ON p.id = k.product_id
        ORDER BY k.date ASC
        LIMIT {limit}
    """

    engine = get_engine()
    df = pd.read_sql(query, con=engine)

    # Tipos seguros
    df["FECHA"] = pd.to_datetime(df["FECHA"], errors="coerce")
    df["CANTIDAD"] = pd.to_numeric(df["CANTIDAD"], errors="coerce")

    df = df.dropna(subset=["PRODUCTO_ID", "FECHA", "CANTIDAD"])

    return df