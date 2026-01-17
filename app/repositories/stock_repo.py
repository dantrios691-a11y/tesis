import pandas as pd
from app.db.connection import get_engine


import pandas as pd
from app.db.connection import get_engine


def fetch_kardex_ml(
    fecha_inicio: str | None = None,
    fecha_fin: str | None = None
) -> pd.DataFrame:

    filtros = []
    params = []

    if fecha_inicio:
        filtros.append("k.date >= %s")
        params.append(fecha_inicio)

    if fecha_fin:
        filtros.append("k.date <= %s")
        params.append(fecha_fin)

    where_clause = ""
    if filtros:
        where_clause = "WHERE " + " AND ".join(filtros)

    query = f"""
        SELECT
            k.date            AS FECHA,
            p.code            AS COD_PRODUCTO,
            k.initial_stock   AS INVENTARIO_INICIAL,
            k.entries         AS ENTRADAS,
            k.sales           AS SALIDAS,
            GREATEST(k.end_stock, 0) AS INV_FINAL
        FROM kardexes k
        INNER JOIN products p ON p.id = k.product_id
        {where_clause}
        ORDER BY k.date ASC
    """

    engine = get_engine()
    df = pd.read_sql(query, con=engine, params=tuple(params))


    # Tipos seguros
    df["FECHA"] = pd.to_datetime(df["FECHA"], errors="coerce")
    df["SALIDAS"] = pd.to_numeric(df["SALIDAS"], errors="coerce")

    return df.dropna(subset=["FECHA", "COD_PRODUCTO"])

def fetch_stock_movements(
    fecha_inicio: str | None = None,
    fecha_fin: str | None = None
) -> pd.DataFrame:

    filtros = []
    params = []

    if fecha_inicio:
        filtros.append("k.date >= %s")
        params.append(fecha_inicio)

    if fecha_fin:
        filtros.append("k.date <= %s")
        params.append(fecha_fin)

    where_clause = ""
    if filtros:
        where_clause = "WHERE " + " AND ".join(filtros)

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
        {where_clause}
        ORDER BY k.date ASC
    """

    engine = get_engine()
    df = pd.read_sql(query, con=engine, params=tuple(params))

    df["FECHA"] = pd.to_datetime(df["FECHA"], errors="coerce")
    df["CANTIDAD"] = pd.to_numeric(df["CANTIDAD"], errors="coerce")

    return df.dropna(subset=["PRODUCTO_ID", "FECHA", "CANTIDAD"])
    
