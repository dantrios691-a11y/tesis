import pandas as pd
from datetime import datetime, timedelta
from app.db.connection import get_engine

# se define cuanto tiempo realizar despues de la ultima prediccion
def fetch_personalized_sales(days: int = 365) -> pd.DataFrame:
    """
    Ventas de productos personalizados (type = 2)
    últimos N días
    """
    fecha_inicio = (datetime.today() - timedelta(days=days)).date()

    query = f"""
        SELECT
            s.customer_id      AS CLIENTE_ID,
            c.name             AS NOMBRE_CLIENTE,
            p.id               AS PRODUCTO_ID,
            p.code             AS CODIGO,
            p.name             AS PRODUCTO,
            d.quantity         AS CANTIDAD,
            s.date             AS FECHA
        FROM sales s
        INNER JOIN customers c ON c.id = s.customer_id
        INNER JOIN details d   ON d.detailable_id = s.id
        INNER JOIN products p  ON p.id = d.product_id
        WHERE d.type = 2
          AND s.status = 1
          AND s.date >= '{fecha_inicio}'
    """

    engine = get_engine()
    df = pd.read_sql(query, con=engine)

    df["FECHA"] = pd.to_datetime(df["FECHA"])
    df["CANTIDAD"] = pd.to_numeric(df["CANTIDAD"], errors="coerce").fillna(0)

    return df
