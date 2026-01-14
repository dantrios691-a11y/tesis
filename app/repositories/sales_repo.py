import pandas as pd
from app.db.connection import get_engine


def fetch_sales() -> pd.DataFrame:
    """
    Obtiene ventas históricas para snapshots de recompra
    """
    query = """
    SELECT
        customer_id AS CLIENTE_ID,
        date AS FECHA_VENTA,
        total_amount AS MONTO
    FROM sales
    WHERE customer_id IS NOT NULL
    """

    engine = get_engine()
    return pd.read_sql(query, con=engine)
