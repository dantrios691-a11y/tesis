import pandas as pd
from app.db.connection import get_engine


def fetch_client_transactions(limit: int = 200000) -> pd.DataFrame:
    """
    Historial de ventas por cliente (base RFM)
    """
    query = """
        SELECT
            c.id              AS CLIENTE_ID,
            c.name            AS NOMBRE_CLIENTE,
            s.id              AS ID_VENTA,
            s.date            AS FECHA,
            s.total_amount    AS MONTO
        FROM sales s
        INNER JOIN customers c ON c.id = s.customer_id
        WHERE s.status = 1
        ORDER BY s.date ASC
    """

    if limit:
        query += f" LIMIT {limit}"

    engine = get_engine()
    df = pd.read_sql(query, con=engine)

    df["FECHA"] = pd.to_datetime(df["FECHA"], errors="coerce")
    df["MONTO"] = pd.to_numeric(df["MONTO"], errors="coerce")

    df = df.dropna(subset=["CLIENTE_ID", "FECHA", "MONTO"])
    df = df[df["MONTO"] > 0]

    return df


def fetch_client_products_history() -> pd.DataFrame:
    """
    Historial de productos comprados por cliente
    """
    query = """
        SELECT
            s.customer_id   AS CLIENTE_ID,
            p.name          AS PRODUCTO,
            s.date          AS FECHA
        FROM sales s
        INNER JOIN details d ON d.detailable_id = s.id
        INNER JOIN products p ON p.id = d.product_id
        WHERE s.status = 1
    """

    engine = get_engine()
    df = pd.read_sql(query, con=engine)

    df["FECHA"] = pd.to_datetime(df["FECHA"], errors="coerce")
    df = df.dropna(subset=["CLIENTE_ID", "PRODUCTO", "FECHA"])

    return df


def fetch_client_snapshots() -> pd.DataFrame:
    """
    Genera snapshots RFM MENSUALES (último día de cada mes)
    """
    df = fetch_client_transactions()

    df["YEAR_MONTH"] = df["FECHA"].dt.to_period("M")

    snapshots = []

    for period, df_m in df.groupby("YEAR_MONTH"):
        snapshot_date = df_m["FECHA"].max()

        ref_date = snapshot_date.normalize()

        agg = (
            df_m.groupby(["CLIENTE_ID", "NOMBRE_CLIENTE"])
            .agg(
                ULTIMA_COMPRA=("FECHA", "max"),
                FREQUENCY=("ID_VENTA", "count"),
                MONETARY=("MONTO", "sum"),
                PRIMERA_COMPRA=("FECHA", "min"),
            )
            .reset_index()
        )

        agg["RECENCY"] = (ref_date - agg["ULTIMA_COMPRA"]).dt.days
        agg["AVG_TICKET"] = agg["MONETARY"] / agg["FREQUENCY"]
        agg["DAYS_ACTIVE"] = (agg["ULTIMA_COMPRA"] - agg["PRIMERA_COMPRA"]).dt.days

        # TARGET: recompra en los siguientes 30 días
        future_mask = (
            (df["FECHA"] > snapshot_date) &
            (df["FECHA"] <= snapshot_date + pd.Timedelta(days=30))
        )

        clientes_recompran = (
            df.loc[future_mask, "CLIENTE_ID"]
            .value_counts()
            .index
        )

        agg["TARGET_RECOMPRA_30D"] = agg["CLIENTE_ID"].isin(clientes_recompran).astype(int)
        agg["FECHA_SNAPSHOT"] = snapshot_date

        snapshots.append(agg)

    out = pd.concat(snapshots, ignore_index=True)

    return out
def fetch_client_names():
    query = """
        SELECT
            id   AS CLIENTE_ID,
            name AS NOMBRE_CLIENTE
        FROM customers
    """
    engine = get_engine()
    return pd.read_sql(query, con=engine)
