import pandas as pd
from datetime import datetime


def generate_month_starts(start_date, end_date):
    months = []
    current = start_date.replace(day=1)

    while current <= end_date:
        months.append(current)
        if current.month == 12:
            current = current.replace(year=current.year + 1, month=1)
        else:
            current = current.replace(month=current.month + 1)

    return months


def build_snapshot_for_month(df_sales: pd.DataFrame, snapshot_date: pd.Timestamp) -> pd.DataFrame:
    history = df_sales[df_sales["FECHA_VENTA"] < snapshot_date].copy()

    if history.empty:
        return pd.DataFrame()

    agg = history.groupby("CLIENTE_ID").agg(
        RECENCY=("FECHA_VENTA", lambda x: (snapshot_date - x.max()).days),
        FREQUENCY=("FECHA_VENTA", "count"),
        MONETARY=("MONTO", "sum"),
        AVG_TICKET=("MONTO", "mean"),
        DAYS_ACTIVE=("FECHA_VENTA", lambda x: (snapshot_date - x.min()).days)
    ).reset_index()

    # TARGET
    future = df_sales[
        (df_sales["FECHA_VENTA"] >= snapshot_date) &
        (df_sales["FECHA_VENTA"] < snapshot_date + pd.Timedelta(days=30))
    ]

    future_clients = set(future["CLIENTE_ID"])

    agg["TARGET_RECOMPRA_30D"] = agg["CLIENTE_ID"].apply(
        lambda x: 1 if x in future_clients else 0
    )

    agg["FECHA_SNAPSHOT"] = snapshot_date

    return agg
