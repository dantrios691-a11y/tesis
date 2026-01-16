import pandas as pd
from sklearn.ensemble import RandomForestClassifier

# ===============================
# FEATURES DEL MODELO (RFM)
# ===============================
FEATURES = [
    "RECENCY",
    "FREQUENCY",
    "MONETARY",
    "AVG_TICKET",
    "DAYS_ACTIVE"
]


# ===============================
# ENTRENAMIENTO DEL MODELO
# ===============================
def train_repurchase_model(df_snapshots: pd.DataFrame) -> RandomForestClassifier:
    """
    Entrena modelo de recompra (clasificación binaria).
    Requiere snapshots históricos con target.
    """

    X = df_snapshots[FEATURES]
    y = df_snapshots["TARGET_RECOMPRA_30D"]

    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=8,
        min_samples_leaf=20,
        random_state=42,
        class_weight="balanced"
    )

    model.fit(X, y)
    return model


# ===============================
# SCORING DE CLIENTES (HOY)
# ===============================
def score_clients_today(
    model: RandomForestClassifier,
    df_snapshots: pd.DataFrame,
    top_n: int = 50
) -> pd.DataFrame:
    """
    Usa el modelo entrenado para obtener
    los clientes con mayor probabilidad de recompra.
    """

    # Último snapshot por cliente
    last_snapshot = (
        df_snapshots
        .sort_values("FECHA_SNAPSHOT")
        .groupby("CLIENTE_ID")
        .tail(1)
        .copy()
    )

    X_last = last_snapshot[FEATURES]
    last_snapshot["PROB_RECOMPRA"] = model.predict_proba(X_last)[:, 1]

    return (
    last_snapshot
    .sort_values(
        ["PROB_RECOMPRA", "RECENCY", "FREQUENCY"],
        ascending=[False, True, False]
    )
    .head(top_n)[["CLIENTE_ID", "PROB_RECOMPRA"]]
    .reset_index(drop=True)
)

