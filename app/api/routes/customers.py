from fastapi import APIRouter
from app.services.client_repurchase_service import get_top_repurchase_clients

router = APIRouter()

@router.get("/clientes/top-recompra")
def top_clientes_recompra():
    result = get_top_repurchase_clients(top_n=50)

    return {
        "mensaje": "Predicción de recompra ejecutada correctamente",
        "top_clientes": result
    }

