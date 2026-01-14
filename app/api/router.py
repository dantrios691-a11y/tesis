from fastapi import APIRouter
from app.api.routes.stock import router as stock_router
from app.api.routes.customers import router as clientes_router
from app.api.routes.personalized_products import router as personalizados_router

api_router = APIRouter(prefix="/api")

# 1️⃣ Predicción de stock / quiebre
api_router.include_router(
    stock_router,
    prefix="/stock",
    tags=["Stock"]
)

# 2️⃣ Clientes que comprarán de nuevo
api_router.include_router(
    clientes_router,
    prefix="/clientes",
    tags=["Clientes"]
)

# 3️⃣ Productos personalizados a preparar
api_router.include_router(
    personalizados_router,
    prefix="/personalizados",
    tags=["Productos Personalizados"]
)

api_router.include_router(
    stock_router,
    prefix="/stock",
    tags=["Stock"]
)
