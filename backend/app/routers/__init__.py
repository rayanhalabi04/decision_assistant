from app.routers.compare import router as compare_router
from app.routers.llm_compare import router as llm_compare_router
from app.routers.predict import router as predict_router
from . import predict, llm_compare, compare, non_rag, rag
__all__ = ["predict_router", "llm_compare_router", "compare_router"]

