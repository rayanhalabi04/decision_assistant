from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.routers import predict, llm_compare, compare, non_rag, rag

app = FastAPI(title="Decision Intelligence Assistant Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def root():
    return {"message": "Backend is running"}


app.include_router(predict.router)
app.include_router(llm_compare.router)
app.include_router(compare.router)
app.include_router(non_rag.router)
app.include_router(rag.router)