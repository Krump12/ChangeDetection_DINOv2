from __future__ import annotations

from pathlib import Path
from typing import Dict

from fastapi import FastAPI
from fastapi import HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse


def create_app() -> FastAPI:
    app = FastAPI(title="DINOv2 Remote Sensing Change Detection API")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health")
    def health() -> Dict[str, str]:
        return {"status": "ok"}

    from .routes_models import router as models_router
    from .routes_predict import router as predict_router

    app.include_router(models_router)
    app.include_router(predict_router)

    @app.get("/files/{file_path:path}")
    def local_file(file_path: str) -> FileResponse:
        path = Path(file_path)
        if not path.is_absolute():
            path = Path.cwd() / path
        if not path.exists() or not path.is_file():
            raise HTTPException(status_code=404, detail="File not found")
        return FileResponse(path)

    return app


app = create_app()
