"""
FastAPI application factory and instance for Pet Breed Classification.
"""

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
import uvicorn

from pet_breed_classification.api.dependencies import load_api_state
from pet_breed_classification.api.routes import router


def create_app(
    checkpoint_dir: Path | None = None,
    backbone_name: str = "resnet50",
) -> FastAPI:
    """Create and configure a FastAPI application instance."""

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI):
        state_dict = load_api_state(checkpoint_dir=checkpoint_dir, backbone_name=backbone_name)
        for key, val in state_dict.items():
            setattr(app_instance.state, key, val)
        yield

    app_instance = FastAPI(
        title="Pet Breed Classification API",
        description="Calibrated pet breed classification with abstention decision",
        version="1.0.0",
        lifespan=lifespan,
    )

    app_instance.include_router(router)
    return app_instance


# Default application instance for uvicorn and direct imports
app = create_app()


def run() -> None:
    """CLI runner to launch the FastAPI serving application."""
    uvicorn.run("pet_breed_classification.api.app:app", host="0.0.0.0", port=8000, reload=True)


if __name__ == "__main__":
    run()
