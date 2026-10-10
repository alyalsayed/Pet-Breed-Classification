"""
Pydantic schemas for the Pet Breed Classification API.
"""

from pydantic import BaseModel, Field


class Top3Item(BaseModel):
    breed: str = Field(..., description="Pet breed name")
    confidence: float = Field(..., description="Calibrated confidence score [0, 1]")


class PredictResponse(BaseModel):
    breed: str = Field(..., description="Top predicted breed")
    species: str = Field(..., description="Species: 'cat' or 'dog'")
    confidence: float = Field(..., description="Calibrated confidence score of top prediction")
    top_3: list[Top3Item] = Field(..., description="Top 3 predicted breeds with confidences")
    decision: str = Field(..., description="'accepted' or 'uncertain' (abstained)")
    model_version: str = Field(..., description="Model version string, e.g. 'v1'")
    logits: list[float] | None = Field(
        default=None,
        description="Raw model logits before temperature scaling (included when return_logits=True)",
    )


class HealthResponse(BaseModel):
    status: str = Field(default="healthy", description="Service health status")
    model_version: str = Field(..., description="Active model version")
    num_classes: int = Field(..., description="Number of supported pet breed classes")
