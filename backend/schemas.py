"""Public API contracts."""
from typing import Literal
from pydantic import BaseModel, Field, field_validator

ModelID = Literal["textcnn", "bilstm", "bert_full", "bert_lora"]


class Tweet(BaseModel):
    text: str = Field(min_length=1, max_length=280)

    @field_validator("text")
    @classmethod
    def validate_text(cls, text: str) -> str:
        if not text.strip():
            raise ValueError("Enter a tweet containing text.")
        return text.strip()


class PredictRequest(Tweet):
    model_id: ModelID


class ModelInfo(BaseModel):
    id: ModelID
    name: str
    available: bool
    status: str
    development: bool
    total_parameters: int | None
    trainable_parameters: int | None


class Prediction(BaseModel):
    model_id: ModelID
    category: str
    confidence: float
    probabilities: dict[str, float]
    inference_ms: float
    development: bool


class ComparisonItem(BaseModel):
    model: ModelInfo
    prediction: Prediction | None = None
    error: str | None = None


class Comparison(BaseModel):
    models: list[ComparisonItem]


class ArtifactResponse(BaseModel):
    available: bool
    data: dict | None = None
    downloads: list[str] = Field(default_factory=list)
