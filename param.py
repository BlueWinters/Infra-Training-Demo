
from datetime import datetime
from pydantic import BaseModel, Field
from typing import Optional


class TrainingConfigSchema(BaseModel):
    """training config"""
    base_model: str = Field("stabilityai/stable-diffusion-xl-base-1.0", description="base model")
    rank: int = Field(32, ge=8, le=256, description="LoRA rank")
    learning_rate: float = Field(1e-4, gt=0)
    max_steps: int = Field(2000, ge=500, le=5000)
    batch_size: int = Field(1, ge=1, le=8)
    gpu_count: int = Field(1, ge=1, le=4)
    enable_xformers: bool = Field(True)
    auto_retry_on_fail: bool = Field(True)
    thresholds: float = Field(True, description="quality of thresholds")


class CreateJobRequest(BaseModel):
    """request body"""
    user_id: str = Field(..., description="user id")
    dataset_id: str = Field(...,)
    config: TrainingConfigSchema = Field(default_factory=TrainingConfigSchema)
    callback_url: Optional[str] = Field(None)


class JobSubmitResponse(BaseModel):
    """submit response body"""
    job_id: str
    status: str  # CREATED | WAITING_GPU
    message: str
    estimated_queue_time: Optional[str] = None


class JobQueryResponse(BaseModel):
    """query response body"""
    job_id: str
    dataset_id: str
    status: str
    progress_pct: float
    result_uri: Optional[str]
    error_msg: Optional[str]
    quality_metrics: Optional[dict]
    created_at: datetime
