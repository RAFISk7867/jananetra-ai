"""Pydantic schemas for Jananetra AI REST APIs."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal, Optional

from pydantic import BaseModel, EmailStr, Field


# --- Authentication & User Schemas ---

class RegisterRequest(BaseModel):
    email: EmailStr
    full_name: str = Field(..., min_length=2, max_length=120)
    organization: Optional[str] = Field(default=None, max_length=160)
    role: Literal["researcher", "hatchery_manager", "aquaculture_engineer", "admin"] = "researcher"
    password: str = Field(..., min_length=8, max_length=128)


class LoginRequest(BaseModel):
    email: EmailStr
    password: str = Field(..., min_length=1, max_length=128)


class ForgotPasswordRequest(BaseModel):
    email: EmailStr


class PasswordChangeRequest(BaseModel):
    current_password: str = Field(..., min_length=1)
    new_password: str = Field(..., min_length=8, max_length=128)


class UserSettingsUpdate(BaseModel):
    full_name: Optional[str] = Field(default=None, min_length=2, max_length=120)
    organization: Optional[str] = Field(default=None, max_length=160)
    theme_preference: Optional[Literal["light", "dark", "system"]] = None
    default_model: Optional[Literal["yolov12_dualattn", "rtdetr_swindconv"]] = None
    default_confidence: Optional[float] = Field(default=None, ge=0.05, le=0.95)


class UserResponse(BaseModel):
    id: str
    email: str
    full_name: str
    organization: Optional[str]
    role: str
    theme_preference: str
    default_model: str
    default_confidence: float
    created_at: datetime

    model_config = {"from_attributes": True}


class AuthTokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_at: datetime
    user: UserResponse


class SessionInfo(BaseModel):
    id: str
    user_agent: Optional[str]
    ip_address: Optional[str]
    is_revoked: bool
    expires_at: datetime
    created_at: datetime
    is_current: bool = False


# --- Image & Detection Schemas ---

class UploadedImageResponse(BaseModel):
    id: str
    original_filename: str
    content_type: str
    file_size_bytes: int
    width: int
    height: int
    image_url: str
    created_at: datetime


class DetectionPredictRequest(BaseModel):
    image_id: str
    model_key: Literal["yolov12_dualattn", "rtdetr_swindconv", "baseline_convfpn"] = "yolov12_dualattn"
    confidence_threshold: float = Field(default=0.35, ge=0.05, le=0.95)
    iou_threshold: float = Field(default=0.45, ge=0.1, le=0.9)
    small_object_tiling: bool = True
    macro_part_merge: bool = False


class BoundingBoxResponse(BaseModel):
    id: str
    class_id: int
    class_name: str
    confidence: float
    x_min: float
    y_min: float
    x_max: float
    y_max: float
    area_px: float


class DetectionDetailResponse(BaseModel):
    job_id: str
    status: str
    model_key: str
    model_display_name: str
    confidence_threshold: float
    iou_threshold: float
    small_object_tiling: bool
    image_id: str
    original_filename: str
    original_image_url: str
    annotated_image_url: Optional[str]
    shrimp_count: int
    mean_confidence: Optional[float]
    min_confidence: Optional[float]
    max_confidence: Optional[float]
    inference_time_ms: float
    preprocessing_time_ms: float
    image_width: int
    image_height: int
    boxes: list[BoundingBoxResponse]
    error_message: Optional[str] = None
    created_at: datetime
    completed_at: Optional[datetime] = None


class DetectionHistoryItem(BaseModel):
    job_id: str
    image_id: str
    original_filename: str
    original_image_url: str
    annotated_image_url: Optional[str]
    model_key: str
    model_display_name: str
    status: str
    shrimp_count: Optional[int]
    mean_confidence: Optional[float]
    confidence_threshold: float
    inference_time_ms: Optional[float]
    created_at: datetime


# --- Models & Comparison Schemas ---

class ModelStatusItem(BaseModel):
    model_key: str
    display_name: str
    architecture_family: str
    input_size: int
    backbone_name: str
    neck_name: str
    head_name: str
    eigencam_target_layer: str
    eigencam_compatible: bool
    checkpoint_path: str
    weights_loaded: bool
    status: Literal["ready", "awaiting_weights", "error"]
    device: str
    parameter_count: Optional[int]
    missing_requirements: list[str]
    description: str


class ModelCompareRequest(BaseModel):
    image_id: Optional[str] = None
    confidence_threshold: float = Field(default=0.35, ge=0.05, le=0.95)
    iou_threshold: float = Field(default=0.45, ge=0.1, le=0.9)
    small_object_tiling: bool = True


class ModelEvaluationRecord(BaseModel):
    id: str
    model_key: str
    dataset_name: str
    dataset_split: str
    num_images: int
    num_ground_truth_boxes: int
    precision_score: Optional[float]
    recall_score: Optional[float]
    f1_score: Optional[float]
    map_50: Optional[float]
    map_50_95: Optional[float]
    mean_inference_time_ms: Optional[float]
    confusion_matrix: Optional[dict[str, Any]]
    notes: Optional[str]
    created_at: datetime


# --- Explainability Schemas ---

class EigenCAMRequest(BaseModel):
    image_id: str
    model_key: Literal["yolov12_dualattn", "rtdetr_swindconv"] = "yolov12_dualattn"
    job_id: Optional[str] = None


class EigenCAMResponse(BaseModel):
    id: str
    image_id: str
    model_key: str
    target_layer: str
    original_image_url: str
    heatmap_url: str
    overlay_url: str
    generation_time_ms: float
    activation_summary: str
    created_at: datetime


# --- Analytics Schemas ---

class OverviewAnalyticsResponse(BaseModel):
    total_images_uploaded: int
    total_detection_jobs: int
    completed_jobs: int
    total_shrimp_detected: int
    average_shrimp_per_image: Optional[float]
    average_inference_time_ms: Optional[float]
    models_ready_count: int
    models_total_count: int
    model_usage: list[dict[str, Any]]
    recent_jobs: list[DetectionHistoryItem]
    recent_activity: list[dict[str, Any]]
