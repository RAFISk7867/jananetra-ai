-- Jananetra AI — Initial Database Schema (PostgreSQL / SQLite compatible)
-- Covers users, sessions, model configs, uploaded images, detection jobs,
-- detection results, bounding boxes, model evaluation runs, explainability, and user activity.

CREATE TABLE IF NOT EXISTS users (
    id TEXT PRIMARY KEY,
    email TEXT NOT NULL UNIQUE,
    full_name TEXT NOT NULL,
    organization TEXT,
    role TEXT NOT NULL DEFAULT 'researcher',
    password_hash TEXT NOT NULL,
    theme_preference TEXT NOT NULL DEFAULT 'light',
    default_model TEXT NOT NULL DEFAULT 'yolov12_dualattn',
    default_confidence REAL NOT NULL DEFAULT 0.35,
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_users_email ON users(email);

CREATE TABLE IF NOT EXISTS user_sessions (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    token_jti TEXT NOT NULL UNIQUE,
    user_agent TEXT,
    ip_address TEXT,
    is_revoked BOOLEAN NOT NULL DEFAULT FALSE,
    expires_at TIMESTAMP NOT NULL,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_sessions_user_id ON user_sessions(user_id);
CREATE INDEX IF NOT EXISTS idx_sessions_jti ON user_sessions(token_jti);

CREATE TABLE IF NOT EXISTS model_configs (
    id TEXT PRIMARY KEY,
    model_key TEXT NOT NULL UNIQUE,
    display_name TEXT NOT NULL,
    architecture_family TEXT NOT NULL,
    input_size INTEGER NOT NULL,
    backbone_name TEXT NOT NULL,
    neck_name TEXT NOT NULL,
    head_name TEXT NOT NULL,
    eigencam_target_layer TEXT NOT NULL,
    eigencam_compatible BOOLEAN NOT NULL DEFAULT TRUE,
    checkpoint_path TEXT NOT NULL,
    parameter_count INTEGER,
    description TEXT NOT NULL,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS uploaded_images (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    original_filename TEXT NOT NULL,
    stored_filename TEXT NOT NULL,
    storage_path TEXT NOT NULL,
    content_type TEXT NOT NULL,
    file_size_bytes INTEGER NOT NULL,
    width INTEGER NOT NULL,
    height INTEGER NOT NULL,
    sha256_hash TEXT NOT NULL,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_uploaded_images_user ON uploaded_images(user_id);

CREATE TABLE IF NOT EXISTS detection_jobs (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    image_id TEXT NOT NULL REFERENCES uploaded_images(id) ON DELETE CASCADE,
    model_key TEXT NOT NULL,
    confidence_threshold REAL NOT NULL,
    iou_threshold REAL NOT NULL DEFAULT 0.45,
    small_object_tiling BOOLEAN NOT NULL DEFAULT TRUE,
    status TEXT NOT NULL DEFAULT 'pending',
    error_message TEXT,
    started_at TIMESTAMP,
    completed_at TIMESTAMP,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_jobs_user_created ON detection_jobs(user_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_jobs_model ON detection_jobs(model_key);

CREATE TABLE IF NOT EXISTS detection_results (
    id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL UNIQUE REFERENCES detection_jobs(id) ON DELETE CASCADE,
    shrimp_count INTEGER NOT NULL,
    mean_confidence REAL,
    min_confidence REAL,
    max_confidence REAL,
    inference_time_ms REAL NOT NULL,
    preprocessing_time_ms REAL NOT NULL,
    annotated_image_path TEXT NOT NULL,
    image_width INTEGER NOT NULL,
    image_height INTEGER NOT NULL,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS bounding_boxes (
    id TEXT PRIMARY KEY,
    result_id TEXT NOT NULL REFERENCES detection_results(id) ON DELETE CASCADE,
    class_id INTEGER NOT NULL DEFAULT 0,
    class_name TEXT NOT NULL DEFAULT 'post_larval_shrimp',
    confidence REAL NOT NULL,
    x_min REAL NOT NULL,
    y_min REAL NOT NULL,
    x_max REAL NOT NULL,
    y_max REAL NOT NULL,
    area_px REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_bboxes_result ON bounding_boxes(result_id);

CREATE TABLE IF NOT EXISTS model_evaluation_runs (
    id TEXT PRIMARY KEY,
    user_id TEXT REFERENCES users(id) ON DELETE SET NULL,
    model_key TEXT NOT NULL,
    dataset_name TEXT NOT NULL,
    dataset_split TEXT NOT NULL DEFAULT 'val',
    num_images INTEGER NOT NULL,
    num_ground_truth_boxes INTEGER NOT NULL,
    precision_score REAL,
    recall_score REAL,
    f1_score REAL,
    map_50 REAL,
    map_50_95 REAL,
    mean_inference_time_ms REAL,
    confusion_matrix_json TEXT,
    notes TEXT,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_eval_model ON model_evaluation_runs(model_key, created_at DESC);

CREATE TABLE IF NOT EXISTS explainability_results (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    image_id TEXT NOT NULL REFERENCES uploaded_images(id) ON DELETE CASCADE,
    job_id TEXT REFERENCES detection_jobs(id) ON DELETE SET NULL,
    model_key TEXT NOT NULL,
    target_layer TEXT NOT NULL,
    heatmap_path TEXT NOT NULL,
    overlay_path TEXT NOT NULL,
    generation_time_ms REAL NOT NULL,
    activation_summary TEXT NOT NULL,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_explain_user ON explainability_results(user_id, created_at DESC);

CREATE TABLE IF NOT EXISTS user_activity (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    action_type TEXT NOT NULL,
    entity_type TEXT,
    entity_id TEXT,
    summary TEXT NOT NULL,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_activity_user_created ON user_activity(user_id, created_at DESC);
