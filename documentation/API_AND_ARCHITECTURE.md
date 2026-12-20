# API & Architecture Reference

Interactive Swagger UI is served at `GET /docs` and ReDoc at `GET /redoc`.

## Endpoints

### System
- `GET /api/health` — Service health & model checkpoint readiness summary.

### Authentication (`/api/auth`)
- `POST /api/auth/register` — Register user, hash password (bcrypt), create session token (JWT).
- `POST /api/auth/login` — Authenticate credentials and issue JWT session.
- `POST /api/auth/logout` — Revoke current session `jti`.
- `GET /api/auth/me` — Fetch authenticated user profile.
- `POST /api/auth/forgot-password` — Queue password recovery request.
- `PATCH /api/auth/settings` — Update profile, theme, default model, confidence threshold.
- `POST /api/auth/change-password` — Verify current password and update hash.
- `GET /api/auth/sessions` / `DELETE /api/auth/sessions/{session_id}` — List and revoke sessions.

### Shrimp Detection (`/api/detection`)
- `POST /api/detection/upload` — Multipart image validation (MIME, extension, Pillow verify, 20 MB cap).
- `POST /api/detection/predict` — Run tiled/full PyTorch inference, count shrimp, render annotated JPEG, store bounding boxes.
- `GET /api/detection/history` — Searchable/filterable detection history for current user.
- `GET /api/detection/{id}` — Detailed detection record including bounding-box coordinates.
- `DELETE /api/detection/{id}` — Delete job and generated result file.

### Models & Comparison (`/api/models`)
- `GET /api/models` — Full architectural metadata, live PyTorch parameter counts, and checkpoint status.
- `GET /api/models/status` — Summary readiness indicator.
- `GET /api/models/evaluations` — Measured validation evaluation runs from database.
- `POST /api/models/compare` — Side-by-side comparison on an uploaded image and evaluation metrics.

### Explainability (`/api/explainability`)
- `POST /api/explainability/eigencam` — Compute genuine SVD EigenCAM on `neck.p3_out` or `encoder.ccff_p3`.
- `GET /api/explainability/history` — Retrieve saved EigenCAM outputs.

### Analytics (`/api/analytics`)
- `GET /api/analytics/overview` — Real DB aggregates, model usage, recent jobs & activity.
- `GET /api/analytics/trends` — Daily detection counts, count distribution buckets, latency trends.
- `GET /api/analytics/model-performance` — Observed runtime statistics and measured benchmark runs.
