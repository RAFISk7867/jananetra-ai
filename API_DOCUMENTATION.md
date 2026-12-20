# Jananetra AI — API Documentation

## Node.js Express Backend (`http://127.0.0.1:5000`)

| Group | Method | Endpoint | Auth | Description |
|---|---|---|---|---|
| Health | GET | `/api/health` | Public | Backend + ML service health check |
| Auth | POST | `/api/auth/register` | Public | Register user (bcrypt + JWT) |
| Auth | POST | `/api/auth/login` | Public | Authenticate user |
| Auth | POST | `/api/auth/logout` | JWT | Logout |
| Auth | GET/PATCH | `/api/auth/me` | JWT | Read/update profile & defaults |
| Auth | POST | `/api/auth/change-password` | JWT | Change password |
| Datasets | GET | `/api/datasets` | Public | List dataset catalog entries |
| Datasets | POST | `/api/datasets/inspect` | JWT | Trigger ML service dataset inspection |
| Models | GET | `/api/models` | Public | Sync & list all 3 model architectures |
| Models | GET | `/api/models/compare` | Public | Compare metrics truthfully (`null` if unevaluated) |
| Training | GET | `/api/training` | JWT | List training experiments |
| Training | POST | `/api/training/start` | JWT | Launch real PyTorch training job |
| Training | GET | `/api/training/:id` | JWT | Poll experiment status & loss history |
| Training | GET | `/api/training/:id/logs` | JWT | Fetch real training log tail |
| Training | POST | `/api/training/:id/stop` | JWT | Signal stop event |
| Training | POST | `/api/training/:id/resume` | JWT | Resume remaining epochs |
| Detection | POST | `/api/detection/image` | JWT | Multipart image upload → ML inference → MongoDB |
| Detection | POST | `/api/detection/video` | JWT | Multipart video upload → frame-level inference |
| Detection | GET | `/api/detection/history` | JWT | Paginated user-scoped history |
| Detection | GET/DELETE | `/api/detection/:id` | JWT | Fetch or delete analysis record |
| Explainability | POST | `/api/explainability/generate` | JWT | Generate real EigenCAM heatmap & overlay |
| Reports | POST | `/api/reports/generate` | JWT | Generate real PDF or CSV report |
| Reports | GET | `/api/reports/:id/download` | JWT | Download generated report |
| Dashboard | GET | `/api/dashboard/stats` | JWT | Real MongoDB aggregate stats |
| Dashboard | GET | `/api/dashboard/recent` | JWT | Latest user analyses |

## Python FastAPI ML Service (`http://127.0.0.1:8001`)
Internal endpoints protected by `X-Internal-API-Key` when `ML_INTERNAL_API_KEY` is set:
`GET /health`, `GET /models`, `POST /dataset/inspect`, `POST /training/start`, `GET /training`, `GET /training/{id}`, `GET /training/{id}/logs`, `POST /training/{id}/stop`, `POST /training/{id}/resume`, `POST /inference/image`, `POST /inference/video`, `POST /explainability/generate`, `POST /evaluation/run`, `GET /evaluation/{id}`.
