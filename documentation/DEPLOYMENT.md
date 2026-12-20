# Deployment Guide

## Option 1: Docker Compose (Production with PostgreSQL + Nginx)

1. Configure environment variables in `.env` (including a strong `JWT_SECRET_KEY` and PostgreSQL credentials).
2. Mount trained `.pt` weights into `./models/checkpoints/`.
3. Launch services:
   ```bash
   cd deployment
   docker compose up -d --build
   ```
   - Frontend: `http://localhost:80`
   - Backend API: `http://localhost:8000` (Swagger at `/docs`)
   - Database: PostgreSQL 16 (`jananetra_ai`)

## Option 2: Bare-Metal / VM Deployment

1. Provision PostgreSQL 15+ and execute `database/migrations/001_initial_schema.sql`.
2. Set `DATABASE_URL=postgresql+psycopg://user:password@host:5432/jananetra_ai` in `.env`.
3. Run FastAPI behind Gunicorn/Uvicorn workers:
   ```bash
   uvicorn backend.main:app --host 0.0.0.0 --port 8000 --workers 2
   ```
4. Build the frontend static bundle (`cd frontend && npm run build`) and serve `frontend/dist/` via Nginx or CDN with `VITE_API_BASE_URL` pointing to the API origin.
