# Jananetra AI — Render Deployment Guide (Safe & Independent)

Your existing GitHub Pages portfolio (**`https://rafisk7867.github.io/`**) is **100% untouched**. Jananetra AI deploys as its own completely separate repository (**`jananetra-ai`**) and **Render** site.

## Security Audit Verified
- Zero `.env` files exist in the project (only `.env.example`).
- Zero secrets (`ROBOFLOW_API_KEY`, `mongodb+srv`, `JWT_SECRET`) found in `frontend/src/`.
- `.gitignore` excludes `.env`, `node_modules/`, `dist/`, `server/node_modules/`, `server/dist/`, `*.db`, `uploads/*`, `results/*`, `models/checkpoints/*.pt`, and `notebooks/*.zip`.

## Step 1: Create a Brand-New Repo on GitHub
1. Go to https://github.com/new
2. Repository name: **`jananetra-ai`** *(do NOT select your portfolio repo!)*
3. Visibility: **Public** or **Private** → click **Create repository** (leave README unchecked).

## Step 2: Push Only `jananetra-ai` to the New Repo
```powershell
cd C:\Users\rafi1\.gemini\antigravity\scratch\jananetra-ai
git init -b main
git add .
git commit -m "Initial production release of Jananetra AI"
git remote add origin https://github.com/RAFISk7867/jananetra-ai.git
git push -u origin main
```

## Step 3: Deploy on Render (1-Click Blueprint)
1. Sign in to https://dashboard.render.com
2. Click **New → Blueprint** → select your **`RAFISk7867/jananetra-ai`** repository.
3. Render automatically reads [`render.yaml`](render.yaml) and creates:
   - **`jananetra-ai-frontend`** (Static React + Vite site with automatic SPA `/* -> /index.html` routing!)
   - **`jananetra-ai-api`** (FastAPI backend with `/api/health` health check!)
4. Once `jananetra-ai-api` gives you its live URL:
   - Set `VITE_API_BASE_URL` on `jananetra-ai-frontend` → `https://<your-api>.onrender.com`
   - Set `CORS_ORIGINS` on `jananetra-ai-api` → `https://<your-frontend>.onrender.com`
5. Click **Manual Deploy → Clear build cache & deploy** on the frontend.

> **Important Production Note on Weights & Storage:** Render's free tier has ephemeral disk and limited RAM. Upload/mount trained `.pt` checkpoints (`baseline_convfpn.pt`, `yolov12_dualattn.pt`, `rtdetr_swindconv.pt`) via persistent disk or external object storage (S3/R2/Hugging Face Hub) for live cloud inference.
