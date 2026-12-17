# Vox — RAG Chatbot

Full-stack Retrieval-Augmented Generation (RAG) chatbot project.

## Structure

- `backend/` — Python + FastAPI RAG API (`.txt`, `.md`, `.pdf` ingestion, chunking, embeddings, vector retrieval, grounded chat with citations)
- `frontend/` — React + TypeScript + Vite web interface (document upload, indexed docs management, grounded chat with clickable source citations)
- `Dockerfile` & `render.yaml` — Single-service container and Render Blueprint configuration (serves both the API and built frontend from one URL)

## Local Development

### 1. Run the Backend

From `backend/`:

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
# Edit .env and set OPENAI_API_KEY or GEMINI_API_KEY
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

### 2. Run the Frontend

From `frontend/` in a second terminal:

```powershell
cd frontend
npm install
npm run dev
```

Open **http://127.0.0.1:5173** in your browser.

## Deploy on Render

1. Push this repository to GitHub (make sure `backend/.env` is not committed — it is in `.gitignore`).
2. In Render, click **New +** → **Blueprint** (or **Web Service**), connect your GitHub repo, and Render will detect `render.yaml` and `Dockerfile`.
3. When prompted for `GEMINI_API_KEY`, paste a fresh Google AI Studio / Gemini API key.
4. *(Recommended for public URLs)* In Render's **Environment** tab, set `APP_ACCESS_KEY` to a secret passcode so only people with the passcode can upload files or query the bot.
5. Click **Apply** / **Create Web Service** and open your `https://<service>.onrender.com` URL.
