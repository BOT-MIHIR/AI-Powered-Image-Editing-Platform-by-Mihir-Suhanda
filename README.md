# AI-Powered Image Editing Platform by Mihir Suhanda

This repository contains a beginner-friendly but production-quality prototype of an AI-assisted image editor. With just an OpenAI API key and Streamlit, you can upload photos, describe edits in plain English, review every generated version, and search your personal library semantically.

---

## 📦 What You Get
- **Streamlit front end** with library, detail, and search views
- **OpenAI-powered captioning** for each upload
- **Prompt-driven editing** via curated Pillow operations
- **Version history** so previous edits are never lost
- **Semantic search** using OpenAI embeddings + cosine similarity
- **Automation scripts** for prompt experiments, smoke testing, and embedding maintenance

---

## 🧰 Prerequisites
- Python 3.11 or later
- OpenAI API key with access to vision + embeddings
- Internet connection (for OpenAI calls)

---

## 🚀 Quick Start (Beginner Friendly)
1. **Clone or download the project**
   ```bash
   git clone https://github.com/<your-account>/ai-image-editing-platform.git
   cd ai-image-editing-platform
   ```
2. **Create a virtual environment** (recommended but optional)
   ```bash
   python -m venv .venv
   .\.venv\Scripts\activate  # Windows PowerShell
   ```
3. **Install all dependencies**
   ```bash
   pip install -r requirements.txt
   ```
4. **Configure your OpenAI API key**
   ```bash
   setx OPENAI_API_KEY "paste-your-key-here"  # Windows PowerShell (persisted)
   $env:OPENAI_API_KEY="paste-your-key-here"  # Temporary for current shell
   ```
5. **Launch the app**
   ```bash
   streamlit run app/streamlit_app.py
   ```
6. **Open the provided URL** in your browser and start experimenting!

> 💡 Tip: Uploaded images are stored under `data/images`, and metadata (captions, edits, embeddings) lives in `data/metadata.json`. Keep these folders if you want to retain your work between sessions.

---

## 🖥️ Using the Interface
- **Upload** tab at the top: drop an image (PNG/JPG/WEBP) ➜ get an instant caption. Click “Edit” on any card to refine it further.
- **Edit Detail** view: type a natural language instruction (e.g., “make it black and white, add blur”). The system shows the latest version and a collapsible history (prompts, operation JSON, explanations).
- **Search bar** (top of the library page): type anything like “sunset beach” or “portrait with warm tones.” The app embeds your query, compares it against every image’s caption + prompts, and reorders the gallery by relevance.
- **Back to Library** button: collapse the detail view and browse again.

---

## 🛠️ Helpful Scripts
| Script | Purpose |
| --- | --- |
| `python scripts/smoke_test.py` | Runs a full upload → caption → edit → search cycle using OpenAI (cleans up afterwards). |
| `python scripts/prompt_playground.py --list` | Shows stored image IDs. |
| `python scripts/prompt_playground.py <image_id> "prompt"` | Displays the AI-generated edit plan JSON without editing the file. |
| `python scripts/reindex_embeddings.py` | Recomputes embeddings for all images (useful after bulk edits or migrations). |

All scripts assume `OPENAI_API_KEY` is available in the environment.

---

## 🧠 Architecture at a Glance
- **Frontend:** Streamlit app (`app/streamlit_app.py`)
- **Captioning:** `src/captioning.py` uses OpenAI vision models
- **Editing:** `src/editing.py` parses prompts into supported operations and applies them with Pillow
- **Storage:** `src/storage.py` manages metadata + version history in JSON
- **Embeddings/Search:** `src/embeddings.py` + `src/search.py`
- **Docs:** consolidated overview in `docs/project_overview.md`

The full system narrative, Mermaid diagram, and weekly breakdown live inside `docs/project_overview.md`.

---

## 🗓️ Project Evolution (Summary)
- **Foundations:** Upload UI, captioning, JSON metadata store
- **Editing & History:** Prompt-driven edits, Pilllow operations, version timelines
- **Semantic Search:** Embedding pipeline, natural-language search, reindex tooling

---

## ✅ Smoke Test Status
We validated the end-to-end flow via `scripts/smoke_test.py` (caption → edit → version → search). To repeat the check:
```bash
$env:OPENAI_API_KEY="your-key"  # Ensure key is set for current shell
python scripts/smoke_test.py
```

---

## 🌐 Deployment Ideas
- Streamlit Community Cloud (free hosting)
- Hugging Face Spaces (GPU optional)
- Custom servers (Docker + Gunicorn + Streamlit)

### Minimal Dockerfile Sketch
```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
ENV STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    STREAMLIT_SERVER_PORT=8501
CMD ["streamlit", "run", "app/streamlit_app.py", "--server.headless=true", "--server.address=0.0.0.0"]
```

---

## 📤 Ready to Share
Once you’re happy with your customizations:
```bash
git init
git add .
git commit -m "feat: initial release of AI image editing platform"
git remote add origin https://github.com/<your-account>/<repo-name>.git
git push -u origin main
```

---

Enjoy building with OpenAI and Streamlit! If you add new model support or editing operations, update `docs/project_overview.md` so future contributors (and recruiters) can follow the journey.
