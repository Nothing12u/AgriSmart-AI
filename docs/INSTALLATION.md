# Installation Guide (Windows 10/11, also Linux/macOS)

Requirements: Python 3.10–3.13, Git, ~2 GB free disk (≈4 GB if you also train the disease model). No GPU is needed.

## 1. Get the code
```powershell
git clone https://github.com/Nothing12u/Crop-Recommendation-System.git
cd Crop-Recommendation-System
git checkout agri-smart-ai-dev
```

## 2. Virtual environment and dependencies (PowerShell)
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1          # if blocked: Set-ExecutionPolicy -Scope Process RemoteSigned
python -m pip install --upgrade pip
pip install -r requirements.txt     # core app (crop, soil, fertilizer, weather, assistant, market)
pip install -r requirements-dl.txt  # OPTIONAL: adds TensorFlow for plant disease detection
```
Lite mode (limited hardware): install only `requirements.txt`; the disease page shows how to enable itself and everything else works.

## 3. Datasets and models
```powershell
python scripts/download_datasets.py            # district dataset (~24 MB) + data card/dictionary
python scripts/preprocess_data.py              # optional: writes data/processed/ and a data-quality report
python scripts/train_crop_model.py             # full comparison, ~3 min on 2 CPU cores  (add --quick for ~1 min)
python scripts/evaluate_models.py              # regenerates docs/MODEL_EVALUATION.md from the saved metrics
```
The trained crop model file is ~150 MB, so it is **not committed**; regenerate it with the command above (or use the Train button in the app).

### Plant disease model (optional)
```powershell
python scripts/download_datasets.py --plantvillage   # git sparse checkout of raw/color (~1.5 GB download)
python scripts/train_disease_model.py                # CPU-friendly default: <=300 images/class, 96 px
python scripts/train_disease_model.py --max-per-class 0 --backbone mobilenetv2 --size 128 --epochs 15   # full data; uses ImageNet weights if reachable
```

### Assistant knowledge base
Put trusted PDFs (ICAR, state agricultural universities, extension documents) in `data/external/documents/` (or upload them in the app), then
```powershell
python scripts/build_rag_index.py
```

## 4. Configure (optional)
Copy `.env.example` to `.env` and fill only what you need (see `docs/API_CONFIGURATION.md`).

## 5. Run
```powershell
streamlit run app.py
```
Open http://localhost:8501.

## 6. Tests
```powershell
pip install -r requirements-dev.txt
python -m pytest -q
```
Tests that need the dataset or trained model are skipped (not faked) if those files are absent.

## Deployment (Streamlit Community Cloud)
Push the branch, create an app pointing at `app.py`, and add secrets in the app settings (same names as `.env.example`). Use `requirements.txt` only
(TensorFlow is too heavy for the free tier). On first run use the in-app **Download dataset** and **Quick-train** buttons, because data and model binaries are
git-ignored. Cloud disk is ephemeral, so imported market CSVs, uploaded documents and prediction history do not persist across restarts.

## Troubleshooting
- `faiss-cpu` fails to install: the assistant falls back to a NumPy search automatically.
- `ModuleNotFoundError: config`: run commands from the repository root.
- Corporate proxy: set `HTTPS_PROXY`; downloads use `requests`.
