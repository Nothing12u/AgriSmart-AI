# System Architecture

## Overall architecture
```mermaid
flowchart LR
  U[User / Browser] --> APP[app.py Streamlit navigation]
  APP --> M1[Dashboard & Dataset Explorer]
  APP --> M2[Soil Intelligence]
  APP --> M3[Crop Recommendation]
  APP --> M4[Fertilizer Advisor]
  APP --> M5[Weather]
  APP --> M6[Disease Detection]
  APP --> M7[RAG Assistant]
  APP --> M8[Market Intelligence]
  APP --> M9[Model Evaluation / Methodology]
  M1 & M2 & M3 --> DL[src/data_loader + preprocessing]
  M3 --> CM[src/crop_model] --> ART[(models/crop joblib)]
  M4 --> FE[src/fertilizer_engine] --> RULES[(config/fertilizer_rules.json)]
  M5 --> WS[src/weather_service] --> OM[(Open-Meteo API)]
  M6 --> DM[src/disease_model] --> KER[(models/disease .keras)]
  M7 --> RE[src/rag_engine] --> IDX[(FAISS index)]
  RE -.optional.-> LLM[(LLM provider)]
  M8 --> MS[src/market_service] --> DB[(SQLite)]
  M3 & M4 & M6 --> DB
```

## Data pipeline
```mermaid
flowchart LR
  A[download_datasets.py] --> B[data/raw CSV]
  B --> C[validate schema, ranges, duplicates]
  C --> D[clean text, drop missing target]
  D --> E[drop rare classes under 100 rows, report]
  E --> F[train_crop_model.py]
  F --> G[(models/crop)]
  F --> H[(docs/results metrics JSON)]
  H --> I[evaluate_models.py to MODEL_EVALUATION.md]
```

## Crop prediction workflow
```mermaid
flowchart TD
  S[Select state, district, season] --> B[Baseline historical record or median]
  B --> E[Edit soil/climate values]
  E --> V{Pydantic validation}
  V -- invalid --> X[Show errors]
  V -- ok --> R[Out-of-range warnings]
  R --> P[Pipeline: engineered features, impute, one-hot, Extra Trees]
  P --> T[Top-3 model scores + historical context]
```

## RAG workflow
```mermaid
flowchart LR
  D[PDF/TXT/MD + sources.json provenance] --> C[Chunk 180 words, 40 overlap, page-aware]
  C --> EMB[TF-IDF or SBERT embeddings]
  EMB --> F[FAISS inner-product index]
  Q[Question] --> EQ[Embed] --> F --> K{score above threshold?}
  K -- no --> REF[Refuse: not in documents]
  K -- yes --> L{LLM configured?}
  L -- yes --> G[Answer from passages with citations]
  L -- no --> X[Extractive cited passages]
```

## Disease detection workflow
```mermaid
flowchart LR
  U[Upload JPG/PNG] --> V[Validate type, size, integrity, dimensions]
  V --> Q[OpenCV blur/exposure warnings]
  Q --> P[Resize, in-memory only]
  P --> N[CNN softmax]
  N --> T[Top-3 + low-confidence flag]
  T --> I[disease_info.json explanation, symptoms, prevention]
```

## Design decisions
- Core pipeline is CPU-only; TensorFlow is an optional extra so the app starts on any laptop or Streamlit Cloud.
- Streamlit caches the dataset (`cache_data`) and models (`cache_resource`); models are loaded from disk, never retrained on page open.
- Every page is wrapped so one failing module shows an error panel instead of crashing the app.
- Secrets only via environment/Streamlit secrets; uploads are validated and processed in memory.
