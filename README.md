# AI-Powered Vehicle Detection, Tracking and Conversational Traffic Analytics

A modular Python baseline for traffic-video ingestion, vehicle detection, multi-object tracking, directional line counting, parking-region occupancy estimation, region entry/exit events, SQLite persistence and database-grounded conversational analytics.

## Repository map

```text
vehicle-intelligence-system/
├── pre_implementation_research/research_references.md
├── data/README.md
├── src/
│   ├── detection/       # YOLO and OpenCV motion detection
│   ├── tracking/        # IoU multi-object tracker
│   ├── counting/        # Virtual line crossing logic
│   ├── parking/         # Polygon occupancy estimate
│   ├── entry_exit/      # Monitored-region transitions
│   ├── analytics/       # Allow-listed database queries
│   ├── database/        # Repository and SQL schema
│   ├── chatbot/         # Optional LLM wording layer
│   ├── config.py
│   ├── pipeline.py
│   └── main.py
├── scripts/             # Dataset inventory, video inspection, frame extraction
├── tests/
├── outputs/             # Sample visualisation guidance
├── requirements.txt, .env.example, .gitignore
├── README.md
└── FINAL_PROJECT_REPORT.md
```

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Default `DETECTOR_BACKEND=motion` uses OpenCV background subtraction and is a motion-object baseline, not semantic vehicle classification. For semantic vehicle detection, install/use the Ultralytics YOLO backend: set `DETECTOR_BACKEND=yolo` in `.env`. The model weights may download on first use and must not be committed. The default COCO model commonly recognises car, motorcycle, bus and truck; it does not guarantee a separate van class.

## Run video pipeline

```bash
python -m src.main --video path/to/traffic.mp4 --db traffic.db --output outputs/annotated.mp4
# Add --display to view frames interactively
```

## Ask traffic analytics questions

```bash
python -m src.chatbot.assistant --db traffic.db --question "How many vehicles crossed the line?"
```

The analytics router executes fixed, allow-listed SQL templates. The optional chatbot uses **OpenRouter** only to phrase the trusted database result; it does not write SQL, query the database, or supply missing counts. Without an API key, deterministic JSON is returned.

#### Configure the free OpenRouter model

1. Create an API key at <https://openrouter.ai/keys>.
2. Copy `.env.example` to `.env` in the repository root.
3. Set `OPENROUTER_API_KEY` to your key. The default `OPENROUTER_MODEL=openrouter/free` automatically selects an available free chat model; it does not intentionally fall back to paid models.
4. Install dependencies with `pip install -r requirements.txt`.
5. Ask a question:

```bash
python -m src.chatbot.assistant --db traffic.db --question "How many vehicles crossed the line?"
```

You can pin a particular free model by changing `OPENROUTER_MODEL` to its exact OpenRouter model slug (usually ending in `:free`). The free router may select a different model on different requests. OpenRouter currently documents a 20-requests-per-minute and 50-requests-per-day limit for free variants on the standard free tier; limits and availability can change, so check its current documentation. If the LLM is unavailable or rate-limited, the chatbot falls back to the deterministic database result. Keep `.env` private; never commit API keys.

## Dataset reproduction

UA-DETRAC is not bundled. Read `data/README.md` for the official download location, preparation instructions and scripts. Do not upload the original dataset, large video files, extracted frames or model weights to GitHub. Check the dataset's current terms before reuse or sharing.

```bash
python -m scripts.prepare_dataset --root data/raw
python scripts/inspect_video.py path/to/video.avi
python scripts/extract_frames.py path/to/video.avi --every 30 --out data/frames
```

## Configuration

Edit `.env`. `COUNT_LINE` is `x1,y1,x2,y2`; polygons are semicolon-separated `x,y` points. All coordinates are normalized to 0–1 and scaled to the video resolution.

## Tests

```bash
python -m pytest -q
```

## Limitations

This is a reproducible baseline, not a benchmark result. Tracking uses greedy IoU matching, not ByteTrack/Deep SORT. Parking occupancy counts tracked centroids inside one polygon and is not stall-level classification. Motion fallback may include non-vehicles. Line direction is based on side transitions and currently counts a track's first crossing only. No UA-DETRAC precision/recall, MOTA, IDF1 or counting-error figures are claimed; run a documented evaluation before reporting metrics.
