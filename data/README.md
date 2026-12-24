# Dataset handling (UA-DETRAC)

The original UA-DETRAC dataset is intentionally **not included** in this repository. Download it from the official project page: https://detrac-db.rit.albany.edu/ . Review the site's current terms, registration and permitted research/commercial use before downloading or redistributing any portion. A commonly referenced dataset paper is: Wen et al., “UA-DETRAC: A New Benchmark and Protocol for Multi-Object Detection and Tracking,” arXiv:1511.04136, https://arxiv.org/abs/1511.04136 .

## Local preparation
1. Create `data/raw/` locally.
2. Download the dataset through the official page and extract the videos/annotations under `data/raw/`, retaining their original split structure.
3. Run `python -m scripts.prepare_dataset --root data/raw` to create `data/manifest.json`.
4. Inspect a video: `python scripts/inspect_video.py path/to/video.avi`.
5. Extract one frame every 30 frames: `python scripts/extract_frames.py path/to/video.avi --every 30 --out data/frames`.
6. Configure normalized line/polygon coordinates in `.env` and run the pipeline.

Do not commit `data/raw/`, extracted frames, large videos, model weights, database files or credentials. Check dataset license/terms before sharing any small sample. The repository contains no original UA-DETRAC media.
