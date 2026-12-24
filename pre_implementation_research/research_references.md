# Pre-implementation research notes

This document records the technical basis and design choices for the implementation. Links were selected as primary project/documentation references; verify current versions and dataset access terms before a formal submission.

## Dataset and traffic video
- UA-DETRAC benchmark: https://detrac-db.rit.albany.edu/ — traffic surveillance benchmark with video sequences and vehicle annotations. Use official annotation splits for reproducible evaluation; do not infer accuracy from a demo video.
- Wen et al., “UA-DETRAC: A New Benchmark and Protocol for Multi-Object Detection and Tracking,” Computer Vision and Image Understanding (2015): https://doi.org/10.1016/j.cviu.2015.06.001 — benchmark motivation and evaluation protocol.

## Detection
- Ultralytics YOLO documentation: https://docs.ultralytics.com/ — model inference and result interfaces. The code filters common COCO vehicle labels and keeps model confidence with each detection.
- OpenCV documentation: https://docs.opencv.org/ — background subtraction and contour extraction used for a no-model motion fallback. Motion blobs are not semantically verified vehicles.

## Tracking
- SORT: Bewley et al., “Simple Online and Realtime Tracking,” ICIP 2016: https://arxiv.org/abs/1602.00763 — online tracking baseline and association context.
- ByteTrack: Zhang et al., ECCV 2022: https://arxiv.org/abs/2110.06864 — stronger association approach for future replacement.
- This repository implements greedy IoU association, not SORT, ByteTrack, or Deep SORT. It is intentionally transparent and suitable for a baseline assignment, but can switch IDs during occlusion or crowded scenes.

## Storage and conversational analytics
- Python sqlite3: https://docs.python.org/3/library/sqlite3.html — local relational persistence.
- OpenRouter documentation: https://openrouter.ai/docs — OpenAI-compatible chat completions endpoint and access to multiple model providers. The project defaults to `openrouter/free`, which routes requests to an available free model. Query selection and SQL remain deterministic and allow-listed in `analytics/service.py`; the model receives only retrieved results and cannot run database queries.

## Security and reliability
- OWASP Top 10 for LLM Applications: https://owasp.org/www-project-top-10-for-large-language-model-applications/ — prompt injection, excessive agency, and output trust considerations. The chatbot limits the LLM to a wording role and falls back to JSON.
- OpenCV VideoCapture documentation: https://docs.opencv.org/4.x/dd/d43/tutorial_py_video_display.html — video reading and frame processing.

## Design rationale
A modular pipeline separates detector, tracker, event logic, persistence, and question answering. Normalized geometry in `.env` makes virtual lines and regions portable across resolutions. SQLite provides a zero-service local database for a take-home demonstration; a production deployment could replace `Repository` with PostgreSQL while preserving the interface. The system stores per-frame observations, which enables simple aggregates but increases database volume; production deployments should batch writes and define retention policies.


## Implementation choices and caveats
- OpenCV VideoCapture and background subtraction provide video ingestion and a non-semantic motion baseline: https://docs.opencv.org/
- Ultralytics YOLO provides an optional pretrained detector backend: https://docs.ultralytics.com/ . COCO class coverage does not imply a dedicated van class.
- Greedy IoU association is a compact baseline; ByteTrack is a stronger tracking reference: https://arxiv.org/abs/2110.06864 .
- SQLite provides a local embedded relational store: https://www.sqlite.org/docs.html .
- OpenRouter is optional and is used only to phrase database-derived results: https://openrouter.ai/docs . Free model availability and request limits can change; see https://openrouter.ai/collections/free-models .
- UA-DETRAC benchmark paper: https://arxiv.org/abs/1511.04136 ; official dataset page: https://detrac-db.rit.albany.edu/ .
