"""Prepare a local UA-DETRAC extraction without redistributing source data.

1) Download data from the official UA-DETRAC page (see data/README.md).
2) Extract archives under data/raw/ while preserving the original split folders.
3) This script inventories video files and optionally extracts reproducible frames.
"""
import argparse, json
from pathlib import Path
VIDEO_EXTS={'.avi','.mp4','.mov'}
p=argparse.ArgumentParser(); p.add_argument('--root',default='data/raw'); p.add_argument('--manifest',default='data/manifest.json'); a=p.parse_args()
root=Path(a.root); files=sorted(str(x) for x in root.rglob('*') if x.suffix.lower() in VIDEO_EXTS) if root.exists() else []
Path(a.manifest).parent.mkdir(parents=True,exist_ok=True)
Path(a.manifest).write_text(json.dumps({'dataset_root':str(root),'video_count':len(files),'videos':files},indent=2))
print(f'Found {len(files)} video files. Manifest: {a.manifest}')
