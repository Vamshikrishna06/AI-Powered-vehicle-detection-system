import argparse
from pathlib import Path
import cv2
p=argparse.ArgumentParser(); p.add_argument('video'); p.add_argument('--out',default='data/frames'); p.add_argument('--every',type=int,default=30); a=p.parse_args()
out=Path(a.out); out.mkdir(parents=True,exist_ok=True); cap=cv2.VideoCapture(a.video)
if not cap.isOpened(): raise SystemExit(f'Cannot open {a.video}')
i=saved=0
while True:
    ok,frame=cap.read()
    if not ok: break
    if i % max(1,a.every)==0: cv2.imwrite(str(out/f'frame_{i:06d}.jpg'),frame); saved+=1
    i+=1
cap.release(); print(f'Processed {i} frames; saved {saved} frames to {out}')
