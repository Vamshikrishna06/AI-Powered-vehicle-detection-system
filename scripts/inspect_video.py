import argparse, cv2
p=argparse.ArgumentParser(); p.add_argument('video'); a=p.parse_args()
c=cv2.VideoCapture(a.video)
if not c.isOpened(): raise SystemExit(f'Cannot open {a.video}')
print({'fps':c.get(cv2.CAP_PROP_FPS),'frames':c.get(cv2.CAP_PROP_FRAME_COUNT),'width':c.get(cv2.CAP_PROP_FRAME_WIDTH),'height':c.get(cv2.CAP_PROP_FRAME_HEIGHT)})
c.release()
