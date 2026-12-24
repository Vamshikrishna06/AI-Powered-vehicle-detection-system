import argparse, time, cv2
from .config import settings
from src.detection.vehicle_detector import VehicleDetector
from src.tracking.iou_tracker import IoUTracker
from src.counting.line_counter import LineCounter
from src.entry_exit.region_monitor import RegionMonitor
from src.parking.occupancy import inside_polygon
from src.database.repository import Repository

def scale_line(line, w, h): return (line[0]*w,line[1]*h,line[2]*w,line[3]*h)
def scale_polygon(poly,w,h): return [(x*w,y*h) for x,y in poly]

def process_video(video, db_path, output=None, display=False):
    cap=cv2.VideoCapture(video)
    if not cap.isOpened(): raise RuntimeError(f'Cannot open video: {video}')
    fps=cap.get(cv2.CAP_PROP_FPS) or 25.0; w=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); h=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer=None
    if output: writer=cv2.VideoWriter(output,cv2.VideoWriter_fourcc(*'mp4v'),fps,(w,h))
    detector=VehicleDetector(settings.detector_backend,settings.yolo_model,settings.confidence)
    tracker=IoUTracker(settings.iou_match_threshold,settings.max_track_age); repo=Repository(db_path)
    line=scale_line(settings.count_line,w,h); parking=scale_polygon(settings.parking_polygon,w,h); region=RegionMonitor(scale_polygon(settings.monitored_region,w,h)); counter=LineCounter(line)
    frame_no=0; start=time.time()
    try:
        while True:
            ok,frame=cap.read()
            if not ok: break
            frame_no+=1; ts=frame_no/fps
            tracks=tracker.update(detector.detect(frame)); occupied=0
            for t in tracks:
                repo.detection(ts,frame_no,t)
                if inside_polygon(t.centroid,parking): occupied+=1
                direction=counter.update(t)
                if direction: repo.line_count(ts,frame_no,t.track_id,direction)
                event=region.update(t)
                if event: repo.region(ts,frame_no,t.track_id,event)
                x1,y1,x2,y2=map(int,t.bbox); cv2.rectangle(frame,(x1,y1),(x2,y2),(40,220,40),2)
                cv2.putText(frame,f'ID {t.track_id} {t.class_name}',(x1,max(20,y1-7)),cv2.FONT_HERSHEY_SIMPLEX,.5,(40,220,40),1)
            repo.parking(ts,frame_no,occupied)
            cv2.line(frame,(int(line[0]),int(line[1])),(int(line[2]),int(line[3])),(0,0,255),2)
            if writer: writer.write(frame)
            if display:
                cv2.imshow('Vehicle analytics (q to quit)',frame)
                if cv2.waitKey(1)&0xFF==ord('q'): break
    finally:
        cap.release()
        if writer: writer.release()
        cv2.destroyAllWindows()
    return {'frames_processed':frame_no,'duration_seconds':round(frame_no/fps,2),'wall_time_seconds':round(time.time()-start,2),'line_counts':counter.counts}

def main():
    p=argparse.ArgumentParser(description='Vehicle detection and traffic analytics')
    p.add_argument('--video',required=True); p.add_argument('--db',default=settings.db_path); p.add_argument('--output'); p.add_argument('--display',action='store_true'); a=p.parse_args()
    print(process_video(a.video,a.db,a.output,a.display))
if __name__=='__main__': main()
