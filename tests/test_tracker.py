from src.tracking.iou_tracker import IoUTracker
def d(x): return {'bbox':(x,0,x+20,20),'class_name':'car','confidence':.9}
def test_track_id_continuity():
    t=IoUTracker(.2,2); a=t.update([d(0)])[0].track_id; b=t.update([d(2)])[0].track_id; assert a==b
def test_track_expires():
    t=IoUTracker(.2,0); t.update([d(0)]); assert t.update([])==[]
