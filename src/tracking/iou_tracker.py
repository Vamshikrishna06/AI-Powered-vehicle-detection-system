from dataclasses import dataclass, field
import numpy as np

def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2-x1) * max(0, y2-y1)
    area_a = max(0, a[2]-a[0]) * max(0, a[3]-a[1])
    area_b = max(0, b[2]-b[0]) * max(0, b[3]-b[1])
    return inter / (area_a + area_b - inter + 1e-9)

@dataclass
class Track:
    track_id: int
    bbox: tuple
    class_name: str
    confidence: float
    age: int = 0
    hits: int = 1
    history: list = field(default_factory=list)
    @property
    def centroid(self):
        x1,y1,x2,y2 = self.bbox
        return ((x1+x2)/2, (y1+y2)/2)

class IoUTracker:
    def __init__(self, threshold=0.3, max_age=12):
        self.threshold, self.max_age = threshold, max_age
        self.tracks, self.next_id = {}, 1
    def update(self, detections):
        unmatched = set(self.tracks)
        pairs = []
        for di, det in enumerate(detections):
            for tid, track in self.tracks.items():
                pairs.append((iou(track.bbox, det['bbox']), di, tid))
        used_dets = set()
        for score, di, tid in sorted(pairs, reverse=True):
            if score < self.threshold or di in used_dets or tid not in unmatched:
                continue
            det = detections[di]; track = self.tracks[tid]
            track.bbox, track.class_name, track.confidence = det['bbox'], det['class_name'], det['confidence']
            track.age = 0; track.hits += 1; track.history.append(track.centroid)
            unmatched.remove(tid); used_dets.add(di)
        for tid in list(unmatched):
            self.tracks[tid].age += 1
            if self.tracks[tid].age > self.max_age:
                del self.tracks[tid]
        for di, det in enumerate(detections):
            if di not in used_dets:
                t = Track(self.next_id, det['bbox'], det['class_name'], det['confidence'])
                t.history.append(t.centroid); self.tracks[self.next_id] = t; self.next_id += 1
        return list(self.tracks.values())
