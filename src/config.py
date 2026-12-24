from dataclasses import dataclass
import os
from dotenv import load_dotenv

load_dotenv()

def _point_list(value: str):
    return [tuple(map(float, pair.split(','))) for pair in value.split(';') if pair.strip()]

@dataclass
class Settings:
    detector_backend: str = os.getenv('DETECTOR_BACKEND', 'motion').lower()
    yolo_model: str = os.getenv('YOLO_MODEL', 'yolov8n.pt')
    confidence: float = float(os.getenv('CONFIDENCE', '0.35'))
    iou_match_threshold: float = float(os.getenv('IOU_MATCH_THRESHOLD', '0.30'))
    max_track_age: int = int(os.getenv('MAX_TRACK_AGE', '12'))
    count_line: tuple = tuple(map(float, os.getenv('COUNT_LINE', '0.1,0.55,0.9,0.55').split(',')))
    parking_polygon: list = None
    monitored_region: list = None
    db_path: str = os.getenv('DB_PATH', 'traffic.db')
    def __post_init__(self):
        self.parking_polygon = _point_list(os.getenv('PARKING_POLYGON', '0.65,0.15;0.95,0.15;0.95,0.45;0.65,0.45'))
        self.monitored_region = _point_list(os.getenv('MONITORED_REGION', '0.05,0.1;0.45,0.1;0.45,0.45;0.05,0.45'))

settings = Settings()
