import cv2

VEHICLE_NAMES = {'car', 'motorcycle', 'bus', 'truck', 'van'}

class VehicleDetector:
    def __init__(self, backend='motion', model_path='yolov8n.pt', confidence=0.35):
        self.backend = backend
        self.confidence = confidence
        self.model = None
        self.bg = None
        if backend == 'yolo':
            try:
                from ultralytics import YOLO
            except ImportError as exc:
                raise RuntimeError('Install ultralytics to use DETECTOR_BACKEND=yolo') from exc
            self.model = YOLO(model_path)
        elif backend == 'motion':
            self.bg = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=32, detectShadows=False)
        else:
            raise ValueError(f'Unknown detector backend: {backend}')

    def detect(self, frame):
        h, w = frame.shape[:2]
        results = []
        if self.backend == 'yolo':
            allowed = VEHICLE_NAMES
            for box in self.model(frame, verbose=False, conf=self.confidence)[0].boxes:
                cls_id = int(box.cls[0])
                name = self.model.names.get(cls_id, str(cls_id))
                if name not in allowed:
                    continue
                x1, y1, x2, y2 = map(float, box.xyxy[0].tolist())
                results.append({'bbox': (x1, y1, x2, y2), 'class_name': name, 'confidence': float(box.conf[0])})
        else:
            mask = self.bg.apply(frame)
            mask = cv2.medianBlur(mask, 5)
            mask = cv2.threshold(mask, 200, 255, cv2.THRESH_BINARY)[1]
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for contour in contours:
                x, y, bw, bh = cv2.boundingRect(contour)
                if bw * bh < 900 or bw < 18 or bh < 18:
                    continue
                results.append({'bbox': (float(x), float(y), float(x+bw), float(y+bh)), 'class_name': 'motion_object', 'confidence': 0.5})
        return results
