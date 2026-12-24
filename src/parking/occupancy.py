import cv2
import numpy as np

def inside_polygon(point, polygon):
    if not polygon: return False
    contour = np.asarray(polygon, dtype='float32')
    return cv2.pointPolygonTest(contour, (float(point[0]), float(point[1])), False) >= 0

class ParkingOccupancy:
    """Estimate occupied tracked objects in a configured parking polygon."""
    def __init__(self, polygon): self.polygon = polygon
    def count(self, tracks): return sum(inside_polygon(t.centroid, self.polygon) for t in tracks)
