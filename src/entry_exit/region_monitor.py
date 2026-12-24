from src.parking.occupancy import inside_polygon

class RegionMonitor:
    """Emit entry/exit transitions for tracked centroids in a polygon."""
    def __init__(self, polygon): self.polygon, self.inside = polygon, set()
    def update(self, track):
        now = inside_polygon(track.centroid, self.polygon); tid = track.track_id
        if now and tid not in self.inside: self.inside.add(tid); return 'entry'
        if not now and tid in self.inside: self.inside.remove(tid); return 'exit'
        return None
