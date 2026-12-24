def side_of_line(point, line):
    x, y = point; x1, y1, x2, y2 = line
    value = (x2-x1)*(y-y1) - (y2-y1)*(x-x1)
    return 1 if value > 0 else (-1 if value < 0 else 0)

class LineCounter:
    """Count the first side transition for each track ID."""
    def __init__(self, line):
        self.line = line; self.previous = {}; self.counts = {'A_to_B': 0, 'B_to_A': 0}; self.seen = set()
    def update(self, track):
        side = side_of_line(track.centroid, self.line); tid = track.track_id
        old = self.previous.get(tid); self.previous[tid] = side
        if old is not None and side and old and old != side and tid not in self.seen:
            direction = 'A_to_B' if old < side else 'B_to_A'
            self.counts[direction] += 1; self.seen.add(tid); return direction
        return None
