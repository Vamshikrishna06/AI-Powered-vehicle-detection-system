from types import SimpleNamespace
from src.counting.line_counter import LineCounter
def test_line_crossing_counted_once():
    c=LineCounter((0,0,10,0))
    t=SimpleNamespace(track_id=1,centroid=(5,-1))
    assert c.update(t) is None
    t.centroid=(5,1); assert c.update(t)=='A_to_B'
    t.centroid=(5,-1); assert c.update(t) is None
    assert c.counts['A_to_B']==1
