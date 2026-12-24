from types import SimpleNamespace
from src.parking.occupancy import inside_polygon, ParkingOccupancy
from src.entry_exit.region_monitor import RegionMonitor
def test_polygon_membership_and_occupancy():
    poly=[(0,0),(10,0),(10,10),(0,10)]
    t=SimpleNamespace(track_id=1,centroid=(5,5))
    assert inside_polygon(t.centroid,poly)
    assert ParkingOccupancy(poly).count([t])==1
def test_region_entry_exit():
    m=RegionMonitor([(0,0),(10,0),(10,10),(0,10)])
    t=SimpleNamespace(track_id=2,centroid=(5,5)); assert m.update(t)=='entry'
    assert m.update(t) is None
    t.centroid=(20,20); assert m.update(t)=='exit'
