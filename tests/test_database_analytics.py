from src.database.repository import Repository
from src.analytics.service import Analytics
def test_schema_and_empty_analytics(tmp_path):
    repo=Repository(tmp_path/'test.db')
    answer=Analytics(repo).answer_data('show vehicle classes')
    assert answer['metric']=='vehicle_classes' and answer['classes']==[]
