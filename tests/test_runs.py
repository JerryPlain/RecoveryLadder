"""Finding a run by its whole tag, and the intervals of a success rate."""
import pytest

from recoveryladder import stats
from recoveryladder.runs import Run, find_run, rows_of


def test_a_run_is_found_by_its_whole_tag(tmp_path):
    for name in ("2026-10-06_215003_dry_t0", "2026-10-06_t0", "2026-10-06_t01"):
        (tmp_path / name).mkdir()
    assert find_run(tmp_path, "t0").name == "2026-10-06_t0" and find_run(tmp_path, "dry_t0").name == "2026-10-06_215003_dry_t0"
    (tmp_path / "2026-10-07_t0").mkdir()
    for tag in ("t", "t0"):                                                # none, and two
        with pytest.raises(FileNotFoundError):
            find_run(tmp_path, tag)


def test_rows_come_back_as_text(tmp_path):
    run = Run.__new__(Run)
    run.dir = tmp_path
    (tmp_path / "tables").mkdir()
    run.save_rows("episodes", [{"name": "a", "success": True, "stopped": None}, {"name": "b", "success": False, "stopped": 13}])
    assert rows_of(tmp_path) == [{"name": "a", "success": "True", "stopped": ""}, {"name": "b", "success": "False", "stopped": "13"}]


def test_the_interval_holds_the_rate():
    low, high = stats.wilson(40, 60)
    assert 0.53 < low < 40 / 60 < high < 0.78 and stats.wilson(0, 60)[0] == 0
