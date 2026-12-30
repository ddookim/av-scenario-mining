import importlib.util
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "fetch_sample", Path(__file__).parents[1] / "scripts" / "fetch_sample.py")
fetch_sample = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fetch_sample)

SID = "00010486-9a07-48ae-b493-cf4545855937"


def test_local_path_maps_valid_key(tmp_path):
    key = f"datasets/av2/motion-forecasting/val/{SID}/scenario_{SID}.parquet"
    assert fetch_sample.local_path(key, tmp_path) == tmp_path / SID / f"scenario_{SID}.parquet"


@pytest.mark.parametrize("key", [
    f"datasets/av2/motion-forecasting/val/../scenario_{SID}.parquet",
    f"datasets/av2/motion-forecasting/val/{SID}/../../etc.parquet",
    f"datasets/av2/motion-forecasting/val/{SID}/evil.sh",
])
def test_local_path_rejects_unexpected_key(tmp_path, key):
    with pytest.raises(ValueError):
        fetch_sample.local_path(key, tmp_path)
