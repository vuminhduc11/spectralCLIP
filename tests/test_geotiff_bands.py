"""read_scene refuses a per-band directory that lacks bands the model reads (e.g. a 4-band PlanetScope-like product)."""

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from spectralclip.serve.geotiff import read_scene


def _write_bands(d, names):
    for n in names:
        with rasterio.open(d / f"{n}.tif", "w", driver="GTiff", width=8, height=8, count=1, dtype="uint16",
                           crs="EPSG:32648", transform=from_origin(600000, 2300000, 10, 10)) as dst:
            dst.write(np.full((1, 8, 8), 1000, np.uint16))


def test_planet_like_four_bands_are_refused(tmp_path):
    _write_bands(tmp_path, ["B02", "B03", "B04", "B08"])
    with pytest.raises(ValueError, match="B11"):
        read_scene(tmp_path)


def test_only_atmospheric_bands_may_be_missing(tmp_path):
    _write_bands(tmp_path, ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"])
    arr, _, _ = read_scene(tmp_path)
    assert arr.shape == (12, 8, 8)
    assert arr[0].max() == 0 and arr[9].max() == 0  # B01, B09 absent -> zeros; the model does not read them


def test_feature_collection_csv_one_row_per_tile():
    from spectralclip.serve.geotiff import feature_collection_csv

    ring = [[106.0, 20.0], [106.01, 20.0], [106.01, 20.01], [106.0, 20.01], [106.0, 20.0]]
    feat = {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [ring]},
            "properties": {"labels": ["Arable land", "Inland waters"], "scores": {"Arable land": 0.9, "Inland waters": 0.6},
                           "dominant": "Arable land", "dominant_score": 0.9, "c_hat": 0.4, "mode": "S1+S2", "col": 0, "row": 120}}
    lines = feature_collection_csv({"type": "FeatureCollection", "features": [feat, feat]}).splitlines()
    assert lines[0].split(",")[-2:] == ["Arable land", "Inland waters"]
    assert len(lines) == 3
    row = lines[1].split(",")
    assert row[:4] == ["0", "120", "106.005", "20.005"] and row[8] == "Arable land;Inland waters"
