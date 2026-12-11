"""Tests for the diagnostics module."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from extremeweatherbench import diagnostics, utils

LATS = [10.0, 40.0, 70.0]
LONS = [0.0, 1.0]
INIT_TIMES = pd.date_range("2021-06-20", periods=2, freq="1D")
LEAD_TIMES = pd.to_timedelta([0, 24, 48], unit="h")
VALID_TIMES = pd.date_range("2021-06-20", periods=4, freq="1D")


def _latitude_field(**dims) -> xr.DataArray:
    """A field whose value at each grid point is its latitude."""
    lat = xr.DataArray(LATS, dims="latitude", coords={"latitude": LATS})
    return lat.expand_dims(**dims, longitude=LONS).copy()


def _forecast(members: int | None = None) -> xr.DataArray:
    """A forecast as case subsetting returns it, padded to lead_time x valid_time."""
    field = _latitude_field(init_time=INIT_TIMES, lead_time=LEAD_TIMES)
    if members:
        field = field.expand_dims(ensemble_member=range(members)).copy()
    mask = np.ones((len(INIT_TIMES), len(LEAD_TIMES)), dtype=bool)
    ds = field.to_dataset(name="t2m").assign_coords(
        valid_time_mask=(("init_time", "lead_time"), mask)
    )
    return utils.convert_init_time_to_valid_time(ds)["t2m"]


def _target() -> xr.DataArray:
    return _latitude_field(valid_time=VALID_TIMES).transpose(
        "valid_time", "latitude", "longitude"
    )


class TestRegionalMean:
    """Test the RegionalMean diagnostic."""

    def test_coslat_weighting(self):
        """Test grid cells are weighted by the cosine of their latitude."""
        fc, tg = diagnostics.RegionalMean().compute(_forecast(), _target())

        weights = np.cos(np.deg2rad(LATS))
        expected = np.sum(weights * LATS) / np.sum(weights)
        np.testing.assert_allclose(fc.values, expected)
        np.testing.assert_allclose(tg.values, expected)

    def test_no_weighting(self):
        """Test weighting="none" gives a plain mean."""
        fc, tg = diagnostics.RegionalMean(weighting="none").compute(
            _forecast(), _target()
        )

        np.testing.assert_allclose(fc.values, 40.0)
        np.testing.assert_allclose(tg.values, 40.0)

    def test_custom_weights(self):
        """Test a weights DataArray replaces the built-in weighting."""
        weights = xr.DataArray(
            [0.0, 0.0, 1.0], dims="latitude", coords={"latitude": LATS}
        )

        fc, tg = diagnostics.RegionalMean(weighting=weights).compute(
            _forecast(), _target()
        )

        np.testing.assert_allclose(fc.values, 70.0)
        np.testing.assert_allclose(tg.values, 70.0)

    def test_only_real_forecast_pairs_with_init_time(self):
        """Test the lead_time x valid_time padding is dropped and init_time is back."""
        fc, tg = diagnostics.RegionalMean().compute(_forecast(), _target())

        assert fc.dims == ("sample",)
        assert fc.sizes["sample"] == len(INIT_TIMES) * len(LEAD_TIMES)
        assert not fc.isnull().any()
        np.testing.assert_array_equal(
            fc["init_time"].values, (fc["valid_time"] - fc["lead_time"]).values
        )
        assert set(pd.DatetimeIndex(fc["init_time"].values)) == set(INIT_TIMES)
        assert tg.dims == ("valid_time",)
        assert "valid_time_mask" not in fc.coords

    def test_points_missing_on_either_side_are_dropped(self):
        """Test forecast and target are averaged over the same valid points."""
        forecast = _forecast()
        target = _target()
        # The forecast has no data at 70N (an ocean mask, say), the target misses a cell
        forecast.loc[{"latitude": 70.0}] = np.nan
        target.loc[{"latitude": 10.0, "longitude": 0.0}] = np.nan

        fc, tg = diagnostics.RegionalMean(weighting="none").compute(forecast, target)

        # Only (10N, 1E), (40N, 0E) and (40N, 1E) have data on both sides
        np.testing.assert_allclose(fc.values, 30.0)
        np.testing.assert_allclose(tg.values, 30.0)

    def test_ensemble_members_are_kept(self):
        """Test extra dims such as ensemble_member pass through the reduction."""
        fc, tg = diagnostics.RegionalMean().compute(_forecast(members=3), _target())

        assert fc.sizes["ensemble_member"] == 3
        assert set(fc.dims) == {"sample", "ensemble_member"}
        assert tg.dims == ("valid_time",)

    def test_station_points_are_weighted_equally(self):
        """Test station targets are averaged without cos-lat weights."""
        coords = {
            "valid_time": VALID_TIMES[:2],
            "latitude": ("location", [10.0, 70.0]),
            "longitude": ("location", [0.0, 1.0]),
        }
        target = xr.DataArray(
            [[10.0, 70.0]] * 2, dims=("valid_time", "location"), coords=coords
        )
        # No valid_time_mask, so real pairs are found from the data instead
        forecast = target.expand_dims(lead_time=LEAD_TIMES[:1]).copy()

        fc, tg = diagnostics.RegionalMean().compute(forecast, target)

        np.testing.assert_allclose(fc.values, 40.0)
        np.testing.assert_allclose(tg.values, 40.0)

    def test_no_shared_valid_times_gives_empty_series(self):
        """Test a forecast that never overlaps the target gives empty series."""
        target = _target().assign_coords(
            valid_time=pd.date_range("2030-01-01", periods=len(VALID_TIMES), freq="1D")
        )

        fc, tg = diagnostics.RegionalMean().compute(_forecast(), target)

        assert fc.sizes["sample"] == 0
        assert tg.sizes["valid_time"] == 0

    def test_unknown_weighting_raises(self):
        """Test an unknown weighting option is rejected."""
        with pytest.raises(ValueError, match="Unknown weighting"):
            diagnostics.RegionalMean(weighting="area")  # type: ignore[arg-type]

    def test_forecast_without_valid_time_raises(self):
        """Test a forecast still on init_time x lead_time is rejected."""
        forecast = _latitude_field(init_time=INIT_TIMES, lead_time=LEAD_TIMES)

        with pytest.raises(ValueError, match="lead_time"):
            diagnostics.RegionalMean().compute(forecast, _target())
