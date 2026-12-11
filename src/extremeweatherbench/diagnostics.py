"""Diagnostics: forecast and target series reduced over a case's region.

Metrics reduce a forecast against its target to a score. Diagnostics return the reduced
series themselves, such as a case's area-averaged 2 m temperature per init time, lead
time and ensemble member, next to the matching target series.
"""

import dataclasses
from typing import Literal, cast

import numpy as np
import pandas as pd
import xarray as xr

from extremeweatherbench import utils

# Coordinates the case pipeline adds for its own bookkeeping
_INTERNAL_COORDS = (
    "valid_time_mask",
    "spatial_ref",
    "ingested_forecast_length",
    "expected_forecast_length",
)


@dataclasses.dataclass
class RegionalMean:
    """Mean of the forecast and the target over the valid points they share.

    Attributes:
        weighting: "coslat" weights grid cells by the cosine of their latitude, "none"
            weights them equally, and a DataArray gives custom weights. Station points
            are weighted equally unless custom weights are given.
    """

    weighting: Literal["coslat", "none"] | xr.DataArray = "coslat"

    def __post_init__(self):
        if not isinstance(self.weighting, xr.DataArray) and self.weighting not in (
            "coslat",
            "none",
        ):
            raise ValueError(
                f"Unknown weighting '{self.weighting}'. "
                "Expected 'coslat', 'none' or a DataArray."
            )

    def compute(
        self, forecast: xr.DataArray, target: xr.DataArray
    ) -> tuple[xr.DataArray, xr.DataArray]:
        """Reduce an aligned forecast and target to regional series.

        Args:
            forecast: Aligned forecast with ``lead_time`` and ``valid_time`` dims, as
                case subsetting produces it.
            target: Aligned target with a ``valid_time`` dim.

        Returns:
            The forecast series on a ``sample`` dim of the valid (init_time,
            lead_time) pairs, with ``init_time``, ``lead_time`` and ``valid_time``
            coords, and the target series on ``valid_time``. Extra dims such as
            ``ensemble_member`` are kept.
        """
        forecast = _valid_forecast_pairs(utils.maybe_densify_dataarray(forecast))
        target = utils.maybe_densify_dataarray(target)

        point_dim = None
        if utils.infer_spatial_layout(target) == "points":
            point_dim = utils._point_dim_name(target)
        if point_dim is not None:
            spatial_dims = [point_dim]
        else:
            spatial_dims = [
                str(d)
                for d in utils._lat_lon_names(target)
                if d is not None and d in target.dims
            ]

        forecast, target = _mask_to_shared_points(forecast, target, spatial_dims)
        weights = self._weights(target, is_grid=point_dim is None)
        forecast_series = _reduce(forecast, spatial_dims, weights)
        target_series = _reduce(target, spatial_dims, weights)
        return forecast_series, target_series

    def _weights(self, da: xr.DataArray, is_grid: bool) -> xr.DataArray | None:
        if isinstance(self.weighting, xr.DataArray):
            return self.weighting
        lat_name, _ = utils._lat_lon_names(da)
        if self.weighting == "coslat" and is_grid and lat_name is not None:
            return np.cos(np.deg2rad(da[lat_name])).clip(min=0)
        return None


def _valid_forecast_pairs(forecast: xr.DataArray) -> xr.DataArray:
    """Keep only the real (lead_time, valid_time) pairs and add their init_time."""
    if not {"lead_time", "valid_time"} <= set(forecast.dims):
        raise ValueError(
            "forecast needs 'lead_time' and 'valid_time' dims, got "
            f"{tuple(forecast.dims)}"
        )
    if "valid_time_mask" in forecast.coords:
        stacked = cast(xr.DataArray, utils.stack_valid_time_pairs(forecast))
    else:
        # Without the pipeline's mask, a pair is real if it holds any data
        stacked = forecast.stack(sample=("lead_time", "valid_time"))
        other_dims = [d for d in stacked.dims if d != "sample"]
        has_data = (
            stacked.notnull().any(other_dims) if other_dims else stacked.notnull()
        )
        stacked = stacked.isel(sample=np.flatnonzero(has_data.values))

    stacked = stacked.reset_index("sample")
    lead_time = pd.to_timedelta(
        utils._lead_time_as_timedelta(stacked["lead_time"]).values
    )
    valid_time = pd.to_datetime(stacked["valid_time"].values)
    return stacked.assign_coords(
        sample=np.arange(stacked.sizes["sample"]),
        init_time=("sample", valid_time - lead_time),
        lead_time=("sample", lead_time),
        valid_time=("sample", valid_time),
    )


def _mask_to_shared_points(
    forecast: xr.DataArray, target: xr.DataArray, spatial_dims: list[str]
) -> tuple[xr.DataArray, xr.DataArray]:
    """Keep the valid times both share, and the points with data on both sides."""
    shared_times = np.intersect1d(forecast["valid_time"], target["valid_time"])
    forecast = forecast.isel(
        sample=np.flatnonzero(np.isin(forecast["valid_time"], shared_times))
    )
    target = target.sel(valid_time=shared_times)
    if shared_times.size == 0:
        return forecast, target

    # A point counts only if every ensemble member (or other extra dim) has data
    fc_extra = [d for d in forecast.dims if d not in [*spatial_dims, "sample"]]
    tg_extra = [d for d in target.dims if d not in [*spatial_dims, "valid_time"]]
    fc_valid = forecast.notnull().all(fc_extra)
    tg_valid = target.notnull().all(tg_extra)

    forecast = forecast.where(
        fc_valid & tg_valid.sel(valid_time=forecast["valid_time"])
    )
    fc_valid_at_time = fc_valid.groupby("valid_time").all("sample")
    target = target.where(tg_valid & fc_valid_at_time)
    return forecast, target


def _reduce(
    da: xr.DataArray, spatial_dims: list[str], weights: xr.DataArray | None
) -> xr.DataArray:
    if weights is None:
        reduced = da.mean(spatial_dims, skipna=True)
    else:
        reduced = da.weighted(weights.fillna(0)).mean(spatial_dims, skipna=True)
    return reduced.drop_vars([c for c in _INTERNAL_COORDS if c in reduced.coords])
