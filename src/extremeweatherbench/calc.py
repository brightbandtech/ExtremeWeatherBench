import logging
from collections.abc import Sequence
from typing import Literal, overload

import numpy as np
import numpy.typing as npt
import shapely
import xarray as xr
from numba import float64, guvectorize, njit
from scipy import ndimage

from extremeweatherbench import utils
from extremeweatherbench.constants import (
    A_BOLTON,
    B_BOLTON,
    E0_BOLTON,
    EARTH_RADIUS_KM,
    EPSILON,
    GRAVITY,
    KELVIN_TO_CELSIUS,
    NS_PER_HOUR,
    Rd,
)

epsilon: float = EPSILON  # Ratio of molecular weights (H2O/dry air)
sat_press_0c: float = E0_BOLTON  # Saturation vapor pressure at 0°C (hPa)
g0: float = GRAVITY  # Standard gravity (m/s^2)
_ns_per_hour = NS_PER_HOUR
logger = logging.getLogger("extremeweatherbench.calc")
logger.setLevel(logging.INFO)


def convert_from_cartesian_to_latlon(
    input_point: np.ndarray | tuple[float, float],
    latitude: xr.DataArray,
    longitude: xr.DataArray,
) -> tuple[float, float]:
    """Convert point from cartesian coordinate system to lat/lon.

    Args:
        input_point: Point as tuple (y, x) in cartesian system
        latitude: Latitude DataArray
        longitude: Longitude DataArray

    Returns:
        Tuple (latitude, longitude) in degrees
    """
    lat_idx = int(input_point[0])
    lon_idx = int(input_point[1])
    return (
        latitude.isel(latitude=lat_idx).values,
        longitude.isel(longitude=lon_idx).values,
    )


def mixing_ratio(
    partial_pressure: float | npt.NDArray, total_pressure: float | npt.NDArray
) -> float | npt.NDArray[np.float64]:
    r"""Calculate the mixing ratio of water vapor in air.

    Uses the formula: $w = (\epsilon * e) / (p - e)$ where $\epsilon \approx
    0.622$; the code uses the unrounded ratio in ``constants.EPSILON``.

    Args:
        partial_pressure: Water vapor partial pressure in hPa.
        total_pressure: Total atmospheric pressure in hPa.

    Returns:
        numpy.ndarray: Mixing ratio in kg/kg (dimensionless).

    Notes:
        - Mixing ratio is approximately constant with height for unsaturated air
        - Values typically range from 0 to ~0.025 kg/kg in the atmosphere
        - ε (epsilon) ≈ 0.622 is the ratio of molecular weights (H2O/dry air)
    """
    # Suppress warnings for this specific calculation
    with np.errstate(divide="ignore", invalid="ignore"):
        return epsilon * partial_pressure / (total_pressure - partial_pressure)


def saturation_vapor_pressure(
    temperature: float | npt.NDArray,
) -> npt.NDArray[np.float64]:
    r"""Calculate saturation vapor pressure using the Clausius-Clapeyron equation.

    Uses the Magnus formula approximation which is accurate for temperatures
    between -40°C and +50°C. Formula:

    $$e_ = 6.112 \times \exp\left(\frac{17.67*T}{T+243.5}\right)$$

    Args:
        temperature: Temperature values in Celsius (can be scalar or array).

    Returns:
        numpy.ndarray: Saturation vapor pressure values in hPa.

    Notes:
        - Based on the Magnus formula which is accurate within ±0.1% for typical
          atmospheric temperatures
        - Saturation vapor pressure increases exponentially with temperature
        - At 0°C: ~6.11 hPa, at 20°C: ~23.4 hPa, at 30°C: ~42.4 hPa
    """
    # Suppress overflow warnings for this calculation
    with np.errstate(over="ignore", invalid="ignore"):
        return sat_press_0c * np.exp(A_BOLTON * temperature / (temperature + B_BOLTON))


def saturation_mixing_ratio(
    pressure: float | npt.NDArray, temperature: float | npt.NDArray
) -> npt.NDArray[np.float64]:
    """Calculates the saturation mixing ratio of a parcel.

    Args:
        pressure: Pressure values in hPa
        temperature: Temperature values in C

    Returns:
        Saturation mixing ratio values in kg/kg
    """
    return mixing_ratio(saturation_vapor_pressure(temperature), pressure)


def haversine_distance(
    input_a: Sequence[float | xr.DataArray],
    input_b: Sequence[float | xr.DataArray],
    units: Literal["km", "kilometers", "deg", "degrees"] = "km",
) -> float | xr.DataArray:
    """Calculate the great-circle/haversine distance between two points on the Earth's
    surface.

    Args:
        input_a: The first point, represented as an ndarray of shape (2,n) in
            degrees lat/lon.
        input_b: The second point(s), represented as an ndarray of shape (2,n)
            in degrees lat/lon.

    Returns:
        The great-circle distance between the two points in kilometers.
    """
    # Convert to radians for calculations
    lat1 = np.radians(input_a[0])
    lon1 = np.radians(input_a[1])
    lat2 = np.radians(input_b[0])
    lon2 = np.radians(input_b[1])

    # Haversine formula for great circle distance
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    c = 2 * np.arcsin(np.sqrt(a))
    if units == "km" or units == "kilometers":
        return EARTH_RADIUS_KM * c
    elif units == "deg" or units == "degrees":
        return np.degrees(c)  # Convert back to degrees
    else:
        raise ValueError(f"Invalid units: {units}")


def great_circle_mask(
    ds: xr.Dataset, latlon_point: tuple[float, float], radius_degrees: float
) -> xr.DataArray:
    """Create a circular mask based on great circle distance for an xarray dataset.

    Args:
        ds: Dataset with 'latitude' and 'longitude' coordinates.
        latlon_point: Tuple containing (latitude, longitude) of the center point.
        radius_degrees: Radius in degrees of great circle distance.

    Returns:
        Boolean mask where True indicates points within the radius.
    """

    distance = haversine_distance(
        latlon_point, (ds.latitude, ds.longitude), units="deg"
    )
    # Create mask as xarray DataArray
    if isinstance(distance, xr.DataArray):
        mask = distance <= radius_degrees
    else:
        # If distance is a scalar, create a DataArray mask
        mask = xr.full_like(ds.latitude, distance <= radius_degrees, dtype=bool)

    return mask


def orography(ds: xr.Dataset) -> xr.DataArray:
    """Calculate the orography from the geopotential at the surface using ERA5.

    Args:
        ds: The potential xarray dataset to calculate the orography from.

    Returns:
        The orography as an xarray DataArray.
    """

    if "geopotential_at_surface" in ds.variables:
        return ds["geopotential_at_surface"].isel(time=0) / g0
    else:
        # Import inputs here to avoid circular import
        from extremeweatherbench import inputs

        era5 = xr.open_zarr(
            inputs.ARCO_ERA5_FULL_URI,
            chunks=None,
            storage_options={"token": "anon"},
        )
        return (
            era5.isel(time=1000000)["geopotential_at_surface"].sel(
                latitude=ds.latitude, longitude=ds.longitude
            )
            / g0
        )


def pressure_at_surface(orography_da: xr.DataArray) -> xr.DataArray:
    """Calculate the pressure at the surface, based on orography.

    The dataarray is orography (geopotential at the surface/g0).

    Args:
        orography_da: The orography dataarray.

    Returns:
        The pressure at the surface of the dataarray in Pa.
    """
    return 101325 * (1 - 2.25577e-5 * orography_da) ** 5.25579


def maybe_calculate_wind_speed(ds: xr.Dataset) -> xr.Dataset:
    """Maybe prepare wind data by computing wind speed.

    If the wind speed is not already present, it will be computed from the eastward
    and northward wind components (u and v). If the wind speed is already present, the
    dataset is returned as is.

    Args:
        ds: The dataset to prepare the wind data from.

    Returns:
        A dataset with the wind speed computed if it is not already present.
    """

    has_wind_speed = "surface_wind_speed" in ds.data_vars
    has_wind_components = (
        "surface_eastward_wind" in ds.data_vars
        and "surface_northward_wind" in ds.data_vars
    )

    # If we don't have wind speed but have components, compute it
    if not has_wind_speed and has_wind_components:
        ds["surface_wind_speed"] = np.hypot(
            ds["surface_eastward_wind"], ds["surface_northward_wind"]
        )

    return ds


def geopotential_thickness(
    da: xr.DataArray,
    top_level: int = 300,
    bottom_level: int = 500,
    geopotential: bool = False,
    pressure_dim: str = "level",
) -> xr.DataArray:
    """Generate the geopotential thickness from the geopotential heights. Defaults to
    geopotential height in meters.

    Args:
        da: The xarray DataArray to generate the geopotential thickness from.
        top_level: The pressure value of the top level to generate the
            geopotential thickness from in hPa.
        bottom_level: The pressure value of the bottom level to generate the
            geopotential thickness from in hPa.
        geopotential: Whether the input DataArray is geopotential height (in m) or
            geopotential (in m^2/s^2). Default is geopotential height.
        pressure_dim: The name of the pressure dimension. Default is "level".

    Returns:
        The geopotential thickness in meters as an xarray DataArray.
    """
    geopotential_heights = da.sel({pressure_dim: top_level})
    geopotential_height_bottom = da.sel({pressure_dim: bottom_level})
    if geopotential:
        geopotential_thickness = (
            geopotential_heights - geopotential_height_bottom
        ) / g0
    else:
        geopotential_thickness = geopotential_heights - geopotential_height_bottom
    geopotential_thickness.attrs = {
        "description": f"Geopotential thickness of {top_level} hPa and {bottom_level} hPa",
        "units": "m",
    }
    return geopotential_thickness


@guvectorize(
    [(float64[:], float64[:], float64[:])],
    "(n),(n)->()",
    nopython=True,
    target="cpu",
)
def _nantrapezoid_kernel(y, x, out):
    """1D nan-aware trapezoid integration kernel."""
    total = 0.0
    for i in range(len(y) - 1):
        y0 = y[i]
        y1 = y[i + 1]
        dx = x[i + 1] - x[i]
        # skip intervals where either endpoint is nan
        if not (np.isnan(y0) or np.isnan(y1)):
            total += dx * (y0 + y1) / 2.0
    out[()] = total


def nantrapezoid_nd(y, x):
    """
    Wrapper that moves the integration axis to last position,
    calls the guvectorize kernel, then returns result.

    y: (..., level, lat, lon)
    x: (level,) or same shape as y
    """

    return _nantrapezoid_kernel(y, x)


def nantrapezoid_pressure_levels(da: xr.DataArray):
    """Calculates the integral using the trapezoid rule for arrays with nans.

    Args:
        da: a DataArray with dimensions (time, latitude, longitude, level). Level units
            are in hPa.

    Returns a DataArray of the computed quantity integrated over the entire column.
    """

    # Chunk the level dimension to ensure successful dask parallelization
    da = da.chunk({"level": -1})
    # Convert levels to Pascals
    levels_pa = da["level"] * 100

    output = xr.apply_ufunc(
        nantrapezoid_nd,
        da,
        levels_pa,
        input_core_dims=[["level"], ["level"]],
        output_core_dims=[[]],
        dask="parallelized",
        output_dtypes=[float],
    )
    return output


@guvectorize(
    [(float64[:], float64[:], float64[:], float64, float64, float64[:])],
    "(n),(n),(n),(),()->(n)",
    nopython=True,
    target="cpu",
)
def _hypsometric_geopotential_kernel(t, q, p, p_msl, t_2m, out):
    """Geopotential on one column of pressure levels (hypsometric equation).

    Levels must be ordered from highest pressure (lowest level) upward. Starts
    at mean sea level (geopotential 0 at ``p_msl``) and adds each layer's
    thickness ``Rd * Tv_mean * ln(p_bottom / p_top)``, with ``Tv_mean`` the mean
    of the layer's end-point virtual temperatures and
    ``Tv = T * (1 + q * (1 / EPSILON - 1))`` for specific humidity ``q``. The layer from sea level to
    the lowest level uses the 2 m temperature (and the lowest level's humidity)
    at its bottom; if ``p_msl`` is lower than the lowest level's pressure,
    that level lies below sea level and its geopotential comes out negative,
    as in extrapolated reanalysis fields.
    """
    n = t.shape[0]
    coeff = 1.0 / EPSILON - 1.0  # ~0.608; Tv = T * (1 + coeff * q)
    tv_prev = t[0] * (1.0 + coeff * q[0])
    tv_sfc = t_2m * (1.0 + coeff * q[0])
    phi = Rd * 0.5 * (tv_sfc + tv_prev) * np.log(p_msl / p[0])
    out[0] = phi
    for k in range(1, n):
        tv = t[k] * (1.0 + coeff * q[k])
        phi += Rd * 0.5 * (tv_prev + tv) * np.log(p[k - 1] / p[k])
        out[k] = phi
        tv_prev = tv


def geopotential_from_temperature_and_humidity(
    air_temperature: xr.DataArray,
    specific_humidity: xr.DataArray,
    air_pressure_at_mean_sea_level: xr.DataArray,
    surface_air_temperature: xr.DataArray,
    level_dim: str = "level",
) -> xr.DataArray:
    """Derive geopotential on pressure levels by hypsometric integration.

    For forecasts that publish temperature and humidity on pressure levels but
    no geopotential (needed for tropical cyclone tracking and CAPE). Integrates
    upward from mean sea level using virtual temperature
    ``Tv = T * (1 + q * (1 / epsilon - 1))`` with specific humidity ``q``
    (exact for moist air without condensate); a Numba column kernel applied
    lazily with ``xr.apply_ufunc``, so dask inputs stay lazy.

    Layer thicknesses (e.g. the 300-500 hPa thickness the TC tracker uses,
    and the level spacing CAPE integrates over) depend only on the layer's
    virtual temperature and are accurate to the trapezoid in ln(p).

    Note:
        Integration starts from mean sea level (geopotential 0 at
        ``air_pressure_at_mean_sea_level``), so over high terrain absolute
        geopotential inherits the error of the sea-level reduction and the
        2 m temperature used for the sub-surface layer. Against ERA5, 500 hPa
        geopotential height derived this way has an RMSE of about 69 m (up to
        about 208 m where orography exceeds 1500 m); layer thicknesses are
        unaffected.

    Args:
        air_temperature: Temperature on pressure levels (K).
        specific_humidity: Specific humidity on the same levels (kg/kg).
        air_pressure_at_mean_sea_level: Mean sea level pressure (Pa).
        surface_air_temperature: 2 m temperature (K).
        level_dim: Name of the pressure-level dimension (values in hPa).

    Returns:
        Geopotential (m^2/s^2) on the input levels, in the input level order
        and with the input temperature's floating-point dtype.

    Raises:
        ValueError: If the pressure levels do not look like hPa (any level
            above 1100).
    """
    levels = air_temperature[level_dim]
    if float(levels.max()) > 1100.0:
        raise ValueError(
            f"Pressure levels on '{level_dim}' must be in hPa, but the largest "
            f"is {float(levels.max())}; convert Pa levels to hPa first."
        )
    order = np.argsort(-levels.values)  # highest pressure (lowest level) first
    temperature = air_temperature.isel({level_dim: order}).astype("float64")
    humidity = (
        specific_humidity.isel({level_dim: order}).clip(0.0, None).astype("float64")
    )
    pressure_pa = xr.DataArray(
        levels.values[order].astype("float64") * 100.0,
        dims=[level_dim],
        coords={level_dim: levels.values[order]},
    )
    # The core dimension must be a single chunk in every dask input.
    if temperature.chunks is not None:
        temperature = temperature.chunk({level_dim: -1})
    if humidity.chunks is not None:
        humidity = humidity.chunk({level_dim: -1})
    geopotential = xr.apply_ufunc(
        _hypsometric_geopotential_kernel,
        temperature,
        humidity,
        pressure_pa,
        air_pressure_at_mean_sea_level.astype("float64"),
        surface_air_temperature.astype("float64"),
        input_core_dims=[[level_dim], [level_dim], [level_dim], [], []],
        output_core_dims=[[level_dim]],
        dask="parallelized",
        output_dtypes=[np.float64],
    )
    # Undo the sort positionally (no float label matching on level values).
    geopotential = geopotential.transpose(*air_temperature.dims).isel(
        {level_dim: np.argsort(order)}
    )
    # Integrate in float64 but return the input precision (e.g. float32).
    if np.issubdtype(air_temperature.dtype, np.floating):
        geopotential = geopotential.astype(air_temperature.dtype)
    geopotential.name = "geopotential"
    geopotential.attrs = {
        "units": "m^2/s^2",
        "description": "Geopotential derived by hypsometric integration of "
        "temperature and specific humidity upward from mean sea level pressure",
    }
    return geopotential


def specific_humidity_from_relative_humidity(
    air_temperature: xr.DataArray, relative_humidity: xr.DataArray, levels: xr.DataArray
) -> xr.DataArray:
    """Compute specific humidity from relative humidity and air temperature.

    Args:
        air_temperature: Air temperature in Kelvin.
        relative_humidity: Relative humidity (0-1 or 0-100 depending on data).
        levels: Pressure levels in hPa.

    Returns:
        A DataArray of specific humidity in kg/kg.
    """
    # Compute saturation mixing ratio; air temperature must be in Kelvin
    sat_mixing_ratio = saturation_mixing_ratio(
        levels, air_temperature - KELVIN_TO_CELSIUS
    )

    # Calculate specific humidity using saturation mixing ratio, epsilon,
    # and relative humidity
    mixing_ratio = (
        epsilon
        * sat_mixing_ratio
        * relative_humidity
        / (epsilon + sat_mixing_ratio * (1 - relative_humidity))
    )
    specific_humidity = mixing_ratio / (1 + mixing_ratio)
    return specific_humidity


def find_land_intersection(
    mask: xr.DataArray, land_mask: xr.DataArray | None = None
) -> xr.DataArray:
    """Find points where a data mask intersects with a land mask.

    Args:
        mask: a boolean mask of data locations that includes latitude and longitude
        land_mask: a boolean mask of land locations

    Returns:
        a mask of points where AR overlaps with land
    """
    if land_mask is None:
        land_mask = utils.regionmask_land_110(mask.latitude, mask.longitude)
        land_mask = land_mask.where(np.isnan(land_mask), 1).where(land_mask == 0, 0)

    overlap = mask.astype(bool) & land_mask.astype(bool)
    return xr.where(overlap, 1, 0)


@overload
def dewpoint_from_specific_humidity(
    pressure: float, specific_humidity: float
) -> float: ...


@overload
def dewpoint_from_specific_humidity(
    pressure: xr.DataArray | float, specific_humidity: xr.DataArray
) -> xr.DataArray: ...


@overload
def dewpoint_from_specific_humidity(
    pressure: npt.NDArray[np.floating] | float,
    specific_humidity: npt.NDArray[np.floating],
) -> npt.NDArray[np.floating]: ...


def dewpoint_from_specific_humidity(
    pressure: float | npt.NDArray[np.floating] | xr.DataArray,
    specific_humidity: float | npt.NDArray[np.floating] | xr.DataArray,
) -> float | npt.NDArray[np.floating] | xr.DataArray:
    r"""Calculate dewpoint from specific humidity.

    This computation follows the methodology used in
    `metpy.calc.dewpoint_from_specific_humidity`. Given specific humidity $q$, mixing
    ratio $w$, and pressure $p$, we compute first $w = q / (1 - q)$ and
    $e = p w / (w + \epsilon)$ where $\epsilon \approx 0.622$ is the ratio of the
    molecular weights of water and dry air and $e$ is the partial pressure of
    water vapor.

    Then, we invert the Bolton (1980) formula to get the dewpoint $T_d$ given $e$:

    $$T_d =\frac{243.5 \log(e / 6.112)}{17.67 - \log(e / 6.112)}$$

    Args:
        pressure: The ambient pressure in hPa.
        specific_humidity: The specific humidity in kg/kg.

    Returns:
        The dewpoint in Kelvin.
    """
    # NOTE: there are some pathological cases where the specific humidity is negative
    # in some NWP and MLWP data sources. For safety, you should restrict the specific
    # humidity to the interval [1e-10, 1], which addresses this and should preserve the
    # remaining physical constraints.
    w = specific_humidity / (1.0 - specific_humidity)
    e = pressure * w / (w + epsilon)
    T_d = B_BOLTON * np.log(e / sat_press_0c) / (A_BOLTON - np.log(e / sat_press_0c))
    return T_d + KELVIN_TO_CELSIUS


@overload
def dewpoint_from_relative_humidity(
    air_temperature: float, relative_humidity: float
) -> float: ...


@overload
def dewpoint_from_relative_humidity(
    air_temperature: xr.DataArray, relative_humidity: xr.DataArray | float
) -> xr.DataArray: ...


@overload
def dewpoint_from_relative_humidity(
    air_temperature: npt.NDArray[np.floating],
    relative_humidity: npt.NDArray[np.floating] | float,
) -> npt.NDArray[np.floating]: ...


def dewpoint_from_relative_humidity(
    air_temperature: float | npt.NDArray[np.floating] | xr.DataArray,
    relative_humidity: float | npt.NDArray[np.floating] | xr.DataArray,
) -> float | npt.NDArray[np.floating] | xr.DataArray:
    r"""Calculate dewpoint temperature from air temperature and relative humidity.

    Inverts the Bolton (1980) saturation vapor pressure relation using
    $e = \text{RH} \cdot e_s(T)$, where
    $\ln(e / e_0) = \ln(\text{RH}) + \frac{17.67\, T_C}{T_C + 243.5}$ and

    $$T_d = \frac{243.5 \ln(e / e_0)}{17.67 - \ln(e / e_0)} + 273.15$$

    Args:
        air_temperature: Air temperature in Kelvin.
        relative_humidity: Relative humidity as a dimensionless fraction in
            (0, 1] (divide percent values by 100 before calling).

    Returns:
        Dewpoint temperature in Kelvin, preserving input type and Dask laziness.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        t_celsius = air_temperature - KELVIN_TO_CELSIUS
        log_ratio = np.log(relative_humidity) + (
            A_BOLTON * t_celsius / (t_celsius + B_BOLTON)
        )
        t_dew = B_BOLTON * log_ratio / (A_BOLTON - log_ratio)
    return t_dew + KELVIN_TO_CELSIUS


def find_landfalls(
    track_data: xr.DataArray,
    land_geom: shapely.geometry.Polygon | None = None,
    ocean_geom: shapely.geometry.Polygon | None = None,
) -> xr.DataArray:
    """Find landfall point(s) where a tracked object intersects land.

    Generalized landfall detection for any object (TC, AR, etc.).
    Only crossings that originate from the open ocean are counted;
    transitions out of inland lakes, ponds, or isolated bays are
    excluded via the explicit ocean geometry check.

    Args:
        track_data: Track DataArray with latitude, longitude, valid_time
            coords. Data values are interpolated at the landfall point.
            Shape: ``(valid_time,)`` for observations or
            ``(lead_time, valid_time)`` for forecasts.
        land_geom: Shapely geometry for land-intersection testing. Uses
            the default NaturalEarth 10 m land polygon when None.
        ocean_geom: Shapely geometry representing the open ocean. Used
            to confirm the starting position is truly oceanic before
            counting a crossing as a landfall. Defaults to the
            NaturalEarth 10 m ocean polygon when None.

    Returns:
        DataArray with interpolated landfall values or empty if no
        landfalls are detected.
    """
    # If no land geometry is provided, use default
    if land_geom is None:
        land_geom = utils.load_land_geometry()

    if ocean_geom is None:
        ocean_geom = utils.load_ocean_geometry()

    # Squeeze track dimension if needed
    if "track" in track_data.dims and track_data.sizes["track"] == 1:
        track_data = track_data.squeeze("track", drop=True)

    # Detect forecast vs single track data
    is_forecast = "lead_time" in track_data.dims and "valid_time" in track_data.dims

    if is_forecast:
        # Convert to init_time coords for boundary detection
        track_data = utils.convert_valid_time_to_init_time(track_data)

        # Flatten to single time dimension
        track_data = track_data.stack(time=("init_time", "lead_time"))

        # Vectorized landfall detection
        landfall_mask = _detect_landfalls_wrapper(track_data, land_geom, ocean_geom)

        # Mask init_time boundaries
        landfall_mask = _mask_init_time_boundaries(landfall_mask, track_data)

    else:
        # Process single track data
        landfall_mask = _detect_landfalls_wrapper(track_data, land_geom, ocean_geom)

    landfalls = _interpolate_and_format_landfalls(
        track_data, landfall_mask, land_geom, is_forecast
    )
    return _deduplicate_landfalls(landfalls)


def _filter_minor_landfalls(
    target_landfalls: xr.DataArray,
    min_separation_hours: float,
) -> xr.DataArray:
    """Remove target landfalls within min_separation_hours of the prior one.

    For multi-landfall storms, rapid sequential crossings (e.g., a TC
    clipping several Caribbean islands within hours of each other) are
    treated as a single landfall event. Only the first crossing in each
    rapid sequence is kept; later crossings within min_separation_hours
    are dropped.

    Args:
        target_landfalls: DataArray with ``landfall`` dim and
            ``valid_time`` coord, as returned by find_landfalls.
        min_separation_hours: Minimum gap (hours) between consecutive
            retained landfalls.

    Returns:
        Filtered DataArray with minor landfalls removed.
    """
    if len(target_landfalls) <= 1:
        return target_landfalls
    ns = (
        target_landfalls.coords["valid_time"]
        .values.astype("datetime64[ns]")
        .astype(np.int64)
    )
    min_gap_ns = int(min_separation_hours * _ns_per_hour)
    # Greedy reset-anchor walk: each kept landfall becomes the new
    # reference, so this cannot be a plain ``np.diff`` threshold.
    keep_idx = [0]
    last_ns = ns[0]
    for i in range(1, len(ns)):
        if ns[i] - last_ns >= min_gap_ns:
            keep_idx.append(i)
            last_ns = ns[i]
    return target_landfalls.isel(landfall=keep_idx)


def _landfall_point_to_init_row(
    da: xr.DataArray,
    init_time: np.datetime64,
) -> xr.DataArray:
    """Promote a scalar landfall point to (init_time,) with coords."""
    lat = float(da.coords["latitude"].values)
    lon = float(da.coords["longitude"].values)
    vt = da.coords["valid_time"].values
    da = da.expand_dims("init_time")
    return da.assign_coords(
        init_time=("init_time", [init_time]),
        latitude=("init_time", [lat]),
        longitude=("init_time", [lon]),
        valid_time=("init_time", [vt]),
    )


def find_next_landfall_for_init_time(
    forecast_landfalls: xr.DataArray,
    target_landfalls: xr.DataArray,
    max_lead_time: np.timedelta64 | None = None,
    min_target_separation_hours: float = 0.0,
    max_time_mismatch_hours: float | None = None,
    track_start_times: dict[np.datetime64, np.datetime64] | None = None,
) -> xr.DataArray:
    """Match forecast landfalls to the closest target landfall.

    For each forecast initialization time, finds the target landfall
    whose valid_time is closest to the forecast's predicted landfall
    time, constrained to be after the forecast track's actual start
    time (and optionally within max_lead_time). This ensures that
    multi-landfall storms pair the model's prediction with the
    observed event it is actually attempting to forecast, rather
    than a chronologically earlier landfall the model cannot
    represent.

    Args:
        forecast_landfalls: Forecast landfall DataArray with init_time
            dimension (from find_landfalls). Must have valid_time
            coordinate indicating when the model predicts landfall.
        target_landfalls: Target landfall DataArray from find_landfalls
            with landfall dimension and valid_time coordinate.
        max_lead_time: If provided, only consider target landfalls
            within this duration after each init_time.
        min_target_separation_hours: If > 0, pre-filter target
            landfalls so that consecutive retained landfalls are at
            least this many hours apart.
        max_time_mismatch_hours: If provided, discard matched pairs
            where the absolute difference between the forecast's
            predicted landfall valid_time and the matched target
            landfall valid_time exceeds this threshold (hours).
        track_start_times: Optional dict mapping init_time to the
            earliest valid_time with non-NaN forecast track data
            (from ``get_forecast_track_start_times``). When
            provided, only target landfalls after the track start
            are considered. Falls back to init_time when not
            provided or when a given init_time is missing.

    Returns:
        DataArray with matched target landfalls indexed by init_time.
        Returns a zero-length DataArray if no matches exist.
    """
    if min_target_separation_hours > 0:
        target_landfalls = _filter_minor_landfalls(
            target_landfalls, min_target_separation_hours
        )
        if len(target_landfalls) == 0:
            return utils._empty_init_time_array()

    if "init_time" in forecast_landfalls.dims:
        init_times = forecast_landfalls.init_time.values
    elif "init_time" in forecast_landfalls.coords:
        init_times = np.array([forecast_landfalls.coords["init_time"].values])
    else:
        raise KeyError("Missing init_time dimension or coordinate.")

    has_forecast_vt = "valid_time" in forecast_landfalls.coords
    forecast_vt_map: dict[np.datetime64, np.datetime64] = {}
    if has_forecast_vt:
        if (
            "landfall" in forecast_landfalls.dims
            and "init_time" in forecast_landfalls.dims
        ):
            # 2D: Map each init to earliest forecast landfall
            # valid_time. valid_time may be 1D (landfall,) or
            # 2D (init_time, landfall).
            lf_vts = forecast_landfalls.coords["valid_time"].values
            vt_2d = lf_vts.ndim == 2
            data = forecast_landfalls.values
            n_lf = forecast_landfalls.sizes["landfall"]
            for j in range(n_lf):
                col = data[:, j]
                non_nan = np.where(~np.isnan(col))[0]
                if len(non_nan) == 0:
                    continue
                owner = init_times[non_nan[0]]
                vt = lf_vts[non_nan[0], j] if vt_2d else lf_vts[j]
                if owner not in forecast_vt_map or vt < forecast_vt_map[owner]:
                    forecast_vt_map[owner] = vt
        else:
            # 1D / scalar: valid_time aligns with init_time.
            fvts = np.atleast_1d(forecast_landfalls.coords["valid_time"].values)
            for idx, it_val in enumerate(init_times):
                if idx < len(fvts):
                    forecast_vt_map[it_val] = fvts[idx]

    target_times = target_landfalls.coords["valid_time"].values

    results = []

    for init_time in init_times:
        # With track_start_times, cutoff is when the forecast
        # has data (>= because the track exists at cutoff).
        # Without, cutoff is the nominal init_time which
        # predates any forecast output (strict >).
        if track_start_times is not None:
            cutoff = track_start_times.get(init_time, init_time)
            future_mask = target_times >= cutoff
        else:
            future_mask = target_times > init_time

        if max_lead_time is not None:
            horizon = init_time + max_lead_time
            future_mask &= target_times <= horizon

        if not future_mask.any():
            continue

        future_indices = np.where(future_mask)[0]
        future_times = target_times[future_indices]

        fc_vt = forecast_vt_map.get(init_time)
        if fc_vt is not None:
            best = future_indices[np.argmin(np.abs(future_times - fc_vt))]
        else:
            best = future_indices[0]

        if max_time_mismatch_hours is not None and fc_vt is not None:
            target_vt = target_times[int(best)]
            mismatch_h = abs(np.int64(fc_vt) - np.int64(target_vt)) / _ns_per_hour
            if mismatch_h > max_time_mismatch_hours:
                continue

        landfall = target_landfalls.isel(landfall=int(best))
        results.append(_landfall_point_to_init_row(landfall, init_time))

    if not results:
        return utils._empty_init_time_array()
    return xr.concat(
        results,
        dim="init_time",
        coords="different",
        compat="equals",
        join="outer",
    )


def _detect_landfalls_wrapper(
    track_data: xr.DataArray,
    land_geom: shapely.geometry.Polygon,
    ocean_geom: shapely.geometry.Polygon,
) -> xr.DataArray:
    """Landfall detection across consecutive point pairs.

    Args:
        track_data: Track data with latitude, longitude coords
        land_geom: Land geometry for intersection testing
        ocean_geom: Ocean geometry used to require the start point is
            in the open ocean before counting a crossing as a landfall

    Returns:
        Boolean DataArray where True indicates a landfall between
        point i and point i+1
    """
    # Determine time dimension name
    time_dims = [d for d in track_data.dims if "time" in d.lower()]
    if not time_dims:
        return xr.DataArray(
            np.array([], dtype=bool),
            dims=track_data.dims,
        )
    time_dim = time_dims[0]

    # Extract coordinates
    lats = track_data.coords["latitude"]
    lons = track_data.coords["longitude"]

    # Convert to -180/180
    lons_180 = (lons + 180) % 360 - 180

    # Get shifted versions for consecutive pairs
    lats_next = lats.shift({time_dim: -1})
    lons_180_next = lons_180.shift({time_dim: -1})

    # Vectorize the landfall check function
    def _check_landfall_scalar(lon1, lat1, lon2, lat2):
        """Scalar landfall check for vectorization."""
        # Handle NaN values (from shift at boundaries)
        if np.isnan(lon1) or np.isnan(lat1) or np.isnan(lon2) or np.isnan(lat2):
            return False
        return _is_true_landfall(lon1, lat1, lon2, lat2, land_geom, ocean_geom)

    # Apply to get landfall mask
    landfall_mask = xr.apply_ufunc(
        _check_landfall_scalar,
        lons_180,
        lats,
        lons_180_next,
        lats_next,
        vectorize=True,
        dask="parallelized",
        output_dtypes=[bool],
    )

    return landfall_mask


def _mask_init_time_boundaries(
    landfall_mask: xr.DataArray,
    track_data: xr.DataArray,
) -> xr.DataArray:
    """Mask out landfalls at init_time boundaries.

    Prevents comparing last point of one init_time with
    first point of next init_time.

    Args:
        landfall_mask: Boolean mask of potential landfalls
        track_data: Original track data with init_time coord

    Returns:
        Masked landfall array with boundaries set to False
    """
    if "init_time" not in track_data.coords:
        return landfall_mask

    # Determine time dimension
    time_dims = [d for d in track_data.dims if "time" in d.lower()]
    if not time_dims:
        return landfall_mask
    time_dim = time_dims[0]

    # Get init_time for each point and the next point
    init_curr = track_data.coords["init_time"]
    init_next = init_curr.shift({time_dim: -1})

    # Only keep landfalls where init_time doesn't change
    same_init = init_curr == init_next

    # Also handle NaN from shift operation
    same_init = same_init.fillna(False)

    return landfall_mask & same_init


def _interpolate_and_format_landfalls(
    track_data: xr.DataArray,
    landfall_mask: xr.DataArray,
    land_geom: shapely.geometry.Polygon,
    is_forecast: bool,
) -> xr.DataArray:
    """Interpolate landfall points and format output.

    When no landfalls are detected the returned array is zero-length, but carries the
    same dim and coordinate names as a populated result for the same arguments.

    Args:
        track_data: Original track data
        landfall_mask: Boolean mask of landfall locations
        land_geom: Land geometry for intersection
        group_by: If not None, group by this coord (e.g., "init_time")

    Returns:
        Formatted landfall DataArray
    """

    landfall_da = xr.DataArray(
        np.array([], dtype=float),
        dims=["landfall"],
        coords={
            "landfall": np.array([], dtype=int),
            "latitude": ("landfall", np.array([], dtype=float)),
            "longitude": ("landfall", np.array([], dtype=float)),
            "valid_time": ("landfall", np.array([], dtype="datetime64[ns]")),
        },
        name="value",
    )
    # Determine time dimension
    time_dims = [d for d in track_data.dims if "time" in d.lower()]

    # Get indices where landfalls occur
    landfall_indices = np.where(landfall_mask.values)[0]

    # Return empty if no landfalls or no time dimension
    if len(landfall_indices) == 0 or not time_dims:
        return landfall_da

    # Extract coordinate arrays
    lats_vals = track_data.coords["latitude"].values
    lons_vals = track_data.coords["longitude"].values
    times_vals = track_data.coords["valid_time"].values
    track_vals = track_data.values

    # Convert longitudes to -180/180
    lons_180 = (lons_vals + 180) % 360 - 180

    # Get init_time if available
    if "init_time" in track_data.coords:
        init_times = track_data.coords["init_time"].values

    # Process each landfall
    landfall_data = []

    for i in landfall_indices:
        try:
            # Create segment
            segment = shapely.geometry.LineString(
                [(lons_180[i], lats_vals[i]), (lons_180[i + 1], lats_vals[i + 1])]
            )

            # Get intersection point
            intersection = segment.intersection(land_geom)

            # Handle different intersection types
            if intersection.is_empty:
                continue

            # Get first intersection point based on geometry type
            geom_type = intersection.geom_type

            if geom_type == "Point":
                landfall_lon, landfall_lat = intersection.x, intersection.y
            elif geom_type == "LineString":
                landfall_lon, landfall_lat = intersection.coords[0]
            elif geom_type in ("MultiPoint", "MultiLineString", "GeometryCollection"):
                # Get first geometry from collection
                first_geom = intersection.geoms[0]
                if first_geom.geom_type == "Point":
                    landfall_lon, landfall_lat = first_geom.x, first_geom.y
                else:
                    landfall_lon, landfall_lat = first_geom.coords[0]
            else:
                continue

            # Interpolate
            full_dist = segment.length
            if full_dist == 0:
                continue

            landfall_dist = shapely.geometry.LineString(
                [(lons_180[i], lats_vals[i]), (landfall_lon, landfall_lat)]
            ).length
            frac = landfall_dist / full_dist
            value = track_vals[i] + frac * (track_vals[i + 1] - track_vals[i])
            if not np.isnan(track_vals[i]):
                value = track_vals[i] + frac * (track_vals[i + 1] - track_vals[i])
            else:
                continue

            # Create DataArray with landfall coordinate and value
            landfall_point = xr.DataArray(
                [value],
                dims=["landfall"],
                coords={
                    "landfall": np.array([i], dtype=int),
                    "latitude": (
                        "landfall",
                        np.array([landfall_lat], dtype=float),
                    ),
                    "longitude": (
                        "landfall",
                        np.array([landfall_lon], dtype=float),
                    ),
                    "valid_time": (
                        "landfall",
                        np.array(
                            [
                                times_vals[i]
                                + frac * (times_vals[i + 1] - times_vals[i])
                            ],
                            dtype="datetime64[ns]",
                        ),
                    ),
                },
                name="value",
            )

            # Add init_time if forecast data
            if is_forecast:
                landfall_point = landfall_point.expand_dims("init_time", axis=0)
                landfall_point = landfall_point.assign_coords(
                    init_time=("init_time", [init_times[i]])
                )

            landfall_data.append(landfall_point)

        except (
            IndexError,
            AttributeError,
            ValueError,
            TypeError,
            ZeroDivisionError,
        ) as e:
            logger.warning(f"Error processing landfall at index {i}: {e}")
            continue

    # Format output based on grouping
    if landfall_data:
        landfall_da = xr.concat(
            landfall_data,
            dim="landfall",
            coords="different",
            compat="equals",
            join="outer",
        )

    return landfall_da


def _deduplicate_landfalls(
    landfalls: xr.DataArray,
    min_distance_km: float = 50.0,
) -> xr.DataArray:
    """Remove landfalls within ``min_distance_km`` of a prior landfall.

    Iterates through the landfall dimension in order, keeping the first
    occurrence and dropping any subsequent landfall whose great-circle
    distance to the most recent kept landfall is less than
    ``min_distance_km``. This eliminates spurious detections that arise
    when a storm crosses a barrier island, enters a coastal bay, and then
    crosses onto the mainland — all part of the same physical event.

    Args:
        landfalls: DataArray with a ``landfall`` dimension and
            ``latitude``/``longitude`` coordinates, as returned by
            ``find_landfalls``.
        min_distance_km: Minimum great-circle distance (km) between two
            consecutive kept landfalls. Defaults to 50 km.

    Returns:
        Deduplicated DataArray with the same structure as the input.
    """
    if len(landfalls) <= 1:
        return landfalls

    lats = landfalls.coords["latitude"].values
    lons = landfalls.coords["longitude"].values

    keep = np.ones(len(landfalls), dtype=bool)
    last_idx = 0

    for i in range(1, len(landfalls)):
        lat1, lon1 = np.radians(lats[last_idx]), np.radians(lons[last_idx])
        lat2, lon2 = np.radians(lats[i]), np.radians(lons[i])
        dlat = lat2 - lat1
        dlon = lon2 - lon1
        a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
        dist_km = 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))
        if dist_km < min_distance_km:
            keep[i] = False
        else:
            last_idx = i

    kept_indices = np.where(keep)[0]
    return landfalls.isel(landfall=kept_indices)


def get_forecast_track_start_times(
    forecast: xr.DataArray,
) -> dict[np.datetime64, np.datetime64]:
    """Map each init_time to the earliest valid_time with data.

    TC tracker output contains NaN at lead times before the
    storm is detected. This returns the valid_time of each
    init_time's first non-NaN data point, telling us when the
    forecast track actually begins.

    Args:
        forecast: Forecast DataArray with ``lead_time`` and
            ``valid_time`` dimensions.

    Returns:
        Dict mapping ``init_time`` → earliest ``valid_time``
        with non-NaN track data for that initialization.
    """
    if "lead_time" not in forecast.dims:
        return {}

    lt_vals = forecast.lead_time.values
    if len(lt_vals) == 0:
        return {}
    if not isinstance(lt_vals[0], np.timedelta64):
        lt_vals = np.array([np.timedelta64(int(lt), "h") for lt in lt_vals])

    vt_vals = forecast.valid_time.values
    data = forecast.values

    start_times: dict[np.datetime64, np.datetime64] = {}
    for j, vt in enumerate(vt_vals):
        for i, lt in enumerate(lt_vals):
            if not np.isnan(data[i, j]):
                init = vt - lt
                if init not in start_times or vt < start_times[init]:
                    start_times[init] = vt

    return start_times


def filter_inits_by_track_start(
    forecast_landfalls: xr.DataArray,
    first_valid_time: np.datetime64,
    track_starts: dict[np.datetime64, np.datetime64],
) -> xr.DataArray:
    """Drop init_times whose track starts after a target event.

    Keeps init_times where the track starts at or before
    ``first_valid_time``, or where the track start is unknown.

    Args:
        forecast_landfalls: DataArray with ``init_time`` dim.
        first_valid_time: Target landfall valid_time cutoff.
        track_starts: Dict from ``get_forecast_track_start_times``.

    Returns:
        Filtered DataArray (may be empty).
    """
    keep = [
        it
        for it in forecast_landfalls.init_time.values
        if track_starts.get(it, first_valid_time) <= first_valid_time
    ]
    if len(keep) < len(forecast_landfalls.init_time):
        return forecast_landfalls.sel(init_time=np.array(keep))
    return forecast_landfalls


def _landfall_pair_time_mismatch(
    forecast_landfalls: xr.DataArray,
    target_landfalls: xr.DataArray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Return ``(fc_vt, tgt_vt, |fc_vt - tgt_vt|)`` as numpy arrays.

    Returns ``None`` if either array lacks the ``init_time`` dim or
    the ``valid_time`` coord needed for pairwise timing filters.
    """
    if not (
        "init_time" in forecast_landfalls.dims
        and "valid_time" in forecast_landfalls.coords
        and "valid_time" in target_landfalls.coords
    ):
        return None
    fc_vt = forecast_landfalls.coords["valid_time"].values
    tgt_vt = target_landfalls.coords["valid_time"].values
    return fc_vt, tgt_vt, np.abs(fc_vt - tgt_vt)


def _apply_landfall_keep_mask(
    forecast_landfalls: xr.DataArray,
    target_landfalls: xr.DataArray,
    keep: np.ndarray,
) -> tuple[xr.DataArray, xr.DataArray]:
    """Select init_times where ``keep`` is True."""
    if keep.all():
        return forecast_landfalls, target_landfalls
    if not keep.any():
        return (
            utils._empty_init_time_array(),
            utils._empty_init_time_array(),
        )
    idx = np.where(keep)[0]
    return (
        forecast_landfalls.isel(init_time=idx),
        target_landfalls.isel(init_time=idx),
    )


def filter_by_landfall_time_window(
    forecast_landfalls: xr.DataArray,
    target_landfalls: xr.DataArray,
    window_hours: float = 24.0,
) -> tuple[xr.DataArray, xr.DataArray]:
    """Drop pairs where forecast and target landfall times
    differ by more than ``window_hours``.

    Keeps:

        abs(fc_valid_time - tgt_valid_time) <= window_hours

    Args:
        forecast_landfalls: ``(init_time,)`` with
            ``valid_time`` coord.
        target_landfalls: Same shape/coords.
        window_hours: Max allowed mismatch in hours.

    Returns:
        Filtered (forecast, target) pair. May be empty.
    """
    pair = _landfall_pair_time_mismatch(forecast_landfalls, target_landfalls)
    if pair is None:
        return forecast_landfalls, target_landfalls
    _fc_vt, _tgt_vt, mismatch = pair

    threshold = np.timedelta64(int(window_hours * 3600), "s")

    return _apply_landfall_keep_mask(
        forecast_landfalls, target_landfalls, mismatch <= threshold
    )


def filter_by_landfall_time_tolerance(
    forecast_landfalls: xr.DataArray,
    target_landfalls: xr.DataArray,
    tolerance_fraction: float = 0.5,
) -> tuple[xr.DataArray, xr.DataArray]:
    """Drop pairs where forecast landfall timing error exceeds
    a fraction of the lead time.

    Keeps::

        abs(fc_vt - tgt_vt) <= fraction * (tgt_vt - init_time)

    A 2-day forecast predicting landfall 4 days late would be
    dropped with the default fraction of 0.5.

    Args:
        forecast_landfalls: ``(init_time,)`` with
            ``valid_time`` coord.
        target_landfalls: Same shape/coords.
        tolerance_fraction: Multiplier on the lead time
            that sets the max allowed mismatch.

    Returns:
        Filtered (forecast, target) pair. May be empty.
    """
    pair = _landfall_pair_time_mismatch(forecast_landfalls, target_landfalls)
    if pair is None:
        return forecast_landfalls, target_landfalls
    _fc_vt, tgt_vt, mismatch = pair

    init_vals = forecast_landfalls.coords["init_time"].values
    threshold = tolerance_fraction * np.abs(tgt_vt - init_vals)

    return _apply_landfall_keep_mask(
        forecast_landfalls, target_landfalls, mismatch <= threshold
    )


def select_first_forecast_landfall_per_init(
    forecast_landfalls: xr.DataArray,
) -> xr.DataArray:
    """Reduce forecast landfalls to one per init_time.

    For each init_time, keeps the forecast landfall with the
    earliest valid_time. This prevents downstream metrics from
    averaging distances across multiple forecast landfalls
    (e.g. island-hopping detections) for a single init_time.

    Args:
        forecast_landfalls: DataArray with ``init_time`` and
            ``landfall`` dimensions, as returned by
            ``find_landfalls`` on forecast data.

    Returns:
        DataArray with one landfall per init_time, indexed by
        ``init_time`` with ``landfall`` dim removed.
    """
    if "init_time" not in forecast_landfalls.dims:
        return forecast_landfalls
    if "landfall" not in forecast_landfalls.dims:
        return forecast_landfalls

    init_times = forecast_landfalls.init_time.values
    vt_vals = forecast_landfalls.coords["valid_time"].values
    data = forecast_landfalls.values
    vt_2d = vt_vals.ndim == 2

    results = []
    for i, it in enumerate(init_times):
        row = data[i, :]
        non_nan = np.where(~np.isnan(row))[0]
        if len(non_nan) == 0:
            continue
        row_vts = vt_vals[i, non_nan] if vt_2d else vt_vals[non_nan]
        earliest_j = non_nan[np.argmin(row_vts)]
        pt = forecast_landfalls.isel(
            init_time=i,
            landfall=earliest_j,
        )
        results.append(_landfall_point_to_init_row(pt, it))

    if not results:
        return utils._empty_init_time_array()
    return xr.concat(
        results,
        dim="init_time",
        coords="different",
        compat="equals",
        join="outer",
    )


def broadcast_first_target_to_init_times(
    init_times: xr.DataArray,
    target: xr.DataArray,
) -> xr.DataArray:
    """Broadcast a single first-approach observation to ``(init_time,)`` shape.

    For the "first" landfall approach, ``find_landfalls`` returns the
    observed target as ``(landfall,)`` with one element and no ``init_time``
    dimension. This function converts it to ``(init_time,)`` so sub-metrics
    always receive arrays with a consistent schema.

    The caller is responsible for filtering ``forecast`` to only the
    init_times that should be evaluated (e.g. those before the observed
    landfall) before passing it here.

    Args:
        init_times: ``init_time`` coordinate from the forecast
            landfall DataArray, determines which init_times the
            broadcast target should span.
        target: ``(landfall,)`` DataArray from ``find_landfalls``
            for observations. Must contain at least one element
            (uses the first).

    Returns:
        ``(init_time,)`` DataArray with the target value,
        latitude, longitude, and valid_time repeated across
        all provided init_times.
    """
    t = target.isel(landfall=0)
    n = len(init_times)
    return xr.DataArray(
        np.full(n, float(t.values)),
        dims=["init_time"],
        coords={
            "init_time": init_times.values,
            "latitude": ("init_time", np.full(n, float(t.coords["latitude"]))),
            "longitude": (
                "init_time",
                np.full(n, float(t.coords["longitude"])),
            ),
            "valid_time": (
                "init_time",
                np.full(n, t.coords["valid_time"].values, dtype="datetime64[ns]"),
            ),
        },
        name=target.name,
    )


# Keep existing _process_single_track_landfall for backward compatibility
# or remove if fully replaced


def _is_true_landfall(
    lon1: float,
    lat1: float,
    lon2: float,
    lat2: float,
    land_geom: shapely.geometry.Polygon,
    ocean_geom: shapely.geometry.Polygon,
) -> bool:
    """Detect true landfall (ocean to land movement).

    Only segments that originate from the open ocean (as defined by the
    Natural Earth ocean polygon) are considered potential landfalls. This
    prevents false detections from inland lakes, ponds, or enclosed bays
    that are not connected to the open ocean.

    Args:
        lon1, lat1: Starting point coordinates
        lon2, lat2: Ending point coordinates
        land_geom: Land geometry for intersection testing
        ocean_geom: Ocean geometry used to verify the start point is in
            the open ocean (not a lake, pond, or isolated bay)

    Returns:
        True if this represents a landfall, False otherwise
    """
    try:
        start_point = shapely.geometry.Point(lon1, lat1)
        end_point = shapely.geometry.Point(lon2, lat2)

        start_in_ocean = ocean_geom.contains(start_point)
        end_over_land = land_geom.contains(end_point)

        # True ocean -> Land = LANDFALL
        if start_in_ocean and end_over_land:
            return True

        # True ocean -> ocean, check if land is between
        if start_in_ocean and not end_over_land:
            segment = shapely.geometry.LineString([(lon1, lat1), (lon2, lat2)])
            if segment.intersects(land_geom):
                return True

        # Lake/pond/bay -> Land, or Land -> Ocean = NOT LANDFALL
        return False

    except (AttributeError, ValueError, TypeError):
        # Return False if geometry operations fail:
        # - AttributeError: invalid/None geometry
        # - ValueError/TypeError: invalid coordinate values
        return False


@njit(cache=True)
def _dilate_rows_or(src: np.ndarray, dst: np.ndarray, radius: int) -> None:
    """Horizontal sliding-window OR with constant-0 (clipped) borders."""
    n_y, n_x = src.shape
    for y in range(n_y):
        count = 0
        end = min(n_x, radius + 1)
        for x in range(end):
            count += src[y, x]
        dst[y, 0] = 1 if count > 0 else 0
        for x in range(1, n_x):
            left = x - 1 - radius
            right = x + radius
            if left >= 0:
                count -= src[y, left]
            if right < n_x:
                count += src[y, right]
            dst[y, x] = 1 if count > 0 else 0


@njit(cache=True)
def _dilate_cols_or(src: np.ndarray, dst: np.ndarray, radius: int) -> None:
    """Vertical sliding-window OR with constant-0 (clipped) borders."""
    n_y, n_x = src.shape
    for x in range(n_x):
        count = 0
        end = min(n_y, radius + 1)
        for y in range(end):
            count += src[y, x]
        dst[0, x] = 1 if count > 0 else 0
        for y in range(1, n_y):
            top = y - 1 - radius
            bot = y + radius
            if top >= 0:
                count -= src[top, x]
            if bot < n_y:
                count += src[bot, x]
            dst[y, x] = 1 if count > 0 else 0


@njit(cache=True)
def _dilate_square_2d(data: np.ndarray, radius: int, out: np.ndarray) -> None:
    """Separable chessboard binary dilation on one 2D slice."""
    n_y, n_x = data.shape
    tmp = np.empty((n_y, n_x), dtype=np.int8)
    _dilate_rows_or(data, tmp, radius)
    _dilate_cols_or(tmp, out, radius)


@njit(cache=True)
def _dilate_square_last2(data: np.ndarray, radius: int) -> np.ndarray:
    """Square dilation on the last two axes of a C-contiguous array."""
    n_y = data.shape[-2]
    n_x = data.shape[-1]
    n_lead = data.size // (n_y * n_x)
    src = data.reshape(n_lead, n_y, n_x)
    out = np.empty((n_lead, n_y, n_x), dtype=np.int8)
    for i in range(n_lead):
        _dilate_square_2d(src[i], radius, out[i])
    return out.reshape(data.shape)


def _binary_dilation_ufunc(data: xr.DataArray, dilation_radius: int) -> np.ndarray:
    """Square binary dilation on the last two (lat, lon) axes.

    Matches ndimage.binary_dilation with a (2r+1)^2 ones structure and
    border_value=0. Extra leading dims are dilated independently.

    Args:
        data: Array of shape (..., lat, lon)
        dilation_radius: radius for the dilation in gridpoints

    Returns:
        Dilated array of the same shape as data
    """
    arr = np.ascontiguousarray(np.asarray(data) != 0, dtype=np.int8)
    radius = int(dilation_radius)
    if arr.ndim < 2:
        raise ValueError("binary dilation requires at least 2 dimensions")
    if radius <= 0:
        return arr
    return _dilate_square_last2(arr, radius)


@njit(cache=True)
def _laplace_2d(data: np.ndarray, out: np.ndarray) -> None:
    """2D Laplace with reflect borders (edge sample repeated)."""
    n_y, n_x = data.shape
    for i in range(n_y):
        im = i if i == 0 else i - 1
        ip = i if i == n_y - 1 else i + 1
        for j in range(n_x):
            jm = j if j == 0 else j - 1
            jp = j if j == n_x - 1 else j + 1
            c = data[i, j]
            out[i, j] = 4.0 * c - data[im, j] - data[ip, j] - data[i, jm] - data[i, jp]


def _discrete_laplace(data: np.ndarray) -> np.ndarray:
    """2D discrete Laplace matching skimage.filters.laplace (ksize=3)."""
    out = np.empty_like(data)
    _laplace_2d(data, out)
    return out


def _compute_blurred_laplacian_ufunc(data: xr.DataArray, sigma: float) -> np.ndarray:
    """Blurred Laplacian: discrete Laplace, then a Gaussian smooth.

    Extra leading dims are filtered independently on lat/lon only.

    Args:
        data: IVT data of shape (..., lat, lon)
        sigma: the standard deviation for the Gaussian filter

    Returns:
        The blurred Laplacian of IVT
    """
    arr = np.asarray(data)
    if arr.dtype.kind == "f":
        arr = np.ascontiguousarray(arr)
    else:
        arr = np.ascontiguousarray(arr, dtype=np.float64)
    if arr.ndim < 2:
        raise ValueError("blurred laplacian requires at least 2 dimensions")
    sigma_f = float(sigma)
    n_y, n_x = arr.shape[-2], arr.shape[-1]
    n_lead = arr.size // (n_y * n_x)
    src = arr.reshape(n_lead, n_y, n_x)
    out = np.empty_like(src)
    for i in range(n_lead):
        out[i] = ndimage.gaussian_filter(_discrete_laplace(src[i]), sigma=sigma_f)
    return out.reshape(arr.shape)
