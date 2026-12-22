import functools
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest
from pvlib import irradiance, solarposition

from domain.config import Config, HeatPumpStates, SouthGlazing
from domain.dynamics import ScheduledSystem, discretize_zoh, kalman_states
from domain.models import BuildingThermalModel
from domain.physics import (
    CP_AIR_J_PER_KG_K,
    FLOOR_CONVECTIVE_SHARE,
    Q_PERSON_SENSIBLE_W,
    RHO_AIR_KG_PER_M3,
    SUN_ON_FLOOR_SHARE,
    envelope_conductance_w_per_k,
    extension_shaded_fraction,
    floor_heat_moved_w,
    floor_heat_w,
    floor_living_fraction,
    floor_loops_conductance_w_per_k,
    ground_floor_conductance_w_per_k,
    horizon_visible_fraction,
    internal_gain_w,
    night_share,
    solar_gain_w,
    zone_floor,
    zone_heat_capacities,
    zone_heat_shortfall_j,
    zone_observation,
    zone_observations,
    zone_state_space,
)
from domain.time import LOCAL_TIMEZONE, to_local_time
from features.building import (
    BuildingThermalIdentifier,
    _robust_horizon,
    facade_irradiance_w_per_m2,
)

TRUE_VOLUME_M3 = 120.0
TRUE_ZONE_AREA_M2 = 46.0
TRUE_SOUTH_GLASS_M2 = 14.0
# The thermostat's room and its glazing (see _config).
TRUE_LIVING_AREA_M2 = 30.0
TRUE_LIVING_GLASS_M2 = 10.0

TRUE_MODEL = BuildingThermalModel(
    ua_envelope_w_per_k=180.0,
    ua_air_mass_w_per_k=450.0,
    c_air_j_per_k=3.0 * RHO_AIR_KG_PER_M3 * TRUE_VOLUME_M3 * CP_AIR_J_PER_KG_K,
    c_mass_j_per_k=18.0e6,
    a_eff_m2=4.5,
    internal_gain_fraction=0.6,
    a_eff_rest_m2=1.5,
    ua_rooms_w_per_k=60.0,
    living_envelope_fraction=0.6,
    living_area_fraction=TRUE_LIVING_AREA_M2 / TRUE_ZONE_AREA_M2,
    closed_shutter_gain_fraction=0.0,
    # The synthetic night's baseload (see _raw_frame): the standby the fit
    # measures, and keeps in whole (see physics.internal_gain_w).
    asleep_baseload_w=200.0,
    # Asleep in the bedrooms, all of them in the rest (see
    # BuildingThermalIdentifier.ASLEEP_IN_REST_FRACTION).
    asleep_in_rest_fraction=1.0,
)


def _config() -> Config:
    """The configuration these tests run against.

    Built here rather than read from data/config.json: that file is the live
    installation's, and it changes whenever a room sensor is added or an entity
    renamed - which would silently change what these tests assert, and makes
    them fail outright wherever the file is absent. The geometry matches the
    synthetic building the rest of this module simulates, so a test may compare
    against TRUE_ZONE_AREA_M2 and TRUE_SOUTH_GLASS_M2.
    """

    return Config(
        solar="sensor.pv_output",
        grid="sensor.grid",
        heat_pump={
            "state": "sensor.heat_pump_state",
            "power": "sensor.heat_pump_power",
            "supply_temperature": "sensor.supply_temperature",
            "return_temperature": "sensor.return_temperature",
            "compressor_frequency": "sensor.compressor_frequency",
            "flow": "sensor.flow",
            "boiler": {
                "setpoint": "sensor.dhw_setpoint",
                "top_temperature": "sensor.dhw_top",
                "bottom_temperature": "sensor.dhw_bottom",
                "ambient_temperature": "sensor.dhw_ambient",
                "target_temperature": 46.0,
            },
        },
        building={
            "thermostat": {
                "temperature": "sensor.living_room",
                "setpoint": "climate.living_room",
            },
            "target_temperature": [["00:00", 20.0, 1.0, 1.0]],
            # Two rooms of unequal size, so an area-weighted mean differs from
            # a plain one - the distinction _shutter_open_fraction and the zone
            # temperature both rest on. The second uses the compact
            # [area, sensor] form, which must keep working.
            "rooms": [
                {"area_m2": TRUE_LIVING_AREA_M2, "temperature": "sensor.living_room"},
                [TRUE_ZONE_AREA_M2 - TRUE_LIVING_AREA_M2, "sensor.bedroom"],
            ],
            "ceiling_height": TRUE_VOLUME_M3 / TRUE_ZONE_AREA_M2,
            # One shaded group and one that is never covered, which is the
            # combination the unshaded-fraction weighting has to handle.
            "south_glazing": [
                {
                    "glass_m2": TRUE_LIVING_GLASS_M2,
                    "cover": "cover.living_room",
                    "thermostat_room": True,
                },
                TRUE_SOUTH_GLASS_M2 - TRUE_LIVING_GLASS_M2,
            ],
        },
        forecast={"solcast": "sensor.solcast", "open_meteo": "sensor.open_meteo"},
        presence=["device_tracker.phone"],
    )


DT_SECONDS = 900.0
# Air leaking through a closed envelope in wind: ~0.1 air changes per hour per
# m/s through TRUE_VOLUME_M3 (rho * c_p ~ 1200 J/m3K).
INFILTRATION_W_PER_K_M_S = 4.0
SAMPLES_PER_DAY = int(24 * 3600 / DT_SECONDS)
N_DAYS = 20

# Matches this installation's own room sensor: 0.1 K reporting resolution, with
# a little noise on top. The identification has to work through both.
SENSOR_RESOLUTION_C = 0.1
MEASUREMENT_NOISE_STD_C = 0.02

COOLING_STATE = "Koelen"
OFF_STATE = "Uit"
COOLING_SUPPLY_C = 16.0
COOLING_RETURN_C = 19.0
COOLING_FLOW_LPM = 14.0


def _raw_frame() -> pd.DataFrame:
    """The shape BuildingThermalIdentifier.prepare() consumes: Open-Meteo
    snapshots joined to the measured series, before any derived column exists.
    """

    start = datetime(2026, 4, 1, tzinfo=timezone.utc)
    n = N_DAYS * SAMPLES_PER_DAY

    target_time = pd.to_datetime(
        [start + timedelta(seconds=DT_SECONDS * i) for i in range(n)]
    )

    hour = np.array([t.hour + t.minute / 60.0 for t in target_time])
    day = np.arange(n) // SAMPLES_PER_DAY

    # A daily outdoor swing large enough to excite the envelope conductance.
    t_out = 12.0 - 8.0 * np.cos(2 * np.pi * (hour - 15.0) / 24.0)

    daylight = np.clip(np.sin(np.pi * (hour - 6.0) / 12.0), 0.0, None)
    direct = 700.0 * daylight
    diffuse = 120.0 * daylight

    # Shutters shut overnight, and kept shut all day every third day so the
    # aperture and the shading are not confounded. Opened at first light, so
    # the low morning sun shows the open horizon in front of them.
    shut_all_day = (day % 3) == 0
    shutter = np.where((hour >= 6.0) & (hour < 20.0) & ~shut_all_day, 100.0, 0.0)

    # Cooling in the afternoon on half the days: without heat injected into the
    # floor the two nodes drift together and their coupling is not excited.
    cooling = ((day % 2) == 1) & (hour >= 13.0) & (hour < 17.0)

    # The household's electricity drops to its standby while it sleeps, at
    # the hours the true model sleeps (local time).
    local = target_time.tz_convert(LOCAL_TIMEZONE)
    asleep = night_share(
        local.hour + local.minute / 60.0,
        TRUE_MODEL.asleep_from_hour,
        TRUE_MODEL.asleep_until_hour,
        TRUE_MODEL.asleep_spread_h,
    )

    return pd.DataFrame(
        {
            "time": target_time - pd.Timedelta(minutes=30),
            "target_time": target_time,
            "T_out": t_out,
            "direct_radiation": direct,
            "diffuse_radiation": diffuse,
            "temperature": t_out,
            "state": np.where(cooling, COOLING_STATE, OFF_STATE),
            "flow_lpm": np.where(cooling, COOLING_FLOW_LPM, 0.0),
            "T_supply": np.where(cooling, COOLING_SUPPLY_C, COOLING_RETURN_C),
            "T_return": COOLING_RETURN_C,
            "baseload_w": 200.0 + 150.0 * (1.0 - asleep),
            "shutter_0": shutter,
            "presence_0": np.where((hour >= 17.0) | (hour < 8.0), "home", "not_home"),
            "T_air": 21.0,
            "room_temperature_0": 21.0,
            "room_temperature_1": 21.0,
        }
    )


class _ShutWindows(BuildingThermalIdentifier):
    """The synthetic house never opens its windows, so its fits hold them
    shut at TRUE_MODEL's, as configured extensions are held: free, they are
    six parameters this data cannot see, and the fit wanders through them -
    three times the evaluations for the same other parameters. Its living
    room has no air of its own either (see
    test_the_occupants_warm_the_living_rooms_air_first), held likewise. Nor
    a screed, and no water side to show one: each run's heat is constant at
    a constant supply, which no floor - screed or none - gives."""

    def _fit_screed(self, df: pd.DataFrame) -> tuple[float, float, float]:
        return 0.0, 0.0, 0.0

    def _bounds(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        lower, initial, upper = super()._bounds()
        shut = [
            "window" in name or name == "ua_living_air_w_per_k"
            for name in self.PARAMETER_NAMES
        ]
        lower[shut] = initial[shut] = upper[shut] = self._parameters(TRUE_MODEL)[shut]

        return lower, initial, upper


def _identifier() -> BuildingThermalIdentifier:
    identifier = _ShutWindows(latitude=52.39, longitude=5.79)
    identifier.room_areas_m2 = [
        TRUE_LIVING_AREA_M2,
        TRUE_ZONE_AREA_M2 - TRUE_LIVING_AREA_M2,
    ]
    identifier.room_temperature_columns = ["room_temperature_0", "room_temperature_1"]
    identifier.thermostat_room_index = 0
    identifier.volume_m3 = TRUE_VOLUME_M3
    # The living room's glass behind its shutter, the rest's never covered.
    identifier.glazing_areas_m2 = [
        TRUE_LIVING_GLASS_M2,
        TRUE_SOUTH_GLASS_M2 - TRUE_LIVING_GLASS_M2,
    ]
    identifier.glazing_in_thermostat_room = [True, False]
    identifier.shutter_areas_m2 = [TRUE_LIVING_GLASS_M2]
    identifier.shutter_columns = ["shutter_0"]
    identifier.shutter_in_thermostat_room = [True]
    identifier.presence_columns = ["presence_0"]
    return identifier


def _simulate(
    rng: np.random.Generator,
    wind_kmh: np.ndarray | None = None,
    rest_loss_w: np.ndarray | None = None,
    true_model: BuildingThermalModel = TRUE_MODEL,
) -> pd.DataFrame:
    """Generate a room-temperature trajectory from the known ODE parameters.

    The forcing is taken from prepare() itself, so the test exercises the real
    irradiance transposition, shutter handling and calorimetry rather than a
    second, parallel implementation of them.

    With wind, the zone also loses INFILTRATION_W_PER_K_M_S per K of
    indoor-outdoor difference per m/s of it - physics TRUE_MODEL lacks; with
    rest_loss_w, the rest loses that heat (W) as well, an open window.
    """

    identifier = _identifier()
    raw = _raw_frame()

    if wind_kmh is not None:
        raw["wind_speed"] = wind_kmh

    prepared = identifier.prepare(raw)

    inputs = identifier._inputs(true_model, prepared)

    a_d, b_d = discretize_zoh(*zone_state_space(true_model), DT_SECONDS)
    observations = zone_observations(true_model)
    share = true_model.living_area_fraction

    state = np.full(4, 21.0)
    rooms = np.empty((len(prepared), 2))

    wind = prepared.get("wind_m_per_s", pd.Series(0.0, index=prepared.index))

    for i in range(len(prepared)):
        # What the thermometers read of the state, which for TRUE_MODEL is
        # each room node alone.
        rooms[i] = observations @ state
        forcing = inputs[i].copy()
        # Into the rooms, like the other internal flows (index 1).
        zone = share * state[0] + (1.0 - share) * state[1]
        forcing[1] -= INFILTRATION_W_PER_K_M_S * wind.iloc[i] * (zone - forcing[0])
        if rest_loss_w is not None:
            forcing[3] -= rest_loss_w[i]
        state = a_d @ state + b_d @ forcing

    noisy = rooms + rng.normal(0.0, MEASUREMENT_NOISE_STD_C, rooms.shape)
    read = np.round(noisy / SENSOR_RESOLUTION_C) * SENSOR_RESOLUTION_C

    raw["room_temperature_0"] = read[:, 0]
    raw["room_temperature_1"] = read[:, 1]

    return raw


@functools.cache
def _fitted():
    """One fit, shared by every test that only needs a calibrated model: the
    fit is the slow part, and nothing these tests check depends on it being
    their own. `now` sits three quarters in, for the tests that need a frame
    reaching past it, as the loader returns when asked for a forecast."""

    df = _simulate(np.random.default_rng(14))
    now = df["target_time"].iloc[len(df) * 3 // 4]

    identifier = _identifier()
    identifier.calibrate(df)

    return df, now, identifier.model, identifier.parameter_std_errors


def _calibrated():
    """A calibrated identifier of its own - the model is copied, so a test may
    break it - with the frame it was fitted on and where now is in it."""

    df, now, model, std_errors = _fitted()
    identifier = _identifier()
    identifier.model = replace(model)
    identifier.parameter_std_errors = dict(std_errors or {})

    return identifier, df.copy(), now


def test_calibrate_fits_the_screed_against_its_own_fit_without_one(monkeypatch):
    """The screed is read off the slabs of a fit without one, made from the
    same data - never off the saved model's - so how often calibration has
    run does not change the model."""

    screed = (6.0e6, 1900.0, 1400.0)
    fitted_against = []

    def fit_screed(self, df):
        fitted_against.append(self.model.screed_capacity_j_per_k)
        return screed

    monkeypatch.setattr(_ShutWindows, "_fit_screed", fit_screed)
    df = _simulate(np.random.default_rng(14))
    identifier = _identifier()

    first = identifier.calibrate(df.copy())

    assert fitted_against == [0.0]
    assert (
        first.screed_capacity_j_per_k,
        first.screed_to_slab_w_per_k,
        first.screed_pipe_ua_w_per_k,
    ) == screed

    assert vars(identifier.calibrate(df.copy())) == pytest.approx(vars(first))
    assert fitted_against == [0.0] * 2


def test_calibrate_fits_the_windows_on_every_season_and_holds_them(monkeypatch):
    """The windows' overnight opening shows on warm nights alone, which the
    recency weights leave next to nothing of by winter: fitted first with
    every day weighing the same, then held while the rest is fitted."""

    monkeypatch.setattr(
        _ShutWindows, "_fit_screed", lambda self, df: (6.0e6, 1900.0, 1400.0)
    )
    fits = []

    def fit(self, train_df, plan, start, f_scale, half_life_days=None):
        lower, _, upper = BuildingThermalIdentifier._bounds(self)
        windows = list(self.WINDOW_PARAMETERS)
        fits.append((half_life_days, (lower == upper)[windows].all()))
        x = np.clip(start, *self._bounds()[::2])

        return x, np.zeros_like(x), 0.0

    monkeypatch.setattr(_ShutWindows, "_fit", fit)
    _identifier().calibrate(_simulate(np.random.default_rng(14)))

    assert all(
        "window" in BuildingThermalIdentifier.PARAMETER_NAMES[index]
        for index in BuildingThermalIdentifier.WINDOW_PARAMETERS
    )
    assert fits == [(np.inf, False), (None, True), (None, True)]


def test_calibrate_recovers_known_parameters():
    identifier, _, _ = _calibrated()
    model = identifier.model

    # The two conductances and the solar aperture set the zone's steady-state
    # energy balance, which is what planning depends on.
    assert model.ua_envelope_w_per_k == pytest.approx(
        TRUE_MODEL.ua_envelope_w_per_k, rel=0.15
    )
    assert model.ua_air_mass_w_per_k == pytest.approx(
        TRUE_MODEL.ua_air_mass_w_per_k, rel=0.25
    )
    assert model.a_eff_m2 == pytest.approx(TRUE_MODEL.a_eff_m2, rel=0.15)
    assert model.internal_gain_fraction == pytest.approx(
        TRUE_MODEL.internal_gain_fraction, abs=0.2
    )
    # The mass capacity sets how long the building coasts, the quantity the
    # whole two-node structure exists for.
    assert model.c_mass_j_per_k == pytest.approx(TRUE_MODEL.c_mass_j_per_k, rel=0.25)


def test_validate_reports_forward_simulation_accuracy():
    identifier, df, _ = _calibrated()
    metrics = identifier.validate(df)

    assert metrics["scored_samples"] > 0
    # Well inside the sensor's own 0.1 K resolution would be suspicious; a few
    # tenths of a kelvin over a six-hour open-loop rollout is the real target.
    assert metrics["mae"] < 0.3
    assert abs(metrics["bias_k"]) < 0.2
    assert metrics["mae_free_float"] < 0.3
    assert metrics["mae_active"] < 0.5


def test_validate_flags_a_parameter_pinned_at_a_bound(caplog):
    identifier, df, _ = _calibrated()
    # The synthetic sensor reads pure air, which is its own lower bound: the
    # fit sits on it by construction, so count only what pinning adds.
    before = identifier.validate(df)["pinned_parameters"]

    identifier.model.ua_envelope_w_per_k = identifier.MAX_UA_ENVELOPE_W_PER_K

    with caplog.at_level("WARNING"):
        metrics = identifier.validate(df)

    assert metrics["pinned_parameters"] == before + 1
    assert "ua_envelope_w_per_k is pinned at a bound" in caplog.text


def test_floor_heat_sign_follows_the_mode():
    """One model covers heating and cooling because this term carries the sign."""

    flow = np.array([COOLING_FLOW_LPM])

    heating = floor_heat_w(flow, np.array([35.0]), np.array([30.0]))
    cooling = floor_heat_w(flow, np.array([16.0]), np.array([19.0]))

    assert heating[0] > 0.0
    assert cooling[0] < 0.0

    # Energy balance: the same flow and the same temperature difference must
    # move the same amount of heat, only in the other direction.
    assert heating[0] == pytest.approx(-floor_heat_w(flow, 30.0, 35.0)[0])


def test_a_step_that_began_on_hot_water_brings_the_floor_only_its_own_heat():
    """The floor's heat is formed per sample (see dataset): a step whose first
    five minutes still heated the tank brings the floor the other two samples'
    heat, not the tank's with it."""

    states = HeatPumpStates()
    frame = _raw_frame().head(4)
    samples = {
        "state": [states.dhw, states.heating, states.heating],
        "flow_lpm": [18.0, 18.0, 18.0],
        "T_supply": [54.0, 25.0, 25.0],
        "T_return": [49.0, 22.0, 22.0],
    }

    for name, values in samples.items():
        frame = frame.drop(columns=name)

        for k, value in enumerate(values):
            frame[f"{name}_{k}"] = value

    prepared = _identifier().prepare(frame)
    heating = floor_heat_w(np.array([18.0]), np.array([25.0]), np.array([22.0]))[0]

    assert prepared["Q_floor_w"].to_numpy() == pytest.approx(2.0 / 3.0 * heating)
    # The step itself as before: the state at its end, its readings' mean.
    assert (prepared["state"] == states.heating).all()
    assert prepared["T_supply"].to_numpy() == pytest.approx(104.0 / 3.0)


def test_closed_shutter_blocks_solar_gain():
    irradiance = np.array([600.0, 600.0])
    gain = solar_gain_w(6.0, np.array([1.0, 0.0]), irradiance)

    assert gain[0] == pytest.approx(6.0 * 600.0)
    assert gain[1] == 0.0


def test_a_shut_shutter_still_passes_part_of_the_sun():
    """A cover reading its closed position is shut, and the glass behind it
    gets the closed-shutter share of the open gain - not none."""

    identifier = _identifier()
    identifier.shutter_closed_positions = [18.0] * len(identifier.shutter_columns)
    frame = _raw_frame()
    frame[identifier.shutter_columns] = 18.0
    shut = identifier.prepare(frame)
    frame[identifier.shutter_columns] = 100.0
    open_ = identifier.prepare(frame)

    assert (shut["open_living"] == 0.0).all()

    sunny = open_["I_facade_w_per_m2"].to_numpy() > 100.0
    # Asleep by floor area: the room's gain is its sun alone, also around
    # waking on a sunny morning.
    model = replace(
        TRUE_MODEL, closed_shutter_gain_fraction=0.1, asleep_in_rest_fraction=None
    )
    # The living room's own heat, its air's included.
    shut_in, open_in = identifier._inputs(model, shut), identifier._inputs(model, open_)
    ratio = shut_in[sunny][:, [2, 6, 7]].sum(axis=1) / (
        open_in[sunny][:, [2, 6, 7]].sum(axis=1)
    )

    assert ratio == pytest.approx(0.1)


def test_occupancy_adds_metabolic_heat_to_the_air_node():
    identifier = _identifier()
    prepared = identifier.prepare(_raw_frame())

    inputs = identifier._inputs(TRUE_MODEL, prepared)
    occupants = prepared["occupants"].to_numpy(dtype=float)

    empty = occupants == 0
    occupied = occupants == 1

    difference = inputs[occupied, 1].mean() - inputs[empty, 1].mean()
    baseload_difference = TRUE_MODEL.internal_gain_fraction * (
        prepared.loc[occupied, "baseload_w"].mean()
        - prepared.loc[empty, "baseload_w"].mean()
    )

    assert difference - baseload_difference == pytest.approx(
        Q_PERSON_SENSIBLE_W, abs=1e-6
    )


def test_a_tracker_away_while_the_hot_water_runs_as_usual_goes_unreported():
    """A tracker away for days while the household draws hot water as it does
    with everyone in is the tracker's fault; one person away with their
    share of the water not drawn, away together with none drawn, or out for
    the day, is the household's."""

    identifier = _identifier()
    identifier.presence_columns = ["presence_0", "presence_1"]
    time = pd.date_range("2026-10-01", periods=30 * 96, freq="15min", tz="UTC")
    day = (time - time[0]).days.to_numpy()
    quarter = np.arange(len(time)) % 96
    # A draw of 5 K at the bottom sensor in the morning and one at night,
    # the tank reheated in the step after.
    morning, night = quarter == 28, quarter == 88
    trip = (day >= 3) & (day < 8)
    together_away = (day >= 20) & (day < 27)
    stuck = (day >= 10) & (day < 18)
    # Out from noon on day 28 to noon the next.
    day_out = ((day == 28) & (quarter >= 48)) | ((day == 29) & (quarter < 48))
    drawn = (morning & ~trip) | night
    bottom = np.where(drawn & ~together_away, 40.0, 45.0)
    first = np.where(trip | together_away | day_out, "not_home", "home")
    second = np.where(stuck | together_away, "not_home", "home")
    frame = pd.DataFrame(
        {
            "time": time,
            "presence_0": first,
            "presence_1": second,
            "tank_bottom_c": bottom,
        }
    )

    trusted = identifier._trusted_presence(frame)

    assert trusted.loc[stuck, "presence_1"].isna().all()
    assert trusted.loc[~stuck, "presence_1"].notna().all()
    assert trusted["presence_0"].notna().all()
    assert (trusted.loc[trip | day_out, "presence_0"] == "not_home").all()
    assert (trusted.loc[together_away, ["presence_0", "presence_1"]] == "not_home").all(
        axis=None
    )


def test_presence_not_yet_recorded_is_the_usual_not_nobody_home():
    """Before its tracker was recorded the household is home as it usually is
    at that time of day, not away."""

    identifier = _identifier()
    raw = _raw_frame()
    measured = identifier.prepare(raw)
    unrecorded = raw["time"] < raw["time"].min() + pd.Timedelta(days=1)
    raw.loc[unrecorded, "presence_0"] = np.nan
    prepared = identifier.prepare(raw)

    early = prepared["time"] < prepared["time"].min() + pd.Timedelta(days=1)
    np.testing.assert_array_equal(
        prepared.loc[early, "occupants"], measured.loc[early, "occupants"]
    )


def test_asleep_the_occupants_heat_moves_to_the_bedrooms():
    identifier = _identifier()
    prepared = identifier.prepare(_raw_frame())

    by_area = identifier._inputs(
        replace(TRUE_MODEL, asleep_in_rest_fraction=None), prepared
    )
    upstairs = identifier._inputs(TRUE_MODEL, prepared)

    local = pd.DatetimeIndex(prepared["time"]).tz_convert(LOCAL_TIMEZONE)
    asleep = night_share(
        local.hour + local.minute / 60.0,
        TRUE_MODEL.asleep_from_hour,
        TRUE_MODEL.asleep_until_hour,
        TRUE_MODEL.asleep_spread_h,
    )
    # Asleep in the small hours, awake in the afternoon.
    assert asleep[local.hour == 3].min() > 0.99
    assert asleep[local.hour == 15].max() < 0.01
    people_w = prepared["occupants"].to_numpy(dtype=float) * Q_PERSON_SENSIBLE_W
    moved = by_area[:, 2] - upstairs[:, 2]

    # The thermostat's room's floor-area share of them, asleep only; the
    # dwelling keeps all of it.
    assert moved.max() > 0.0
    np.testing.assert_allclose(
        moved, asleep * TRUE_MODEL.living_area_fraction * people_w, atol=1e-9
    )
    np.testing.assert_allclose(
        upstairs[:, 2] + upstairs[:, 3], by_area[:, 2] + by_area[:, 3], atol=1e-9
    )
    np.testing.assert_array_equal(upstairs[:, 1], by_area[:, 1])


def test_before_a_day_off_the_household_sleeps_its_own_hours():
    """Friday's and Saturday's nights take their own hours, read off the
    electricity of those nights alone; the others keep theirs."""

    identifier = _identifier()
    prepared = identifier.prepare(_raw_frame())
    weekend = prepared["weekend_night"].to_numpy(dtype=bool)
    local = pd.DatetimeIndex(prepared["time"]).tz_convert(LOCAL_TIMEZONE)
    assert weekend[(local.day_of_week == 6) & (local.hour == 8)].all()
    assert not weekend[(local.day_of_week == 0) & (local.hour == 8)].any()

    # A household up at 8:30 after those nights, at 6:30 after the others.
    hour = prepared["hour"].to_numpy(dtype=float)
    asleep = night_share(hour, 23.0, np.where(weekend, 8.5, 6.5), 0.25)
    prepared["baseload_w"] = 120.0 + 200.0 * (1.0 - asleep)

    to_bed, up, _, asleep_w, weekend_to_bed, weekend_up = identifier._measured_sleep(
        prepared
    )
    assert (to_bed, up, weekend_to_bed, weekend_up) == pytest.approx(
        (23.0, 6.5, 23.0, 8.5), abs=0.1
    )
    assert asleep_w == pytest.approx(120.0, abs=5.0)

    # At 7:30 the household is up on a Monday and still asleep on a Sunday.
    model = replace(
        TRUE_MODEL, weekend_asleep_from_hour=23.0, weekend_asleep_until_hour=8.5
    )
    own = identifier._inputs(model, prepared)
    shared = identifier._inputs(replace(model, weekend_asleep_from_hour=None), prepared)
    morning = (local.hour == 7) & (local.minute == 30)
    assert np.allclose(own[morning & ~weekend], shared[morning & ~weekend])
    sunday = morning & weekend & (prepared["occupants"].to_numpy() > 0)
    assert sunday.any()
    # Asleep, their heat is upstairs rather than at the thermostat.
    assert (own[sunday, 6] < shared[sunday, 6]).all()


def test_awake_the_household_and_what_it_switches_on_are_in_the_living_room():
    identifier = _identifier()
    prepared = identifier.prepare(_raw_frame())
    standby_w = float(prepared["baseload_w"].quantile(0.2))
    model = replace(TRUE_MODEL, asleep_baseload_w=standby_w)

    by_area = identifier._inputs(model, prepared)
    living = identifier._inputs(replace(model, awake_in_living_fraction=1.0), prepared)

    local = pd.DatetimeIndex(prepared["time"]).tz_convert(LOCAL_TIMEZONE)
    awake = 1.0 - night_share(
        local.hour + local.minute / 60.0,
        model.asleep_from_hour,
        model.asleep_until_hour,
        model.asleep_spread_h,
    )
    people_w = prepared["occupants"].to_numpy(dtype=float) * Q_PERSON_SENSIBLE_W
    # The standby stays spread by floor area; only what runs above it moves.
    switched_on_w = model.internal_gain_fraction * np.clip(
        prepared["baseload_w"].to_numpy(dtype=float) - standby_w, 0.0, None
    )
    # The room's and its air's together (see
    # test_the_occupants_warm_the_living_rooms_air_first).
    moved = living[:, 2] + living[:, 6] - by_area[:, 2] - by_area[:, 6]

    assert moved.max() > 0.0
    np.testing.assert_allclose(
        moved,
        (1.0 - model.living_area_fraction) * (switched_on_w + awake * people_w),
        atol=1e-9,
    )
    np.testing.assert_allclose(
        living[:, 2] + living[:, 3] + living[:, 6],
        by_area[:, 2] + by_area[:, 3] + by_area[:, 6],
        atol=1e-9,
    )
    np.testing.assert_array_equal(living[:, 1], by_area[:, 1])


def test_validate_flags_a_physically_impossible_aperture(caplog):
    """A converged fit is not the same as an identified window.

    Real cooling-season data produced an effective aperture under 6% of the
    configured glass area with a small standard error - statistically
    determined, physically impossible, since it implies a g-value no glazing
    has. Validation has to say so rather than report the fit as a result.
    """

    identifier, df, _ = _calibrated()

    identifier.model.a_eff_m2 = 0.05 * TRUE_LIVING_GLASS_M2
    identifier.model.a_eff_rest_m2 = 0.05 * (TRUE_SOUTH_GLASS_M2 - TRUE_LIVING_GLASS_M2)

    with caplog.at_level("WARNING"):
        metrics = identifier.validate(df)

    assert metrics["implausible_aperture"] == 1.0
    assert metrics["aperture_fraction"] == pytest.approx(0.05)
    assert "no real glazing has" in caplog.text


def test_validate_accepts_a_realistic_aperture():
    identifier, df, _ = _calibrated()

    # The synthetic truth is 6 of 14 m2, a g-value times frame factor of 0.43 -
    # an ordinary double-glazed window.
    metrics = identifier.validate(df)

    assert metrics["implausible_aperture"] == 0.0


def test_shading_is_weighted_by_glass_area():
    """A large screen must outweigh a small window, which is why the areas are
    configured per shutter rather than averaged over shutters.
    """

    identifier = _identifier()
    identifier.glazing_areas_m2 = [12.0, 3.0]
    identifier.shutter_areas_m2 = [12.0, 3.0]
    identifier.shutter_columns = ["shutter_0", "shutter_1"]

    # Big window fully open, small one shut.
    df = pd.DataFrame({"shutter_0": [100.0], "shutter_1": [0.0]})

    assert identifier._shutter_open_fraction(df)[0] == pytest.approx(12.0 / 15.0)

    # Reversed: the same unweighted mean, a very different physical result.
    df = pd.DataFrame({"shutter_0": [0.0], "shutter_1": [100.0]})

    assert identifier._shutter_open_fraction(df)[0] == pytest.approx(3.0 / 15.0)


def test_glass_without_a_shutter_is_always_unshaded():
    identifier = _identifier()
    identifier.glazing_areas_m2 = [10.0, 5.0]
    identifier.shutter_areas_m2 = [5.0]
    identifier.shutter_columns = ["shutter_0"]

    df = pd.DataFrame({"shutter_0": [0.0]})

    # The 10 m2 without a cover keeps contributing while the 5 m2 is shut.
    assert identifier._shutter_open_fraction(df)[0] == pytest.approx(10.0 / 15.0)


def test_validate_flags_a_model_that_loses_to_persistence(caplog):
    """Holding the last measurement is the baseline any thermal model must beat.

    It costs nothing and is hard to beat indoors over a few hours, so a model
    that loses to it is adding error rather than information - which a small
    MAE next to the 0.1 K sensor resolution can otherwise hide.
    """

    identifier, df, _ = _calibrated()

    # A badly wrong envelope makes the dynamics drift away from every anchor.
    identifier.model.ua_envelope_w_per_k = identifier.MAX_UA_ENVELOPE_W_PER_K

    with caplog.at_level("WARNING"):
        metrics = identifier.validate(df)

    assert metrics["skill_vs_persistence"] <= 0.0
    assert "adding error, not information" in caplog.text


def test_validate_reports_positive_skill_for_the_calibrated_model():
    identifier, df, _ = _calibrated()

    metrics = identifier.validate(df)

    assert metrics["mae_persistence"] > 0.0
    # On synthetic data generated by this very model, it must beat the baseline.
    assert metrics["skill_vs_persistence"] > 0.0


def test_validate_splits_skill_by_regime():
    """An overall skill averages over two regimes with very different counts.

    Planning only ever acts while the floor circuit runs, so that regime needs
    its own baseline and its own number - otherwise a model that fails exactly
    there still reports a healthy headline figure.
    """

    identifier, df, _ = _calibrated()

    metrics = identifier.validate(df)

    for regime in ("free_float", "active"):
        assert metrics[f"skill_{regime}"] <= 1.0
        assert metrics[f"mae_persistence_{regime}"] > 0.0
        assert metrics[f"samples_{regime}"] > 0.0

    # The headline is not simply one of the two.
    assert metrics["samples_free_float"] + metrics["samples_active"] == pytest.approx(
        metrics["scored_samples"]
    )
    assert metrics["active_windows"] > 0.0


def test_validate_reports_too_few_active_windows_as_untested(caplog):
    """Samples inside one rollout are not independent observations.

    With only a handful of windows containing floor activity, the active skill
    is noise, and saying so is the difference between "this model failed" and
    "this model has not been tried".
    """

    identifier, df, _ = _calibrated()

    identifier.MIN_ACTIVE_WINDOWS = 10_000

    with caplog.at_level("WARNING"):
        metrics = identifier.validate(df)

    assert metrics["active_windows"] < 10_000
    assert "effectively untested" in caplog.text
    # Not reported as a failure of the model.
    assert "cannot predict the response" not in caplog.text


def test_validate_flags_a_model_that_cannot_predict_the_forced_response(caplog):
    identifier, df, _ = _calibrated()

    identifier.MIN_ACTIVE_WINDOWS = 1
    # Break the balance delivered heat enters: with five times the envelope
    # loss it leaks out far faster than it does. Breaking the slab alone no
    # longer does it, since the sun warms the room node and is still predicted
    # in the same windows.
    identifier.model.ua_envelope_w_per_k *= 5.0

    with caplog.at_level("WARNING"):
        metrics = identifier.validate(df)

    assert metrics["skill_active"] <= 0.0
    assert "cannot predict the response" in caplog.text


def test_zone_temperature_is_weighted_by_floor_area():
    """Thermostats are not spread evenly over a dwelling.

    Four of this installation's five zones are upstairs, so a plain average
    counts the ground floor for 20% of a temperature it is half the area of.
    With warm air collecting upstairs that biases the modelled temperature, so
    the mean is weighted by the area each sensor stands for.
    """

    identifier = _identifier()
    identifier.room_temperature_columns = ["room_temperature_0", "room_temperature_1"]
    identifier.room_areas_m2 = [36.0, 4.0]

    df = _raw_frame()
    df["room_temperature_0"] = 20.0
    df["room_temperature_1"] = 30.0

    prepared = identifier.prepare(df)

    # Weighted: (36*20 + 4*30) / 40 = 21.0, not the plain mean of 25.0.
    assert prepared["T_air"].iloc[0] == pytest.approx(21.0)


def test_a_dropped_out_sensor_drops_its_weight_too():
    identifier = _identifier()
    identifier.room_temperature_columns = ["room_temperature_0", "room_temperature_1"]
    identifier.room_areas_m2 = [36.0, 4.0]

    df = _raw_frame()
    df["room_temperature_0"] = 20.0
    df["room_temperature_1"] = np.nan

    prepared = identifier.prepare(df)

    # The remaining sensor stands for the whole zone rather than being diluted,
    # and the rest of the house going unmeasured does not void the step.
    assert prepared["T_air"].iloc[0] == pytest.approx(20.0)
    assert prepared["T_living"].iloc[0] == pytest.approx(20.0)
    assert prepared["T_rest"].isna().all()


def test_volume_is_derived_from_the_zone_areas_and_ceiling_height():
    """One fact, one place. A separately configured volume would be a second
    place for the same geometry to be wrong.
    """

    config = _config()
    identifier = BuildingThermalIdentifier(latitude=52.39, longitude=5.79)
    identifier.dataset(config)

    expected = sum(room.area_m2 for room in config.building.rooms) * (
        config.building.ceiling_height
    )

    assert identifier.volume_m3 == pytest.approx(expected)
    assert identifier.room_areas_m2 == [room.area_m2 for room in config.building.rooms]


def test_a_room_may_name_the_thermostat_that_opens_its_loops():
    """[area, thermometer, thermostat mode]: the mode is loaded per sample
    beside the heat it splits (see prepare); a room without one is open."""

    config = _config()
    rooms = config.building.rooms
    rooms[1] = type(rooms[1]).model_validate(
        [rooms[1].area_m2, "sensor.bedroom", ["climate.bedroom", "state"]]
    )
    identifier = BuildingThermalIdentifier(latitude=52.39, longitude=5.79)
    definition = identifier.dataset(config)
    loaded = {d.name: d for d in definition.definitions}

    assert rooms[0].climate is None
    # Without an attribute, its mode rather than Home Assistant's numeric value.
    plain = type(rooms[1]).model_validate([7.0, "sensor.bath", "climate.bath"])
    assert plain.climate.attribute == "state"
    assert identifier.room_climate_columns == [None, "room_climate_1"]
    assert loaded["room_climate_1"].sensor.entity_id == "climate.bedroom"
    assert loaded["room_climate_1"].sensor.attribute == "state"


def test_every_series_the_building_loads_is_joined_onto_its_grid():
    """A definition left out of the joins is loaded and then dropped: the
    baseload was, once taken from the meters' balance."""

    definition = BuildingThermalIdentifier(latitude=52.39, longitude=5.79).dataset(
        _config()
    )
    joined = {join.right for join in definition.joins} | {
        join.left for join in definition.joins
    }

    assert {d.name for d in definition.definitions} <= joined
    assert "baseload_w" in joined


def test_filter_infers_the_unmeasured_mass_node():
    """The point of the filter: a state nothing measures still gets corrected.

    Hard-resetting the measured states while letting the unmeasured ones
    free-run leaves them inconsistent, which is neither simulation nor
    estimation. The filter has to pull the slabs towards something the
    measured rooms support.
    """

    identifier, df, _ = _calibrated()

    prepared = identifier.prepare(df)
    model = identifier.model
    a, b = zone_state_space(model)

    measured = prepared[["T_living", "T_rest"]].to_numpy(dtype=float)
    estimates = kalman_states(
        a,
        b,
        measured,
        identifier._inputs(model, prepared),
        prepared["dt_seconds"].to_numpy(dtype=float),
        identifier.PROCESS_NOISE_W,
        identifier.SENSOR_RESOLUTION_K**2 / 12.0,
        zone_observations(model),
        identifier.DISTURBANCE_INPUTS,
    )

    assert estimates.shape == (len(prepared), 4)
    # The measured states track their measurements closely...
    assert np.abs(estimates[100:, :2] - measured[100:]).mean() < 0.1
    # ...while each slab is a distinct, inferred quantity rather than a copy
    # of its room.
    assert np.abs(estimates[100:, 2] - estimates[100:, 0]).mean() > 0.0


def test_filter_result_does_not_hinge_on_the_process_noise():
    """Above the sensor's own noise the estimate must stop depending on it.

    A filter setting that changes the verdict would make the comparison between
    the two structures a matter of tuning rather than of evidence.
    """

    identifier, df, _ = _calibrated()

    scores = []

    for noise_w in (3_000.0, 10_000.0, 30_000.0):
        identifier.PROCESS_NOISE_W = noise_w
        scores.append(identifier.validate(df)["skill_vs_persistence"])

    assert max(scores) - min(scores) < 0.05


def test_validate_flags_an_envelope_that_reacts_too_weakly(caplog):
    """A mean error cannot show a wrong reaction to the drive.

    If the envelope conductance is off, the error a window ends with grows with
    the indoor-outdoor difference that drove it - and it does so in both
    directions, so the two halves cancel in any average. Halving the
    conductance is exactly that failure.
    """

    identifier, df, _ = _calibrated()

    identifier.model.ua_envelope_w_per_k *= 0.5

    with caplog.at_level("WARNING"):
        metrics = identifier.validate(df)

    assert metrics["envelope_bias_slope_k_per_k"] < 0.0
    assert metrics["envelope_bias_span_k"] > identifier.SENSOR_RESOLUTION_K
    assert "envelope response is too weak" in caplog.text


def test_validate_reports_no_envelope_trend_for_the_calibrated_model(caplog):
    identifier, df, _ = _calibrated()

    with caplog.at_level("WARNING"):
        metrics = identifier.validate(df)

    # Fitted to data this model generated, so its reaction to the drive must
    # not be distinguishable from no reaction at all. The raw slope is never
    # exactly zero - what matters is that it stays within its own uncertainty.
    assert abs(metrics["envelope_bias_slope_k_per_k"]) <= (
        identifier.SIGNIFICANT_SLOPE_STD_ERRORS
        * metrics["envelope_bias_slope_std_error"]
    )
    assert "envelope response is too" not in caplog.text


def test_envelope_trend_ignores_sunlit_windows():
    """Solar gain and the outdoor difference move together, so a trend fitted
    over every window measures the net of two errors instead of the envelope.

    Measured on real data: over all windows the single-node model this
    replaced slopes +0.0009 K/K and looks clean, while after dark it slopes
    -0.0218 - its oversized solar term cancelling its own envelope error. Only
    dark windows
    isolate the envelope.
    """

    identifier, df, _ = _calibrated()

    metrics = identifier.validate(df)

    prepared = identifier.prepare(df)
    sunlit = prepared["shutter_open_fraction"] * prepared["I_facade_w_per_m2"]

    assert metrics["dark_windows"] > 0
    # The trend must rest on fewer windows than the run has in total, or it is
    # not excluding anything.
    assert (sunlit >= identifier.NEGLIGIBLE_SOLAR_GAIN_W).any()
    assert metrics["dark_windows"] < metrics["scored_samples"] / (
        identifier.ROLLOUT_HORIZON_HOURS * 4
    )


def _windy_days() -> np.ndarray:
    """Wind (km/h), steady within a day and random between days: independent
    of the daily indoor-outdoor cycle, and of this module's own day-periodic
    cooling and shutter patterns, which a periodic wind would line up with."""

    day = np.arange(N_DAYS * SAMPLES_PER_DAY) // SAMPLES_PER_DAY

    return np.random.default_rng(1).uniform(0.0, 40.0, N_DAYS)[day]


def test_validate_flags_heat_lost_to_wind_the_model_lacks(caplog):
    """Wind takes heat the model has no term for, and validation says so.

    Whether as wind or as envelope is the data's to settle: the loss scales
    with wind times the indoor-outdoor difference, which over these days
    correlates 0.85 with the difference alone, so most of it - the mean wind's
    share - reads as an envelope conducting more than the model, and only the
    day-to-day variation as wind. Both mean the zone loses heat the model
    keeps."""

    identifier, _, _ = _calibrated()
    windy = _simulate(np.random.default_rng(14), wind_kmh=_windy_days())

    with caplog.at_level("WARNING"):
        metrics = identifier.validate(windy)

    # The loss reads as envelope here, the wind's own slope within its error:
    # never as wind bringing heat.
    assert metrics["envelope_bias_slope_k_per_k"] < 0.0
    assert metrics["wind_bias_slope_k_per_k_m_s"] < metrics["wind_bias_slope_std_error"]
    assert (
        "loses more heat with the wind" in caplog.text
        or "the envelope response is too weak" in caplog.text
    )


def test_validate_reports_no_wind_trend_where_wind_changes_nothing(caplog):
    identifier, df, _ = _calibrated()
    # The same trajectory, now with wind the zone never felt.
    df["wind_speed"] = _windy_days()

    with caplog.at_level("WARNING"):
        metrics = identifier.validate(df)

    assert abs(metrics["wind_bias_slope_k_per_k_m_s"]) <= (
        identifier.SIGNIFICANT_SLOPE_STD_ERRORS * metrics["wind_bias_slope_std_error"]
    )
    assert "with the wind" not in caplog.text


def test_forecast_starts_where_the_measurements_stop():
    identifier, df, now = _calibrated()

    forecast = identifier.forecast(df, now)

    assert forecast.index.min() <= now
    assert forecast.index.max() > now
    # It picks up from the filter, so the first value is what the filter had.
    estimated = identifier.estimate(df[df["target_time"] <= now])
    assert forecast["living"].iloc[0] == pytest.approx(
        estimated["living"].iloc[-1], abs=1e-6
    )


def test_trajectory_is_the_filter_until_now_and_the_forecast_after():
    """One filter pass for both halves: what a plan starts from, and the
    history the dashboard draws it against."""

    identifier, df, now = _calibrated()

    trajectory = identifier.trajectory(df, now)
    forecast = identifier.forecast(df, now)
    past = trajectory.index < forecast.index.min()

    assert trajectory.loc[~past, "mass"].to_numpy() == pytest.approx(
        forecast["mass"].to_numpy()
    )
    assert trajectory.loc[past, "measured"].notna().any()
    assert trajectory.loc[trajectory.index > now, "measured"].isna().all()


def test_two_node_forecast_carries_the_thermostat_reading():
    """The curve drawn against the measurement has to be the same quantity:
    the thermostat reads its room's air, not its slab."""

    identifier, df, now = _calibrated()

    forecast = identifier.forecast(df, now)

    assert forecast["reading"].to_numpy() == pytest.approx(
        forecast["living"].to_numpy()
    )


def test_forecast_delivers_no_heat_to_the_zone():
    """Free-running: it answers what the house does if nothing is done to it.

    There is no decision in it, which is why it does not live in the optimizer.
    """

    identifier, df, now = _calibrated()

    # Cooling runs in the synthetic frame, so a forecast that used them would
    # visibly pull the zone down.
    with_cooling = identifier.forecast(df, now)

    cold = df.copy()
    cold["state"] = "Uit"
    cold["flow_lpm"] = 0.0
    without = identifier.forecast(cold, now)

    # The past differs (the filter saw different history), but the forward part
    # must not respond to floor heat at all.
    assert len(with_cooling) == len(without)


def test_forecast_takes_the_rooms_unexplained_heat_by_time_of_day():
    """A window opened upstairs every night, which no sensor sees, shows in
    the filter and recurs in the forecast - only at night, only upstairs."""

    loss_w = 300.0
    raw = _raw_frame()
    hour = pd.DatetimeIndex(raw["target_time"]).tz_convert(LOCAL_TIMEZONE).hour
    night = np.asarray(hour < 6)
    identifier = _identifier()
    identifier.model = TRUE_MODEL
    now = raw["target_time"].iloc[len(raw) * 3 // 4]

    zones = []
    for loss in (0.0, loss_w):
        df = _simulate(np.random.default_rng(7), rest_loss_w=night * loss)
        zones.append(
            identifier.trajectory(
                df,
                now,
                room_heat_w=identifier.room_heat_habit(identifier.prepare(df), now),
            )
        )
    ahead = zones[0].index > now
    added = (zones[1] - zones[0]).loc[ahead]
    asleep = pd.DatetimeIndex(added.index).tz_convert(LOCAL_TIMEZONE).hour < 6

    assert added.loc[asleep, "rest_gain_w"].mean() == pytest.approx(-loss_w, rel=0.2)
    assert added.loc[~asleep, "rest_gain_w"].abs().mean() < 0.1 * loss_w
    assert added["living_gain_w"].abs().mean() < 0.1 * loss_w


def test_the_rooms_habit_leaves_out_what_a_run_leaves_behind(monkeypatch):
    """The filter gives back after a run what its model took too much for in
    it: none of that is the rooms' habit, nor a heat seen on too few days."""

    identifier = _identifier()
    identifier.model = TRUE_MODEL
    time = pd.date_range("2026-11-01", periods=14 * 96, freq="15min", tz="UTC")
    local = time.tz_convert(LOCAL_TIMEZONE)
    hour = np.asarray(local.hour + local.minute / 60)
    unexplained = np.zeros((len(time), 2))
    # After the floor's runs of 10-12 h for an hour, at night a real habit, and
    # on two days only some at 20 h.
    unexplained[(hour >= 12) & (hour < 13), 0] = 1000.0
    unexplained[hour < 5, 0] = 100.0
    unexplained[(hour >= 20) & (hour < 22) & (np.asarray(local.day) <= 2), 0] = 500.0
    prepared = pd.DataFrame(
        {
            "time": time,
            "dt_seconds": 900.0,
            # And runs at 20 h on every other day, which leaves the two.
            "Q_floor_w": np.where(
                ((hour >= 10) & (hour < 12))
                | ((hour >= 20) & (hour < 22) & (np.asarray(local.day) > 2)),
                3000.0,
                0.0,
            ),
        }
    )
    monkeypatch.setattr(identifier, "_filtered", lambda *a: None)
    monkeypatch.setattr(identifier, "_inputs", lambda *a: None)
    monkeypatch.setattr(identifier, "_schedule", lambda *a: None)
    monkeypatch.setattr(identifier, "_unexplained_heat_w", lambda *a: unexplained)

    habit = identifier.room_heat_habit(prepared, time[-1].to_pydatetime())

    assert habit.loc[12 * 60 : 13 * 60, "living"].abs().max() < 1.0
    assert habit.loc[20 * 60 : 21 * 60 + 45, "living"].abs().max() < 1.0
    assert habit.loc[2 * 60, "living"] == pytest.approx(100.0)


def test_forecast_needs_both_a_past_and_a_future():
    identifier, df, _ = _calibrated()

    with pytest.raises(ValueError, match="No future rows"):
        identifier.forecast(df, df["target_time"].max())

    with pytest.raises(ValueError, match="No future rows"):
        identifier.forecast(df, df["target_time"].min() - timedelta(hours=1))


def test_forecast_uses_a_supplied_baseload_curve():
    """The baseload forecaster's own curve beats carrying one reading forward."""

    identifier, df, now = _calibrated()

    prepared = identifier.prepare(df)
    high = pd.Series(5000.0, index=prepared["time"])

    plain = identifier.forecast(df, now)
    boosted = identifier.forecast(df, now, baseload_w=high)

    # More appliance heat means a warmer house, and it has to reach the model.
    assert boosted["living"].iloc[-1] > plain["living"].iloc[-1]


def test_forecast_shutters_hold_for_the_day_then_follow_the_time_of_day():
    """A shutter opened just now stays open for the rest of the day - someone
    is in - but says nothing about noon tomorrow: from then on it stands as it
    did on that weekday before."""

    identifier, df, now = _calibrated()
    identifier.model = replace(identifier.model, closed_shutter_gain_fraction=0.1)
    df = df.copy()
    df["shutter_0"] = 0.0
    shut = identifier.forecast(df, now)
    # Shut throughout, opened only in the reading at now.
    df["shutter_0"] = np.where(df["target_time"] >= now, 100.0, 0.0)

    forecast = identifier.forecast(df, now)
    ahead = forecast.index > now
    today = np.array(
        [to_local_time(t).date() == to_local_time(now).date() for t in forecast.index]
    )

    assert (
        forecast.loc[ahead & today, "living_sun_w"]
        > shut.loc[ahead & today, "living_sun_w"]
    ).any()
    np.testing.assert_allclose(
        forecast.loc[ahead & ~today, "living_sun_w"],
        shut.loc[ahead & ~today, "living_sun_w"],
    )


def test_forecast_shutters_follow_their_weekday_habit_while_shut():
    """Shut now, a shutter opens as it did on the same weekday the weeks
    before - the household's week, not the frame's last days."""

    identifier, df, now = _calibrated()
    identifier.model = replace(identifier.model, closed_shutter_gain_fraction=0.1)
    df = df.copy()
    df["shutter_0"] = 0.0
    weeks = pd.date_range(now - timedelta(days=21), now, freq="15min")
    weekday = np.array([to_local_time(t).weekday() for t in weeks])

    def forecast(position: np.ndarray) -> pd.DataFrame:
        history = pd.DataFrame(
            {"time": weeks, "shutter_0": position, "presence_0": "not_home"}
        )
        return identifier.forecast(df, now, habits=history)

    shut = forecast(np.zeros(len(weeks)))
    # Open all of today's weekday, shut on every other.
    habit = forecast(np.where(weekday == to_local_time(now).weekday(), 100.0, 0.0))
    ahead = habit.index > now
    today = np.array(
        [to_local_time(t).date() == to_local_time(now).date() for t in habit.index]
    )

    assert (
        habit.loc[ahead & today, "living_sun_w"]
        > shut.loc[ahead & today, "living_sun_w"]
    ).any()
    np.testing.assert_allclose(
        habit.loc[ahead & ~today, "living_sun_w"],
        shut.loc[ahead & ~today, "living_sun_w"],
    )


def test_forecast_presence_follows_its_weekday_habit():
    """Who is home ahead is who was home on that weekday at that time of day
    the weeks before - the household's week, not the frame's last days, from
    which a weekend morning was forecast as a weekday."""

    identifier, df, now = _calibrated()
    weeks = pd.date_range(now - timedelta(days=21), now, freq="15min")
    weekday = np.array([to_local_time(t).weekday() for t in weeks])

    def forecast(home: np.ndarray) -> pd.DataFrame:
        history = pd.DataFrame(
            {
                "time": weeks,
                "shutter_0": 0.0,
                "presence_0": np.where(home, "home", "not_home"),
            }
        )
        return identifier.forecast(df, now, habits=history)

    away = forecast(np.zeros(len(weeks), dtype=bool))
    # Home all of today's weekday, away on every other.
    habit = forecast(weekday == to_local_time(now).weekday())
    ahead = habit.index > now
    today = np.array(
        [to_local_time(t).date() == to_local_time(now).date() for t in habit.index]
    )

    np.testing.assert_allclose(
        habit.loc[ahead & today, "internal_gain_w"]
        - away.loc[ahead & today, "internal_gain_w"],
        Q_PERSON_SENSIBLE_W,
    )
    np.testing.assert_allclose(
        habit.loc[ahead & ~today, "internal_gain_w"],
        away.loc[ahead & ~today, "internal_gain_w"],
    )


def test_forecast_presence_takes_its_habit_over_six_weeks():
    """A tracker out for three weeks leaves who is home its weekday from the
    weeks before: the habit reaches back PRESENCE_HABIT_DAYS, past the
    shutters' three weeks."""

    identifier, df, now = _calibrated()
    weeks = pd.date_range(
        now - timedelta(days=identifier.PRESENCE_HABIT_DAYS), now, freq="15min"
    )
    weekday = np.array([to_local_time(t).weekday() for t in weeks])
    # Nothing reported over the last three weeks.
    out = weeks >= now - timedelta(days=identifier.HABIT_HISTORY_DAYS)

    def forecast(home: np.ndarray) -> pd.DataFrame:
        history = pd.DataFrame(
            {
                "time": weeks,
                "shutter_0": 0.0,
                "presence_0": np.where(out, None, np.where(home, "home", "not_home")),
            }
        )
        return identifier.forecast(df, now, habits=history)

    away = forecast(np.zeros(len(weeks), dtype=bool))
    habit = forecast(weekday == to_local_time(now).weekday())
    ahead = habit.index > now
    today = np.array(
        [to_local_time(t).date() == to_local_time(now).date() for t in habit.index]
    )

    np.testing.assert_allclose(
        habit.loc[ahead & today, "internal_gain_w"]
        - away.loc[ahead & today, "internal_gain_w"],
        Q_PERSON_SENSIBLE_W,
    )


def test_forecast_takes_the_sky_ahead_from_the_pv_forecast():
    """The array is the facade's sun meter ahead as it is behind: forecast to
    give twice what it gives at Open-Meteo's irradiance on its plane, it puts
    twice the sun on the zone - but for what the obstructions take off the
    extra light, which comes as beam."""

    identifier, df, now = _calibrated()
    identifier.pv_power_per_irradiance_m2 = 2.0
    # Asleep and awake by floor area: the room's gain is its sun alone, also
    # around waking on a sunny morning.
    model = identifier.get_model()
    identifier.model = replace(
        model,
        asleep_in_rest_fraction=1.0 - model.living_area_fraction,
        awake_in_living_fraction=model.living_area_fraction,
        # No side walls, as the true house: the fit's traces of them would
        # shade a sun grazing the facade.
        extension_east_depth_ratio=0.0,
        extension_west_depth_ratio=0.0,
    )
    df = df.copy()
    df["global_tilted_irradiance"] = df["direct_radiation"] + df["diffuse_radiation"]
    pv = pd.Series(
        2.0
        * identifier.pv_power_per_irradiance_m2
        * df["global_tilted_irradiance"].to_numpy(),
        index=df["target_time"],
    )

    plain = identifier.forecast(df, now)
    sunnier = identifier.forecast(df, now, pv_w=pv)
    lit = (plain.index > now) & (
        df.set_index("target_time")["global_tilted_irradiance"].reindex(plain.index)
        >= identifier.PV_CORRECTION_MIN_IRRADIANCE_W_PER_M2
    ).to_numpy()

    assert lit.any()
    # The sun with the occupants' heat in the room's air added back: twice.
    np.testing.assert_allclose(
        sunnier.loc[lit, ["living_gain_w", "living_air_gain_w", "living_sun_w"]].sum(
            axis=1
        ),
        2.0
        * plain.loc[lit, ["living_gain_w", "living_air_gain_w", "living_sun_w"]].sum(
            axis=1
        ),
        rtol=2e-3,
    )


def test_forecast_presence_follows_the_time_of_day_not_the_last_reading():
    """Home just now says nothing about tomorrow's afternoon: ahead the
    household is in as it was at that time of day before."""

    identifier, df, now = _calibrated()
    usual = identifier.forecast(df, now)
    df = df.copy()
    # Home in the reading at now and all of the carried-forward rows after it.
    df["presence_0"] = np.where(df["target_time"] >= now, "home", df["presence_0"])

    forecast = identifier.forecast(df, now)
    ahead = forecast.index > now

    np.testing.assert_allclose(
        forecast.loc[ahead, "internal_gain_w"], usual.loc[ahead, "internal_gain_w"]
    )


def test_a_rooms_sun_warms_that_room_before_the_rest():
    """Each room's glazing warms its own room: the house only follows through
    the coupling between them, so for the first hour the thermostat's room
    runs ahead."""

    a_d, b_d = discretize_zoh(*zone_state_space(TRUE_MODEL), 3600.0)
    sun_in_living = np.array([20.0, 0.0, 2000.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

    state = a_d @ np.full(4, 20.0) + b_d @ sun_in_living

    assert state[0] - 20.0 > 2.0 * (state[1] - 20.0) > 0.0


def test_the_sun_through_open_glass_falls_mostly_on_the_floor():
    """Each floor's sun through its open glass lands whole in the zone: its
    share on that floor's surface, the rest in the living room's air - or,
    without an air node, the room - and upstairs in the room."""

    air_c = RHO_AIR_KG_PER_M3 * CP_AIR_J_PER_KG_K * TRUE_VOLUME_M3 * 0.3
    for model in (
        TRUE_MODEL,
        replace(TRUE_MODEL, ua_living_air_w_per_k=600.0, c_living_air_j_per_k=air_c),
    ):
        _, b = zone_state_space(model)
        landed = zone_heat_capacities(model)[:, None] * b[:, 7:9]
        air = 4 if model.ua_living_air_w_per_k else 0

        np.testing.assert_allclose(landed.sum(axis=0), [1.0, 1.0])
        np.testing.assert_allclose(landed[2:4], np.diag([SUN_ON_FLOOR_SHARE] * 2))
        assert landed[air, 0] == landed[1, 1] == pytest.approx(1.0 - SUN_ON_FLOOR_SHARE)


def test_glazing_takes_its_room_in_the_compact_form():
    glazing = SouthGlazing.model_validate(
        [12.0, ["cover.woonkamer", "current_position"], 18.0, True]
    )

    assert glazing.thermostat_room is True
    assert glazing.closed_position == 18.0
    assert SouthGlazing.model_validate([2.0, "cover.bedroom"]).thermostat_room is False


def test_extensions_are_depths_over_the_glazings_width():
    """Each side's depth over the glazing's width, the glazing floor to
    ceiling; configured, they are held rather than fitted."""

    config = _config()
    config.building.south_glazing[0] = SouthGlazing.model_validate(
        [TRUE_LIVING_GLASS_M2, "cover.living_room", 0.0, True, [2.4, 0.0]]
    )
    identifier = BuildingThermalIdentifier(latitude=52.39, longitude=5.79)
    identifier.dataset(config)
    width_m = TRUE_LIVING_GLASS_M2 / config.building.ceiling_height

    assert identifier.extensions == {
        "east": pytest.approx(2.4 / width_m),
        "west": 0.0,
    }
    lower, _, upper = identifier._bounds()
    assert lower[10] == upper[10] == pytest.approx(2.4 / width_m)
    assert lower[11] == upper[11] == 0.0


def test_extensions_belong_to_the_thermostats_room():
    config = _config()
    config.building.south_glazing[1] = SouthGlazing.model_validate(
        {"glass_m2": 2.0, "extensions": [2.4, 2.4]}
    )

    with pytest.raises(ValueError, match="thermostat's room"):
        BuildingThermalIdentifier(latitude=52.39, longitude=5.79).dataset(config)


def test_configured_extensions_are_held_through_the_fit():
    identifier = _identifier()
    identifier.extensions = {"east": 0.4, "west": 0.7}
    model = identifier.calibrate(
        _simulate(
            np.random.default_rng(14),
            true_model=replace(
                TRUE_MODEL,
                extension_east_depth_ratio=0.4,
                extension_west_depth_ratio=0.7,
            ),
        )
    )

    assert model.extension_east_depth_ratio == 0.4
    assert model.extension_west_depth_ratio == 0.7
    assert identifier.parameter_std_errors["extension_west_depth_ratio"] == 0.0


def test_the_zone_needs_the_thermostats_own_room():
    config = _config()
    config.building.rooms = config.building.rooms[1:]

    with pytest.raises(ValueError, match="thermostat's own room"):
        BuildingThermalIdentifier(latitude=52.39, longitude=5.79).dataset(config)


def test_the_upper_slab_warms_the_living_room_through_its_ceiling():
    """What the rest's slab gives off through the ceiling, the living room
    takes up - and nothing else changes."""

    model = replace(TRUE_MODEL, ua_ceiling_w_per_k=120.0)
    a, b = zone_state_space(model)
    without, _ = zone_state_space(replace(model, ua_ceiling_w_per_k=0.0))
    share = model.living_area_fraction
    c_living = model.c_air_j_per_k * share
    c_slab_rest = model.c_mass_j_per_k * (1.0 - share)

    assert c_living * a[0, 3] == pytest.approx(120.0)
    assert c_slab_rest * a[3, 0] == pytest.approx(120.0)
    assert c_living * (without[0, 0] - a[0, 0]) == pytest.approx(120.0)
    assert c_slab_rest * (without[3, 3] - a[3, 3]) == pytest.approx(120.0)
    changed = ~np.isclose(a, without)
    assert {(i, j) for i, j in zip(*np.nonzero(changed), strict=True)} == {
        (0, 0),
        (0, 3),
        (3, 0),
        (3, 3),
    }


def test_the_living_rooms_slab_loses_heat_to_the_ground_below_it():
    """A house at one temperature over colder ground loses UA x dT through
    the living room's floor alone; Rc 3.7 over 42 m2 is 10.4 W/K, and no
    floor on the ground none."""

    ua = ground_floor_conductance_w_per_k(42.0, 3.7)
    model = replace(TRUE_MODEL, ua_ground_w_per_k=ua)
    a, b = zone_state_space(model)
    ground = np.zeros(b.shape[1])
    ground[0], ground[9] = 20.0, 10.0
    flows = zone_heat_capacities(model) * (a @ np.full(4, 20.0) + b @ ground)

    assert ua == pytest.approx(42.0 / 4.04)
    assert ground_floor_conductance_w_per_k(42.0, None) == 0.0
    assert flows.sum() == pytest.approx(-ua * 10.0)
    assert flows[2] == pytest.approx(-ua * 10.0)


def test_the_floors_heat_lands_only_under_the_loops_that_are_open():
    """With the rest's loops closed the floor's heat all enters the living
    room's screed, the zone storing the same heat; with every loop open
    nothing is moved."""

    model = replace(
        TRUE_MODEL, screed_capacity_j_per_k=6.0e6, screed_to_slab_w_per_k=1900.0
    )
    a, b = zone_state_space(model)
    share = model.living_area_fraction
    shares = np.array([share, 1.0 - share])
    capacity = np.concatenate(
        [
            model.c_air_j_per_k * shares,
            (model.c_mass_j_per_k - 6.0e6) * shares,
            6.0e6 * shares,
        ]
    )
    living = floor_living_fraction(share, 0.0, share)
    moved = floor_heat_moved_w(1000.0, living, share)
    heated = capacity * (
        b @ np.array([0.0, 0.0, 0.0, 0.0, 1000.0, moved, 0.0, 0.0, 0.0, 0.0])
    )

    assert heated.sum() == pytest.approx(1000.0)
    assert heated[4] == pytest.approx(1000.0)
    assert heated[5] == pytest.approx(0.0, abs=1e-9)
    every_loop = floor_living_fraction(share, 1.0 - share, share)
    assert floor_heat_moved_w(1000.0, every_loop, share) == pytest.approx(0.0)


def test_a_plan_takes_the_loops_the_last_run_held_longest():
    """The rooms switch at a run's ends, one at a time: the last run's loops
    are the set it held longest, at its flow then - not its last step, not
    an earlier run's, and not a lone step's after it."""

    columns = ["floor_open_living", "floor_open_rest", "floor_flow_lpm"]
    nan = (np.nan, np.nan, np.nan)
    every, two, bath = (0.5, 0.5, 18.0), (0.5, 0.07, 16.0), (0.0, 0.07, 9.0)
    zone = pd.DataFrame(
        [two, two, two, nan, every, every, two, two, two, bath, nan, bath, nan],
        columns=columns,
    )

    assert BuildingThermalIdentifier.last_run_loops(zone) == (0.5, 0.07, 16.0)
    assert BuildingThermalIdentifier.last_run_loops(zone.iloc[:6]) == (0.5, 0.5, 18.0)
    assert BuildingThermalIdentifier.last_run_loops(zone.iloc[[3, 10]]) is None


def test_the_pump_flow_is_learned_per_open_loop_area_held_an_hour():
    """The median flow through each open loop area the heating runs held, as
    a share of the floor area: a set held a lone quarter hour is a switch,
    not counted; steps without a run neither."""

    now = datetime(2026, 11, 9, 12, 0, tzinfo=timezone.utc)
    rows = (
        [(0.5, 0.07, 16.0)] * 4
        + [(0.5, 0.5, 18.0)] * 3
        + [(0.5, 0.5, 17.0)] * 2
        + [(0.5, 0.0, 18.5)]
        + [(np.nan, np.nan, np.nan)] * 2
    )
    frame = pd.DataFrame(
        rows, columns=["floor_open_living", "floor_open_rest", "floor_flow_lpm"]
    ).assign(
        time=pd.date_range(end=now, periods=len(rows), freq="15min"),
        Q_floor_w=[3000.0] * 10 + [0.0] * 2,
    )
    identifier = BuildingThermalIdentifier(latitude=52.39, longitude=5.79)

    assert identifier.loop_flows(frame, now) == ([0.57, 1.0], [16.0, 18.0])


def test_a_room_that_closes_its_loops_takes_none_of_the_floors_heat():
    """Per sample, as the heat: a step whose last two samples ran with the
    rest's loops closed moves those samples' rest share of the heat under the
    living room, and was open over the rest a third of it."""

    states = HeatPumpStates()
    identifier = _identifier()
    identifier.room_climate_columns = [None, "room_climate_1"]
    frame = _raw_frame().head(4)
    samples = {
        "state": [states.heating] * 3,
        "flow_lpm": [18.0] * 3,
        "T_supply": [25.0] * 3,
        "T_return": [22.0] * 3,
        "room_climate_1": ["heat", "off", "off"],
    }

    for name, values in samples.items():
        frame = frame.drop(columns=name, errors="ignore")

        for k, value in enumerate(values):
            frame[f"{name}_{k}"] = value

    prepared = identifier.prepare(frame)
    heating = floor_heat_w(np.array([18.0]), np.array([25.0]), np.array([22.0]))[0]
    rest = 1.0 - identifier.living_area_fraction

    assert prepared["Q_floor_w"].to_numpy() == pytest.approx(heating)
    assert prepared["Q_floor_moved_w"].to_numpy() == pytest.approx(
        2.0 / 3.0 * heating * rest
    )
    assert prepared["floor_open_rest"].to_numpy() == pytest.approx(rest / 3.0)
    assert prepared["floor_open_living"].to_numpy() == pytest.approx(1.0 - rest)
    assert prepared["floor_flow_lpm"].to_numpy() == pytest.approx(18.0)


def test_a_screed_holds_part_of_the_slabs_heat_at_the_floors_surface():
    """With a screed each floor's top layer is it: the floor's heat enters it
    alone, it passes the heat up to its room and down to the concrete, and
    the zone stores the same heat - the screed's capacity taken from the
    slabs'. Without one, the four states as before."""

    model = replace(
        TRUE_MODEL, screed_capacity_j_per_k=6.0e6, screed_to_slab_w_per_k=1900.0
    )
    a, b = zone_state_space(model)
    share = model.living_area_fraction
    shares = np.array([share, 1.0 - share])
    capacity = np.concatenate(
        [
            model.c_air_j_per_k * shares,
            (model.c_mass_j_per_k - 6.0e6) * shares,
            6.0e6 * shares,
        ]
    )
    uniform = np.full(6, 20.0)

    stored = capacity @ (
        a @ uniform
        + b @ np.array([20.0, 0.0, 0.0, 0.0, 1000.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    )
    assert stored == pytest.approx(1000.0)
    assert np.nonzero(b[:, 4])[0].tolist() == [4, 5]
    # Surface up to the room, conductance down to the concrete.
    assert capacity[0] * a[0, 4] == pytest.approx(model.ua_air_mass_w_per_k * share)
    assert capacity[4] * a[4, 2] == pytest.approx(1900.0 * share)
    assert zone_state_space(TRUE_MODEL)[0].shape == (4, 4)


def test_the_occupants_warm_the_living_rooms_air_first():
    """The occupants' heat lands in the living room's air, which its
    thermostat reads: settled, the air sits their heat over its conductance
    above the room's walls and furnishings - the same heat into the zone,
    landing in the room itself without an air node."""

    air_c = (
        RHO_AIR_KG_PER_M3
        * CP_AIR_J_PER_KG_K
        * TRUE_VOLUME_M3
        * (TRUE_MODEL.living_area_fraction)
    )
    model = replace(TRUE_MODEL, ua_living_air_w_per_k=600.0, c_living_air_j_per_k=air_c)
    people = np.array([20.0, 0.0, 0.0, 0.0, 0.0, 0.0, 150.0, 0.0, 0.0, 0.0])

    a, b = zone_state_space(model)
    plain_a, plain_b = zone_state_space(TRUE_MODEL)
    uniform = np.full(5, 20.0)

    assert a.shape == (5, 5)
    assert zone_heat_capacities(model) @ (a @ uniform + b @ people) == pytest.approx(
        150.0
    )
    assert zone_heat_capacities(TRUE_MODEL) @ (
        plain_a @ uniform[:4] + plain_b @ people
    ) == pytest.approx(150.0)
    # Conduction both ways alike: C A symmetric.
    capacity = zone_heat_capacities(model)
    assert capacity[:, None] * a == pytest.approx((capacity[:, None] * a).T)

    # Settled, the air passes their heat on to the room and, by convection,
    # to the floor's surface under it.
    settled = np.linalg.solve(a, -b @ people)
    convective = (
        FLOOR_CONVECTIVE_SHARE * model.ua_air_mass_w_per_k * model.living_area_fraction
    )
    assert 600.0 * (settled[4] - settled[0]) + convective * (
        settled[4] - settled[2]
    ) == pytest.approx(150.0)
    assert capacity[2] * a[2, 4] == pytest.approx(convective)
    assert capacity[2] * (a[2, 0] + a[2, 4]) == pytest.approx(
        model.ua_air_mass_w_per_k * model.living_area_fraction
    )
    assert zone_observation(model) @ settled == pytest.approx(settled[4])


def test_a_screed_in_halves_holds_the_same_heat_and_shows_it_later():
    """With the screed in halves the water heats the pipes' half, which
    passes it down to the concrete and up through the other half to the
    room: the zone stores the same heat and settles where one screed node
    does, but the room sees a run later."""

    single = replace(
        TRUE_MODEL, screed_capacity_j_per_k=6.0e6, screed_to_slab_w_per_k=1900.0
    )
    halves = replace(single, screed_layer_w_per_k=600.0)
    a, b = zone_state_space(halves)
    share = halves.living_area_fraction
    shares = np.array([share, 1.0 - share])
    capacity = np.concatenate(
        [
            halves.c_air_j_per_k * shares,
            (halves.c_mass_j_per_k - 6.0e6) * shares,
            3.0e6 * shares,
            3.0e6 * shares,
        ]
    )
    heat = np.array([20.0, 0.0, 0.0, 0.0, 1000.0, 0.0, 0.0, 0.0, 0.0, 0.0])

    assert a.shape == (8, 8)
    assert np.nonzero(b[:, 4])[0].tolist() == [6, 7]
    assert capacity @ (a @ np.full(8, 20.0) + b @ heat) == pytest.approx(1000.0)
    # Conduction both ways alike: C A symmetric.
    assert capacity[:, None] * a == pytest.approx((capacity[:, None] * a).T)

    def room_after(model, seconds):
        a_d, b_d = discretize_zoh(*zone_state_space(model), seconds)
        x = a_d @ np.full(len(a_d), 20.0) + b_d @ heat
        return x[0]

    assert room_after(halves, 3600.0) < room_after(single, 3600.0) - 0.005

    def room_settled(model):
        a_m, b_m = zone_state_space(model)
        return -np.linalg.solve(a_m, b_m @ heat)[0]

    assert room_settled(halves) == pytest.approx(room_settled(single))


def test_a_screed_in_halves_takes_the_waters_heat_as_one_when_closely_coupled():
    """The water's heat into a screed in halves (_layered_screed_heat) is one
    node's as the conductance between the halves grows."""

    capacity, down, surface, dt = 9.0e6, 1900.0, 650.0, 900.0
    loops = water = np.full(8, 1600.0)
    supply, slab, room = np.full(8, 28.0), np.full(8, 21.0), np.full(8, 20.0)
    heat = BuildingThermalIdentifier._layered_screed_heat(
        loops, water, supply, slab, room, capacity, down, 1.0e8, surface, dt
    )
    total = water[0] + down + surface
    balance = (water[0] * 28.0 + down * 21.0 + surface * 20.0) / total
    decay = np.exp(-total / capacity * dt)
    mean = (1.0 - decay) / (total / capacity * dt)
    screed = (down * 21.0 + surface * 20.0) / (down + surface)
    expected = []

    for _ in range(8):
        expected.append(1600.0 * (28.0 - balance - (screed - balance) * mean))
        screed = balance + (screed - balance) * decay

    assert heat == pytest.approx(expected, rel=1e-3)


def test_the_heat_short_at_the_end_is_the_living_rooms_through_its_loops():
    """The heat the floor must deliver to bring the thermostat's room to its
    target: its own parts' shortfall, over the share of the water under it -
    twice that with every loop open, that alone with only its own - however
    cold the rest; none where the room is warm enough, nor with its own
    loops closed."""

    model = replace(
        TRUE_MODEL,
        screed_capacity_j_per_k=6.0e6,
        screed_to_slab_w_per_k=1900.0,
        screed_layer_w_per_k=600.0,
    )
    capacities = zone_heat_capacities(model)
    state = np.array([19.0, 16.0] * 4)
    living_j = capacities[::2].sum() * 1.0

    assert zone_heat_shortfall_j(model, state, 20.0, 1.0) == pytest.approx(living_j)
    assert zone_heat_shortfall_j(model, state, 20.0, 0.5) == pytest.approx(
        2.0 * living_j
    )
    assert zone_heat_shortfall_j(model, state, 18.0, 0.5) == 0.0
    assert zone_heat_shortfall_j(model, state, 20.0, 0.0) == 0.0


def test_the_screed_is_read_off_how_runs_fall_off():
    """A run's heat at one supply falls as its screed warms: from the start
    and how fast and how far it falls, the screed's capacity and its
    conductance down to the slabs - also from runs through half the loops,
    which heat half the screed from water the pump drives faster through
    them."""

    capacity, down, pipes = 9.0e6, 1900.0, 1600.0
    surface = TRUE_MODEL.ua_air_mass_w_per_k
    identifier = _identifier()
    identifier.model = TRUE_MODEL
    share = identifier.living_area_fraction
    rng = np.random.default_rng(5)
    rows, slabs = [], []
    time = pd.Timestamp("2026-07-01T00:00Z")

    for run in range(8):
        supply = rng.uniform(15.0, 18.0) if run % 2 else 25.0
        slab, room = rng.uniform(19.0, 22.0), rng.uniform(20.0, 23.0)
        open_, flow = (0.5, 16.0) if run % 4 > 1 else (1.0, 18.0)
        loops = float(floor_loops_conductance_w_per_k(pipes, open_, flow))
        water = loops / open_
        total = water + down + surface
        balance = (water * supply + down * slab + surface * room) / total
        decay = np.exp(-total / capacity * DT_SECONDS)
        mean = (1.0 - decay) / (total / capacity * DT_SECONDS)
        screed = slab

        for step in range(12 + 4):
            on = step < 12
            heat = loops * (supply - balance - (screed - balance) * mean) if on else 0.0
            screed = balance + (screed - balance) * decay if on else slab
            rows.append(
                {
                    "time": time,
                    "state": "Koelen" if run % 2 else "Verwarmen",
                    "T_supply": supply if on else np.nan,
                    "Q_floor_w": heat + (rng.normal(0.0, 30.0) if on else 0.0),
                    "T_living": room,
                    "T_rest": room,
                    "dt_seconds": DT_SECONDS,
                    "floor_open_living": open_ * share if on else np.nan,
                    "floor_open_rest": open_ * (1.0 - share) if on else np.nan,
                    "floor_flow_lpm": flow if on else np.nan,
                    "flow_lpm": flow if on else 0.0,
                }
            )
            if not on:
                rows[-1]["state"] = "Uit"
            slabs.append(slab)
            time += pd.Timedelta(seconds=DT_SECONDS)

    states = np.zeros((len(slabs), 4))
    states[:, 2] = states[:, 3] = slabs
    identifier._filtered = lambda model, df: states
    fitted, fitted_down, fitted_pipes = BuildingThermalIdentifier._fit_screed(
        identifier, pd.DataFrame(rows)
    )

    assert fitted == pytest.approx(capacity, rel=0.15)
    assert fitted_down == pytest.approx(down, rel=0.15)
    assert fitted_pipes == pytest.approx(pipes, rel=0.05)


def test_a_schedule_is_exact_at_whole_values_and_linear_between():
    """Each step's system is the exact discretization at a whole value, and
    between two the blend of them - within 1e-5 of the exact one."""

    schedule = ScheduledSystem(
        lambda ua: zone_state_space(TRUE_MODEL, ua), np.array([180.0, 180.4])
    )
    a_d, b_d = schedule.steps(np.array([DT_SECONDS, DT_SECONDS]))
    exact = discretize_zoh(*zone_state_space(TRUE_MODEL, 180.4), DT_SECONDS)

    assert a_d[0] == pytest.approx(
        discretize_zoh(*zone_state_space(TRUE_MODEL), DT_SECONDS)[0]
    )
    assert a_d[1] == pytest.approx(exact[0], abs=1e-6)
    assert b_d[1] == pytest.approx(exact[1], rel=1e-5, abs=1e-12)


def test_a_constant_schedule_filters_as_the_constant_system():
    """An envelope that does not move gives the filter of before."""

    rng = np.random.default_rng(3)
    a, b = zone_state_space(TRUE_MODEL)
    n = 50
    inputs = np.column_stack(
        [rng.uniform(0, 15, n), rng.uniform(0, 500, n)] + [np.zeros(n)] * 8
    )
    measured = 20.0 + rng.normal(0, 0.1, (n, 2))
    dt = np.full(n, DT_SECONDS)
    arguments = (
        measured,
        inputs,
        dt,
        30.0,
        1e-3,
        zone_observations(TRUE_MODEL),
        (2, 3, 4),
    )
    schedule = ScheduledSystem(
        lambda ua: zone_state_space(TRUE_MODEL, ua),
        np.full(n, TRUE_MODEL.ua_envelope_w_per_k),
    )

    assert kalman_states(a, b, *arguments, schedule=schedule) == pytest.approx(
        kalman_states(a, b, *arguments)
    )


def test_a_draught_at_the_thermostat_takes_less_heat_out_of_the_zone():
    """A dip in the thermostat's reading that fades within the hour is taken
    in part as its draught, which moves no heat: the zone keeps more of its
    heat than when the whole dip is room heat lost - and without a draught's
    spread the filter is the one without it. Rooms as heavy as this
    installation's fit (furnishings and inner walls, some 20 MJ/K): in a light
    one a dip is room heat at little cost, and the filter takes it as that."""

    model = replace(TRUE_MODEL, c_air_j_per_k=20e6)
    a, b = zone_state_space(model)
    n = 24
    inputs = np.zeros((n, b.shape[1]))
    inputs[:, 0] = 20.0
    calm = np.full((n, 2), 20.0)
    dipped = calm.copy()
    dipped[8:, 0] -= 0.5 * np.exp(-np.arange(n - 8) * DT_SECONDS / 1200.0)
    capacities = zone_heat_capacities(model)

    def heat_j(measured, drift_k):
        estimates = kalman_states(
            a,
            b,
            measured,
            inputs,
            np.full(n, DT_SECONDS),
            3000.0,
            1e-5,
            zone_observations(model),
            (2, 3, 4),
            reading_drift_k=drift_k,
            reading_recovery_seconds=1200.0,
        )
        return estimates @ capacities

    lost_j = heat_j(calm, (0.0, 0.0)) - heat_j(dipped, (0.0, 0.0))

    assert heat_j(dipped, (0.0, 0.0)) == pytest.approx(
        heat_j(dipped, ()), rel=0, abs=1e-6
    )
    assert (heat_j(calm, (0.1, 0.0)) - heat_j(dipped, (0.1, 0.0)))[8] < 0.95 * lost_j[8]


def test_a_single_reading_is_filtered_without_a_step():
    """One reading so far - a frame whose only known sample is its first -
    is the filter's start, whether or not the envelope is scheduled."""

    a, b = zone_state_space(TRUE_MODEL)
    observation = zone_observations(TRUE_MODEL)
    schedule = ScheduledSystem(
        lambda ua: zone_state_space(TRUE_MODEL, ua),
        np.array([TRUE_MODEL.ua_envelope_w_per_k]),
    )

    for system in (None, schedule):
        estimates = kalman_states(
            a,
            b,
            np.array([[20.0, 19.0]]),
            np.zeros((1, b.shape[1])),
            np.array([DT_SECONDS]),
            30.0,
            1e-3,
            observation,
            (2, 3, 4),
            system,
        )

        assert estimates.shape == (1, a.shape[0])
        np.testing.assert_allclose(observation @ estimates[0], [20.0, 19.0])


def test_the_windows_open_overnight_on_warm_days_only():
    """Half the nights open at the half day, none on cold days, every night
    on hot ones - half open at the opening and closing hours, shut by day."""

    model = replace(
        TRUE_MODEL,
        ua_window_w_per_k=60.0,
        window_half_day_c=17.0,
        window_spread_k=1.0,
        window_open_hour=22.0,
        window_close_hour=6.0,
        window_hour_spread_h=0.25,
    )
    ua = TRUE_MODEL.ua_envelope_w_per_k

    assert envelope_conductance_w_per_k(
        model, [17.0, 0.0, 30.0, 30.0, 30.0, 30.0], [2.0, 2.0, 2.0, 14.0, 22.0, 6.0]
    ) == pytest.approx([ua + 30.0, ua, ua + 60.0, ua, ua + 30.0, ua + 30.0], abs=1e-3)
    assert envelope_conductance_w_per_k(TRUE_MODEL, 25.0, 2.0) == pytest.approx(ua)


def test_the_wind_drives_air_through_the_window_left_ajar_overnight():
    """Each m/s of wind adds its conductance in the windows' hours, on cold
    days too; none by day, none in a model saved before it."""

    model = replace(
        TRUE_MODEL,
        ua_wind_w_per_k_per_m_s=5.0,
        window_open_hour=22.0,
        window_close_hour=6.0,
        window_hour_spread_h=0.25,
    )
    ua = TRUE_MODEL.ua_envelope_w_per_k

    assert envelope_conductance_w_per_k(
        model, [5.0, 5.0], [14.0, 2.0], [4.0, 4.0]
    ) == pytest.approx([ua, ua + 20.0], abs=1e-3)
    assert envelope_conductance_w_per_k(TRUE_MODEL, 5.0, 2.0, 4.0) == pytest.approx(ua)


def test_the_day_the_windows_follow_is_the_last_24_hours():
    prepared = _identifier().prepare(_raw_frame())
    expected = prepared.set_index("time")["T_out"].rolling("24h").mean()

    assert prepared["T_out_day"].to_numpy() == pytest.approx(expected.to_numpy())
    # A whole day of this frame's swing averages out to its mean.
    assert prepared["T_out_day"].iloc[200] == pytest.approx(12.0, abs=0.1)


def test_observation_is_the_rooms_air():
    assert zone_observation(TRUE_MODEL).tolist() == [1.0, 0.0, 0.0, 0.0]


def test_filter_lets_an_unmodelled_floor_flow_disturb_the_mass():
    """The pipe run to this heat pump's shed loses part of what was measured
    into the floor circuit, so the slabs are not driven exactly as measured. A
    disturbance on that channel lets the filter correct for it; one on the
    rooms' channel alone has to push the whole error through the rooms."""

    rng = np.random.default_rng(7)
    identifier = _identifier()
    prepared = identifier.prepare(_raw_frame())
    inputs = identifier._inputs(TRUE_MODEL, prepared)
    a, b = zone_state_space(TRUE_MODEL)
    a_d, b_d = discretize_zoh(a, b, DT_SECONDS)

    # The house receives four fifths of the floor heat the meter reports.
    delivered = inputs.copy()
    delivered[:, 4] *= 0.8

    state = np.full(4, 21.0)
    states = np.empty((len(prepared), 4))

    for i in range(len(prepared)):
        states[i] = state
        state = a_d @ state + b_d @ delivered[i]

    measured = states[:, :2] + rng.normal(
        0.0, MEASUREMENT_NOISE_STD_C, (len(states), 2)
    )
    dt_seconds = prepared["dt_seconds"].to_numpy(dtype=float)

    def mass_error(channels: tuple[int, ...]) -> float:
        estimates = kalman_states(
            a,
            b,
            measured,
            inputs,
            dt_seconds,
            identifier.PROCESS_NOISE_W,
            identifier.SENSOR_RESOLUTION_K**2 / 12.0,
            zone_observations(TRUE_MODEL),
            channels,
        )
        return float(np.abs(estimates[50:, 2] - states[50:, 2]).mean())

    assert mass_error(identifier.DISTURBANCE_INPUTS) < mass_error((1,))


def test_facade_irradiance_follows_from_the_horizontal_components():
    """The beam's normal intensity comes from its horizontal share by
    geometry, so the facade sees the sun from those two components alone."""

    noon = pd.Series([pd.Timestamp("2026-08-11T11:30Z")])
    zenith = solarposition.get_solarposition(
        pd.DatetimeIndex(noon), latitude=52.39, longitude=5.79
    )["apparent_zenith"].to_numpy()
    expected = irradiance.get_total_irradiance(
        surface_tilt=90.0,
        surface_azimuth=155.0,
        solar_zenith=zenith,
        solar_azimuth=solarposition.get_solarposition(
            pd.DatetimeIndex(noon), latitude=52.39, longitude=5.79
        )["azimuth"].to_numpy(),
        dni=500.0 / np.cos(np.radians(zenith)),
        ghi=np.array([700.0]),
        dhi=np.array([200.0]),
        model="isotropic",
    )["poa_global"]

    facade, _, _, _ = facade_irradiance_w_per_m2(
        noon,
        direct_horizontal=np.array([500.0]),
        diffuse_horizontal=np.array([200.0]),
        latitude=52.39,
        longitude=5.79,
        azimuth_deg=155.0,
    )

    assert facade[0] > 300.0
    assert facade[0] == pytest.approx(float(np.asarray(expected)[0]), rel=1e-6)


def test_the_facade_sun_follows_what_the_pv_array_measured():
    """An array of 1.8 W per W/m2 measuring 900 W under a forecast 250 W/m2
    on its plane had twice the forecast's sun; without a measurement, or under
    too little forecast light to divide by, the forecast stands."""

    identifier = BuildingThermalIdentifier(latitude=52.0, longitude=5.0)
    frame = pd.DataFrame(
        {
            "global_tilted_irradiance": [250.0, 250.0, 20.0, 400.0],
            "pv_w": [900.0, np.nan, 100.0, 720.0],
        }
    )

    identifier.pv_power_per_irradiance_m2 = identifier._pv_power_per_irradiance(frame)

    assert identifier.pv_power_per_irradiance_m2 == pytest.approx(
        np.median([900.0 / 250.0, 720.0 / 400.0])
    )

    identifier.pv_power_per_irradiance_m2 = 1.8

    assert identifier._measured_sky(frame) == pytest.approx([2.0, 1.0, 1.0, 1.0])


def test_an_extension_shades_its_side_of_the_day_by_its_depth():
    """A west extension half as deep as the glazing is wide covers it fully
    once the sun is 63.4 degrees west of the facade's normal (tan = 2), half of
    it at 45, and none of it with the sun on the facade or in the east."""

    shaded = extension_shaded_fraction(
        np.array([-45.0, 0.0, 45.0, np.degrees(np.arctan(2.0)), 80.0, 120.0]),
        east_depth_ratio=0.0,
        west_depth_ratio=0.5,
    )

    assert shaded == pytest.approx([0.0, 0.0, 0.5, 1.0, 1.0, 1.0])


def test_the_obstructions_across_hide_the_low_sun_on_their_side():
    """Below the horizon they make on the sun's side of the facade's normal no
    direct sun reaches the glass, well above it all of it."""

    visible = horizon_visible_fraction(
        np.array([10.0, 20.0, 30.0, 10.0, 10.0]),
        np.array([-30.0, -30.0, -30.0, 30.0, 60.0]),
        horizon_east_deg=20.0,
        horizon_west_deg=5.0,
    )

    assert visible == pytest.approx([0.0, 0.5, 1.0, 0.993, 0.993], abs=1e-3)


def test_the_obstructions_across_hide_the_low_sun_upstairs_too():
    """Both floors look out at the same houses across: below their horizon no
    direct sun reaches the rest's glazing either. The extensions beside the
    ground floor shade only its glass - upstairs looks over them."""

    identifier = _identifier()
    prepared = identifier.prepare(_raw_frame())
    open_ = prepared["open_rest"].to_numpy(dtype=float)
    diffuse = (
        prepared["I_facade_w_per_m2"] - prepared["I_facade_direct_w_per_m2"]
    ).to_numpy(dtype=float)
    lit = prepared["I_facade_direct_w_per_m2"].to_numpy(dtype=float) > 50.0
    open_sky = replace(TRUE_MODEL, horizon_east_deg=0.0, horizon_west_deg=0.0)

    walled = replace(
        open_sky, extension_east_depth_ratio=4.0, extension_west_depth_ratio=4.0
    )
    hidden = replace(open_sky, horizon_east_deg=90.0, horizon_west_deg=90.0)
    rest_sun = {
        name: identifier._inputs(model, prepared)[:, 8]
        for name, model in (("open", open_sky), ("walled", walled), ("hidden", hidden))
    }

    assert lit.any()
    assert rest_sun["walled"] == pytest.approx(rest_sun["open"])
    assert rest_sun["hidden"] == pytest.approx(
        solar_gain_w(TRUE_MODEL.a_eff_rest_m2, open_, diffuse)
    )
    assert (rest_sun["hidden"][lit] < rest_sun["open"][lit]).all()


def test_a_shut_shutter_upstairs_takes_its_sun_from_behind_the_horizon_too():
    """A shutter upstairs shuts its glass: the rest's open sun is gone, and
    the share a shut shutter passes on is of the sun that clears the houses
    across - the shutter hangs where the glass is."""

    identifier = _identifier()
    identifier.shutter_areas_m2 = [*identifier.shutter_areas_m2, 4.0]
    identifier.shutter_columns = [*identifier.shutter_columns, "shutter_1"]
    identifier.shutter_in_thermostat_room = [True, False]
    identifier.shutter_closed_positions = [0.0, 0.0]
    frame = _raw_frame()
    frame["shutter_1"] = 0.0
    prepared = identifier.prepare(frame)
    lit = prepared["I_facade_direct_w_per_m2"].to_numpy(dtype=float) > 50.0
    open_sky = replace(
        TRUE_MODEL,
        horizon_east_deg=0.0,
        horizon_west_deg=0.0,
        closed_shutter_gain_fraction=0.2,
    )
    hidden = replace(open_sky, horizon_east_deg=90.0, horizon_west_deg=90.0)
    open_in, hidden_in = (
        identifier._inputs(model, prepared) for model in (open_sky, hidden)
    )
    elevation, from_normal = (
        prepared[c].to_numpy(dtype=float)
        for c in ("sun_elevation_deg", "sun_from_normal_deg")
    )
    hidden_beam = prepared["I_facade_direct_w_per_m2"].to_numpy(dtype=float) * (
        horizon_visible_fraction(elevation, from_normal, 0.0, 0.0)
        - horizon_visible_fraction(elevation, from_normal, 90.0, 90.0)
    )

    assert (prepared["open_rest"] == 0.0).all()
    assert open_in[:, 8] == pytest.approx(0.0)
    assert open_in[:, 3] - hidden_in[:, 3] == pytest.approx(
        solar_gain_w(TRUE_MODEL.a_eff_rest_m2, 0.2, hidden_beam)
    )
    assert (hidden_in[lit, 3] < open_in[lit, 3]).all()


def test_a_horizon_is_found_where_no_single_day_sets_it():
    """A row of houses east across the street, on every low morning of the
    synthetic house, is found; the open west, and the east too once all but
    one morning's direct sun is kept off both floors' glass, stay open."""

    true_model = replace(TRUE_MODEL, horizon_east_deg=16.0)
    identifier = _identifier()
    # The household's sleep as the true model's, as calibrate() reads it off
    # the electricity before the scan.
    identifier.sleep = (
        true_model.asleep_from_hour,
        true_model.asleep_until_hour,
        true_model.asleep_spread_h,
        true_model.asleep_baseload_w,
        true_model.weekend_asleep_from_hour,
        true_model.weekend_asleep_until_hour,
    )
    raw = _simulate(np.random.default_rng(14), true_model=true_model)
    x = identifier._parameters(replace(true_model, horizon_east_deg=0.0))
    step = identifier.HORIZON_SCAN_STEP_DEG

    def scan(frame: pd.DataFrame) -> tuple[float, float]:
        prepared = identifier.prepare(frame)
        plan = identifier._rollout_plan(prepared, DT_SECONDS)
        return identifier._horizon_scan(x, prepared, plan, MEASUREMENT_NOISE_STD_C)

    east, west = scan(raw)
    assert abs(east - 16.0) <= step
    assert west == 0.0

    # One morning's low sun left on the glass: that day alone shows it. The
    # rest's glass has no shutter, so the other mornings are overcast.
    morning = (raw["target_time"].dt.hour < 9) & (raw["target_time"].dt.day != 3)
    raw.loc[morning, identifier.shutter_columns] = 0.0
    raw.loc[morning, "direct_radiation"] = 0.0
    assert scan(raw) == (0.0, 0.0)


def test_no_single_day_sets_the_horizon_either_way():
    """Five days showing a horizon of 18 deg are not held open by one day
    whose cost rises steeply with the angle; one day asking for a horizon
    alone is held open; two days showing it open keep it open."""

    grid = np.arange(0.0, 31.0, 2.0)
    shows = np.abs(grid - 18.0)[:, None] * np.ones(5)
    against = 40.0 * grid[:, None]
    flat = np.zeros((len(grid), 5))

    assert _robust_horizon(grid, np.hstack([shows, against])) == 18.0
    assert _robust_horizon(grid, np.hstack([flat, shows[:, :1]])) == 0.0
    assert _robust_horizon(grid, np.hstack([shows, against, against])) == 0.0


def test_internal_gain_keeps_the_standby_whole():
    """The standby stays in the dwelling whole, what is switched on above it at
    the share; without a standby the whole baseload at the share, as before."""

    baseload = np.array([80.0, 130.0, 1130.0])
    occupants = np.array([0.0, 1.0, 2.0])

    gain = internal_gain_w(baseload, 0.4, occupants, standby_w=130.0)

    np.testing.assert_allclose(
        gain,
        [80.0, 130.0 + Q_PERSON_SENSIBLE_W, 130.0 + 400.0 + 2 * Q_PERSON_SENSIBLE_W],
    )
    np.testing.assert_allclose(
        internal_gain_w(baseload, 0.4, occupants),
        0.4 * baseload + occupants * Q_PERSON_SENSIBLE_W,
    )


def test_sets_sharing_a_system_share_its_filter_covariance_exactly():
    """kalman_filter's `same`: the covariance and gain carried once for sets
    with the same steps and observation, the estimates bit for bit those of
    carrying them for every set - with a drifting reading and a missing one."""

    from domain.dynamics import discrete_steps, kalman_filter

    rng = np.random.default_rng(3)
    a = np.array([[-2e-4, 1e-4], [5e-5, -1e-4]])
    b = np.array([[1e-6, 0.0, 2e-4], [0.0, 1e-6, 0.0]])
    dt = np.full(60, 900.0)
    a_steps, b_steps = discrete_steps(a, b, dt)
    other_a, other_b = discrete_steps(a * 1.01, b, dt)
    systems = np.stack([a_steps, a_steps, other_a, a_steps])
    inputs_b = np.stack([b_steps, b_steps, other_b, b_steps])
    inputs = rng.normal(size=(4, 60, 3)) * [100.0, 100.0, 1.0]
    measured = 20.0 + rng.normal(size=(60, 2)) * 0.1
    measured[17, 1] = np.nan
    observation = np.stack([np.eye(2)] * 3 + [np.eye(2) * 0.9])
    arguments = (
        systems,
        inputs_b,
        measured,
        inputs,
        300.0,
        0.01,
        observation,
        (0, 1),
        (0.1, 0.0),
        np.full(59, 0.5),
    )

    np.testing.assert_array_equal(
        kalman_filter(*arguments, [0, 0, 2, 3]), kalman_filter(*arguments)
    )


def test_a_settled_filter_ends_where_the_step_by_step_one_does():
    """kalman_filter's `stationary`: on a system whose step does not change,
    the gain carried step by step settles to the Riccati equation's - so past
    its start the estimates are the same."""

    from domain.dynamics import discrete_steps, kalman_filter

    rng = np.random.default_rng(5)
    a = np.array([[-2e-4, 1e-4], [5e-5, -1e-4]])
    b = np.array([[1e-6, 0.0, 2e-4], [0.0, 1e-6, 0.0]])
    a_steps, b_steps = discrete_steps(a, b, np.full(400, 900.0))
    arguments = (
        a_steps,
        b_steps,
        20.0 + rng.normal(size=(400, 2)) * 0.1,
        rng.normal(size=(400, 3)) * [100.0, 100.0, 1.0],
        300.0,
        0.01,
        np.eye(2),
        (0, 1),
        (0.1, 0.0),
        np.full(399, 0.5),
    )

    np.testing.assert_allclose(
        kalman_filter(*arguments, stationary=True)[200:],
        kalman_filter(*arguments)[200:],
        atol=1e-9,
    )


def test_a_rooms_run_rise_is_its_rise_per_k_of_the_rests_with_its_loops_open():
    """Over a heating run a room with its loops open rises against the rest's
    mean; one too seldom open, the thermostat's room and a room without a
    thermostat mode keep the rest's own rise (1)."""

    identifier = BuildingThermalIdentifier(latitude=52.39, longitude=5.79)
    identifier.room_temperature_columns = [f"room_temperature_{i}" for i in range(4)]
    identifier.room_climate_columns = [None, "room_climate_1", "room_climate_2", None]
    identifier.thermostat_room_index = 0
    now = datetime(2026, 11, 9, 12, 0, tzinfo=timezone.utc)
    time = pd.date_range(end=now, periods=4 * 20, freq="15min")
    hours = np.arange(len(time)) / 4.0
    frame = pd.DataFrame(
        {
            "time": time,
            "Q_floor_w": 3000.0,
            "T_rest": 18.0 + 0.1 * hours,
            "room_temperature_0": 20.0,
            "room_temperature_1": 18.0 + 0.06 * hours,
            "room_temperature_2": 18.0 + 0.125 * hours,
            "room_temperature_3": 18.0 + 0.1 * hours,
            "room_climate_1": "heat",
            # Open the last 8 hours only: too seldom.
            "room_climate_2": np.where(hours >= hours[-1] - 8.0, "heat", "off"),
        }
    )
    assert identifier.room_run_rise(frame, now) == pytest.approx([1.0, 0.6, 1.0, 1.0])


def test_a_reading_of_its_own_mixture_and_noise_corrects_a_hidden_state():
    """A reading that sees a different mixture of states each step, with a
    noise of its own, pulls a state no other thermometer sees towards it -
    the more the less noisy it is - and corrects nothing where it is
    missing."""

    # A room read directly over a mass that nothing else reads, an
    # unmodelled heat flow reaching the mass alone.
    a = np.array([[-1.0e-4, 1.0e-4], [1.0e-5, -1.0e-5]])
    b = np.array([[0.0, 0.0], [0.0, 1.0e-6]])
    steps = 40
    room = np.full((steps, 1), 20.0)
    mass = np.full((steps, 1), np.nan)
    mass[20:] = 23.0
    rows = np.zeros((steps, 2, 2))
    rows[:, 0, 0] = 1.0
    rows[:, 1, 1] = 1.0

    def mass_estimate(noise_k):
        return kalman_states(
            a,
            b,
            np.hstack([room, mass]),
            np.zeros((steps, 2)),
            np.full(steps, 900.0),
            300.0,
            (1.0e-4, noise_k**2),
            rows,
            (1,),
            observation_per_step=True,
        )[:, 1]

    sharp, blunt = mass_estimate(0.1), mass_estimate(1.0)

    # Nothing before the reading; then most of the way to it, the room's
    # own reading holding the rest back through their coupling.
    assert sharp[19] == pytest.approx(20.0, abs=0.01)
    assert sharp[-1] > 21.5
    assert blunt[-1] < sharp[-1] - 0.5


def test_the_water_reads_the_screed_once_a_run_settled():
    """The water's reading of the screed (see _water_reading): its supply
    less its heat over the pipes at the step's open loops and flow, once the
    compressor settled since the latest the run can have begun (here the end
    of its step's second sample), either mode; against the pipe halves under
    the loops open; none off a run nor without the pipes' UA."""

    identifier = _identifier()
    share = identifier.living_area_fraction
    model = replace(
        TRUE_MODEL,
        screed_capacity_j_per_k=6.0e6,
        screed_to_slab_w_per_k=1900.0,
        screed_layer_w_per_k=600.0,
    )
    state = ["Uit", "Verwarmen", "Verwarmen", "Verwarmen", "Verwarmen", "Koelen"]
    df = pd.DataFrame(
        {
            "time": pd.Timestamp("2026-07-01T00:00Z")
            + pd.to_timedelta(np.arange(6) * DT_SECONDS, unit="s"),
            "state": state,
            # Begun in the second of the step's three samples.
            "state_0": ["Uit", "Uit", *state[2:]],
            "state_1": state,
            "state_2": state,
            "T_supply": [np.nan, 30.0, 30.0, 30.0, 30.0, 16.0],
            "T_return": [np.nan, 26.0, 26.0, 26.0, 26.0, 18.0],
            "Q_floor_w": [0.0, 4500.0, 4000.0, 3500.0, 3000.0, -1500.0],
            # Only the living room's loops open in the fifth quarter hour.
            "floor_open_living": [np.nan, share, share, share, share, share],
            "floor_open_rest": [
                np.nan,
                1 - share,
                1 - share,
                1 - share,
                0.0,
                1 - share,
            ],
            "floor_flow_lpm": [np.nan, 18.0, 18.0, 18.0, 16.0, 18.0],
            "flow_lpm": [0.0, 18.0, 18.0, 18.0, 16.0, 18.0],
        }
    )

    water, rows = identifier._water_reading(model, df, 1600.0)

    every = float(floor_loops_conductance_w_per_k(1600.0, 1.0, 18.0))
    living = float(floor_loops_conductance_w_per_k(1600.0, share, 16.0))
    # The second quarter hour starts 5 minutes after the run's latest start.
    assert water == pytest.approx(
        [
            np.nan,
            np.nan,
            np.nan,
            30.0 - 3500.0 / every,
            30.0 - 3000.0 / living,
            np.nan,
        ],
        nan_ok=True,
    )
    assert rows[4] == pytest.approx(zone_floor(model, 1.0))
    assert rows[3] == pytest.approx(
        share * zone_floor(model, 1.0) + (1 - share) * zone_floor(model, 0.0)
    )

    unread, _ = identifier._water_reading(model, df, None)
    assert np.isnan(unread).all()


def test_the_water_is_not_read_once_the_screed_settled_nor_in_a_defrost():
    """Past FloorCircuitIdentifier.SCREED_SETTLE into a run the water sees the
    screed by the pipes, warmer than the pipe half; in a defrost, or while the
    loops' water still warms, it sees no steady exchange (see
    _water_reading)."""

    identifier = _identifier()
    steps = 12
    df = pd.DataFrame(
        {
            "time": pd.Timestamp("2026-07-01T00:00Z")
            + pd.to_timedelta(np.arange(steps) * DT_SECONDS, unit="s"),
            "state": ["Uit"] + ["Verwarmen"] * (steps - 1),
            "state_0": ["Uit"] + ["Verwarmen"] * (steps - 1),
            "state_1": ["Uit"] + ["Verwarmen"] * (steps - 1),
            "state_2": ["Uit"] + ["Verwarmen"] * (steps - 1),
            "T_supply": [np.nan] + [30.0] * (steps - 1),
            # Samples of the sixth step: the loops' water still warms a
            # sensor step (water mean 25.0 -> 25.5).
            **{
                f"T_{name}_{i}": [np.nan] * 5
                + [value + 0.5 * i / 2]
                + [value + 0.25] * (steps - 6)
                for name, value in (("supply", 29.75), ("return", 20.25))
                for i in range(3)
            },
            "Q_floor_w": [0.0] + [3000.0] * (steps - 1),
            "floor_open_living": [np.nan]
            + [identifier.living_area_fraction] * (steps - 1),
            "floor_open_rest": [np.nan]
            + [1 - identifier.living_area_fraction] * (steps - 1),
            "floor_flow_lpm": [np.nan] + [18.0] * (steps - 1),
            "flow_lpm": [0.0] + [18.0] * (steps - 1),
            # Five minutes of a defrost in the fourth step.
            "defrost": [0.0] * 3 + [1 / 3] + [0.0] * (steps - 4),
        }
    )

    water, _ = identifier._water_reading(TRUE_MODEL, df, 1600.0)
    # From its first step's first sample, the latest it can have begun.
    since = df["time"] - df["time"].iloc[1] - pd.Timedelta(seconds=DT_SECONDS / 3)

    assert np.isnan(water[[3, 5]]).all()
    assert np.isfinite(water[[4, 6]]).all()
    assert np.isfinite(
        water[(since > timedelta(hours=1)) & (since < timedelta(hours=1, minutes=45))]
    ).all()
    assert np.isnan(water[since >= timedelta(hours=2)]).all()
