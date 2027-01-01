"""What the system has measured, predicted, and planned.

The running picture the dashboard draws and the optimizer starts from, as
plain series of timestamped points.
"""

import logging
import math
from datetime import date, datetime, timezone
from typing import Any, Generic, TypeVar

from pydantic import BaseModel, Field, ValidationError, field_validator

from domain.mpc import MPCResult

logger = logging.getLogger(__name__)

P = TypeVar("P")


class SeriesPoint(BaseModel, Generic[P]):
    time: datetime
    value: P


class BoilerMeasurement(BaseModel):
    top_temperature: list[SeriesPoint[float]] = Field(default_factory=list)
    bottom_temperature: list[SeriesPoint[float]] = Field(default_factory=list)
    ambient_temperature: list[SeriesPoint[float]] = Field(default_factory=list)
    # Top less bottom, held since the tank was last mixed (K, see
    # physics.tank_stratification_k): what the cold layer is read from.
    stratification: list[SeriesPoint[float]] = Field(default_factory=list)
    # The tank as a plan starts from it (deg C, see
    # StateManager._tank_temperature): mixed, through a run never below the
    # tank before it, and none through the run under way.
    temperature: list[SeriesPoint[float]] = Field(default_factory=list)


class HeatPumpMeasurement(BaseModel):
    state: list[SeriesPoint[str]] = Field(default_factory=list)
    power: list[SeriesPoint[float]] = Field(default_factory=list)
    supply_temperature: list[SeriesPoint[float]] = Field(default_factory=list)
    return_temperature: list[SeriesPoint[float]] = Field(default_factory=list)
    flow: list[SeriesPoint[float]] = Field(default_factory=list)
    compressor_frequency: list[SeriesPoint[float]] = Field(default_factory=list)
    # The operating mode it is set to (see HeatPumpConfig.mode).
    mode: list[SeriesPoint[str]] = Field(default_factory=list)
    # The state's and the defrost's own changes since the previous local
    # midnight, each holding until the next: `state` is each quarter's first,
    # while a run starts and ends mid-quarter and a defrost lasts minutes.
    state_changes: list[SeriesPoint[str]] = Field(default_factory=list)
    defrost: list[SeriesPoint[bool]] = Field(default_factory=list)
    boiler: BoilerMeasurement = Field(default_factory=BoilerMeasurement)


class BuildingMeasurement(BaseModel):
    setpoint: list[SeriesPoint[float]] = Field(default_factory=list)
    # The thermostat's room, which the setpoint refers to and the building
    # model plans (see Optimization._zone).
    zone_temperature: list[SeriesPoint[float]] = Field(default_factory=list)
    # The highest of config.building.dew_points: the air most likely to
    # condense on a cooled surface.
    dew_point: list[SeriesPoint[float]] = Field(default_factory=list)


class Measurements(BaseModel):
    solar: list[SeriesPoint[float]] = Field(default_factory=list)
    baseload: list[SeriesPoint[float]] = Field(default_factory=list)
    heat_pump: HeatPumpMeasurement = Field(default_factory=HeatPumpMeasurement)
    building: BuildingMeasurement = Field(default_factory=BuildingMeasurement)


class SolcastForecast(BaseModel):
    p10: list[SeriesPoint[float]] = Field(default_factory=list)
    p50: list[SeriesPoint[float]] = Field(default_factory=list)
    p90: list[SeriesPoint[float]] = Field(default_factory=list)


class OpenMeteoForecast(BaseModel):
    temperature: list[SeriesPoint[float]] = Field(default_factory=list)
    wind_speed: list[SeriesPoint[float]] = Field(default_factory=list)
    dew_point: list[SeriesPoint[float]] = Field(default_factory=list)


class Forecast(BaseModel):
    solcast: SolcastForecast = Field(default_factory=SolcastForecast)
    open_meteo: OpenMeteoForecast = Field(default_factory=OpenMeteoForecast)


class ZoneHabit(BaseModel):
    """The heat each room gains beyond the building model per local quarter
    hour of the day (W, 96 each): the median over the past weeks, made once a
    day (see BuildingThermalIdentifier.room_heat_habit)."""

    day: date
    living_w: list[float]
    rest_w: list[float]
    # Each room's rise in a heating run with its loops open per K of the
    # rest's (see BuildingThermalIdentifier.room_run_rise), as
    # building.rooms; empty is the rest's own.
    run_rise: list[float] = Field(default_factory=list)
    # The pump's flow (L/min) through each open loop area the runs held (see
    # BuildingThermalIdentifier.loop_flows); empty is the last run's.
    loop_open: list[float] = Field(default_factory=list)
    loop_flow_lpm: list[float] = Field(default_factory=list)


class TapHabit(BaseModel):
    """The tap draws of the past weeks (see TapForecaster.habit): per K above
    the mains per local quarter hour of the day (W/K, 96), and a heavy day's
    draws (sum of quarter-hour means, W; None without a full week). Made once
    a day."""

    day: date
    draw_w_per_k: list[float]
    heavy_day_w: float | None


class BaseloadHabit(BaseModel):
    """The baseload's habit (see BaseloadForecaster.habit): its p10, mean and
    p90 per local quarter hour of the week from Monday 00:00 (W, 672 each).
    Made once a day."""

    day: date
    p10_w: list[float]
    p50_w: list[float]
    p90_w: list[float]


class Predictions(BaseModel):
    solar: list[SeriesPoint[float]] = Field(default_factory=list)
    # Calibrated p10/p90 band around `solar` (see features.solar.predict_solar_band),
    # used as the MPC's pessimistic/optimistic solar scenarios.
    solar_p10: list[SeriesPoint[float]] = Field(default_factory=list)
    solar_p90: list[SeriesPoint[float]] = Field(default_factory=list)
    baseload: list[SeriesPoint[float]] = Field(default_factory=list)
    # The band around `baseload` (see BaseloadForecaster.BAND_QUANTILES), the
    # MPC's low and high baseload scenarios.
    baseload_p10: list[SeriesPoint[float]] = Field(default_factory=list)
    baseload_p90: list[SeriesPoint[float]] = Field(default_factory=list)
    tap: list[SeriesPoint[float]] = Field(default_factory=list)
    boiler: list[SeriesPoint[float]] = Field(default_factory=list)
    # The filter's estimate of the building's thermal mass - screed and
    # internal walls - which no sensor measures. Continuous by construction,
    # because the filter corrects every step rather than restarting each
    # horizon, and lagging and damped relative to the air as a heavy mass
    # should be. This is also the state an MPC must start a plan from.
    thermal_mass: list[SeriesPoint[float]] = Field(default_factory=list)
    # The indoor dew point over the plan's horizon (see features.dew_point):
    # what a cooled floor must stay above.
    dew_point: list[SeriesPoint[float]] = Field(default_factory=list)
    zone_habit: ZoneHabit | None = None
    tap_habit: TapHabit | None = None
    baseload_habit: BaseloadHabit | None = None


class BoilerSchedule(BaseModel):
    target_temperature: list[SeriesPoint[float]] = Field(default_factory=list)
    temperatures: list[SeriesPoint[float]] = Field(default_factory=list)
    # What the tank's sensors read along the plan (see
    # MPCOptimizer.sensor_temperatures), on the same times as temperatures.
    top_temperatures: list[SeriesPoint[float]] = Field(default_factory=list)
    bottom_temperatures: list[SeriesPoint[float]] = Field(default_factory=list)
    # Whether the plan heats the tank (1/0): the next plan starts from it (see
    # MPCInput.previous_tank_on).
    on: list[SeriesPoint[int]] = Field(default_factory=list)
    # When the plan started the tank, until the heat pump takes that start up
    # or a plan drops it (see Optimization.start_given).
    given: datetime | None = None


class HeatPumpSchedule(BaseModel):
    # One machine, one plan: the electricity it draws (W) and the heat it
    # delivers (W), each for the tank and the floor together - the floor's
    # heat as a magnitude, so cooling counts positive too.
    power: list[SeriesPoint[float]] = Field(default_factory=list)
    heat: list[SeriesPoint[float]] = Field(default_factory=list)
    boiler: BoilerSchedule = Field(default_factory=BoilerSchedule)


class BuildingSchedule(BaseModel):
    # The comfort band of the heat pump's mode, wanted temperature and edges
    # (see config.ComfortSchedule), over today and tomorrow.
    target_temperature: list[SeriesPoint[float]] = Field(default_factory=list)
    minimum_temperature: list[SeriesPoint[float]] = Field(default_factory=list)
    maximum_temperature: list[SeriesPoint[float]] = Field(default_factory=list)
    # The zone's part of the plan, for comparison with what the thermostats
    # do - not acted on yet (see Optimization._zone). Its heat and power are
    # the heat pump's (see HeatPumpSchedule).
    temperatures: list[SeriesPoint[float]] = Field(default_factory=list)
    # The supply each planned step runs the floor at: while cooling, the
    # setpoint the plan would give the heat pump. Only steps it runs.
    supply: list[SeriesPoint[float]] = Field(default_factory=list)
    # Whether the plan serves the zone (1/0), as BoilerSchedule.on.
    on: list[SeriesPoint[int]] = Field(default_factory=list)
    # The supply setpoint last published during a cooling run, which a later
    # one in the same run may not exceed (see Optimization.zone_supply_c).
    supply_setpoint: SeriesPoint[float] | None = None
    # The heat (W) the measured solar surplus buys that the auto-adaptive
    # bias holds a run to above its least, and when it last changed (see
    # Optimization._zone_bias).
    sun_heat_w: SeriesPoint[float] | None = None
    # When the plan stopped the floor run still under way: from then the run
    # counts as ended (see Optimization.run). None once the compressor no
    # longer serves the zone, or a plan goes on with it.
    stopped: datetime | None = None
    # As BoilerSchedule.given, of the zone.
    given: datetime | None = None


class Plan(BaseModel):
    """The last plan solved, whole: what a solve that fails follows from the
    quarter hour running then (see Optimization.previous_plan)."""

    made: datetime
    times: list[datetime]
    result: MPCResult
    # What the program planned it on (see Optimization.plan_basis).
    basis: str = ""

    @field_validator("result", mode="before")
    @classmethod
    def supply_nan(cls, value: Any) -> Any:
        """The supply's NaN where the floor is not run, read back from a
        state.json that stored it as null: pydantic writes NaN to JSON as
        null in some versions, and every plan stored so was dropped on
        loading (the add-on, 24 Nov 2026)."""

        if isinstance(value, dict) and value.get("space_supply_c"):
            value = value | {
                "space_supply_c": [
                    math.nan if c is None else c for c in value["space_supply_c"]
                ]
            }

        return value


class Schedule(BaseModel):
    heat_pump: HeatPumpSchedule = Field(default_factory=HeatPumpSchedule)
    building: BuildingSchedule = Field(default_factory=BuildingSchedule)


class Prices(BaseModel):
    """What the grid charges and pays per quarter hour (EUR/kWh), over today
    and tomorrow (see Optimization._save_prices)."""

    import_: list[SeriesPoint[float]] = Field(default_factory=list)
    export: list[SeriesPoint[float]] = Field(default_factory=list)
    # The first quarter hour not published yet: from there on they are
    # forecast. None where all are known, as of a fixed tariff.
    forecast_from: datetime | None = None


class HeatPumpMonth(BaseModel):
    """The heat pump's runs over the finished days of a local month, added up
    a day at a time (see Optimization.publish_month)."""

    # The last day looked at, and how many of the days had known prices.
    through: date
    days: int = 0
    electricity_kwh: float = 0.0
    # The part of that electricity from own sun, exported without the runs.
    solar_kwh: float = 0.0
    # Moved either way: into the house and the tank, or out of it cooling.
    thermal_kwh: float = 0.0
    # What the runs added to the house's bill.
    cost_eur: float = 0.0
    # What the house's bill would have been higher with the same heat moved
    # blind to the hours' prices and own sun (see features.saving), and the
    # part of it the sun gives: the rest is the prices'.
    saved_eur: float = 0.0
    saved_solar_eur: float = 0.0


class State(BaseModel):
    updated: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    measurements: Measurements = Field(default_factory=Measurements)
    forecast: Forecast = Field(default_factory=Forecast)
    predictions: Predictions = Field(default_factory=Predictions)
    schedule: Schedule = Field(default_factory=Schedule)
    prices: Prices = Field(default_factory=Prices)
    saved_month: HeatPumpMonth | None = None
    plan: Plan | None = None

    @field_validator("plan", mode="wrap")
    @classmethod
    def plan_or_none(cls, value: Any, handler) -> Plan | None:
        """A plan kept from before an update that changed MPCResult is
        dropped, not the whole state with it: a state that does not validate
        is started afresh (see StateRepository.load), and MPCResult changes
        far more often than the rest."""

        try:
            return handler(value)
        except ValidationError as error:
            logger.warning("Previous plan dropped, it no longer fits: %s", error)
            return None
