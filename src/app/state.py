import logging
import math
from datetime import datetime, time, timedelta, timezone
from pathlib import Path
from typing import Mapping, Sequence

import joblib
import pandas as pd

from domain.config import Config
from domain.dataset import DatasetDefinition
from domain.mpc import MPCConfig
from domain.physics import tank_stratification_k
from domain.state import (
    BaseloadHabit,
    HeatPumpMonth,
    Plan,
    SeriesPoint,
    State,
    TapHabit,
    ZoneHabit,
)
from domain.time import local_day_start, to_local_time
from features.dataset import DatasetBuilder, DatasetLoader
from features.solar import (
    NOWCAST_SPREAD_WINDOW,
    PREDICT_STEP_MINUTES,
    SolarBiasIdentifier,
    nowcast_solar,
    nowcast_weight,
    predict_solar,
    predict_solar_band,
)
from infrastructure.repositories import ConfigRepository, StateRepository

logger = logging.getLogger(__name__)


class StateManager:
    def __init__(
        self,
        loader: DatasetLoader,
        state_repository: StateRepository,
        config_repository: ConfigRepository,
        models_path: Path,
        latitude: float,
        longitude: float,
    ):
        self.loader = loader
        self.state_repository = state_repository
        self.config_repository = config_repository
        self.models_path = models_path
        self.latitude = latitude
        self.longitude = longitude

    def load(self) -> State:
        return self.state_repository.load()

    def update(self) -> None:
        now = datetime.now(timezone.utc)

        # Local midnight, not UTC midnight: the dashboard shows the local day,
        # and UTC midnight would drop its first hours east of Greenwich.
        start = local_day_start(now).astimezone(timezone.utc)

        config = self.config_repository.load()

        # Loaded from the previous local midnight and trimmed afterwards: sensors
        # filled with their previous value need a reading from before midnight,
        # or the day's first interval stays empty (seen as a 00:15 start).
        df = self.loader.load(
            self._dataset(config),
            local_day_start(now, days=-1).astimezone(timezone.utc),
            now,
        )
        df = df[df["time"] >= start]

        # The changes first: the tank's stratification is read with them.
        state = self.load()
        self._map_changes(state, config, now)
        # From the sensors' minute means, as the boiler model was fitted on
        # (see BoilerThermalIdentifier): each sensor flips a step every 16 s
        # or so, and held from the quarters' last readings the difference
        # caught the top's flip up with the bottom's flip down (real data, 31
        # Oct 2026: 47.5/46.0 held, 1.5 K, where the minutes held 1.17 K - the
        # tank read 2 K colder than the model reads its own sensors).
        boiler = config.heat_pump.boiler
        minutes = self.loader.load(
            DatasetBuilder()
            .timeseries(
                "top",
                boiler.top_temperature,
                interval="1m",
                aggregation="mean",
                fill="previous",
            )
            .timeseries(
                "bottom",
                boiler.bottom_temperature,
                interval="1m",
                aggregation="mean",
                fill="previous",
            )
            .build(),
            local_day_start(now, days=-1).astimezone(timezone.utc),
            now,
        )
        df = df.assign(
            boiler_stratification=self.tank_stratification(
                df["time"],
                minutes,
                state.measurements.heat_pump.state_changes,
                config.heat_pump.states.dhw,
            )
        )
        state = self._map(df, state, config=config)

        recent_solar = self.loader.load(
            DatasetBuilder()
            .timeseries("pv_production", config.solar, aggregation="mean")
            .build(),
            now - NOWCAST_SPREAD_WINDOW,
            now,
        )
        self._predict_solar(state, now, recent_solar.set_index("time")["pv_production"])

        self.state_repository.save(state)

    def _map_changes(self, state: State, config: Config, now: datetime) -> None:
        """The operating state's and the defrost's changes (see
        HeatPumpMeasurement.state_changes). From the previous local midnight,
        so the change in force at today's start is among them; a sensor
        without one in that window is filled per minute with the reading
        before it, hence only the changes kept."""

        builder = DatasetBuilder().timeseries(
            "state", config.heat_pump.state, aggregation=None, fill="previous"
        )

        if config.heat_pump.defrost is not None:
            builder = builder.timeseries(
                "defrost", config.heat_pump.defrost, aggregation=None, fill="previous"
            )

        frame = self.loader.load(
            builder.build(), local_day_start(now, days=-1).astimezone(timezone.utc), now
        )

        def changes(column: str) -> pd.DataFrame:
            if column not in frame:
                return frame.iloc[:0]

            points = frame[["time", column]].dropna()

            return points[points[column] != points[column].shift()]

        heat_pump = state.measurements.heat_pump
        heat_pump.state_changes = [
            SeriesPoint(time=time, value=value)
            for time, value in changes("state").itertuples(index=False)
        ]
        heat_pump.defrost = [
            SeriesPoint(time=time, value=float(value) > 0.0)
            for time, value in changes("defrost").itertuples(index=False)
        ]

    def _predict_solar(
        self, state: State, now: datetime, recent_solar: pd.Series
    ) -> None:
        """Builds state.predictions.solar and its calibrated p10/p90 band from
        the live Solcast forecast curves and whatever SolarBiasIdentifier last
        calibrated, so the MPC optimizer and the dashboard chart always see a
        forecast as current as the state refresh itself. Leaves existing
        predictions untouched when there's no Solcast curve or no calibrated
        model yet, rather than clobbering a stale-but-real prediction with an
        empty one.
        """

        forecast = state.forecast.solcast

        if not forecast.p50:
            return

        identifier = SolarBiasIdentifier(self.latitude, self.longitude)
        identifier.load(self.models_path)

        if identifier.model is None:
            return

        step = timedelta(minutes=PREDICT_STEP_MINUTES)
        nowcast = self._current_quarter_nowcast(state.measurements.solar, now)

        p50 = predict_solar(
            identifier.model,
            self._future_series(forecast.p50, now),
            self.latitude,
            self.longitude,
        )
        p10 = p90 = None

        if forecast.p10 and forecast.p90:
            p10, p90 = predict_solar_band(
                identifier.model,
                self._future_series(forecast.p10, now),
                self._future_series(forecast.p90, now),
                now,
                self.latitude,
                self.longitude,
            )

        # Without a calibrated band there is no forecast variance to weigh the
        # measurement against, so it stands alone.
        weight = 1.0

        if (
            nowcast is not None
            and p10 is not None
            and p90 is not None
            and nowcast[0] in p10.index
            and nowcast[0] in p90.index
        ):
            weight = nowcast_weight(recent_solar, p10[nowcast[0]], p90[nowcast[0]])

        # The running quarter hour - the step the optimizer acts on - combines
        # the measurement-based estimate with the forecast (see
        # nowcast_weight). The measurement moves the whole band, not its width:
        # it says where the output is now, not how much the sky will still
        # change within the quarter hour. Blending each scenario with the one
        # measurement instead shrank the band by (1 - weight): on 24 days the
        # calibration had not seen, 73% of the rest of the quarter hour fell
        # outside p10-p90 (median width 49 W) - the plan took a run's first
        # step as all but certain sun. Shifted, 34% did (220 W), and the p10/p90
        # pinball loss fell from 79.9 to 64.4 W. A run's expected grid import
        # over its minimum runtime was already close to what it really drew,
        # and stayed so (within 0.01 kWh either way).
        shift = 0.0
        shifted_at = None

        if nowcast is not None and nowcast[0] in p50.index:
            shifted_at = nowcast[0]
            shift = weight * (nowcast[1] - p50[shifted_at])

        def from_now(series: pd.Series) -> pd.Series:
            # Only quarter hours that haven't ended.
            series = series[series.index > now - step]

            if shift and shifted_at is not None:
                at = series.index == shifted_at
                series = series.copy()
                series[at] = (series[at] + shift).clip(lower=0.0)

            return series

        state.predictions.solar = self._series_points(from_now(p50))

        if p10 is not None and p90 is not None:
            state.predictions.solar_p10 = self._series_points(from_now(p10))
            state.predictions.solar_p90 = self._series_points(from_now(p90))
        else:
            state.predictions.solar_p10 = []
            state.predictions.solar_p90 = []

    @staticmethod
    def _future_series(points: list[SeriesPoint], now: datetime) -> pd.Series:
        series = pd.Series(
            [point.value for point in points],
            index=pd.DatetimeIndex([point.time for point in points]),
        )

        # From the period running at `now`: Solcast times are period starts, so
        # that period's value is the forecast for right now - starting after
        # `now` instead left the optimizer's plan beginning up to 30 minutes
        # ahead.
        running = series.index[series.index <= now]

        return series[series.index >= running.max()] if len(running) else series

    @staticmethod
    def _latest_measurement(
        measured: list[SeriesPoint], now: datetime
    ) -> tuple[pd.Timestamp, float, pd.Timestamp] | None:
        """(start of the quarter hour running at `now`, the latest measured
        quarter-hour mean, the middle of the time that mean covers), or None
        without a measurement from this or the previous quarter hour - e.g. the
        PV sensor stops reporting at night."""

        if not measured:
            return None

        step = timedelta(minutes=PREDICT_STEP_MINUTES)
        quarter = pd.Timestamp(now).floor(f"{PREDICT_STEP_MINUTES}min")
        latest_start = pd.Timestamp(measured[-1].time)

        if not quarter - step <= latest_start <= quarter:
            return None

        # A running quarter hour's mean covers its start up to now.
        latest_end = min(latest_start + step, pd.Timestamp(now))

        return (
            quarter,
            float(measured[-1].value),
            latest_start + (latest_end - latest_start) / 2,
        )

    def _current_quarter_nowcast(
        self, measured: list[SeriesPoint], now: datetime
    ) -> tuple[pd.Timestamp, float] | None:
        """(start of the quarter hour running at `now`, PV output expected over
        it) from the latest measurement (see nowcast_solar), or None."""

        latest = self._latest_measurement(measured, now)

        if latest is None:
            return None

        quarter, measured_w, measured_time = latest
        value = nowcast_solar(
            measured_w,
            measured_time,
            quarter + timedelta(minutes=PREDICT_STEP_MINUTES) / 2,
            self.latitude,
            self.longitude,
        )

        return None if value is None else (quarter, value)

    def baseload_forecast(
        self,
        state: State,
        times: list[datetime],
        now: datetime,
        points: list[SeriesPoint[float]] | None = None,
    ) -> list[float]:
        """Baseload forecast at `times`, extended where it does not reach (see
        extend_forecast), 0.0 without any. The quarter hour running at `now` -
        the step the optimizer acts on - takes the measurement so far instead:
        load that is on right now is real. On real data, for the rest of that
        quarter hour over 28 days, that cut the error from 105.6 to 95.0 W. It
        does expect more load that then isn't drawn (21.9 -> 47.1 W, an
        appliance run ending within the quarter hour), but that only delays
        heating until the next replan minutes later, while missing load that is
        on (83.8 -> 47.9 W) starts a run that imports from the grid for at least
        its minimum runtime. The lower of forecast and measurement was tried
        first: least phantom load (8.9 W), but the most missed load (92.5 W) -
        the costlier error.

        `points` is the forecast to align, the median by default; a band
        quantile takes the measurement as well, since load that is on is
        certain.
        """

        points = state.predictions.baseload if points is None else points
        forecast = self.extend_forecast({p.time: p.value for p in points}, times)
        latest = self._latest_measurement(state.measurements.baseload, now)

        if latest is not None and times and pd.Timestamp(times[0]) == latest[0]:
            forecast[0] = latest[1]

        return [0.0 if math.isnan(value) else value for value in forecast]

    @staticmethod
    def _series_points(series: pd.Series) -> list[SeriesPoint]:
        return [
            SeriesPoint(time=pd.Timestamp(t).to_pydatetime(), value=float(v))
            for t, v in zip(series.index, series, strict=True)
        ]

    def update_prediction(self, name: str, series: pd.Series) -> None:
        state = self.load()

        points = [
            SeriesPoint(time=pd.to_datetime(str(time)), value=float(value))
            for time, value in series.items()
        ]

        if hasattr(state.predictions, name):
            setattr(state.predictions, name, points)
        else:
            raise ValueError(f"Unknown prediction: '{name}'")

        self.state_repository.save(state)

    def update_schedule(
        self,
        schedule: Sequence[int],
        temperatures: Sequence[float],
        power_w: Sequence[float],
        times: list[datetime],
        heat_w: Sequence[float] = (),
        dhw_running: bool = False,
        run_temperatures: Sequence[SeriesPoint] = (),
        top_temperatures: Sequence[float] = (),
        bottom_temperatures: Sequence[float] = (),
    ) -> None:
        state = self.load()

        state.schedule.heat_pump.power = [
            SeriesPoint(time=t, value=float(on) * float(power))
            for t, on, power in zip(times, schedule, power_w, strict=False)
        ]
        state.schedule.heat_pump.heat = [
            SeriesPoint(time=t, value=float(heat))
            for t, heat in zip(times, heat_w, strict=False)
        ]

        # At whole quarters only, as the sensors are measured: each value is
        # the tank at its step's start, the first the tank now, partway into
        # its quarter - at the quarter's start a heating tank's line ran up to
        # 15 minutes ahead, at now a point fell between the quarters. So from
        # the first quarter's end on. Through a DHW run under way the quarters
        # the run has ended come before it, by its heat balance (see
        # _tank_temperature).
        boiler = state.schedule.heat_pump.boiler
        boiler.temperatures, boiler.top_temperatures, boiler.bottom_temperatures = (
            [
                SeriesPoint(time=t, value=float(val))
                for t, val in zip(times[1:], values[1:], strict=False)
            ]
            for values in (temperatures, top_temperatures, bottom_temperatures)
        )

        if dhw_running:
            state.schedule.heat_pump.boiler.temperatures[:0] = run_temperatures
        state.schedule.heat_pump.boiler.on = [
            SeriesPoint(time=t, value=int(on))
            for t, on in zip(times, schedule, strict=False)
        ]

        self.state_repository.save(state)

    def update_prices(
        self,
        times: list[datetime],
        import_price: Sequence[float],
        export_price: Sequence[float],
        forecast_from: datetime | None = None,
    ) -> None:
        state = self.load()
        state.prices.import_, state.prices.export = (
            [
                SeriesPoint(time=t, value=float(value))
                for t, value in zip(times, values, strict=True)
            ]
            for values in (import_price, export_price)
        )
        state.prices.forecast_from = forecast_from
        self.state_repository.save(state)

    def update_supply_setpoint(self, point: SeriesPoint | None) -> None:
        state = self.load()
        state.schedule.building.supply_setpoint = point
        self.state_repository.save(state)

    def update_sun_heat(self, heat: SeriesPoint | None) -> None:
        state = self.load()
        state.schedule.building.sun_heat_w = heat
        self.state_repository.save(state)

    def update_plan(self, plan: Plan) -> None:
        state = self.load()
        state.plan = plan
        self.state_repository.save(state)

    def update_month(self, month: HeatPumpMonth) -> None:
        state = self.load()
        state.saved_month = month
        self.state_repository.save(state)

    def update_given(self, tank: datetime | None, zone: datetime | None) -> None:
        state = self.load()
        state.schedule.heat_pump.boiler.given = tank
        state.schedule.building.given = zone
        self.state_repository.save(state)

    def update_zone_stopped(self, stopped: datetime | None) -> None:
        state = self.load()
        state.schedule.building.stopped = stopped
        self.state_repository.save(state)

    def update_zone(
        self,
        temperature: pd.Series,
        thermal_mass: pd.Series,
    ) -> None:
        """The zone as the optimization job estimates it (see
        Optimization._zone): its measured temperature, and the
        thermal mass no sensor measures."""

        state = self.load()

        state.measurements.building.zone_temperature = self._series_points(temperature)
        state.predictions.thermal_mass = self._series_points(thermal_mass)

        self.state_repository.save(state)

    def update_habit(
        self, name: str, habit: ZoneHabit | TapHabit | BaseloadHabit
    ) -> None:
        """A habit made today (see Predictions.zone_habit, tap_habit,
        baseload_habit)."""

        state = self.load()
        setattr(state.predictions, name, habit)
        self.state_repository.save(state)

    def update_building_schedule(
        self,
        heat_w: Sequence[float],
        temperatures: Sequence[float],
        times: list[datetime],
        supply_c: Sequence[float] = (),
        power_w: Sequence[float] = (),
        on: Sequence[int] = (),
        thermal_mass: Sequence[float] = (),
    ) -> None:
        """The zone's part of the plan, not acted on yet. Its heat and power go
        into the heat pump's plan beside the tank's (see update_schedule, which
        rewrote those this same run): one plan, one machine serving both. The
        thermal mass ahead is the plan's: update_zone stored the zone left
        alone from now on, and beside a planned floor run that showed the slab
        cooling while the run heated the room."""

        state = self.load()
        heat_pump = state.schedule.heat_pump

        def plus(points: list[SeriesPoint], values: Sequence[float]) -> list:
            extra = {t: float(v) for t, v in zip(times, values, strict=False)}
            return [
                SeriesPoint(time=p.time, value=p.value + extra.get(p.time, 0.0))
                for p in points
            ]

        heat_pump.power = plus(heat_pump.power, power_w)
        heat_pump.heat = plus(heat_pump.heat, [abs(h) for h in heat_w])
        state.schedule.building.temperatures = [
            SeriesPoint(time=t, value=float(value))
            for t, value in zip(times, temperatures, strict=False)
        ]
        # NaN where the floor is not run; left out, so no line is drawn there.
        state.schedule.building.supply = [
            SeriesPoint(time=t, value=float(value))
            for t, value in zip(times, supply_c, strict=False)
            if not math.isnan(value)
        ]
        state.schedule.building.on = [
            SeriesPoint(time=t, value=int(value))
            for t, value in zip(times, on, strict=False)
        ]

        def planned(points: list[SeriesPoint], values: Sequence[float]) -> list:
            return [point for point in points if point.time < times[0]] + [
                SeriesPoint(time=t, value=float(value))
                for t, value in zip(times, values, strict=False)
            ]

        if thermal_mass:
            state.predictions.thermal_mass = planned(
                state.predictions.thermal_mass, thermal_mass
            )

        self.state_repository.save(state)

    def _map(
        self,
        df: pd.DataFrame,
        existing: State | None = None,
        config: Config | None = None,
    ) -> State:
        state = State(updated=datetime.now(timezone.utc))

        if existing is not None:
            state.predictions = existing.predictions
            state.schedule = existing.schedule
            state.prices = existing.prices
            state.saved_month = existing.saved_month
            # The plan a failed solve falls back on (see
            # Optimization.previous_plan): dropped here, every state update
            # between two solves left none.
            state.plan = existing.plan
            # Measured, but by the optimization job, which averages the rooms
            # as the building model does (see update_zone).
            state.measurements.building.zone_temperature = (
                existing.measurements.building.zone_temperature
            )
            # Read before (see update): the stratification is read with them.
            state.measurements.heat_pump.state_changes = (
                existing.measurements.heat_pump.state_changes
            )
            state.measurements.heat_pump.defrost = (
                existing.measurements.heat_pump.defrost
            )

        state.measurements.solar = self._parse_series(df, "pv_production")
        state.measurements.baseload = self._parse_series(df, "baseload")
        state.measurements.heat_pump.state = self._parse_series(df, "heat_pump_state")
        state.measurements.heat_pump.return_temperature = self._parse_series(
            df, "heat_pump_return_temperature"
        )
        state.measurements.heat_pump.flow = self._parse_series(df, "heat_pump_flow")

        # Only while water flows past the sensor - heating, the tank or
        # cooling: standing, it reads the water at the unit, not the loop's.
        if "heat_pump_supply_temperature" in df and "heat_pump_flow" in df:
            state.measurements.heat_pump.supply_temperature = self._parse_series(
                df.assign(
                    heat_pump_supply_temperature=df[
                        "heat_pump_supply_temperature"
                    ].where(df["heat_pump_flow"] > 0.0)
                ),
                "heat_pump_supply_temperature",
            )
        state.measurements.heat_pump.power = self._parse_series(df, "heat_pump_power")
        state.measurements.heat_pump.compressor_frequency = self._parse_series(
            df, "heat_pump_compressor_frequency"
        )
        state.measurements.heat_pump.boiler.top_temperature = self._parse_series(
            df, "boiler_top_temperature"
        )
        state.measurements.heat_pump.boiler.bottom_temperature = self._parse_series(
            df, "boiler_bottom_temperature"
        )
        state.measurements.heat_pump.boiler.ambient_temperature = self._parse_series(
            df, "boiler_ambient_temperature"
        )

        if config is not None and "boiler_stratification" in df:
            dhw = config.heat_pump.states.dhw
            changes = state.measurements.heat_pump.state_changes
            state.measurements.heat_pump.boiler.stratification = self._parse_series(
                df, "boiler_stratification"
            )
            state.measurements.heat_pump.boiler.temperature = self._parse_series(
                df.assign(boiler_temperature=self._tank_temperature(df, changes, dhw)),
                "boiler_temperature",
            )
        state.measurements.building.setpoint = self._parse_series(
            df, "thermostat_setpoint"
        )
        state.measurements.heat_pump.mode = self._parse_series(df, "heat_pump_mode")
        dew_points = [
            column for column in df.columns if column.startswith("dew_point_")
        ]

        if dew_points:
            state.measurements.building.dew_point = self._parse_series(
                df.assign(dew_point=df[dew_points].max(axis=1, skipna=True)),
                "dew_point",
            )

        for forecast_source in ["solcast", "open_meteo"]:
            source_obj = getattr(state.forecast, forecast_source)
            for attr in type(source_obj).model_fields:
                setattr(source_obj, attr, self._parse_series(df, attr))

        if config is not None:
            times = sorted(df["time"].dropna().unique())

            if times:
                state.schedule.heat_pump.boiler.target_temperature = (
                    self.resolve_schedule(
                        config.heat_pump.boiler.target_temperature, times
                    )
                )
                # Over the whole of today and tomorrow, the dashboard's window,
                # not only the measured part of it: the band the plan keeps to.
                step = timedelta(hours=MPCConfig().step_hours)
                start = local_day_start(state.updated).astimezone(timezone.utc)
                end = local_day_start(state.updated, days=2)
                window = [start + i * step for i in range((end - start) // step)]
                comfort = config.building.comfort(self.cooling(state, config))

                for field, schedule in zip(
                    (
                        "target_temperature",
                        "minimum_temperature",
                        "maximum_temperature",
                    ),
                    comfort or ([], [], []),
                    strict=True,
                ):
                    setattr(
                        state.schedule.building,
                        field,
                        self.resolve_schedule(schedule, window) if schedule else [],
                    )

        return state

    @staticmethod
    def tank_stratification(
        times: pd.Series,
        minutes: pd.DataFrame,
        changes: list[SeriesPoint],
        dhw: str,
    ) -> pd.Series:
        """Per quarter in `times` (labelled at its start) the tank's
        stratification held by its last minute read (see
        physics.tank_stratification_k), from the sensors' minute means
        (`minutes`: time, top, bottom), mixed where the operating state's
        changes have DHW in force; NaN where no minute was read. Held over
        the minutes since the previous local midnight that `minutes` covers:
        a quarter's last reading alone loses a larger difference an earlier
        minute showed."""

        top = pd.to_numeric(minutes["top"], errors="coerce").to_numpy()
        bottom = pd.to_numeric(minutes["bottom"], errors="coerce").to_numpy()
        change_times = pd.to_datetime([c.time for c in changes], utc=True)
        in_force = change_times.searchsorted(minutes["time"], side="right") - 1
        mixing = [i >= 0 and changes[i].value == dhw for i in in_force]
        held = pd.Series(
            tank_stratification_k(
                top,
                bottom,
                mixing,
                (minutes["time"] - minutes["time"].iloc[0]).dt.total_seconds(),
            ),
            index=minutes["time"],
        ).where(pd.notna(top) & pd.notna(bottom))
        quarter = held.resample("15min").last()

        return times.map(quarter)

    def _tank_temperature(
        self,
        df: pd.DataFrame,
        changes: list[SeriesPoint],
        dhw: str,
    ) -> pd.Series:
        """The tank measured as a plan starts from it: mixed (see
        BoilerThermalModel.mixed_temperature), or the sensors' average without
        a calibrated model, per quarter as its last reading - at its end.

        Through a DHW run that has ended, never below the tank before it: the
        heat pump only puts heat in, and the dip its sensors show as it starts
        is its circulation stirring the cold layer up, not heat lost (real
        data, 27 Oct 2026: 26.0 degC before a run, 24.3 a quarter into it,
        29.3 by its heat balance). Through the run under way none: its
        sensors lag the heat the plan starts from (see
        MPCOptimizer._initial_temperature), 3.3 K on average 15-30 minutes
        in over 19 runs in October, and the plan's line takes over from the
        tank before it - until the booster takes over, when the plan starts
        from the sensors again."""

        top = pd.to_numeric(df["boiler_top_temperature"], errors="coerce")
        bottom = pd.to_numeric(df["boiler_bottom_temperature"], errors="coerce")
        path = self.models_path / "boiler.joblib"
        # Read as saved, without the identifier that made it: that would
        # import the modelling libraries a state update stays free of.
        model = joblib.load(path) if path.exists() else None

        if model is None or "boiler_ambient_temperature" not in df:
            tank = (top + bottom) / 2.0
        else:
            tank = pd.Series(
                model.mixed_temperature(
                    top,
                    bottom,
                    pd.to_numeric(df["boiler_ambient_temperature"], errors="coerce"),
                    df["boiler_stratification"],
                ),
                index=df.index,
            )

        read = df["time"] + pd.Timedelta(minutes=15)
        # Each run once, from its change into DHW to the next change out.
        runs = [
            c
            for i, c in enumerate(changes)
            if i == 0 or (c.value == dhw) != (changes[i - 1].value == dhw)
        ]

        frequency = pd.to_numeric(
            df.get("heat_pump_compressor_frequency", pd.Series(index=df.index)),
            errors="coerce",
        )

        for i, change in enumerate(runs):
            if change.value != dhw:
                continue

            inside = read > change.time

            if i + 1 < len(runs):
                inside &= read <= runs[i + 1].time
            else:
                # At 0 Hz after the compressor has run, the booster has taken
                # over and the plan starts from the sensors (see Optimization.
                # dhw_timing): drawn as a run that has ended.
                ran = frequency[inside].dropna()

                if not ((ran > 0.0).any() and ran.iloc[-1] <= 0.0):
                    tank[inside] = float("nan")
                    continue

            before = tank[(read <= change.time) & tank.notna()].iloc[-1:]
            tank[inside] = (
                pd.concat([before, tank[inside]]).cummax().iloc[len(before) :]
            )

        return tank

    def _parse_series(self, df: pd.DataFrame, column: str) -> list[SeriesPoint]:
        if column not in df.columns:
            return []

        return [
            SeriesPoint(
                time=row["time"],
                value=row[column],
            )
            for _, row in df[["time", column]].dropna().iterrows()
        ]

    def align_predictions(
        self,
        points: list[SeriesPoint],
        times: list[datetime],
        default: float = 0.0,
    ) -> list[float]:
        """Looks up a forecast's own points by exact timestamp against `times`
        (typically another forecast's horizon, e.g. solar's), falling back to
        `default` wherever no matching point exists - the forecast may not have
        been run, may cover a different horizon, or may not exist at all for
        this installation. `default=0.0` means "assume none of whatever this
        forecast predicts", the same assumption implicitly made before a given
        forecast existed at all, not a claim that the true value is zero.
        """

        by_time = {point.time: point.value for point in points}

        return [by_time.get(t, default) for t in times]

    @staticmethod
    def extend_forecast(
        values: Mapping[datetime, float] | pd.Series,
        times: list[datetime],
        fallback: float | None = None,
    ) -> list[float]:
        """A forecast at `times`, also beyond where it reaches. A step it has
        no value for takes the same quarter hour a day earlier, as far back as
        needed: sun, load, tap draws and temperature all follow the day's
        rhythm, which holding the last value would lose - the afternoon sun
        held through the night. 24 hours in UTC, so on a DST change day the
        local time it repeats is off by an hour. Where a day earlier is
        missing too, `fallback`, or None to hold the nearest value; NaN for an
        empty forecast."""

        day = timedelta(days=1)
        known = {t: v for t, v in values.items() if not math.isnan(v)}
        extended: list[float] = []

        for t in times:
            value = known.get(t, known.get(t - day))

            if value is not None:
                known[t] = value

            extended.append(math.nan if value is None else value)

        series = pd.Series(extended, dtype=float)

        if fallback is None:
            return series.ffill().bfill().tolist()

        return series.fillna(fallback).tolist()

    @staticmethod
    def cooling(state: State, config: Config) -> bool:
        """Whether the heat pump is set to cool (see HeatPumpConfig.mode)."""

        mode = state.measurements.heat_pump.mode

        return bool(mode) and str(mode[-1].value).startswith(
            config.heat_pump.states.cooling
        )

    def resolve_schedule(
        self,
        target: float | list[tuple[time, float]],
        times: list[datetime],
    ) -> list[SeriesPoint]:
        if isinstance(target, (float, int)):
            return [SeriesPoint(time=t, value=float(target)) for t in times]

        schedule = sorted(target)

        def get_val(t: time) -> float:
            past = [val for st, val in schedule if st <= t]
            return past[-1] if past else schedule[-1][1]

        return [
            SeriesPoint(time=t, value=get_val(to_local_time(t).time())) for t in times
        ]

    def _dataset(self, config: Config) -> DatasetDefinition:
        builder = (
            DatasetBuilder()
            .attribute_series(
                "solcast",
                config.forecast.solcast,
                attributes=["p10", "p50", "p90"],
            )
            .attribute_series(
                "open_meteo",
                config.forecast.open_meteo,
                # The outdoor dew point for the indoor one's forecast (see
                # features.dew_point), the wind for the price's (see
                # features.price).
                attributes=["temperature", "dew_point", "wind_speed"],
            )
            # Powers and flows over time (see Aggregation's "time_mean"):
            # the heat pump's power reports every few seconds while running
            # but seldom at 0, and a run that stopped a minute into a quarter
            # was drawn at 745 W through all of it, against 49 W over time
            # (real data, 2 Oct 13:45).
            .timeseries(
                "pv_production",
                config.solar,
                aggregation="time_mean",
                interval="15m",
            )
            .sum_series("baseload", config.baseload_terms, interval="15m")
            .timeseries(
                "heat_pump_state",
                config.heat_pump.state,
                interval="15m",
                aggregation="first",
                fill="previous",
            )
            # Distinguishes the compressor from the resistive booster within a
            # run: the operating state stays "SWW" while the booster finishes
            # the tank, but the compressor is off at 0 Hz. Only reported on
            # change - including the change to 0 Hz - so the previous reading
            # is the current one (see BoilerThermalIdentifier.dataset for the
            # two fills that were tried and rejected here).
            .timeseries(
                "heat_pump_compressor_frequency",
                config.heat_pump.compressor_frequency,
                interval="15m",
                aggregation="last",
                fill="previous",
            )
            .timeseries(
                "heat_pump_power",
                config.heat_pump.power,
                interval="15m",
                aggregation="time_mean",
            )
            # What the floor sends back and how fast, which a cooling run's
            # supply setpoint follows (see Optimization.zone_supply_c). The
            # return a state, so its last reading; flow rate-like, stopping
            # when the pump does.
            .timeseries(
                "heat_pump_return_temperature",
                config.heat_pump.return_temperature,
                interval="15m",
                aggregation="last",
                fill="previous",
            )
            # Only drawn (see _map): the quarter's mean, as the plan's supply
            # is one per quarter.
            .timeseries(
                "heat_pump_supply_temperature",
                config.heat_pump.supply_temperature,
                interval="15m",
                aggregation="time_mean",
            )
            .timeseries(
                "heat_pump_flow",
                config.heat_pump.flow,
                interval="15m",
                aggregation="time_mean",
            )
            .timeseries(
                "thermostat_setpoint",
                config.building.thermostat.setpoint,
                aggregation="last",
                interval="15m",
                fill="previous",
            )
            .timeseries(
                "boiler_top_temperature",
                config.heat_pump.boiler.top_temperature,
                aggregation="last",
                interval="15m",
                fill="previous",
                # A temperature is a state, not a flow: planning must start from
                # the most recent reading, and the quarter's average lags it
                # while the tank is heating. This tank climbs about 0.6 K a
                # minute on a run - it read 47.50 at 10:54:27 while the state
                # said 46.75, exactly the mean of 10:50-10:55, so a plan made
                # minutes after a run ended started from a tank 1.5-2 K colder
                # than it really was and added a second run for the shortfall.
                #
                # Which is why nothing here averages, at either level. Given
                # that, the bucket width no longer matters: last-of-lasts is
                # the same reading whatever it is grouped by first (checked
                # against minute buckets on irregular readings, every minute of
                # a twelve hour window, identical throughout), so this asks for
                # the quarter hours it actually needs rather than fifteen times
                # the rows.
            )
            .timeseries(
                "boiler_bottom_temperature",
                config.heat_pump.boiler.bottom_temperature,
                aggregation="last",
                interval="15m",
                fill="previous",
                # See boiler_top_temperature.
            )
            .timeseries(
                "boiler_ambient_temperature",
                config.heat_pump.boiler.ambient_temperature,
                aggregation="last",
                interval="15m",
                fill="previous",
                # See boiler_top_temperature - a state, so the last reading.
            )
        )

        # Both states, so the last reading: a mode only reports when it is
        # changed, and a dew point changes slowly.
        if config.heat_pump.mode is not None:
            builder = builder.timeseries(
                "heat_pump_mode",
                config.heat_pump.mode,
                aggregation="last",
                interval="15m",
                fill="previous",
            )

        for i, sensor in enumerate(config.building.dew_points):
            builder = builder.timeseries(
                f"dew_point_{i}",
                sensor,
                aggregation="last",
                interval="15m",
                fill="previous",
            )

        return builder.build()
