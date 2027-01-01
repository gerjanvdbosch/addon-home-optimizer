import dataclasses
import hashlib
import logging
import math
from collections.abc import Callable, Sequence
from datetime import datetime, time, timedelta, timezone
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from app.state import StateManager
from domain import ecodan
from domain.config import BoilerConfig, Config, HeatPumpStates, Price, Tariff
from domain.jobs import OptimizeConfig
from domain.models import BoilerThermalModel, FloorCircuitModel, HeatPumpCOPModel
from domain.mpc import MPCConfig, MPCInput, MPCResult
from domain.physics import (
    ground_temperature_c,
    indoor_dew_point_c,
    mains_water_temperature_c,
    water_j_per_k,
    water_w_per_k,
    zone_observations,
)
from domain.sensors import SensorReference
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
from features.baseload import BaseloadForecaster
from features.boiler import BoilerThermalIdentifier, saved_flow_gain
from features.building import BuildingThermalIdentifier
from features.cop import HeatPumpCOPIdentifier
from features.dataset import DatasetBuilder, DatasetLoader
from features.dew_point import DewPointIdentifier
from features.floor import FloorCircuitIdentifier
from features.optimizer import (
    SOLAR_SCENARIO_WEIGHTS,
    ZONE_BOUND_MARGIN_K,
    MPCOptimizer,
    surplus_scenarios,
)
from features.price import (
    PRICE_PERIOD,
    SOLCAST_PERIOD,
    WIND_PERIOD,
    PriceIdentifier,
    on_quarters,
    predict_price,
    published_prices,
)
from features.saving import (
    RUNS,
    DayRuns,
    day_saving,
    run_readings,
    runs_per_mode,
)
from features.tap import TapForecaster
from infrastructure.home_assistant import HomeAssistant
from infrastructure.repositories import ConfigRepository

logger = logging.getLogger(__name__)


class Optimization:
    # What a Home Assistant automation acts on: whether the quarter hour running
    # now is planned to heat the hot water, and when the next planned run starts
    # and with which SWW setpoint.
    DHW_STATUS_ENTITY = "binary_sensor.home_optimizer_dhw_status"
    DHW_START_ENTITY = "sensor.home_optimizer_dhw_start"
    DHW_SETPOINT_ENTITY = "sensor.home_optimizer_dhw_setpoint"
    DHW_SOC_ENTITY = "sensor.home_optimizer_dhw_soc"
    # The floor's, published the same way while the plan drives it (see
    # publish_zone).
    ZONE_STATUS_ENTITY = "binary_sensor.home_optimizer_zone_status"
    ZONE_START_ENTITY = "sensor.home_optimizer_zone_start"
    ZONE_SUPPLY_ENTITY = "sensor.home_optimizer_zone_supply"
    # The auto-adaptive setpoint bias for the run (see domain.ecodan), only with
    # HeatPumpConfig.auto_adaptive on.
    ZONE_BIAS_ENTITY = "sensor.home_optimizer_zone_bias"
    ZONE_SETPOINT_ENTITY = "sensor.home_optimizer_zone_setpoint"
    # The rest's thermostats' setpoint, only with BuildingConfig.rest_temperature
    # set (see publish_zone).
    ZONE_REST_SETPOINT_ENTITY = "sensor.home_optimizer_zone_rest_setpoint"
    # Today's and tomorrow's cost, heat pump, baseload and grid, measured up to now
    # and planned on (see publish_day): kind, then today or tomorrow.
    DAY_ENTITY = "sensor.home_optimizer_{}_{}"
    # Today's and tomorrow's defrosts, measured up to now and expected on, with
    # the hours the coil is expected to frost and the heat the defrosts take
    # back (see publish_defrosts).
    DEFROSTS_ENTITY = "sensor.home_optimizer_defrosts_{}"
    # What the month's runs saved by their timing (see publish_month).
    MONTH_ENTITY = "sensor.home_optimizer_saved_month"
    # Whether the plan in force was solved now, and when it was (see
    # publish_status).
    STATUS_ENTITY = "sensor.home_optimizer_status"
    # How far back the bottom sensor's coldest reading bounds the mains (see
    # mains_c): a household empties its tank every few days, and the street's
    # water follows the ground over weeks - the seasonal course falls ~0.4 K a
    # week in November - so a week-old reading still holds it within the
    # sensor's 0.5 K step.
    MAINS_READING_DAYS = 7

    def __init__(
        self,
        loader: DatasetLoader,
        state_manager: StateManager,
        config_repository: ConfigRepository,
        models_path: Path,
        home_assistant: HomeAssistant,
    ) -> None:
        self.loader = loader
        self.state_manager = state_manager
        self.config_repository = config_repository
        self.models_path = models_path
        self.home_assistant = home_assistant

    def run(self, optimize_config: OptimizeConfig) -> None:
        state = self.state_manager.load()
        config = self.config_repository.load()

        mpc_config = MPCConfig(
            weight_comfort_eur_per_k2h=config.building.comfort_weight
        )

        # From the quarter hour running now to the end of tomorrow, the
        # clock's choice rather than however far the last solar prediction
        # happened to reach: the weather forecasts end there, so planning
        # beyond it would plan on guesses, and solved over 48 instead of 26
        # hours the same first run took twice as long (real data, 2 Oct). At
        # most optimize_config.steps. A forecast that falls short is extended
        # (see StateManager.extend_forecast), except the sun.
        step = timedelta(hours=mpc_config.step_hours)
        now = datetime.now(timezone.utc)
        first = pd.Timestamp(now).floor(step).to_pydatetime()
        steps = min(
            optimize_config.steps, (local_day_start(now, days=2) - first) // step
        )
        forecast_times = [first + i * step for i in range(steps)]

        # The baseload ahead (see BaseloadForecaster), into the predictions the
        # plan, the zone and the charts read.
        for name, series in self._baseload(state, config, now, forecast_times).items():
            self.state_manager.update_prediction(str(name), series)

        state = self.state_manager.load()

        def extended(
            points: list[SeriesPoint], fallback: float | None = None
        ) -> tuple[float, ...]:
            return tuple(
                self.state_manager.extend_forecast(
                    {p.time: p.value for p in points}, forecast_times, fallback
                )
            )

        # No sun where Solcast has none: the weather another day had is no
        # forecast, and a plan counting on sun that does not come heats on
        # the grid at the last moment.
        def solar(points: list[SeriesPoint]) -> tuple[float, ...]:
            return tuple(self.state_manager.align_predictions(points, forecast_times))

        def hours_since(time: datetime | None) -> float | None:
            return None if time is None else (now - time).total_seconds() / 3600.0

        predictions = state.predictions
        solar_forecast = list(solar(predictions.solar))
        # Within the horizon Solcast normally has every step, so a gap means
        # it has stopped updating - worth fixing at the source.
        forecast_solar = {p.time for p in predictions.solar}
        missing = [t for t in forecast_times if t not in forecast_solar]

        if missing:
            logger.warning(
                "Solar forecast misses %d of %d steps (first %s): planned "
                "without sun there; is Solcast still updating?",
                len(missing),
                len(forecast_times),
                to_local_time(missing[0]).strftime("%a %H:%M"),
            )

        if not predictions.solar_p10 or not predictions.solar_p90:
            solar_p10, solar_p90 = (), ()
        else:
            solar_p10 = solar(predictions.solar_p10)
            solar_p90 = solar(predictions.solar_p90)

        if not predictions.baseload_p10 or not predictions.baseload_p90:
            baseload_p10, baseload_p90 = (), ()
        else:
            baseload_p10, baseload_p90 = (
                tuple(
                    self.state_manager.baseload_forecast(
                        state, forecast_times, now, points
                    )
                )
                for points in (predictions.baseload_p10, predictions.baseload_p90)
            )

        # The stored state.schedule.heat_pump.boiler.target_temperature is
        # resolved against *today's* timestamps (see StateManager.update()) - not
        # the future forecast horizon the MPC actually needs. Resolve the raw
        # config schedule against the forecast's own timestamps instead.
        target_temps = tuple(
            point.value
            for point in self.state_manager.resolve_schedule(
                config.heat_pump.boiler.target_temperature, forecast_times
            )
        )

        dynamics_forecaster = BoilerThermalIdentifier()
        dynamics_forecaster.load(path=self.models_path)
        thermal_model = dynamics_forecaster.get_model()

        # None if cop_dhw hasn't been calibrated yet (load() warns and leaves
        # it unset rather than raising) - MPCOptimizer falls back to the flat
        # boiler_electrical_power_w assumption in that case.
        cop_identifier = HeatPumpCOPIdentifier(key="dhw")
        cop_identifier.load(path=self.models_path)
        cop_model = cop_identifier.model

        dhw_state = config.heat_pump.states.dhw

        import_price = self._price(
            "import", config.prices.import_, state, forecast_times
        )
        export_price = self._price(
            "export", config.prices.export, state, forecast_times
        )
        heat_pump_changes = self._heat_pump_changes(config, now)
        boiler_on_current, run_start, idle_elapsed_hours = self.dhw_timing(
            *heat_pump_changes,
            dhw_state,
            now,
            state.measurements.heat_pump.defrost,
        )
        compressor_elapsed_hours = (
            (now - run_start).total_seconds() / 3600.0 if run_start else 0.0
        )
        # Handed over from the zone: the compressor running when the state
        # changed into DHW.
        frequency_before = [
            p for p in heat_pump_changes[1] if run_start and p.time < run_start
        ]
        compressor_handed_over = bool(frequency_before) and (
            frequency_before[-1].value > 0.0
        )
        # The last defrost in the run under way: the compressor rises again
        # from its end (see MPCInput.defrost_ended_hours).
        defrosts = [
            p
            for p in state.measurements.heat_pump.defrost
            if run_start is not None and p.time >= run_start
        ]
        defrost_ended_hours = (
            (0.0 if defrosts[-1].value else (now - defrosts[-1].time).total_seconds())
            / 3600.0
            if any(p.value for p in defrosts)
            else None
        )
        # The plan starts now, partway into the quarter its first step belongs
        # to (see MPCInput.first_step_hours).
        first_step_hours = (
            forecast_times[0] + timedelta(hours=mpc_config.step_hours) - now
        ).total_seconds() / 3600.0

        if not 0.0 < first_step_hours < mpc_config.step_hours:
            first_step_hours = None
        run_start_temp_top = run_start_temp_bottom = None
        run_start_stratification_k = run_start_ambient_c = None
        stratification = {
            p.time: p.value for p in state.measurements.heat_pump.boiler.stratification
        }

        run_minutes = (
            self._run_minutes(config, run_start, now) if run_start is not None else None
        )

        if run_start is not None:
            # The tank as the run found it: the last sensor reading of a
            # measurement interval (one planning step) that ended before it
            # began - none if the run began before the day's readings do.
            reading_interval = timedelta(hours=mpc_config.step_hours)
            boiler = state.measurements.heat_pump.boiler
            before_top = [
                p
                for p in boiler.top_temperature
                if p.time + reading_interval <= run_start
            ]
            before_bottom = [
                p
                for p in boiler.bottom_temperature
                if p.time + reading_interval <= run_start
            ]
            ambient = {p.time: p.value for p in boiler.ambient_temperature}

            if before_top and before_bottom:
                run_start_temp_top = before_top[-1].value
                run_start_temp_bottom = before_bottom[-1].value
                run_start_stratification_k = stratification.get(before_top[-1].time)
                run_start_ambient_c = ambient.get(before_top[-1].time)

            # Better the minute before the run began: a tap after that
            # quarter's last reading took its heat from the tank before the
            # run (real data, 31 Oct 2026: 35.5/25.0 degC at 12:29, a tap at
            # 12:33 to 33.0/22.5, the run at 12:43 - the plan 1.25 K warm).
            # The stratification is held through it, as at rest (see
            # physics.tank_stratification_k).
            before = (
                run_minutes[run_minutes["time"] + pd.Timedelta("1min") <= run_start]
                if run_minutes is not None
                else pd.DataFrame()
            )

            if not before.empty:
                run_start_temp_top = float(before["T_top"].iloc[-1])
                run_start_temp_bottom = float(before["T_bottom"].iloc[-1])
                run_start_ambient_c = float(before["T_ambient"].iloc[-1])
                run_start_stratification_k = max(
                    run_start_stratification_k or 0.0,
                    run_start_temp_top - run_start_temp_bottom,
                )

        # The quarters the run under way has ended so far, drawn by the heat
        # balance the plan starts from (see MPCOptimizer.run_temperature): its
        # sensors lag that heat (see StateManager._tank_temperature).
        step = timedelta(hours=mpc_config.step_hours)
        run_quarters = []

        if run_start is not None:
            time = forecast_times[0]

            while time > run_start:
                run_quarters.insert(0, time)
                time -= step

        # The heat the run under way has put in by those quarters and by now,
        # as the plan starts from it.
        run_heat_j = (
            self._run_heat_j(run_minutes, run_start, [*run_quarters, now])
            if run_minutes is not None and run_start is not None
            else None
        )

        mains_c = self.mains_c(config.heat_pump.boiler, now)
        day_start = local_day_start(now).astimezone(timezone.utc)
        day_end = local_day_start(now, days=1).astimezone(timezone.utc)
        targets_today = self.state_manager.resolve_schedule(
            config.heat_pump.boiler.target_temperature,
            [day_start + i * step for i in range((day_end - day_start) // step)],
        )

        # The tap draws: the past weeks' own profile, held to what today has
        # drawn up to this plan, and what the target's draws have not drawn
        # yet still to come (see TapForecaster). Kept in the state to be
        # looked at; no draws assumed beyond it, the assumption made before
        # it existed.
        tap = TapForecaster(self.models_path)
        draws = tap.prepare(
            # From a reading before midnight: the boiler's prepare() drops the
            # first, which has no interval of its own.
            self.loader.load(
                tap.dataset(config),
                local_day_start(now).astimezone(timezone.utc)
                - 2 * pd.Timedelta(BoilerThermalIdentifier.SAMPLE_INTERVAL),
                now,
            )
        )
        tap_w = tap.predict(
            draws,
            steps=len(forecast_times),
            habit=self._tap_habit(state, config, tap, now),
            target_since=self.target_since(targets_today, mains_c, now),
        )
        self.state_manager.update_prediction("tap", tap_w)
        tap_forecast = tuple(
            self.state_manager.extend_forecast(tap_w, forecast_times, 0.0)
        )
        run_end = now - timedelta(hours=idle_elapsed_hours)
        hot_water_c = (
            self.hot_water_c(
                state.measurements.heat_pump.boiler.top_temperature,
                run_end,
                mpc_config,
            )
            if not boiler_on_current
            else None
        )
        # Without a DHW run in the changes loaded, run_end is only their first.
        target_temps = self.served_targets(
            target_temps,
            forecast_times,
            targets_today,
            run_end
            if any(p.value == dhw_state for p in heat_pump_changes[0])
            else None,
            hot_water_c,
            mains_c,
            lambda since: (
                tap.drawn_j(draws, since) / water_j_per_k(thermal_model.volume_l)
            ),
            now,
        )

        # Empty without any Open-Meteo forecast (fresh install, fetch not yet
        # run), not 0 deg C: MPCOptimizer then falls back to the flat
        # boiler_electrical_power_w assumption.
        outdoor_temperature_forecast = (
            extended(state.forecast.open_meteo.temperature)
            if state.forecast.open_meteo.temperature
            else ()
        )

        boiler_schedule = state.schedule.heat_pump.boiler
        tank_given = self.open_start(
            boiler_schedule.given,
            SeriesPoint(time=first, value=1) in boiler_schedule.on,
            *heat_pump_changes,
            dhw_state,
        )
        zone_given = None

        data = MPCInput(
            solar_forecast_w=solar_forecast,
            hot_water_c=hot_water_c,
            mains_water_temperature=mains_c,
            ambient_temperature=state.measurements.heat_pump.boiler.ambient_temperature[
                -1
            ].value,
            current_temp_top=state.measurements.heat_pump.boiler.top_temperature[
                -1
            ].value,
            current_temp_bottom=state.measurements.heat_pump.boiler.bottom_temperature[
                -1
            ].value,
            boiler_on_current=boiler_on_current,
            current_stratification_k=stratification.get(
                state.measurements.heat_pump.boiler.top_temperature[-1].time
            ),
            run_start_stratification_k=run_start_stratification_k,
            target_temperature_top=target_temps,
            tap_forecast_w=tap_forecast,
            outdoor_temperature_forecast=outdoor_temperature_forecast,
            solar_p10_w=solar_p10,
            solar_p90_w=solar_p90,
            compressor_elapsed_hours=compressor_elapsed_hours,
            defrost_ended_hours=defrost_ended_hours,
            compressor_handed_over=compressor_handed_over,
            run_start_temp_top=run_start_temp_top,
            run_start_ambient_c=run_start_ambient_c,
            run_heat_j=run_heat_j[-1] if run_heat_j else None,
            run_start_temp_bottom=run_start_temp_bottom,
            first_step_hours=first_step_hours,
            idle_elapsed_hours=idle_elapsed_hours,
            baseload_forecast_w=tuple(
                self.state_manager.baseload_forecast(state, forecast_times, now)
            ),
            baseload_p10_w=baseload_p10,
            baseload_p90_w=baseload_p90,
            previous_tank_on=tuple(
                int(on)
                for on in self.state_manager.align_predictions(
                    state.schedule.heat_pump.boiler.on, forecast_times
                )
            ),
            previous_space_on=tuple(
                int(on)
                for on in self.state_manager.align_predictions(
                    state.schedule.building.on, forecast_times
                )
            ),
            tank_given_hours=hours_since(tank_given),
            import_price_eur_per_kwh=import_price,
            export_price_eur_per_kwh=self._at_most_import(export_price, import_price),
        )
        data = self._with_legionella(
            data, forecast_times, config.heat_pump.boiler, thermal_model, mpc_config
        )

        # One plan for the one heat pump: the tank and, where it can be
        # planned, the zone, sharing the compressor (see publish_dhw and
        # publish_zone).
        dhw_only = MPCOptimizer(
            thermal_model=thermal_model, config=mpc_config, cop_model=cop_model
        )
        prices_forecast_from = self._save_prices(
            config,
            state,
            forecast_times,
            *dhw_only.prices(
                dataclasses.replace(data, export_price_eur_per_kwh=export_price)
            ),
        )
        optimizer, planned = dhw_only, data
        serving = False
        estimate, zone = self._zone(
            state,
            config,
            forecast_times,
            mpc_config,
            optimize_config.cooling,
            now,
        )

        if zone is not None:
            inputs, models = zone
            optimizer = MPCOptimizer(
                thermal_model=thermal_model,
                config=mpc_config,
                cop_model=cop_model,
                **models,
            )
            states = config.heat_pump.states
            mode = states.cooling if inputs["zone_cooling"] else states.heating
            defrost = state.measurements.heat_pump.defrost
            serving = running = self.zone_running(*heat_pump_changes, mode, defrost)
            # A run the plan stopped is over, though the compressor runs on
            # until the thermostats the blueprint lowers have stopped it: going
            # on is a start again. Seen as under way, the next solve took it up
            # again for free: near ties between stopping now and a quarter later
            # turned the status off and on 6 times on 13 Nov 2026 (0-6 a day
            # in Nov), and the run went on an hour past the plan's first stop.
            if running and state.schedule.building.stopped is not None:
                running = False
            zone_given = self.open_start(
                state.schedule.building.given,
                SeriesPoint(time=first, value=1) in state.schedule.building.on,
                *heat_pump_changes,
                mode,
            )
            planned = dataclasses.replace(
                data,
                **inputs,
                space_on_current=running,
                space_elapsed_hours=(
                    self.zone_run_hours(
                        *heat_pump_changes, mode, states.dhw, now, defrost
                    )
                    if running
                    else 0.0
                ),
                space_handover_hours=(
                    self.zone_handover_hours(
                        *heat_pump_changes, mode, states.dhw, now, defrost
                    )
                    if running
                    else None
                ),
                space_given_hours=(
                    hours_since(zone_given) if not boiler_on_current else None
                ),
            )

        # Stopped at its time limit, a plan with the zone is the best found by
        # then, and kept: proving a 48-hour plan with the zone takes minutes,
        # finding it seconds (real data: within 0.008 EUR of the optimum at
        # 60 s, proven only at 144 s), and the next quarter's solve starts from
        # it. Such plans were once dropped for hot water alone, after one was
        # held by every warm start after (8 Oct 2026: 0.751 EUR against
        # 0.672) - likely HiGHS reusing the warm start's instance, which
        # proved plans optimal that were not (see MPCOptimizer.solve), rather
        # than the time limit.
        # A plan that cannot be solved - infeasible, or none found within the
        # time limit - leaves the previous one in force from this quarter hour
        # on, so its starts and stops still come; without one (or past its
        # end) the hot water alone, as the zone must not take that plan down
        # with it. Published as the status either way (see publish_status).
        status, plan_time, reason = "OK", now, None
        basis = self.plan_basis(
            state, config, forecast_times, planned.zone_cooling, prices_forecast_from
        )

        try:
            result = optimizer.solve(
                planned,
                program=self.program_due(
                    state.plan,
                    basis,
                    forecast_times,
                    boiler_on_current,
                    planned.space_on_current,
                ),
            )

            # A steered run heats at its least, more only into the sun - also
            # where that leaves the comfort band (started late, by hand or a
            # forecast too warm): the plan starts earlier or runs longer, not
            # harder (user, 24 Nov 2026). Heating harder for the band, the
            # controller's next step up in the cold was its cold-widened least
            # rise, 1.6 kW more at 2 degC, for a shortfall of 0.01 K.
            if zone is not None and result.zone_below_band_k > ZONE_BOUND_MARGIN_K:
                logger.info(
                    "Zone %.2f K below its band at the least heat",
                    result.zone_below_band_k,
                )
        except Exception as error:
            reason = self.failure_reason(error)
            previous = self.previous_plan(state.plan, forecast_times)

            if previous is not None:
                logger.warning(
                    "Plan failed (%s): the plan of %s followed",
                    reason,
                    previous[0].isoformat(),
                    exc_info=not isinstance(error, RuntimeError),
                )
                status, (plan_time, result) = "previous_plan", previous
            elif zone is not None:
                logger.warning("Plan with the zone failed, hot water alone: %s", error)
                status = "dhw_only"
                zone, optimizer, planned = None, dhw_only, data

                try:
                    result = optimizer.solve(planned)
                except Exception:
                    self.publish_status(
                        "no_plan",
                        None,
                        reason,
                        config.heat_pump.states,
                        self.state_manager.cooling(state, config),
                    )
                    raise
            else:
                self.publish_status(
                    "no_plan",
                    None,
                    reason,
                    config.heat_pump.states,
                    self.state_manager.cooling(state, config),
                )
                raise

        # Only a whole plan: one of the hot water alone would, followed, leave
        # the zone without its runs where an older whole one still has them.
        if status == "OK":
            self.state_manager.update_plan(
                Plan(made=now, times=forecast_times, result=result, basis=basis)
            )

        # A stop of the run under way holds until the compressor no longer
        # serves the zone or a plan takes the run up again (see
        # BuildingSchedule.stopped) - none without the zone planned, so a
        # stop left from before never ends a run started meanwhile.
        stopped = self.zone_stopped(
            state.schedule.building.stopped,
            serving and zone is not None,
            # A run planned again from the next quarter hour is a pause, not a
            # stop: held as one, each
            # solve after put the start off by another quarter hour (replay of
            # 13 Nov 2026: 12:10-14:10). Nor is one handed over to the tank:
            # the compressor goes on, and held as stopped the tank's block
            # would be priced as a start.
            any(result.space_schedule[:2]) or any(result.schedule[:2]),
            now,
        )

        if stopped != state.schedule.building.stopped:
            self.state_manager.update_zone_stopped(stopped)

        self.state_manager.update_given(
            self.start_given(tank_given, result.schedule, boiler_on_current, now),
            self.start_given(zone_given, result.space_schedule, serving, now),
        )

        logger.info(
            "Optimization completed: schedule=%s objective=%.3f",
            result.schedule,
            result.objective_value,
        )

        run_tank = [
            (
                time,
                optimizer.run_temperature(
                    planned, (time - run_start).total_seconds() / 3600.0, heat_j
                ),
            )
            for time, heat_j in zip(
                # The heat by now, last, is the plan's start.
                run_quarters,
                run_heat_j or [None] * len(run_quarters),
                strict=False,
            )
        ]
        top_c, bottom_c = optimizer.sensor_temperatures(planned, result)
        self.state_manager.update_schedule(
            schedule=result.schedule,
            temperatures=result.temperatures,
            top_temperatures=top_c,
            bottom_temperatures=bottom_c,
            power_w=result.electrical_power_w,
            times=forecast_times,
            heat_w=result.heat_w,
            dhw_running=boiler_on_current,
            run_temperatures=[
                SeriesPoint(time=t, value=c) for t, c in run_tank if c is not None
            ],
        )

        self.publish_dhw(
            result,
            forecast_times,
            thermal_model,
            self.tank_level(
                # The tank the plan starts from: mixed, or by its heat balance
                # through a run under way (see MPCOptimizer._initial_temperature).
                result.temperatures[0],
                mains_c,
                self._dhw_setpoint_c(config, now),
                thermal_model.volume_l,
                tap.drawn_j(draws),
            ),
        )

        # Saved with the plan, not before the solve: a cold solve takes a
        # minute, and in it the dashboard drew this estimate's mass, the zone
        # left alone, beside the previous plan's floor runs.
        if estimate is not None:
            # The thermostat's room, which comfort is set in, and the slab
            # under it.
            self.state_manager.update_zone(
                temperature=estimate["measured"].dropna(),
                thermal_mass=estimate["slab_living"],
            )

        # Empty without a zone plan, so the dashboard shows none rather than
        # an old one.
        self.state_manager.update_building_schedule(
            heat_w=result.space_heat_w,
            temperatures=result.zone_temperatures,
            times=forecast_times,
            supply_c=result.space_supply_c,
            power_w=result.space_electrical_w,
            on=result.space_schedule,
            thermal_mass=result.zone_mass_temperatures,
        )
        self.publish_zone(
            result,
            forecast_times,
            state,
            config,
            planned if zone is not None else None,
            heat_pump_changes[0],
            now,
            optimizer.floor_circuit_model,
            optimizer.space_cop_model,
        )
        self.publish_status(
            status,
            plan_time,
            reason,
            config.heat_pump.states,
            self.state_manager.cooling(state, config),
        )
        # Last, so it reads after what was published: the day's and month's
        # sensors, then the tables (see log_day_costs).
        self.publish_defrosts(state, planned, result, optimizer, forecast_times, now)
        self.log_day_costs(
            config, state, planned, result, optimizer, forecast_times, now
        )

    # A plan's per-step fields that past its end hold nothing - off, no heat,
    # no power; the rest (temperatures, the supply, the flow) hold their last.
    NOTHING_PLANNED_FIELDS = frozenset(
        {
            "schedule",
            "space_schedule",
            "heat_w",
            "space_heat_w",
            "space_least_heat_w",
            "electrical_power_w",
            "space_electrical_w",
            "electricity_step_kwh",
        }
    )

    @staticmethod
    def plan_basis(
        state: State,
        config: Config,
        times: list[datetime],
        cooling: bool,
        prices_forecast_from: datetime | None = None,
    ) -> str:
        """What a plan's runs are chosen on, in short: the forecasts as
        published, the configuration - prices and wanted temperatures - the
        mode, up to when dynamic prices are published (see _save_prices), and
        where the horizon ends. Not the readings nor what is predicted from
        them, which drift every solve by less than a plan's runs answer to."""

        basis = (
            state.forecast.model_dump_json(),
            config.model_dump_json(),
            times[-1].isoformat(),
            str(cooling),
            str(prices_forecast_from),
        )

        return hashlib.sha256("".join(basis).encode()).hexdigest()

    @classmethod
    def program_due(
        cls,
        plan: Plan | None,
        basis: str,
        times: list[datetime],
        tank_running: bool,
        zone_running: bool,
    ) -> bool:
        """Whether the program is to plan anew, or the plan in force only to be
        carried on (see MPCOptimizer.solve): anew on another basis (see
        plan_basis) - the forecast is published once an hour, and every flip
        of a plan over a night followed one (17 Dec 2026) - and where the heat
        pump serves the tank or the zone though the plan does not, this
        quarter hour nor the next, as a run started by hand."""

        previous = cls.previous_plan(plan, times)

        if previous is None or plan.basis != basis:
            return True

        result = previous[1]

        return (tank_running and not any(result.schedule[:2])) or (
            zone_running and not any(result.space_schedule[:2])
        )

    @classmethod
    def previous_plan(
        cls, plan: Plan | None, times: list[datetime]
    ) -> tuple[datetime, MPCResult] | None:
        """When the last plan solved was made, and it over `times` (see
        shifted_result); None without one, or one that ended before them."""

        if plan is None or times[0] not in plan.times:
            return None

        return plan.made, cls.shifted_result(
            plan.result, plan.times.index(times[0]), len(times)
        )

    @classmethod
    def shifted_result(cls, result: MPCResult, start: int, steps: int) -> MPCResult:
        """The plan from its step `start` on, over `steps` steps: past its
        own end nothing planned (NOTHING_PLANNED_FIELDS), the rest held at
        its last."""

        planned_steps = len(result.schedule)
        changes = {}

        for field in dataclasses.fields(result):
            values = getattr(result, field.name)

            if not isinstance(values, tuple) or not values:
                continue

            # Per step, or per step and the end (a state after the last step).
            extra = len(values) - planned_steps

            if extra not in (0, 1):
                continue

            kept = values[start : start + steps + extra]
            fill = 0 if field.name in cls.NOTHING_PLANNED_FIELDS else values[-1]
            changes[field.name] = kept + (fill,) * (steps + extra - len(kept))

        return dataclasses.replace(result, **changes)

    @staticmethod
    def failure_reason(error: Exception) -> str:
        """Why a plan failed, in a few words: the solver's termination
        condition (e.g. 'infeasible'), or the error."""

        text = str(error)

        if "Termination condition:" in text:
            return text.rsplit(".", 1)[-1].strip()

        return f"{type(error).__name__}: {text}"[:80]

    def publish_status(
        self,
        status: str,
        plan_time: datetime | None,
        reason: str | None,
        heat_pump_states: HeatPumpStates,
        cooling: bool,
    ) -> None:
        """Whether the plan in force was solved now ('OK'), is a previous one
        followed ('previous_plan'), the hot water's alone ('dhw_only'),
        or there is none ('no_plan'); when the plan in force was made and
        why the last solve failed. An automation warns on the plan's age: a
        job that never gets this far leaves it to grow too.

        With it the heat pump state's label per mode, so the blueprint
        follows the config rather than its own copy, and the mode the heat
        pump is set to ('heating' or 'cooling', see HeatPumpConfig.mode):
        cooling, its controller follows its setpoint and the blueprint sets
        no least bias below the room."""

        self.home_assistant.set_state(
            self.STATUS_ENTITY,
            status,
            {
                "friendly_name": "Home Optimizer status",
                "plan_time": plan_time.isoformat() if plan_time else None,
                "reason": reason,
                "heat_pump_states": heat_pump_states.model_dump(),
                "mode": "cooling" if cooling else "heating",
            },
        )

    def _run_minutes(
        self, config: Config, run_start: datetime, now: datetime
    ) -> pd.DataFrame:
        """The DHW run under way per minute, as the boiler model is identified
        on (see BoilerThermalIdentifier.prepare), from the minute before it
        began: the tank as the run found it and the heat it has put in."""

        boiler = BoilerThermalIdentifier()
        # Its flow gain (see BoilerThermalModel.flow_gain).
        boiler.load(self.models_path)
        # prepare() drops the first reading, which has no interval of its own.
        return boiler.prepare(
            self.loader.load(
                boiler.dataset(config),
                run_start - 3 * pd.Timedelta(boiler.SAMPLE_INTERVAL),
                now,
            )
        )

    @staticmethod
    def _run_heat_j(
        df: pd.DataFrame, run_start: datetime, times: list[datetime]
    ) -> list[float] | None:
        """The heat the DHW run under way had carried to the tank by each of
        `times` (J): its calorimetry (see _run_minutes), each minute's reading
        held until the next. None where it shows none - no flow reported yet,
        say - and the plan's own heat input stands in. Taken from the minutes,
        not the state's quarter hours: the heat is flow times temperature
        rise, and the product of two quarter-hour means is not the quarter's
        heat."""

        heat_w = pd.to_numeric(df["q_in_override_w"], errors="coerce")

        if heat_w.isna().all():
            return None

        # Each minute from its reading to the next (s since the run began).
        elapsed_s = (df["time"] - pd.Timestamp(run_start)).dt.total_seconds()
        start_s = elapsed_s.clip(lower=0.0)
        end_s = elapsed_s.shift(-1, fill_value=(times[-1] - run_start).total_seconds())

        return [
            float(
                (
                    heat_w.fillna(0.0)
                    * (
                        end_s.clip(upper=(t - run_start).total_seconds()) - start_s
                    ).clip(lower=0.0)
                ).sum()
            )
            for t in times
        ]

    def _heat_pump_changes(
        self, config: Config, now: datetime
    ) -> tuple[list[SeriesPoint], list[SeriesPoint]]:
        """The operating state's and compressor frequency's own changes since
        the previous local midnight, for dhw_timing - so a run or pause that
        spans midnight is seen.

        Their changes, not the state's quarter-hour readings: when a DHW run
        began sets how much heat it has put in so far (see
        MPCOptimizer._initial_temperature), and a quarter's reading placed that
        at the quarter's start. Replayed over 41 real runs, the tank a run had
        heated came out 2.3 K off on average from the quarter's start against
        1.6 K from the exact one, and a run begun late in its quarter 4.1 K too
        warm - up to 16 minutes of run misjudged. Both only report on change, so
        this is a few dozen points a day; the dashboard keeps its quarter hours.
        """

        frame = self.loader.load(
            DatasetBuilder()
            .timeseries(
                "state", config.heat_pump.state, aggregation=None, fill="previous"
            )
            .timeseries(
                "frequency",
                config.heat_pump.compressor_frequency,
                aggregation=None,
                fill="previous",
            )
            .build(),
            local_day_start(now, days=-1).astimezone(timezone.utc),
            now,
        )

        def changes(column: str) -> list[SeriesPoint]:
            if column not in frame:
                return []

            points = frame[["time", column]].dropna()

            return [
                SeriesPoint(time=time, value=value)
                for time, value in points.itertuples(index=False)
            ]

        return changes("state"), changes("frequency")

    def mains_c(self, boiler: BoilerConfig, now: datetime) -> float:
        """The mains water a draw lets into the tank (deg C): the seasonal
        course (see physics.mains_water_temperature_c), never warmer than the
        coldest the bottom sensor read over the last MAINS_READING_DAYS - water
        let in at the bottom cannot be warmer than the coldest water seen
        there. The course is the climate's; a cold spell cools the street's
        water below it: emptied tanks read 15.5/14.5 degC against 15.7/14.6 in
        October 2026, but 12.0-12.5 against 13.1-13.8 from 11 November on: the
        heat above the mains 0.23 kWh short, the SoC 3 %-points low as the tank
        emptied (26 Nov: 0 % at 22:00 with a shower still running warm)."""

        seasonal_c = mains_water_temperature_c(to_local_time(now).timetuple().tm_yday)
        lowest = self.loader.load(
            DatasetBuilder()
            .timeseries(
                "bottom", boiler.bottom_temperature, interval="1d", aggregation="min"
            )
            .build(),
            now - timedelta(days=self.MAINS_READING_DAYS),
            now,
        )["bottom"].min()

        return min(seasonal_c, float(lowest)) if pd.notna(lowest) else seasonal_c

    @staticmethod
    def hot_water_c(
        top: list[SeriesPoint], since: datetime, mpc_config: MPCConfig
    ) -> float | None:
        """The top sensor's highest since the last DHW run ended at `since`
        (deg C, see MPCInput.hot_water_c): in each quarter that ended after
        it, labelled at its start - the quarter under way too. None without
        one."""

        step = timedelta(hours=mpc_config.step_hours)
        readings = [p.value for p in top if p.time + step > since]

        return max(readings) if readings else None

    @staticmethod
    def target_since(
        today: Sequence[SeriesPoint], mains_c: float, now: datetime
    ) -> datetime | None:
        """When the last tank target window today that has begun by now
        began - quarters with a target above the mains (see served_targets) -
        the hot water made ready for the draws after it. `today`: the day's
        targets per quarter hour from its local midnight. None before one."""

        began = None

        for previous, point in zip([None, *today], today, strict=False):
            if point.time > now:
                break

            if point.value > mains_c and (
                previous is None or previous.value <= mains_c
            ):
                began = point.time

        return began

    @staticmethod
    def served_targets(
        targets: tuple[float, ...],
        times: Sequence[datetime],
        today: Sequence[SeriesPoint],
        run_end: datetime | None,
        hot_water_c: float | None,
        mains_c: float,
        drawn_k: Callable[[datetime], float],
        now: datetime,
    ) -> tuple[float, ...]:
        """The tank targets with today's lowered by what has been drawn
        (drawn_k(since), K of the whole tank) since today's last DHW run ended
        at run_end, where that run heated the tank to them (hot_water_c, see
        hot_water_c). `today`: the day's targets per quarter hour from its
        local midnight.

        A target window - quarters with a target above the mains (mains_c,
        deg C) - is only lowered by what was drawn since the previous window
        today ended: draws before that were the previous target's water
        (morning showers after a 07:00 target, then a run left for the 18:00
        one). A target at or below the mains is none: draws cannot take the
        tank below the mains (see MPCOptimizer).

        A target is the hot water made ready for the day's draws: drawn before
        its time, it was used early, not lost, and heating it again only
        heats for draws the day has already had (real plan, 31 Oct 2026: a
        run to 48 degC at noon, a shower at 16:45 local, then a run planned at
        17:15 to have 45 degC again at 18:00). What the rest of the day still
        draws stays covered: the tap forecast holds it to a heavy day less
        what has been drawn (see TapForecaster.BUDGET_DAYS), 5.6 kWh, under
        the 7.3 kWh a 200 l tank at 45 degC holds above the mains. Tomorrow's
        targets are left as they are: their water is not made yet."""

        if run_end is None or hot_water_c is None or run_end < local_day_start(now):
            return targets

        since: dict[datetime, datetime] = {}
        window_since = ended = None

        for i, point in enumerate(today):
            previous = i > 0 and today[i - 1].value > mains_c

            if point.value > mains_c and not previous:
                window_since = ended
            elif point.value <= mains_c and previous:
                ended = point.time

            since[point.time] = max(run_end, window_since or run_end)

        drawn = {start: drawn_k(start) for start in set(since.values())}

        return tuple(
            target - drawn[since[time]]
            if time in since and mains_c < target <= hot_water_c
            else target
            for time, target in zip(times, targets, strict=True)
        )

    @staticmethod
    def value_at(points: Sequence[SeriesPoint], time: datetime, value):
        """The value a series of changes holds at `time`, each from its own
        time until the next; `value` before the first."""

        for point in points:
            if point.time > time:
                break
            value = point.value

        return value

    @staticmethod
    def dhw_timing(
        heat_pump_state: list[SeriesPoint],
        compressor_frequency: list[SeriesPoint],
        dhw_state: str,
        now: datetime,
        defrost: Sequence[SeriesPoint] = (),
    ) -> tuple[bool, datetime | None, float]:
        """(whether a DHW run is under way, when its compressor run began, None
        without one, hours since the last DHW run ended - 0 while one runs),
        from the operating state's and compressor frequency's changes: each
        value holds from its own time until the next.

        The compressor run, not the operating state alone: the state stays on
        DHW while the resistive booster finishes the tank, and the booster runs
        with the compressor off at 0 Hz (see BoilerThermalIdentifier.booster_
        active), so counting that time would credit the minimum runtime with
        time the compressor did not run. A run's first minutes at 0 Hz, the
        pump circulating before the compressor comes up, are the run's own
        start and count, as does a pause the compressor comes up from again,
        and a stop in a defrost (its changes in `defrost`).
        Without a frequency the state is all there is, and
        assuming the compressor ran keeps a real run protected. The pause is
        taken from the change that ended the last DHW run - from the first
        change loaded (the previous local midnight's, see _heat_pump_changes)
        if none shows, which errs short and keeps it.
        """

        if not heat_pump_state:
            return False, None, 0.0

        def frequency_at(time: datetime) -> float:
            return Optimization.value_at(compressor_frequency, time, 1.0)

        if heat_pump_state[-1].value == dhw_state:
            # The change into DHW that began the stretch under way.
            dhw_start = heat_pump_state[-1].time

            for point in reversed(heat_pump_state):
                if point.value != dhw_state:
                    break
                dhw_start = point.time

            changes = sorted(
                {dhw_start}
                | {p.time for p in compressor_frequency if dhw_start < p.time <= now}
            )
            running = [frequency_at(time) > 0.0 for time in changes]
            # At 0 Hz after the compressor has run, the booster has taken over.
            # A compressor that came up again had only paused, and its run goes
            # on from the change into DHW (real data, 17, 23 and 26 Oct 2026: 2
            # minutes at 0 Hz, the booster off, mid-run; taken from the restart
            # the plan started 3-4 K cold, from the sensors that lag the heat).
            booster = any(running) and not running[-1]

            if booster:
                # Nor a stop in a defrost: the compressor stops there and
                # comes up again after it (real data, 31 Oct 2026: 0 Hz from
                # 12:58 to 13:00 in a defrost, the plan started from sensors
                # stirred 5 K below the run's heat).
                stop = max(i for i in range(1, len(changes)) if running[i - 1])
                booster = not Optimization.value_at(defrost, changes[stop], False)

            return True, None if booster else dhw_start, 0.0

        idle_start = heat_pump_state[-1].time

        for point in reversed(heat_pump_state):
            if point.value == dhw_state:
                break
            idle_start = point.time

        return False, None, max(0.0, (now - idle_start).total_seconds() / 3600.0)

    @staticmethod
    def _gone_by(times: list[datetime]) -> list[datetime]:
        """The quarter hours from local midnight up to the first of `times`."""

        step = timedelta(hours=MPCConfig().step_hours)
        day_start = local_day_start(times[0]).astimezone(timezone.utc)

        return [day_start + i * step for i in range((times[0] - day_start) // step)]

    def _published(self, sensor: SensorReference, times: list[datetime]) -> np.ndarray:
        """The prices the sensor has published at `times` (EUR/kWh), NaN where
        none: whatever it publishes, the plan still runs."""

        try:
            published = self.loader.load(published_prices(sensor), times[0], times[-1])
        except Exception as error:
            logger.warning("No prices from %s: %s", sensor.entity_id, error)
            published = pd.DataFrame()

        if "price" not in published.columns:
            return np.full(len(times), np.nan)

        return on_quarters(
            pd.Series(
                published["price"].to_numpy(dtype=float),
                index=pd.DatetimeIndex(published["time"]),
            ),
            times,
            PRICE_PERIOD,
        )

    def _price(
        self,
        key: Literal["import", "export"],
        price: Price,
        state: State,
        times: list[datetime],
    ) -> tuple[float, ...]:
        """A price per step (EUR/kWh). A sensor's as published where they are
        (see config.Price), forecast beyond (see features.price). Without a
        calibrated forecast the mean of those published stands in, a flat
        price that moves nothing into the steps not known; empty without any,
        so the plan falls back to MPCConfig's flat ones."""

        if isinstance(price, Tariff):
            return tuple(
                weekend if to_local_time(t).weekday() >= 5 else weekday
                for t, weekday, weekend in zip(
                    times,
                    self._price(key, price.weekdays, state, times),
                    self._price(key, price.weekend, state, times),
                    strict=True,
                )
            )

        if not isinstance(price, SensorReference):
            return tuple(
                point.value
                for point in self.state_manager.resolve_schedule(price, times)
            )

        sensor = price

        if sensor.attribute is None:
            logger.warning(
                "Prices from %s need the attribute they are published in (e.g. "
                "data): planning on flat prices.",
                sensor.entity_id,
            )
            return ()

        # From midnight on: the forecast takes its level from the whole of
        # today's prices (see features.price.predict_price).
        day = [*self._gone_by(times), *times]

        def points(points: list[SeriesPoint]) -> pd.Series:
            return pd.Series(
                np.array([p.value for p in points], dtype=float),
                index=pd.DatetimeIndex([p.time for p in points]),
            )

        day_prices = self._published(sensor, day)
        prices = day_prices[-len(times) :]
        missing = np.isnan(prices)

        if not missing.any():
            return tuple(prices.tolist())

        identifier = PriceIdentifier(key)
        identifier.load(self.models_path)

        if identifier.model is not None:
            forecast = predict_price(
                identifier.model,
                day,
                on_quarters(points(state.forecast.solcast.p50), day, SOLCAST_PERIOD)
                / 1000.0,
                on_quarters(
                    points(state.forecast.open_meteo.wind_speed), day, WIND_PERIOD
                ),
                day_prices,
            )[-len(times) :]
        elif not missing.all():
            forecast = np.full(len(times), np.nanmean(prices))
        else:
            logger.warning(
                "No prices published by %s and none forecast: planning on flat prices.",
                sensor.entity_id,
            )
            return ()

        logger.info(
            "%s prices: %d of %d steps published, from %s %s",
            key.capitalize(),
            (~missing).sum(),
            len(times),
            to_local_time(times[int(np.argmax(missing))]).strftime("%a %H:%M"),
            "forecast" if identifier.model is not None else "at their mean",
        )

        return tuple(np.where(missing, forecast, prices).tolist())

    @staticmethod
    def _at_most_import(
        export_price: tuple[float, ...], import_price: tuple[float, ...]
    ) -> tuple[float, ...]:
        """The export price as the plan takes it: a supplier's bonus on solar
        can lift it over the import (Zonneplan's 10% between sunrise and
        sunset, under net metering until 2027 and in a price spike after),
        where the plan would import to earn (see
        MPCConfig.export_price_eur_per_kwh)."""

        import_price = import_price or (
            (MPCConfig.import_price_eur_per_kwh,) * len(export_price)
        )

        return tuple(
            min(export, bought)
            for export, bought in zip(export_price, import_price, strict=False)
        )

    def _save_prices(
        self,
        config: Config,
        state: State,
        times: list[datetime],
        import_price: tuple[float, ...],
        export_price: tuple[float, ...],
    ) -> datetime | None:
        """The plan's prices into the state, after those of today's quarters
        gone by. Read apart: together, a stand-in mean (see _price) would take
        the hours gone by into the plan. Returns the first quarter hour not
        published yet (see Prices.forecast_from)."""

        past = self._gone_by(times)
        prices = config.prices

        # None at midnight; without any published the plan's flat price.
        if past:
            import_price = (
                self._price("import", prices.import_, state, past)
                or (MPCConfig.import_price_eur_per_kwh,) * len(past)
            ) + import_price
            export_price = (
                self._price("export", prices.export, state, past)
                or (MPCConfig.export_price_eur_per_kwh,) * len(past)
            ) + export_price

        day = [*past, *times]
        forecast_from = None

        # Import and export are published together: both follow the market.
        if isinstance(prices.import_, SensorReference) and prices.import_.attribute:
            known = np.flatnonzero(~np.isnan(self._published(prices.import_, day)))
            ahead = day[known[-1] + 1 :] if len(known) else day
            forecast_from = ahead[0] if ahead else None

        self.state_manager.update_prices(day, import_price, export_price, forecast_from)

        return forecast_from

    # What a day's line adds up, per row (kWh, the cost EUR): the heat each
    # run's mode moves as <mode>_heat (see publish_day's COP).
    DAY_COLUMNS = (
        "import",
        "export",
        "solar",
        "dhw",
        "heating",
        "cooling",
        "standby",
        "house",
        "dhw_heat",
        "heating_heat",
        "cooling_heat",
        "cost",
    )
    # What draws the electricity (see costed).
    CONSUMERS = ("dhw", "heating", "cooling", "standby", "house")
    HEAT_PUMP = ("dhw", "heating", "cooling", "standby")

    @classmethod
    def costed(cls, frame: pd.DataFrame, import_price, export_price) -> pd.DataFrame:
        """`frame` (see DAY_COLUMNS) with what the grid costs, `cost` (EUR), and
        what makes it up, `<column>_cost`: the import at the import price, the
        export earning the export price. Each consumer pays its share of a
        step's draw as the step pays it: its import at the import price, its
        own sun at the export price - what that sun would have earned exported
        (as dhw_summary prices a run). The sun then earns its yield at the
        export price, and consumers and sun add up to the grid's cost."""

        import_price = np.asarray(import_price, dtype=float)
        export_price = np.asarray(export_price, dtype=float)
        bought = frame["import"].to_numpy(dtype=float)
        drawn = bought - frame["export"].to_numpy(dtype=float) + frame["solar"]
        drawn = np.asarray(drawn, dtype=float)
        # A step drawing nothing has no consumer to pay; its price is moot.
        price = np.divide(
            bought * import_price + (drawn - bought) * export_price,
            drawn,
            out=import_price.copy(),
            where=drawn > 0.0,
        )
        frame["import_cost"] = bought * import_price
        frame["export_cost"] = -frame["export"] * export_price
        frame["cost"] = frame["import_cost"] + frame["export_cost"]
        frame["solar_cost"] = -frame["solar"] * export_price

        for column in cls.CONSUMERS:
            frame[f"{column}_cost"] = frame[column] * price

        return frame

    def log_day_costs(
        self,
        config: Config,
        state: State,
        data: MPCInput,
        result: MPCResult,
        optimizer: MPCOptimizer,
        times: list[datetime],
        now: datetime,
    ) -> None:
        """Publishes today's and tomorrow's cost and energy (see publish_day) and
        the month's saving (see publish_month), then logs per local day the
        grid's import and export, the solar, the heat pump's electricity per
        mode, the rest of the house and their cost: today measured up to now and
        planned on from it, tomorrow planned."""

        measured = self.measured_energy(config, state, now)
        planned = self.planned_energy(result, data, times, optimizer)
        # The sensors first, the log after them, as the other sensors (see
        # publish_zone).
        today = to_local_time(now).date()

        for days, name in ((0, "today"), (1, "tomorrow")):
            date = today + timedelta(days=days)
            self.publish_day(
                name,
                *(
                    frame[[to_local_time(t).date() == date for t in frame["time"]]]
                    for frame in (measured, planned)
                ),
            )

        self.publish_month(config, state, optimizer, now)

        step = timedelta(hours=optimizer.config.step_hours)
        logger.info(
            "Planned runs (kWh):\n%s",
            "\n".join(self.planned_runs(result, data, planned, times, step)),
        )

        # The table's columns: header, and what each day's cell sums.
        columns = (
            ("eur", "cost", None),
            ("meas", "cost", "measured"),
            ("plan", "cost", "planned"),
            ("in", "import", None),
            ("out", "export", None),
            ("solar", "solar", None),
            ("hp", ("dhw", "heating", "cooling", "standby"), None),
            ("dhw", "dhw", None),
            ("heat", "heating", None),
            ("cool", "cooling", None),
            ("stby", "standby", None),
            ("house", "house", None),
        )
        lines = [f"{'day':<10}" + "".join(f"{h:>7}" for h, _, _ in columns)]

        for date in dict.fromkeys(to_local_time(t).date() for t in times):
            parts = {
                name: frame[[to_local_time(t).date() == date for t in frame["time"]]]
                for name, frame in (("measured", measured), ("planned", planned))
            }
            cells = []

            for _, column, part in columns:
                rows = parts[part] if part else pd.concat(parts.values())
                value = float(rows[list(np.atleast_1d(column))].to_numpy().sum())
                cells.append(f"{value:>7.2f}" if abs(value) >= 0.005 else f"{'-':>7}")

            lines.append(f"{date:%a %d %b}" + "".join(cells))

        logger.info("Day costs (EUR, kWh):\n%s", "\n".join(lines))

    def publish_day(
        self, name: str, measured: pd.DataFrame, planned: pd.DataFrame
    ) -> None:
        """A day's cost (EUR), the heat pump's electricity, the rest of the
        house's, its baseload, and the grid meter's balance (kWh), as four
        sensors, measured up to now and planned on, each with those two parts
        as attributes: the cost with what makes it up (see costed), the heat
        pump with its modes, the grid with its import, export and the solar
        behind it. Through the
        day their history shows how the plan's day turned out."""

        # The meter's net import, negative on a day that exports more; what it
        # costs stays with the cost, as import and export are priced apart.
        measured, planned = (
            frame.assign(grid=frame["import"] - frame["export"])
            for frame in (measured, planned)
        )
        day = pd.concat([measured, planned])

        def total(columns, frame: pd.DataFrame = day) -> float:
            # Summed by pandas: a day without measured minutes yet has none of
            # the cost columns there (NaN in the concat).
            return round(float(frame[list(np.atleast_1d(columns))].sum().sum()), 2)

        cost_parts = {
            **{f"{c}_eur": total(f"{c}_cost") for c in ("import", "export", "solar")},
            "heat_pump_eur": total([f"{c}_cost" for c in self.HEAT_PUMP]),
            **{f"{c}_eur": total(f"{c}_cost") for c in self.HEAT_PUMP},
            "baseload_eur": total("house_cost"),
        }
        sensors = (
            ("cost", "cost", "EUR", "monetary", "eur", cost_parts),
            (
                "heat_pump_energy",
                self.HEAT_PUMP,
                "kWh",
                "energy",
                "kwh",
                {
                    **{f"{c}_kwh": total(c) for c in self.HEAT_PUMP},
                    # The heat those runs moved, beside their electricity.
                    **{f"{m}_heat_kwh": total(f"{m}_heat") for m in RUNS},
                },
            ),
            ("baseload_energy", "house", "kWh", "energy", "kwh", {}),
            (
                "grid_energy",
                "grid",
                "kWh",
                "energy",
                "kwh",
                {f"{c}_kwh": total(c) for c in ("import", "export", "solar")},
            ),
        )

        for kind, columns, unit, device_class, suffix, parts in sensors:
            self.home_assistant.set_state(
                self.DAY_ENTITY.format(kind, name),
                f"{total(columns):.2f}",
                {
                    "friendly_name": f"Home Optimizer {kind.replace('_', ' ')} {name}",
                    "device_class": device_class,
                    "unit_of_measurement": unit,
                    f"measured_{suffix}": total(columns, measured),
                    f"planned_{suffix}": total(columns, planned),
                    **parts,
                },
            )

        def cop(modes, frame: pd.DataFrame = day) -> float | None:
            # The heat the runs moved over the electricity they drew, standby
            # left out: that draw is no run's (the Ecodan books it to
            # heating). Unrounded sums, so a short run's COP is not off by the
            # rounding of its kWh.
            modes = list(modes)
            electricity = float(frame[modes].sum().sum())
            heat = float(frame[[f"{m}_heat" for m in modes]].sum().sum())
            return round(heat / electricity, 2) if electricity > 0.0 else None

        whole = cop(RUNS)
        self.home_assistant.set_state(
            self.DAY_ENTITY.format("cop", name),
            "unknown" if whole is None else f"{whole:.2f}",
            {
                "friendly_name": f"Home Optimizer COP {name}",
                "state_class": "measurement",
                "measured": cop(RUNS, measured),
                "planned": cop(RUNS, planned),
                **{f"{m}_cop": cop([m]) for m in RUNS},
            },
        )

    def day_runs(
        self,
        config: Config,
        optimizer: MPCOptimizer,
        measured: pd.DataFrame,
        start: datetime,
        end: datetime,
    ) -> list[DayRuns]:
        """A finished day's runs per mode (see features.saving.runs_per_mode),
        with the day's readings and the configured schedules they answer to."""

        quarters = [t.to_pydatetime() for t in measured["time"]]

        def wanted(schedule: float | list[tuple[time, float]]) -> np.ndarray:
            points = self.state_manager.resolve_schedule(schedule, quarters)
            return np.array([point.value for point in points])

        heating, cooling = (config.building.comfort(mode) for mode in (False, True))

        return runs_per_mode(
            measured,
            self.loader.load(run_readings(config), start, end),
            optimizer,
            tank_wanted_c=wanted(config.heat_pump.boiler.target_temperature),
            heating_wanted_c=wanted(heating[0]) if heating else None,
            cooling_wanted_c=wanted(cooling[0]) if cooling else None,
        )

    def publish_month(
        self, config: Config, state: State, optimizer: MPCOptimizer, now: datetime
    ) -> None:
        """What the runs saved (EUR) by knowing the hours' prices and own sun:
        the house's bill against its bill with the same heat moved blind to
        both, and how much of that each gives (see features.saving). Over the
        finished days of the month yesterday lies in, so the 1st still shows the
        whole month before. With it what the runs added to the bill and what a
        kWh of heat they moved cost - into the house and the tank, or out of the
        house cooling: a run at a dearer hour may pay in its COP.

        A day is added once, at most one a plan: a state lost mid-month
        catches up over the next plans, not in one long job. A day whose
        prices the sensor has not published is left out, as _price would
        stand in a forecast for them."""

        yesterday = to_local_time(now).date() - timedelta(days=1)
        first = yesterday.replace(day=1)
        month = state.saved_month

        if month is None or month.through < first:
            month = HeatPumpMonth(through=first - timedelta(days=1))

        if month.through < yesterday:
            day = month.through + timedelta(days=1)
            start, end = (
                local_day_start(now, days=-days).astimezone(timezone.utc)
                for days in ((yesterday - day).days + 1, (yesterday - day).days)
            )
            month = month.model_copy(update={"through": day})
            step = timedelta(minutes=15)
            times = [start + i * step for i in range((end - start) // step)]
            prices = config.prices

            if not any(
                isinstance(price, SensorReference)
                and np.isnan(self._published(price, times)).any()
                for price in (prices.import_, prices.export)
            ):
                # Up to the day's last instant: midnight is the next day's.
                measured = self.measured_energy(
                    config, state, end - timedelta(microseconds=1)
                )

                if not measured.empty:
                    quarters = [t.to_pydatetime() for t in measured["time"]]
                    import_price, export_price = (
                        np.array(self._price(key, price, state, quarters))
                        for key, price in (
                            ("import", prices.import_),
                            ("export", prices.export),
                        )
                    )
                    added = day_saving(
                        measured,
                        self.day_runs(config, optimizer, measured, start, end),
                        import_price,
                        export_price,
                    )
                    month = month.model_copy(
                        update={
                            "days": month.days + 1,
                            **{k: getattr(month, k) + v for k, v in added.items()},
                        }
                    )

            self.state_manager.update_month(month)

        def per(total: float, amount: float) -> float | None:
            return round(total / amount, 4) if amount > 0.0 else None

        def percentage(part: float, whole: float) -> int | None:
            return round(100.0 * part / whole) if whole > 0.0 else None

        self.home_assistant.set_state(
            self.MONTH_ENTITY,
            f"{month.saved_eur:.2f}" if month.days else "unknown",
            {
                "friendly_name": "Home Optimizer saved month",
                "device_class": "monetary",
                "unit_of_measurement": "EUR",
                "month": f"{first:%Y-%m}",
                "days": month.days,
                "thermal_kwh": round(month.thermal_kwh, 2),
                "electricity_kwh": round(month.electricity_kwh, 2),
                "cost_eur": round(month.cost_eur, 2),
                "saved_solar_eur": round(month.saved_solar_eur, 2),
                "saved_price_eur": round(month.saved_eur - month.saved_solar_eur, 2),
                "saved_percentage": percentage(
                    month.saved_eur, month.cost_eur + month.saved_eur
                ),
                "solar_percentage": percentage(month.solar_kwh, month.electricity_kwh),
                "thermal_price": per(month.cost_eur, month.thermal_kwh),
                "electricity_price": per(month.cost_eur, month.electricity_kwh),
            },
        )

    @staticmethod
    def zone_handover_hours(
        heat_pump_state: list[SeriesPoint],
        compressor_frequency: list[SeriesPoint],
        mode_state: str,
        dhw_state: str,
        now: datetime,
        defrost: Sequence[SeriesPoint] = (),
    ) -> float | None:
        """How long ago hot water handed the floor run under way over (see
        MPCInput.space_handover_hours): zone_run_hours is 0 for such a run
        only. None for any other, and after a defrost since."""

        since = Optimization.running_since(heat_pump_state, mode_state)

        if (
            since is None
            or not any(p.time < since for p in heat_pump_state)
            or Optimization.zone_run_hours(
                heat_pump_state,
                compressor_frequency,
                mode_state,
                dhw_state,
                now,
                defrost,
            )
            > 0.0
            or any(p.value for p in defrost if p.time >= since)
        ):
            return None

        return (now - since).total_seconds() / 3600.0

    @staticmethod
    def planned_defrosts(
        result: MPCResult,
        data: MPCInput,
        times: list[datetime],
        optimizer: MPCOptimizer,
    ) -> pd.DataFrame:
        """The plan per step from now: the defrosts its runs are expected to
        take, the hours their coil is expected to frost, the heat (kWh) the
        defrosts take back from the water and the hours they run - each mode
        at its own model's rate and frost share at the step's forecast
        outdoor temperature (see
        HeatPumpCOPModel.defrost_rate_per_h), split between the tank and the
        zone by their draw as planned_energy splits it, and the tank's start
        from rest its own start-up defrost by its chance (see
        HeatPumpCOPModel.start_defrost_chance), as its ramp plans it, and the
        zone's run hot water hands over its own (see
        HeatPumpCOPModel.handover_defrosts). Cooling's coil is the condenser:
        none."""

        step_hours = optimizer.config.step_hours
        steps = len(result.schedule)
        outdoor = data.outdoor_temperature_forecast
        tank_w = np.abs(np.array(result.electrical_power_w, dtype=float))
        zone_w = np.abs(
            np.array(result.space_electrical_w or (0.0,) * steps, dtype=float)
        )
        rows = []
        # Since hot water handed the zone's run over (h), None for any other.
        handed_over_h = 0.0 if data.boiler_on_current else data.space_handover_hours

        for k in range(steps):
            hours = (
                data.first_step_hours
                if k == 0 and data.first_step_hours
                else step_hours
            )
            parts = (
                (optimizer.cop_model, tank_w[k] if result.schedule[k] else 0.0),
                (
                    None if data.zone_cooling else optimizer.space_cop_model,
                    zone_w[k]
                    if result.space_schedule and result.space_schedule[k]
                    else 0.0,
                ),
            )
            drawn = sum(w for _, w in parts)
            defrosts = frost_hours = heat_kwh = running_hours = 0.0

            for model, w in parts:
                if model is None or not w or not outdoor:
                    continue

                running_h = hours * w / drawn
                running_hours += running_h
                count = running_h * model.defrost_rate_per_h(outdoor[k])
                defrosts += count
                frost_hours += running_h * float(model.frost_share(outdoor[k]))
                heat_kwh += count * model.defrost_heat_j / 3.6e6

            tank = optimizer.cop_model
            before_on = (
                (data.boiler_on_current or data.space_on_current)
                if k == 0
                else result.schedule[k - 1]
                or bool(result.space_schedule and result.space_schedule[k - 1])
            )

            if tank is not None and result.schedule[k] and not before_on and outdoor:
                chance = tank.start_defrost_chance(outdoor[k])
                defrosts += chance
                heat_kwh += chance * tank.defrost_heat_j / 3.6e6

            zone = parts[1][0]

            if result.schedule[k]:
                handed_over_h = 0.0
            elif not (result.space_schedule and result.space_schedule[k]):
                handed_over_h = None
            elif handed_over_h is not None:
                if zone is not None and outdoor:
                    count = zone.handover_defrosts(
                        outdoor[k]
                    ) * zone.handover_defrost_share(handed_over_h, hours)
                    defrosts += count
                    heat_kwh += count * zone.defrost_heat_j / 3.6e6

                handed_over_h += hours

            rows.append((times[k], defrosts, frost_hours, heat_kwh, running_hours))

        return pd.DataFrame(
            rows,
            columns=[
                "time",
                "defrosts",
                "frost_hours",
                "defrost_heat_kwh",
                "running_hours",
            ],
        )

    def publish_defrosts(
        self,
        state: State,
        data: MPCInput,
        result: MPCResult,
        optimizer: MPCOptimizer,
        times: list[datetime],
        now: datetime,
    ) -> None:
        """Today's and tomorrow's defrosts as two sensors: today those
        measured since midnight and those the plan expects on, tomorrow the
        plan's, as whole counts; with the two parts, the hours the coil is
        expected to frost and the heat the defrosts take back as attributes
        (see planned_defrosts)."""

        planned = self.planned_defrosts(result, data, times, optimizer)
        today = to_local_time(now).date()
        measured = sum(
            1
            for point in state.measurements.heat_pump.defrost
            if point.value and local_day_start(now) <= point.time <= now
        )

        for days, name in ((0, "today"), (1, "tomorrow")):
            date = today + timedelta(days=days)
            day = planned[[to_local_time(t).date() == date for t in planned["time"]]]
            measured_day = measured if days == 0 else 0
            # Whole counts, a defrost comes whole: the two parts add up to it.
            planned_day = round(float(day["defrosts"].sum()))
            self.home_assistant.set_state(
                self.DEFROSTS_ENTITY.format(name),
                f"{measured_day + planned_day}",
                {
                    "friendly_name": f"Home Optimizer defrosts {name}",
                    "state_class": "measurement",
                    "measured": measured_day,
                    "planned": planned_day,
                    "frost_hours": round(float(day["frost_hours"].sum()), 2),
                    # Of the planned running time: how hard the coil frosts,
                    # whatever the runs' length.
                    "frost_percentage": round(
                        100.0
                        * float(day["frost_hours"].sum())
                        / float(day["running_hours"].sum())
                    )
                    if day["running_hours"].sum() > 0
                    else 0,
                    "defrost_heat_kwh": round(float(day["defrost_heat_kwh"].sum()), 2),
                },
            )

    @staticmethod
    def planned_runs(
        result: MPCResult,
        data: MPCInput,
        planned: pd.DataFrame,
        times: list[datetime],
        step: timedelta,
    ) -> list[str]:
        """The plan's runs as table lines, in order of their start: which, its
        day, start and end and the electricity it draws (see
        planned_energy)."""

        modes = [("dhw", "dhw", result.schedule)]

        if result.space_schedule:
            zone = "cool" if data.zone_cooling else "heat"
            modes.append(
                (
                    zone,
                    "cooling" if data.zone_cooling else "heating",
                    result.space_schedule,
                )
            )

        runs = []

        for label, column, schedule in modes:
            k = 0

            while k < len(schedule):
                if not schedule[k]:
                    k += 1
                    continue

                end = k

                while end + 1 < len(schedule) and schedule[end + 1]:
                    end += 1

                runs.append(
                    (
                        times[k],
                        label,
                        times[end] + step,
                        float(planned[column].iloc[k : end + 1].sum()),
                    )
                )
                k = end + 1

        lines = [f"{'day':<12}{'start':<7}{'end':<7}{'run':<6}{'kwh':>5}"]

        for start, label, end, kwh in sorted(runs):
            lines.append(
                f"{to_local_time(start):%a %d %b}  {to_local_time(start):%H:%M}  "
                f"{to_local_time(end):%H:%M}  {label:<6}{kwh:>5.2f}"
            )

        return lines if runs else [*lines, "none"]

    def measured_energy(
        self, config: Config, state: State, now: datetime
    ) -> pd.DataFrame:
        """Today so far per quarter hour (see DAY_COLUMNS), from the meters'
        minutes over time: import and export apart per minute, as the grid
        meter counts them - over a quarter hour's mean they would net."""

        frame = self.loader.load(
            DatasetBuilder()
            .timeseries("grid", config.grid, aggregation="time_mean", interval="1m")
            .timeseries("solar", config.solar, aggregation="time_mean", interval="1m")
            .timeseries(
                "power", config.heat_pump.power, aggregation="time_mean", interval="1m"
            )
            .timeseries(
                "state",
                config.heat_pump.state,
                aggregation="last",
                interval="1m",
                fill="previous",
            )
            .timeseries(
                "supply",
                config.heat_pump.supply_temperature,
                aggregation="time_mean",
                interval="1m",
            )
            .timeseries(
                "return",
                config.heat_pump.return_temperature,
                aggregation="time_mean",
                interval="1m",
            )
            .timeseries(
                "flow", config.heat_pump.flow, aggregation="time_mean", interval="1m"
            )
            .build(),
            local_day_start(now).astimezone(timezone.utc),
            now,
        )
        frame = frame.dropna(subset=["grid", "solar", "power"])

        if frame.empty:
            return pd.DataFrame(columns=["time", *self.DAY_COLUMNS])

        kwh = 1.0 / 60.0 / 1000.0
        grid = frame["grid"].astype(float)
        power = frame["power"].astype(float)
        states = config.heat_pump.states
        mode = frame["state"]
        # The heat the water carries away from the heat pump (kWh), at the
        # flow as the tank's heat balance reads it (see
        # BoilerThermalModel.flow_gain): the sensor reads ~13% low, which the
        # Ecodan's own delivered-heat counters keep. Net of what a defrost
        # takes back; taken from the water while cooling.
        heat = (
            water_w_per_k(
                frame["flow"].astype(float) * saved_flow_gain(self.models_path)
            )
            * (frame["supply"].astype(float) - frame["return"].astype(float))
        ).fillna(0.0) * kwh
        runs = power.where(mode.isin([getattr(states, name) for name in RUNS]), 0.0)
        # The grid meter as it was, and without the runs (see features.saving).
        meters = {"": grid, "idle_": grid - runs}
        minutes = pd.DataFrame(
            {
                **{
                    f"{name}{way}": (sign * meter).clip(lower=0.0) * kwh
                    for name, meter in meters.items()
                    for way, sign in (("import", 1.0), ("export", -1.0))
                },
                "solar": frame["solar"].astype(float).clip(lower=0.0) * kwh,
                "dhw": power.where(mode == states.dhw, 0.0) * kwh,
                "heating": power.where(mode == states.heating, 0.0) * kwh,
                "cooling": power.where(mode == states.cooling, 0.0) * kwh,
                "standby": (power - runs) * kwh,
                "house": (grid + frame["solar"].astype(float) - power) * kwh,
                "dhw_heat": heat.where(mode == states.dhw, 0.0),
                "heating_heat": heat.where(mode == states.heating, 0.0),
                "cooling_heat": -heat.where(mode == states.cooling, 0.0),
                "time": pd.to_datetime(frame["time"]).dt.floor("15min"),
            }
        )
        quarters = minutes.groupby("time").sum().reset_index()
        quarter_times = [t.to_pydatetime() for t in quarters["time"]]
        prices = config.prices

        return self.costed(
            quarters,
            self._price("import", prices.import_, state, quarter_times),
            self._price("export", prices.export, state, quarter_times),
        )

    @staticmethod
    def planned_energy(
        result: MPCResult,
        data: MPCInput,
        times: list[datetime],
        optimizer: MPCOptimizer,
    ) -> pd.DataFrame:
        """The plan per step from now (see DAY_COLUMNS): the heat pump's draw
        split between the tank and the zone, and the house's import and export
        at the median forecasts."""

        step_hours = optimizer.config.step_hours
        hours = np.array(
            [
                data.first_step_hours
                if j == 0 and data.first_step_hours
                else step_hours
                for j in range(len(result.electricity_step_kwh))
            ]
        )
        drawn = np.array(result.electricity_step_kwh, dtype=float)
        tank_w = np.abs(np.array(result.electrical_power_w, dtype=float))
        zone_w = np.abs(
            np.array(result.space_electrical_w or (0.0,) * len(drawn), dtype=float)
        )
        # A step serves the tank or the zone (see dhw_summary).
        tank_share = np.divide(
            tank_w, tank_w + zone_w, out=np.zeros_like(drawn), where=tank_w + zone_w > 0
        )
        # The house's import and export at the median sun and mean baseload, the
        # day a forecast expects: the plan's own scenarios weight each
        # quarter's p90 baseload - its peaks - as if a third of the day drew
        # it (7.1 kWh for 7 Nov 2026 against 5.55 at p50; 6 Nov drew 5.2).
        baseload_w = np.array(
            data.baseload_forecast_w or (0.0,) * len(drawn), dtype=float
        )[: len(drawn)]
        solar_w = np.array(data.solar_forecast_w[: len(drawn)], dtype=float)
        grid_w = drawn / hours * 1000.0 + baseload_w - solar_w

        import_price, export_price = optimizer.prices(data)
        zone = drawn * (1.0 - tank_share)
        # The heat the plan moves (kWh): the tank's by either source, as its
        # draw counts the booster's electricity; the zone's either way.
        tank_heat = np.array(result.heat_w[: len(drawn)], dtype=float) * hours / 1000.0
        zone_heat = (
            np.abs(np.array(result.space_heat_w or (0.0,) * len(drawn), dtype=float))
            * hours
            / 1000.0
        )
        frame = pd.DataFrame(
            {
                "time": times[: len(drawn)],
                "import": np.clip(grid_w, 0.0, None) * hours / 1000.0,
                "export": np.clip(-grid_w, 0.0, None) * hours / 1000.0,
                "solar": solar_w * hours / 1000.0,
                "dhw": drawn * tank_share,
                "heating": 0.0 if data.zone_cooling else zone,
                "cooling": zone if data.zone_cooling else 0.0,
                "standby": 0.0,
                "house": baseload_w * hours / 1000.0,
                "dhw_heat": tank_heat,
                "heating_heat": 0.0 if data.zone_cooling else zone_heat,
                "cooling_heat": zone_heat if data.zone_cooling else 0.0,
            }
        )

        return Optimization.costed(
            frame, import_price[: len(drawn)], export_price[: len(drawn)]
        )

    def _with_legionella(
        self,
        data: MPCInput,
        times: list[datetime],
        boiler: BoilerConfig,
        thermal_model: BoilerThermalModel,
        mpc_config: MPCConfig,
    ) -> MPCInput:
        """The plan's input with a disinfection target, once one is due.

        The last day both tank sensors reached the disinfection temperature
        starts the interval: the whole tank has to be at temperature, not just
        the water around one sensor. One query per sensor for its daily maximum,
        so the period costs a row per day rather than every reading in it. The
        target goes in once the interval ends within the plan's horizon, so the
        choice is between today and tomorrow - or, once it has ended, within the
        fine-resolution horizon from now; where, disinfection_step decides. A
        day early costs the next interval a day, but over 40 real days choosing
        between the two put 24% more of the run on the sun (59.6 against 47.9
        kWh) than choosing within its last day alone: better on 16 of the 20
        days the choice differed, worse on 3.
        """

        legionella = boiler.legionella

        if legionella is None:
            return data

        now = datetime.now(timezone.utc)
        daily_max = self.loader.load(
            DatasetBuilder()
            .timeseries("top", boiler.top_temperature, interval="1d", aggregation="max")
            .timeseries(
                "bottom", boiler.bottom_temperature, interval="1d", aggregation="max"
            )
            .build(),
            now - timedelta(days=legionella.interval),
            now,
        )
        disinfected = daily_max["time"][
            daily_max[["top", "bottom"]].min(axis=1) >= legionella.temperature
        ]
        window = timedelta(hours=mpc_config.legionella_overdue_hours)
        # To the end of the local day the interval ends on: the daily maxima are
        # UTC days, and a deadline at their midnight fell in the night, leaving
        # only night hours - grid power - to choose from. Counted in calendar
        # days: seven times 24 hours across a change to winter time ended an
        # hour early, on the day before.
        deadline = (
            local_day_start(disinfected.max(), days=legionella.interval + 1)
            if len(disinfected)
            else now
        )

        if deadline <= now:
            deadline = now + window
        elif deadline > times[-1] + timedelta(hours=mpc_config.step_hours):
            # The last step runs until its own end, so a deadline at midnight is
            # within a forecast whose last step starts at 23:45.
            return data

        k = self.disinfection_step(
            data, times, deadline, thermal_model, legionella.temperature, mpc_config
        )
        targets = list(data.target_temperature_top)
        targets[k] = max(targets[k], legionella.temperature)

        return dataclasses.replace(data, target_temperature_top=tuple(targets))

    @staticmethod
    def disinfection_step(
        data: MPCInput,
        times: list[datetime],
        deadline: datetime,
        thermal_model: BoilerThermalModel,
        temperature: float,
        mpc_config: MPCConfig,
    ) -> int:
        """The step before `deadline` the tank should be at `temperature` by:
        the one whose run leading up to it the expected solar surplus over the
        baseload covers most (over the calibrated scenarios, see
        surplus_scenarios). The run lasts as long as the heat pump takes to
        lift the tank to its own limit and the booster from there. Surplus beyond
        what the run draws is counted too, though it would be exported anyway: a
        simplification that only matters between two stretches that are both
        sunnier than the run needs. Not the step running now, which no plan can
        still heat for; the latest of equals, so the tank is hot no longer than
        it has to be.
        """

        heat_capacity_j_per_k = water_j_per_k(thermal_model.volume_l)
        start_c = thermal_model.mixed_temperature(
            data.current_temp_top,
            data.current_temp_bottom,
            data.ambient_temperature,
            data.current_stratification_k,
        )
        limit_c = thermal_model.heat_pump_max_tank_temperature_c or temperature
        seconds = (
            heat_capacity_j_per_k
            * max(min(temperature, limit_c) - start_c, 0.0)
            / (thermal_model.q_in_steady_w or thermal_model.q_in_nominal_w)
        )

        if thermal_model.booster_heat_w and temperature > limit_c:
            seconds += (
                heat_capacity_j_per_k
                * (temperature - max(limit_c, start_c))
                / thermal_model.booster_heat_w
            )

        run_steps = max(1, math.ceil(seconds / (mpc_config.step_hours * 3600.0)))
        surplus = sum(weight * surplus for weight, surplus in surplus_scenarios(data))
        covered = np.concatenate(([0.0], np.cumsum(surplus)))
        candidates = [k for k in range(1, len(times)) if times[k] <= deadline] or [1]

        return max(
            candidates,
            key=lambda k: (covered[k] - covered[max(k - run_steps, 0)], k),
        )

    def _baseload(
        self, state: State, config: Config, now: datetime, times: list[datetime]
    ) -> pd.DataFrame:
        """The baseload at `times` from its habit (see BaseloadForecaster.habit),
        made once a day and kept in the state: its twelve weeks load in a
        second or so, and a day moves the median one week in eight."""

        baseload = BaseloadForecaster()
        today = to_local_time(now).date()
        habit = state.predictions.baseload_habit

        if habit is None or habit.day != today:
            p10, p50, p90 = baseload.habit(
                self.loader.load(
                    baseload.dataset(config),
                    now - timedelta(weeks=BaseloadForecaster.BAND_WEEKS, days=1),
                    now,
                )
            )
            habit = BaseloadHabit(day=today, p10_w=p10, p50_w=p50, p90_w=p90)
            self.state_manager.update_habit("baseload_habit", habit)

        return baseload.predict(
            (habit.p10_w, habit.p50_w, habit.p90_w), pd.DatetimeIndex(times)
        )

    def _tap_habit(
        self, state: State, config: Config, tap: TapForecaster, now: datetime
    ) -> tuple[pd.Series, float | None]:
        """The tap draws' habit (see TapForecaster.habit), made once a day and
        kept in the state: its four weeks of the boiler's minutes load in some
        1 s a plan."""

        today = to_local_time(now).date()
        habit = state.predictions.tap_habit

        if habit is None or habit.day != today:
            profile, heavy_day_w = tap.habit(
                self.loader.load(
                    tap.dataset(config),
                    now - timedelta(days=TapForecaster.PROFILE_DAYS + 1),
                    now,
                )
            )
            habit = TapHabit(
                day=today,
                draw_w_per_k=profile.tolist(),
                heavy_day_w=heavy_day_w,
            )
            self.state_manager.update_habit("tap_habit", habit)

        return pd.Series(habit.draw_w_per_k), habit.heavy_day_w

    def _room_heat_habit(
        self,
        state: State,
        config: Config,
        identifier: BuildingThermalIdentifier,
        now: datetime,
    ) -> pd.DataFrame:
        """The rooms' habit (see BuildingThermalIdentifier.room_heat_habit),
        made once a day and kept in the state: a median over three weeks moves
        little in a day (the forecast as good, within 0.002 K), and its weeks
        load in some 2 s against the zone's own 0.6 s. The rooms' rise in a
        run (see BuildingThermalIdentifier.room_run_rise) from the same weeks,
        into state.predictions.zone_habit."""

        today = to_local_time(now).date()
        habit = state.predictions.zone_habit

        # Made again where it lacks the rooms' rise (made before it was kept).
        if habit is None or habit.day != today or not habit.run_rise:
            weeks = self.loader.load(
                identifier.dataset(config),
                now - timedelta(days=identifier.HABIT_HISTORY_DAYS),
                now,
            )
            prepared = identifier.prepare(weeks)
            frame = identifier.room_heat_habit(prepared, now)
            loop_open, loop_flow_lpm = identifier.loop_flows(prepared, now)
            habit = ZoneHabit(
                day=today,
                living_w=frame["living"].tolist(),
                rest_w=frame["rest"].tolist(),
                run_rise=identifier.room_run_rise(prepared, now),
                loop_open=loop_open,
                loop_flow_lpm=loop_flow_lpm,
            )
            self.state_manager.update_habit("zone_habit", habit)
            state.predictions.zone_habit = habit

        return pd.DataFrame(
            {"living": habit.living_w, "rest": habit.rest_w},
            index=range(0, 24 * 60, 24 * 60 // len(habit.living_w)),
        )

    def _zone(
        self,
        state: State,
        config: Config,
        times: list[datetime],
        mpc_config: MPCConfig,
        cooling: bool | None = None,
        now: datetime | None = None,
    ) -> tuple[pd.DataFrame | None, tuple[dict, dict] | None]:
        """The zone as a second demand on the compressor: the filter's
        estimate of it (None without one), and what the plan needs of it
        (MPCInput fields) with the models it plans it with (MPCOptimizer
        arguments), or None where it cannot be planned.

        The zone is estimated here, where it is planned, rather than on every
        state update: one load and one filter pass give both the state a plan
        starts from and the measured temperature and thermal mass the dashboard
        draws. Two-node, because only that structure has the thermal mass a
        floor buffer is made of. Only planned with a comfort schedule for
        the mode (see BuildingConfig.comfort).

        Published for Home Assistant (see publish_zone). A floor run under way
        is the plan's to continue or stop (space_on_current, set by the
        caller): left out, the plan saw the compressor off, stopped a run it
        needed again half an hour later and paid a start for nothing. The tank
        then waits at most a step, as for any hand-over from the floor (see
        MPCOptimizer._add_space_heating).

        Cooled rather than heated while the heat pump is set to cool (see
        HeatPumpConfig.mode), from the cooling runs' own models, and only with
        dew points configured: the floor may not be cooled below them.
        """

        identifier = BuildingThermalIdentifier(
            self.state_manager.latitude, self.state_manager.longitude
        )
        identifier.load(self.models_path)

        if identifier.model is None:
            return None, None

        now = datetime.now(timezone.utc)
        # From the previous local midnight, so the dashboard has yesterday
        # beside today, and before that the filter's own warm-up.
        start = local_day_start(now, days=-1).astimezone(timezone.utc) - timedelta(
            hours=identifier.MASS_WARMUP_HOURS
        )
        end = times[-1] + timedelta(hours=mpc_config.step_hours)
        # Heat adds up, so the zone needs the load to expect, not the median the
        # energy plan works with: an evening's cooking falls on either side of
        # it, and the median picks the side without (backtest over 27 days,
        # 17-19 h: median 254 W against 578 W measured on average, the band's
        # expectation by Swanson's weights 551 W; all day 174 and 257 against
        # 257 W). The median alone where there is no band.
        predictions = state.predictions
        bands = [
            pd.Series({point.time: point.value for point in points}, dtype=float)
            for points in (
                predictions.baseload_p10,
                predictions.baseload,
                predictions.baseload_p90,
            )
        ]
        p10, p50, p90 = bands
        w10, w50, w90 = SOLAR_SCENARIO_WEIGHTS
        baseload = (
            w10 * p10 + w50 * p50 + w90 * p90
            if not (p10.empty or p50.empty or p90.empty)
            else p50
        )

        # The sun on the facade ahead, from the array's own forecast (see
        # BuildingThermalIdentifier.forecast()).
        pv = pd.Series(
            {point.time: point.value for point in predictions.solar}, dtype=float
        )

        # The heat pump's own mode unless this run asks for one (see
        # OptimizeConfig.cooling).
        if cooling is None:
            cooling = self.state_manager.cooling(state, config)

        # How the heat pump runs the floor by itself in this mode - None until
        # its runs have shown it, and the plan may then choose the zone's heat
        # freely. Its pipes read the screed in the water as well (see
        # BuildingThermalIdentifier._water_reading).
        key = "cooling" if cooling else "heating"
        floor_circuit = FloorCircuitIdentifier(
            self.state_manager.latitude,
            self.state_manager.longitude,
            self.models_path,
            key=key,
        )
        floor_circuit.load(self.models_path)

        try:
            zone = identifier.trajectory(
                self.loader.load(identifier.dataset(config), start, end),
                now,
                baseload if not baseload.empty else None,
                pv if not pv.empty else None,
                self.loader.load(
                    identifier.habit_dataset(),
                    # The longer of the two habits: who is home's.
                    now - timedelta(days=identifier.PRESENCE_HABIT_DAYS),
                    now,
                ),
                self._room_heat_habit(state, config, identifier, now),
                (
                    floor_circuit.model.pipe_ua_w_per_k
                    if floor_circuit.model is not None
                    else None
                ),
            )
        except ValueError as error:
            # Normal right after a restart with no measurements yet, or before
            # the weather forecast reaches past now.
            logger.warning("No zone estimate: %s", error)
            return None, None

        zone.index = pd.to_datetime(zone.index, utc=True)

        comfort = config.building.comfort(cooling)

        if comfort is None:
            return zone, None

        # The plan starts where the filter's estimate of the whole zone state
        # stands at its first step: both rooms and their slabs.
        planned = zone.reindex(pd.DatetimeIndex(times))
        state_names = list(identifier.state_names(identifier.model))

        if planned[state_names].iloc[0].isna().any():
            logger.info("Zone not planned: no zone estimate at %s", times[0])
            return zone, None

        # Only cooling keeps the floor above the dew point; forecast all year
        # all the same, so the dashboard draws it while heating too.
        forecast_c = self._dew_point_forecast(state, times, mpc_config)
        dew_point_c = forecast_c if cooling else []

        if dew_point_c is None:
            logger.info(
                "Zone not planned: no dew point to keep the floor above while "
                "cooling (see building.dew_points)"
            )
            return zone, None

        def gain(column: str) -> tuple[float, ...]:
            return tuple(
                self.state_manager.extend_forecast(zone[column].dropna(), times, 0.0)
            )

        target_c, minimum_c, maximum_c = (
            tuple(
                point.value
                for point in self.state_manager.resolve_schedule(schedule, times)
            )
            for schedule in comfort
        )
        # Every loop, at the flow its runs ran at, without a run in the frame.
        loops = identifier.last_run_loops(zone)
        floor_open = ((loops[0], loops[1]),) * len(times) if loops else ()
        loop_flows = ((loops[0] + loops[1], loops[2]),) if loops else ()
        rest_minimum_c = config.building.rest_temperature
        rest_rooms: tuple[tuple[float, float, float], ...] = ()

        # Set to the rest's minimum while a heating run is served (see
        # publish_zone), each room's own thermostat opens its loops while the
        # room is below it and closes them once it gets there (see
        # MPCInput.zone_rest_rooms).
        if rest_minimum_c is not None and not cooling:
            rooms = config.building.rooms
            total_m2 = sum(room.area_m2 for room in rooms)
            habit = state.predictions.zone_habit
            run_rise = (
                habit.run_rise
                if habit is not None and len(habit.run_rise) == len(rooms)
                else [1.0] * len(rooms)
            )
            rest_row = zone_observations(identifier.model)[1]
            rest_now_c = float(rest_row @ planned[state_names].iloc[0].to_numpy())

            for room, ratio in zip(rooms, run_rise, strict=True):
                if room.temperature == config.building.thermostat.temperature:
                    continue

                reading = self._last_reading(room.temperature, now)

                # A room whose thermostat stopped reporting counts closed, as
                # no heat it takes is known.
                if reading is None:
                    continue

                read_at, room_c = reading
                # Risen since its reading - up to a report interval old (see
                # _last_reading) - as the filter has the rest's rise, at the
                # room's own rate: that lag matters while a run warms it.
                before = zone[state_names].loc[:read_at].dropna()
                since_k = (
                    ratio * (rest_now_c - float(rest_row @ before.iloc[-1].to_numpy()))
                    if not before.empty
                    else 0.0
                )
                rest_rooms += (
                    (room.area_m2 / total_m2, rest_minimum_c - room_c - since_k, ratio),
                )

            # At the flow the runs had through as much open loop area, between
            # two such between them; the last run's without any.
            if habit is not None and habit.loop_open:
                loop_flows = tuple(
                    zip(habit.loop_open, habit.loop_flow_lpm, strict=True)
                )

        inputs = dict(
            zone_state=tuple(float(c) for c in planned[state_names].iloc[0]),
            zone_target_temperature=target_c,
            zone_minimum_temperature=minimum_c,
            zone_maximum_temperature=maximum_c,
            # Extended where the weather forecast behind the estimate does not
            # reach; no gain assumed without any. The sun through the glazing
            # is not: as for the solar forecast, none where none is forecast.
            zone_internal_gain_w=gain("internal_gain_w"),
            zone_living_gain_w=tuple(planned["living_gain_w"].fillna(0.0)),
            zone_rest_gain_w=tuple(planned["rest_gain_w"].fillna(0.0)),
            zone_living_air_gain_w=gain("living_air_gain_w"),
            zone_living_sun_w=tuple(planned["living_sun_w"].fillna(0.0)),
            zone_rest_sun_w=tuple(planned["rest_sun_w"].fillna(0.0)),
            zone_ground_c=tuple(
                ground_temperature_c(
                    [to_local_time(t).timetuple().tm_yday for t in times]
                ).tolist()
            ),
            # Beyond the forecast the envelope a day earlier, else the nearest.
            zone_envelope_w_per_k=tuple(
                self.state_manager.extend_forecast(
                    zone["envelope_w_per_k"].dropna(), times
                )
            ),
            zone_floor_open=floor_open,
            zone_rest_rooms=rest_rooms,
            zone_loop_flows=loop_flows,
            zone_auto_adaptive=config.heat_pump.auto_adaptive,
            zone_cooling=cooling,
            zone_mass_minimum_c=tuple(
                c + config.building.dew_point_margin for c in dew_point_c
            ),
            zone_supply_minimum_c=(
                tuple(dew_point_c) if not config.building.insulated_pipes else ()
            ),
        )

        # The measurements start at local midnight, so any hot water among
        # them was today's. Heating too: the zone's hand-over search reads
        # its days and alternates on where tomorrow begins - without them it
        # only ever tried earlier (real data, 17 Nov 2026: hot water kept at
        # 11:30 at 4 degC, at 13:45 1.4 ct cheaper).
        if not cooling or config.building.dhw_after_cooling:
            inputs["zone_local_day"] = tuple(
                to_local_time(t).toordinal() for t in times
            )
            inputs["dhw_earlier_today"] = any(
                point.value == config.heat_pump.states.dhw
                for point in state.measurements.heat_pump.state
            )

        space_cop = HeatPumpCOPIdentifier(key=key)
        space_cop.load(path=self.models_path)

        return zone, (
            inputs,
            dict(
                building_model=identifier.model,
                floor_circuit_model=floor_circuit.model,
                space_cop_model=space_cop.model,
            ),
        )

    def _dew_point_forecast(
        self, state: State, times: list[datetime], mpc_config: MPCConfig
    ) -> list[float] | None:
        """The indoor dew point at each step (deg C), None without one measured.

        From the one measured now, carried along the outdoor forecast by the
        identified moisture balance (see features.dew_point) - Open-Meteo's dew
        point. Held at the measured one without that model or forecast, as
        before there was one.
        Stored as a prediction, so the dashboard draws what the plan used.
        """

        measured = state.measurements.building.dew_point

        if not measured:
            return None

        now_c = float(measured[-1].value)
        identifier = DewPointIdentifier()
        identifier.load(self.models_path)
        outdoor_c = pd.Series(
            self.state_manager.extend_forecast(
                {p.time: p.value for p in state.forecast.open_meteo.dew_point}, times
            )
        )

        if identifier.model is None or outdoor_c.isna().all():
            forecast_c = [now_c] * len(times)
        else:
            forecast_c = indoor_dew_point_c(
                identifier.model,
                now_c,
                outdoor_c.to_numpy(),
                mpc_config.step_hours,
            ).tolist()

        self.state_manager.update_prediction(
            "dew_point", pd.Series(forecast_c, index=times)
        )

        return forecast_c

    @staticmethod
    def zone_running(
        heat_pump_state: list[SeriesPoint],
        compressor_frequency: list[SeriesPoint],
        mode_state: str,
        defrost: Sequence[SeriesPoint] = (),
    ) -> bool:
        """Whether a floor run is under way: the compressor running in the
        zone's mode now, so a plan that goes on with it makes no start. The
        state alone does not say so - it stays on heating at 0 Hz between
        runs. Without a frequency the state is all there is, as in
        dhw_timing. A stop in a defrost (its changes in `defrost`) is no end:
        the compressor comes up again after it in the same run, as in
        zone_run_hours (7 Nov 2026: 0 Hz in a defrost 16 minutes into a run,
        and the plan went over to hot water)."""

        if not heat_pump_state or heat_pump_state[-1].value != mode_state:
            return False

        if not compressor_frequency or compressor_frequency[-1].value > 0.0:
            return True

        return bool(
            Optimization.value_at(defrost, compressor_frequency[-1].time, False)
        )

    @staticmethod
    def zone_stopped(
        stopped: datetime | None, serving: bool, planned_on: bool, now: datetime
    ) -> datetime | None:
        """When the plan stopped the floor run under way (see
        BuildingSchedule.stopped): from the first plan that leaves it off
        (planned_on, now and next quarter hour) while the compressor serves
        the zone, until it no longer does or a plan takes the run up again."""

        if not serving or planned_on:
            return None

        return stopped or now

    @staticmethod
    def open_start(
        given: datetime | None,
        planned_on: bool,
        heat_pump_state: list[SeriesPoint],
        compressor_frequency: list[SeriesPoint],
        mode_state: str,
    ) -> datetime | None:
        """The start given (see start_given) as far as it still stands: the run
        it began is still on now in the plan that gave it (planned_on), and the
        compressor has not served it since. Each solve moves that run on, so it
        ends by itself only where none came for as long as the run was to last
        - the add-on down - and a run made and done meanwhile is no start
        still to come. Without a frequency the state is all there is, as in
        zone_running."""

        if given is None or not planned_on:
            return None

        taken_up = any(
            point.time >= given
            and Optimization.value_at(heat_pump_state, point.time, None) == mode_state
            and Optimization.value_at(compressor_frequency, point.time, 1.0) > 0.0
            for point in (*heat_pump_state, *compressor_frequency)
        )

        return None if taken_up else given

    @staticmethod
    def start_given(
        given: datetime | None, schedule: Sequence[int], serving: bool, now: datetime
    ) -> datetime | None:
        """When the plan gave a start the heat pump has not taken up yet (see
        MPCInput.space_given_hours): from the first plan on now, until the
        heat pump is serving it or a plan is off now."""

        return (given or now) if any(schedule[:1]) and not serving else None

    @staticmethod
    def running_since(changes: list[SeriesPoint], mode_state: str) -> datetime | None:
        """When the heat pump entered the mode it is in now (from its state's
        own changes), None when it is not in it."""

        if not changes or changes[-1].value != mode_state:
            return None

        since = changes[-1].time

        for point in reversed(changes):
            if point.value != mode_state:
                break
            since = point.time

        return since

    @staticmethod
    def zone_run_hours(
        heat_pump_state: list[SeriesPoint],
        compressor_frequency: list[SeriesPoint],
        mode_state: str,
        dhw_state: str,
        now: datetime,
        defrost: Sequence[SeriesPoint] = (),
    ) -> float:
        """How long the floor run under way has run since the compressor
        started it on the zone (hours, see MPCInput.space_elapsed_hours): from
        the change into the zone's mode, or from the compressor's last start
        within it - the state stays in that mode at 0 Hz between runs. 0 for a
        run the tank handed over, the compressor running on from hot water.

        A stop in a defrost (its changes in `defrost`) is no new start: the
        compressor comes up again after it in the same run, as in dhw_timing.
        Nor is a change from DHW at 0 Hz a hand-over - the booster finishing
        the tank or a DHW run that had ended - but a start from off, counted
        from the compressor's start."""

        since = Optimization.running_since(heat_pump_state, mode_state)

        if since is None:
            return 0.0

        before = [p for p in heat_pump_state if p.time < since]
        handed_over = bool(before) and before[-1].value == dhw_state
        frequency_before = [p for p in compressor_frequency if p.time < since]
        stops = [since] if frequency_before and frequency_before[-1].value <= 0 else []
        stops += [
            p.time
            for p in compressor_frequency
            if p.time >= since
            and p.value <= 0
            and not Optimization.value_at(defrost, p.time, False)
        ]

        if stops:
            starts = [
                p.time
                for p in compressor_frequency
                if p.time >= stops[-1] and p.value > 0
            ]

            if not starts:
                return 0.0

            since, handed_over = starts[0], False

        return 0.0 if handed_over else max((now - since).total_seconds() / 3600.0, 0.0)

    @staticmethod
    def zone_supply_c(
        planned_c: float,
        heat_w: float,
        return_c: float | None,
        flow_lpm: float | None,
        minimum_c: float | None,
        previous_c: float | None,
        cooling: bool,
        overshoot: tuple[float, float] = ecodan.NO_OVERSHOOT,
    ) -> float:
        """The supply setpoint for a run under way (deg C), to the heat pump's
        half degree: heat_w the planned heat into the floor, negative while
        cooling.

        From the water the floor sends back, return + the rise to ask for the
        planned heat: Q / (m_dot c_p) less the supply's overshoot over the
        setpoint at that rise (overshoot, see domain.ecodan.asked_rise_k) - the
        controller holds the supply above a small rise asked, so asked the
        full rise a run moved that much more heat than planned (real data, 61
        runs 25 Sep-4 Dec 2026, the overshoot fitted on the days before each:
        the heat of the full rise 13.8% under the measured, 21% at 2-2.5 K
        asked, and with the overshoot 0.2%; per run 15.6% off against 6.1%).
        Set on what
        the floor does rather than on the plan's estimate of a mass no sensor
        measures (0.5-1 K off, enough to put the heat pump under its least
        heat or a cooling supply under the dew point). The plan's own supply without a
        return to go on - a run's first quarter hour, while the loop still
        holds the still water it stood with. Never above an earlier setpoint of
        the same cooling run, nor below one of the same heating run: set past
        the water in the loop, the heat pump turns down past its least and
        stops. Never below the supply minimum (the dew point uninsulated pipes
        carry), which comes first - a run whose dew point rose past it is for
        the plan to stop.
        """

        setpoint_c = planned_c

        if return_c is not None and flow_lpm:
            setpoint_c = return_c + ecodan.asked_rise_k(heat_w, flow_lpm, overshoot)

        if previous_c is not None:
            setpoint_c = (min if cooling else max)(setpoint_c, previous_c)

        # The nearest half degree, as for the hot water setpoint - but never
        # rounded under the minimum.
        rounded_c = math.floor(round(2 * setpoint_c, 2) + 0.5) / 2

        if minimum_c is not None:
            rounded_c = max(rounded_c, math.ceil(round(2 * minimum_c, 2)) / 2)

        return rounded_c

    # The resolution the zone's room setpoints are published at (K): half a
    # degree, the step thermostats take (Danfoss Icon: target_temp_step 0.5,
    # never another value in 60 days). Between steps the thermostat rounds,
    # and rounded down a run's setpoint could fall under the room.
    ZONE_SETPOINT_STEP_C = 0.5
    # How far a run's room setpoint stays past the room as last measured (K):
    # the thermostat reads the room continuously, Home Assistant about every 30
    # minutes, so the setpoint has to stay ahead of what the room can do in
    # one report and a replan (35 min). Largest in Jun-Nov 2026: +0.86 K
    # heating (7 Oct, morning sun, no run; within runs +0.47 K), -0.22 K
    # cooling.
    ZONE_SETPOINT_MARGIN_K = 1.0

    @classmethod
    def zone_setpoint_c(
        cls,
        schedule: tuple[int, ...],
        first: int,
        temperatures: tuple[float, ...],
        measured_c: float | None,
        cooling: bool,
        tank: tuple[int, ...] = (),
    ) -> str:
        """The room setpoint (deg C) for the zone run starting at step first:
        the least step of ZONE_SETPOINT_STEP_C past the warmest (coolest)
        temperature the plan has the room at from that run's start to the next
        run's, and ZONE_SETPOINT_MARGIN_K past measured_c, the room as last
        measured. temperatures are at each step's start. The run is the
        compressor's: a tank block it hands over to and back (tank) does not
        end it, the floor goes on after it.

        Past the room, so a room the sun warms faster than the plan has it
        stays below the setpoint until the next reading and replan raise it:
        the thermostat reads the air, which the sun warms within minutes and
        which cools as fast once it is gone, while the plan sees the floor and
        the mass too (three runs in Oct-Nov 2026 ended at the thermostat, the
        room 0.03-0.05 K under its setpoint, five minutes before the plan's
        end). Not held to the comfort band: the plan ends the run (status),
        and the sun takes the air past the band's edge, not the floor the plan
        charges - held there, a sunny room past the edge had the thermostat
        ask for nothing, and a run to charge the floor never started."""

        end = first

        while end + 1 < len(schedule) and (
            schedule[end + 1] or (end + 1 < len(tank) and tank[end + 1])
        ):
            end += 1

        following = next(
            (k for k in range(end + 1, len(schedule)) if schedule[k]), len(schedule)
        )
        window = temperatures[first : following + 1]
        step = cls.ZONE_SETPOINT_STEP_C
        margin = cls.ZONE_SETPOINT_MARGIN_K

        # Strictly past the plan's: at the room's own temperature a thermostat
        # asks for nothing.
        if cooling:
            steps = math.ceil(round(min(window) / step, 6)) - 1

            if measured_c is not None:
                steps = min(steps, math.floor(round((measured_c - margin) / step, 6)))

        else:
            steps = math.floor(round(max(window) / step, 6)) + 1

            if measured_c is not None:
                steps = max(steps, math.ceil(round((measured_c + margin) / step, 6)))

        return f"{steps * step:.1f}"

    # A run heats at the controller's least, more only into solar surplus
    # (user's rule, 12 Nov 2026): the plan's own heat, re-solved every 5
    # minutes, moved the bias 24 times in 2.75 hours that afternoon, 16 of
    # them with the room unchanged - near ties at the least (3.0-3.7 kW).
    # The sun's heat moves two bias steps at least (~0.7 kW at the
    # controller's ~3.5 kW per K): one step, ~70 W of draw, is far finer than
    # the surplus itself moves. Over 28 heating-season days (20 Sep-12 Nov
    # 2026, 1-minute meter and heat pump readings, 08-17 h) two steps took
    # 8.5 bias changes a day against 13.4 at one, 1.8 of them reversed
    # within half an hour against 2.6, at the same export.
    ZONE_BIAS_DEADBAND_K = 0.2
    # The surplus the grid meter measures (its reading without the heat
    # pump's own draw) sets the sun's heat: lowered once it fell short all of
    # ZONE_BIAS_LOWER_WINDOW (its best minute; a median of 10 minutes took
    # more changes, as many reversed), raised to what held all of
    # ZONE_BIAS_RAISE_WINDOW (its worst minute) - a passing cloud moves
    # neither, the floor stores what a few minutes of import cost. A little
    # import is fine, the meter at 0 not required. The compressor takes 5-10
    # minutes to follow a step (13 Nov 2026: flow setpoint within 2 minutes,
    # +100-230 W of draw only after 10), so a shorter raise draws next to
    # nothing: only stable sun (user, 13 Nov 2026). Over 37 sunny days (20
    # Sep-12 Nov 2026, 08-17 h, the draw lagged 5 minutes) 20 and 10 minutes
    # took 4.2 changes a day against 6.7 at 10 and 5, 0.3 reversed within
    # half an hour against 1.5, for 0.13 kWh of sun a day (~1.7 ct).
    ZONE_BIAS_LOWER_WINDOW = timedelta(minutes=10)
    ZONE_BIAS_RAISE_WINDOW = timedelta(minutes=20)

    def _zone_bias(
        self,
        config: Config,
        data: MPCInput,
        result: MPCResult,
        state: State,
        k: int,
        on: bool,
        since: datetime | None,
        now: datetime,
        run_setpoint_c: float | None = None,
        least_heat_w: float = 0.0,
        min_supply_c: float = 0.0,
        max_heat_w: float = math.inf,
        overshoot: tuple[float, float] = ecodan.NO_OVERSHOOT,
    ) -> tuple[float, float | None, str]:
        """The bias to publish now, how far (K) it lies above the least where
        it asks for more (None where not), and why (for the log): for a
        heating run
        under way or handed over (step k its first), the bias at which the
        controller asks for its least, or for the heat the measured solar
        surplus buys where that is more; outside one, or without the
        readings, its least, at most 0; 0 - the controller left to its
        setpoint - while cooling or without the room or its setpoint.

        The least is the target a step below the room, so the bias follows
        the room and the setpoint at once and nothing else. The sun's heat is
        held within a run under way since `since` (see ZONE_BIAS_RAISE_WINDOW)
        and never aims past the comfort band's maximum: it is surplus stored
        in the floor, not heat the room needs.

        Against the thermostat's setpoint, which the controller follows -
        before the heat pump heats, run_setpoint_c, the room setpoint the
        blueprint gives the run as it starts: the one measured is still the
        one before (6 Nov 2026: 15 degC, the bias clamped at 2.5 K)."""

        outdoor = config.heat_pump.outdoor_temperature
        assert outdoor is not None
        building = state.measurements.building
        measured = state.measurements.heat_pump

        if data.zone_cooling:
            return 0.0, None, " | cooling, thermostat follows its setpoint"

        setpoint_c = run_setpoint_c if on and since is None else None

        if setpoint_c is None and building.setpoint:
            setpoint_c = building.setpoint[-1].value

        if setpoint_c is None or not building.zone_temperature:
            return 0.0, None, " | no room temperature or setpoint"

        # The room as the controller has it: the thermostat's last report, its
        # feedback number set within a second of each (24 Nov 2026). Not the
        # quarter hour's mean the plan measures by: in a falling room that is
        # above the last report, and a target a step below it at or above the
        # controller's room - in the cold the widened least rise, 1.3 K more
        # at 2 degC.
        reported_c = self._latest(config.building.thermostat.temperature, now)
        room_c = (
            reported_c
            if reported_c is not None
            else building.zone_temperature[-1].value
        )
        # Outside a run, or within one without the readings, the least, at
        # most 0. Not 0 with the setpoint above the room - still the run's,
        # left to it the controller heats on hard until the thermostat is
        # lowered (11 Nov 2026: 0 at the plan's end, the living room still at
        # 20.5, supply 28 -> 30.8 degC). Never above 0: at or below the room
        # the setpoint alone asks for the least, and a positive bias would add
        # to a thermostat raised by hand.
        least_k = ecodan.least_bias_k(room_c, setpoint_c)
        readings = f"room {room_c:.1f}, setpoint {setpoint_c:.1f}"

        if not on or not result.space_heat_w:
            return least_k, None, f" = minimum | no heating run | {readings}"

        step = timedelta(hours=MPCConfig().step_hours)

        # The flow measured once the heat pump has heated this run for a
        # quarter hour, as zone_supply_c takes it: before, the quarter's mean
        # holds the hot water's circuit or the pump still off. Till then the
        # plan's, the floor's last (or this) run's.
        settled = since is not None and now - since >= step
        flow_lpm = (
            measured.flow[-1].value * saved_flow_gain(self.models_path)
            if settled and measured.flow and measured.flow[-1].value > 0
            else result.zone_floor_flow_lpm[k]
            if result.zone_floor_flow_lpm
            else None
        )
        outdoor_c = self._latest(outdoor, now)

        if not (flow_lpm and outdoor_c is not None and data.zone_maximum_temperature):
            return (
                least_k,
                None,
                f" = minimum | no flow or outdoor reading | {readings}",
            )

        readings += f", flow {flow_lpm:.0f} L/min, outdoor {outdoor_c:.1f} °C"

        # The controller holds its supply at its floor (min_supply_c) however
        # low the bias asks, so over a return below it the least bias already
        # gives the floor's heat (12 Nov 2026: supply 24.0-24.5 over a 20.5
        # degC return at -0.8 and -1.0 K alike, which asked 23.9 and 23.3).
        # From the run's settled return, as the flow above.
        if settled and min_supply_c and measured.return_temperature:
            least_heat_w = max(
                least_heat_w,
                water_w_per_k(flow_lpm)
                * (min_supply_c - measured.return_temperature[-1].value),
            )

        # Logged as the heat pump's draw at the plan's COP, to set beside the
        # grid meter and its power sensor; the heat where the plan has none.
        cop = (
            result.space_heat_w[k] / result.space_electrical_w[k]
            if result.space_electrical_w and result.space_electrical_w[k] > 0
            else None
        )

        def kw(heat_w: float) -> str:
            return (
                f"{heat_w / cop / 1000:.2f} kW"
                if cop
                else f"{heat_w / 1000:.1f} kW heat"
            )

        if cop:
            readings += f", COP {cop:.1f}"

        # The sun's heat rounded down: no more than the surplus buys, nor past
        # the floor's most.
        def bias_k(heat_w: float) -> float:
            return ecodan.setpoint_bias_k(
                heat_w=heat_w,
                flow_lpm=flow_lpm,
                outdoor_c=outdoor_c,
                room_c=room_c,
                setpoint_c=setpoint_c,
                maximum_c=data.zone_maximum_temperature[k],
                least_heat_w=least_heat_w,
                round_up=False,
                overshoot=overshoot,
            )

        previous = state.schedule.building.sun_heat_w
        held = (
            previous
            if previous is not None and since is not None and previous.time >= since
            else None
        )
        held_w = held.value if held is not None else 0.0
        sun_w = held_w
        surplus = self._surplus_w(config, now)
        why = "held" if sun_w else "no sun"

        if surplus is None or not cop:
            sun_w, why = 0.0, "no surplus reading"
        else:
            # At most the compressor's own output, as the plan's (see
            # MPCOptimizer): asked for more, the controller's curve gives up to
            # ~8 kW at a supply whose lower COP draws past the surplus.
            best_w, worst_w = surplus
            note = f"surplus best {best_w:.0f} W, worst {worst_w:.0f} W"

            if (
                bias_k(min(worst_w * cop, max_heat_w))
                >= bias_k(sun_w) + self.ZONE_BIAS_DEADBAND_K - 1e-9
            ):
                sun_w, why = min(worst_w * cop, max_heat_w), f"raised, {note}"
            elif (
                bias_k(best_w * cop) <= bias_k(sun_w) - self.ZONE_BIAS_DEADBAND_K + 1e-9
            ):
                sun_w, why = min(best_w * cop, max_heat_w), f"lowered, {note}"
            else:
                why = f"{why}, {note}"

        if sun_w != held_w:
            self.state_manager.update_sun_heat(SeriesPoint(time=now, value=sun_w))

        plan = f"plan {kw(result.space_heat_w[k])}"

        # Past the band's maximum the target falls below the room, which
        # asks for no less than the least.
        bias = max(bias_k(sun_w), least_k)

        # At the least bias the heat pump gives its least (see
        # ecodan.least_heat_w).
        if bias == least_k:
            asked = f"minimum (~{kw(least_heat_w)})"
        else:
            asked = f"sun {kw(sun_w)}"

        return (
            bias,
            None if bias == least_k else round(bias - least_k, 1),
            f" = {asked} | {why} | {plan} | {readings}",
        )

    def publish_zone(
        self,
        result: MPCResult,
        times: list[datetime],
        state: State,
        config: Config,
        data: MPCInput | None,
        heat_pump_state: list[SeriesPoint],
        now: datetime,
        floor_circuit: FloorCircuitModel | None = None,
        space_cop: HeatPumpCOPModel | None = None,
    ) -> None:
        """Writes the plan's floor decision to Home Assistant, as publish_dhw
        does the hot water's: on/off for the quarter hour running now, the
        start of the run under way or the next one planned, the room setpoint
        the thermostat is to have now - the run's while one is under way (see
        zone_setpoint_c), the comfort band's edge between runs - and the
        supply setpoint while a run is under way (see zone_supply_c).

        All four 'unknown' where the zone cannot be planned at all: nothing
        then for an automation to act on.
        The supply 'unknown' outside a run too.
        """

        status = start = setpoint = room = "unknown"
        # The rest's thermostats' setpoint (see
        # BuildingConfig.rest_temperature), only with that minimum set: the
        # minimum while a heating run is served, the idle setpoint otherwise -
        # also where the zone cannot be planned.
        minimum_c = config.building.rest_temperature
        rest_c = config.building.rest_idle_temperature
        published = None
        bias: float | None = None
        raise_bias: float | None = None
        bias_reason = " | zone not planned"

        if data is not None and result.space_schedule:
            schedule = result.space_schedule
            running = schedule[0] == 1
            states = config.heat_pump.states
            since = self.running_since(
                heat_pump_state,
                states.cooling if data.zone_cooling else states.heating,
            )
            first = next((k for k, on in enumerate(schedule) if on), None)
            # The tank's block under way and the zone's run planned straight
            # after it: on from the tank's start, so the heat pump goes from
            # the hot water straight on to the floor - the hot water comes
            # first, it is not cut short for heat (19 hand-overs 18 Oct-6 Nov
            # 2026 with the thermostat asking throughout, runs to 74 minutes).
            # Off until the tank's last quarter hour, a tank done sooner than
            # planned stopped the heat pump and started it again for the zone,
            # a start the plan does not make: it counts the hand-over as one
            # run. Heating only: the heat pump stops to reverse between cooling
            # and the tank anyway.
            tank = result.schedule
            tank_end = next((j for j, on in enumerate(tank) if not on), len(tank))
            hand_over = (
                not running
                and not data.zone_cooling
                and bool(tank)
                and tank[0] == 1
                and tank_end < len(schedule)
                and schedule[tank_end] == 1
            )
            # The step whose supply the run is given: its first, after the
            # tank's when handed over. Handed over the run is set up - its
            # setpoints and bias - but on only from its own start, which the
            # status and start say.
            k = tank_end if hand_over else 0
            serving = running or hand_over
            status = "on" if running else "off"

            if minimum_c is not None and serving and not data.zone_cooling:
                rest_c = minimum_c

            if first is not None:
                start = (
                    since if running and since is not None else times[first]
                ).isoformat()

            # The room setpoint the thermostat is given for that run, which
            # asks the heat pump for heat while the room is below it: what the
            # run warms the room to in the plan, up to the next run - after it
            # too, as the screed gives its heat to the room for hours - and,
            # above the room as measured. Without that a run that heats the
            # floor for later, the room already as warm as the plan has it,
            # asked for nothing (real plan, 25 Oct 2026: 19.8 degC against a
            # room at 19.82). Status says when it ends. Between runs the
            # comfort band's edge now, so the thermostat asks for heat (cold)
            # only where the room passed what the plan allows:
            # left at a run's setpoint the heat pump ran on 20-75 minutes past
            # the plan's end (3-5 Nov 2026). Inside the band, on its step.
            band = (
                data.zone_maximum_temperature
                if data.zone_cooling
                else data.zone_minimum_temperature
            )

            under_way = hand_over or (running and since is not None)

            if serving and first is not None and result.zone_temperatures:
                room = self.zone_setpoint_c(
                    schedule,
                    first,
                    result.zone_temperatures,
                    (
                        state.measurements.building.zone_temperature[-1].value
                        if state.measurements.building.zone_temperature
                        else None
                    ),
                    data.zone_cooling,
                    tank,
                )
                # Held within a run under way or handed over: never short of
                # the thermostat's setpoint, which the blueprint only raises
                # then - a replan lowering it changes nothing there (7 Nov
                # 2026: 20.0 and 20.5 in turn, the thermostat at 21), and the
                # bias, set against the published one until the floor heats,
                # aimed past the room (13 Nov 2026: 20.0 and 20.5 in turn
                # through the tank's run, the thermostat at 20.5, at the
                # hand-over the target 0.46 K above the room).
                measured = state.measurements.building.setpoint

                if under_way and measured:
                    held = (min if data.zone_cooling else max)(
                        float(room), measured[-1].value
                    )
                    room = f"{held:.1f}"
            elif not serving and band:
                step = self.ZONE_SETPOINT_STEP_C
                within = math.ceil if data.zone_cooling else math.floor
                room = f"{within(round(band[0] / step, 6)) * step:.1f}"

            if config.heat_pump.auto_adaptive:
                bias, raise_bias, bias_reason = self._zone_bias(
                    config,
                    data,
                    result,
                    state,
                    k,
                    serving,
                    since if running else None,
                    now,
                    float(room) if room != "unknown" else None,
                    # The compressor's least heat into the floor this step, as
                    # the plan has it (see domain.ecodan.setpoint_bias_k), the
                    # controller's least supply, and the most heat the floor's
                    # runs have moved.
                    *(
                        (
                            result.space_least_heat_w[k]
                            if result.space_least_heat_w
                            else 0.0,
                            floor_circuit.min_supply_c,
                            result.space_most_heat_w[k]
                            if result.space_most_heat_w
                            else math.inf,
                        )
                        if floor_circuit is not None
                        else (0.0, 0.0, math.inf)
                    ),
                    space_cop.supply_overshoot
                    if space_cop is not None
                    else ecodan.NO_OVERSHOOT,
                )

            if serving and result.space_supply_c:
                measured = state.measurements.heat_pump
                step = timedelta(hours=MPCConfig().step_hours)
                settled = since is not None and now - since >= step
                previous = state.schedule.building.supply_setpoint
                published = self.zone_supply_c(
                    planned_c=result.space_supply_c[k],
                    heat_w=result.space_heat_w[k],
                    return_c=(
                        measured.return_temperature[-1].value
                        if settled and measured.return_temperature
                        else None
                    ),
                    flow_lpm=(
                        measured.flow[-1].value * saved_flow_gain(self.models_path)
                        if settled and measured.flow
                        else None
                    ),
                    minimum_c=(
                        data.zone_supply_minimum_c[k]
                        if data.zone_supply_minimum_c
                        else None
                    ),
                    previous_c=(
                        previous.value
                        if previous is not None
                        and since is not None
                        and previous.time >= since
                        else None
                    ),
                    cooling=data.zone_cooling,
                    overshoot=(
                        space_cop.supply_overshoot
                        if space_cop is not None
                        else ecodan.NO_OVERSHOOT
                    ),
                )
                setpoint = str(published)

        self.state_manager.update_supply_setpoint(
            SeriesPoint(time=now, value=published) if published is not None else None
        )

        self.home_assistant.set_state(
            self.ZONE_SETPOINT_ENTITY,
            room,
            {
                "friendly_name": "Home Optimizer zone setpoint",
                "device_class": "temperature",
                "unit_of_measurement": "°C",
            },
        )

        if minimum_c is not None:
            self.home_assistant.set_state(
                self.ZONE_REST_SETPOINT_ENTITY,
                f"{rest_c:.1f}",
                {
                    "friendly_name": "Home Optimizer zone rest setpoint",
                    "device_class": "temperature",
                    "unit_of_measurement": "°C",
                },
            )
        self.home_assistant.set_state(
            self.ZONE_SUPPLY_ENTITY,
            setpoint,
            {
                "friendly_name": "Home Optimizer zone supply",
                "device_class": "temperature",
                "unit_of_measurement": "°C",
            },
        )
        # The status after the setpoints: the blueprint acts on its change at
        # once and reads them then - before, a run's start read the comfort
        # band's edge still published between runs (15 Nov 2026: started at
        # 15 degC, the run's 19 a moment later).
        self.home_assistant.set_state(
            self.ZONE_START_ENTITY,
            start,
            {"friendly_name": "Home Optimizer zone start", "device_class": "timestamp"},
        )
        self.home_assistant.set_state(
            self.ZONE_STATUS_ENTITY,
            status,
            {"friendly_name": "Home Optimizer zone status"},
        )

        if config.heat_pump.auto_adaptive:
            text = f"{bias:.1f}" if bias is not None else "unknown"
            self.home_assistant.set_state(
                self.ZONE_BIAS_ENTITY,
                text,
                {
                    "friendly_name": "Home Optimizer zone bias",
                    "unit_of_measurement": "°C",
                    # How far (K) the bias lies above the least where it asks
                    # for more - the sun's heat now, whatever else may later -
                    # for a writer that sets the least itself on each of the
                    # thermostat's reports and adds this (None: the least).
                    # Above the least, not as a bias: the controller's heat
                    # follows the target's distance from the room, which the
                    # least moves with between the add-on's 5-minute plans.
                    "raise_bias": raise_bias,
                },
            )
            # After the sensors, before the plan's runs (see log_day_costs).
            logger.info("Zone bias %s K%s", text, bias_reason)

    def _dhw_setpoint_c(self, config: Config, now: datetime) -> float | None:
        """The heat pump's DHW setpoint now (deg C), None without a reading."""

        return self._latest(config.heat_pump.boiler.setpoint, now)

    def _last_reading(
        self, reference: SensorReference, now: datetime
    ) -> tuple[datetime, float] | None:
        """A room thermometer's last reading and when it last held, None
        without one in the day before now (a thermostat that stopped
        reporting).

        A thermostat reports on a fixed interval, but a reading is recorded
        only when it changes: up to two hours apart for a steady room (real
        data, 15-16 Nov 2026), which in the hour before now alone came and
        went between replans, and the plan with its loops. The most common
        gap between its records is that interval (30 minutes for each of the
        rooms' Danfoss thermostats, over a day and a week alike; the shorter
        ones are reports between, a setpoint changed), so an unchanged reading
        still held at its last report on that grid - some 0.07 K of a run's
        rise before now at most. A single record in a day is a room that
        held it all day."""

        frame = self.loader.load(
            DatasetBuilder()
            .timeseries("value", reference, aggregation="last", interval="1m")
            .build(),
            now - timedelta(days=1),
            now,
        )

        if frame.empty or "value" not in frame:
            return None

        readings = frame.assign(
            value=pd.to_numeric(frame["value"], errors="coerce")
        ).dropna(subset=["value"])

        if readings.empty:
            return None

        times = pd.to_datetime(readings["time"])
        recorded_at = times.iloc[-1].to_pydatetime()
        value = float(readings["value"].iloc[-1])

        if len(times) < 2:
            return now, value

        interval = times.diff().dropna().dt.round("1min").mode().iloc[0]
        reports = (now - recorded_at) // interval.to_pytimedelta()

        return recorded_at + reports * interval.to_pytimedelta(), value

    def _latest(self, reference: SensorReference, now: datetime) -> float | None:
        """A sensor's last reading in the quarter hour before now, None without."""

        frame = self.loader.load(
            DatasetBuilder()
            .timeseries(
                "value", reference, aggregation="last", interval="15m", fill="previous"
            )
            .build(),
            now - timedelta(minutes=15),
            now,
        )
        readings = pd.to_numeric(
            frame.get("value", pd.Series(dtype=float)), errors="coerce"
        ).dropna()

        return float(readings.iloc[-1]) if not readings.empty else None

    def _surplus_w(self, config: Config, now: datetime) -> tuple[float, float] | None:
        """The solar surplus the heat pump had (W), at least 0: its own draw
        less the grid meter's, per minute - solar less the rest of the house -
        at its best minute of ZONE_BIAS_LOWER_WINDOW and its worst of
        ZONE_BIAS_RAISE_WINDOW. None without readings."""

        frame = self.loader.load(
            DatasetBuilder()
            .timeseries(
                "grid", config.grid, aggregation="mean", interval="1m", fill="previous"
            )
            .timeseries(
                "heat_pump",
                config.heat_pump.power,
                aggregation="mean",
                interval="1m",
                fill="previous",
            )
            .build(),
            now - self.ZONE_BIAS_RAISE_WINDOW,
            now,
        )
        # Beyond the sun the rest of the house's draw is not the heat pump's
        # to make up (as optimizer.surplus_scenarios).
        surplus = (
            pd.to_numeric(
                frame.get("heat_pump", pd.Series(dtype=float)), errors="coerce"
            )
            - pd.to_numeric(frame.get("grid", pd.Series(dtype=float)), errors="coerce")
        ).clip(lower=0.0)
        recent = surplus[
            pd.to_datetime(frame["time"], utc=True) >= now - self.ZONE_BIAS_LOWER_WINDOW
        ].dropna()

        if recent.empty:
            return None

        return float(recent.max()), float(surplus.min())

    @staticmethod
    def tank_level(
        tank_c: float,
        mains_c: float,
        setpoint_c: float | None,
        volume_l: float,
        drawn_today_j: float,
    ) -> tuple[float | None, dict[str, float]]:
        """What the tank holds, for its SoC sensor: the share of a tank at its
        setpoint (%, at most 100; None without a setpoint above the mains),
        and as attributes the heat above the mains water (kWh) - what tapping
        can take out, every litre replaced from the mains - and the heat drawn
        today (kWh). Heat, not litres: litres of mixed tap water rest on a tap
        temperature assumed, and the tank's own water leaves at a temperature
        that falls as it empties."""

        heat_capacity_j_per_k = water_j_per_k(volume_l)
        above_mains_k = max(tank_c - mains_c, 0.0)
        soc = (
            round(min(100.0 * above_mains_k / (setpoint_c - mains_c), 100.0), 1)
            if setpoint_c is not None and setpoint_c > mains_c
            else None
        )

        return soc, {
            "available_kwh": round(above_mains_k * heat_capacity_j_per_k / 3.6e6, 2),
            "drawn_today_kwh": round(drawn_today_j / 3.6e6, 2),
        }

    def publish_dhw(
        self,
        result: MPCResult,
        times: list[datetime],
        thermal_model: BoilerThermalModel | None = None,
        tank_level: tuple[float | None, dict[str, float]] | None = None,
    ) -> None:
        """Writes the plan's hot water decision to Home Assistant: on/off for the
        quarter hour running now, and the start and SWW setpoint of the next
        planned run (the current one if it is heating now, 'unknown' without
        any); and the tank's level (see tank_level()) where given.

        The heat pump heats until its setpoint and stops by itself; the heat
        left in the plate exchanger and the loops then still mixes through, and the
        tank settles setpoint_overshoot_k above the setpoint (real data: median
        1.75 K). The plan counts that heat - a run it plans ends that much above
        what its targets need (see MPCOptimizer) - so the setpoint is the run's
        planned end less it: the setpoint its targets need, and the tank ends
        where the plan has it. That margin above the need stays on purpose: it
        absorbs a tap or loss forecast that turns out worse, where planning the
        run to end exactly on target made every replan that saw a fraction of a
        degree short start another run. Rounded to the heat pump's nearest half
        degree, at most a quarter degree below the need (replayed on 14 real
        runs, 12-26 September 2026: no afternoon top-up). Not below the heat
        pump's own limit: a run the booster finishes ends on its thermostat.
        """

        schedule = result.schedule
        heating_now = bool(schedule) and schedule[0] == 1
        start = next((k for k, on in enumerate(schedule) if on), None)
        next_start = "unknown"
        setpoint = "unknown"

        if start is not None:
            end = start
            while end + 1 < len(schedule) and schedule[end + 1]:
                end += 1

            end_temperature = result.temperatures[min(end + 1, len(schedule) - 1)]
            overshoot_k = thermal_model and thermal_model.setpoint_overshoot_k
            limit_c = thermal_model and thermal_model.heat_pump_max_tank_temperature_c

            if overshoot_k and (limit_c is None or end_temperature <= limit_c):
                end_temperature -= overshoot_k

            next_start = times[start].isoformat()
            setpoint = str(math.floor(round(2 * end_temperature, 2) + 0.5) / 2)

        if tank_level is not None:
            soc, attributes = tank_level
            self.home_assistant.set_state(
                self.DHW_SOC_ENTITY,
                "unknown" if soc is None else str(soc),
                {
                    "friendly_name": "Home Optimizer DHW SoC",
                    "unit_of_measurement": "%",
                    "state_class": "measurement",
                    **attributes,
                },
            )

        self.home_assistant.set_state(
            self.DHW_START_ENTITY,
            next_start,
            {"friendly_name": "Home Optimizer DHW start", "device_class": "timestamp"},
        )
        self.home_assistant.set_state(
            self.DHW_SETPOINT_ENTITY,
            setpoint,
            {
                "friendly_name": "Home Optimizer DHW setpoint",
                "device_class": "temperature",
                "unit_of_measurement": "°C",
            },
        )
        # Last: the blueprint sets the heat pump to the setpoint as the
        # status turns on (see publish_zone).
        self.home_assistant.set_state(
            self.DHW_STATUS_ENTITY,
            "on" if heating_now else "off",
            {"friendly_name": "Home Optimizer DHW status"},
        )
