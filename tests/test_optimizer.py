import dataclasses
import itertools
import time
from dataclasses import replace
from types import SimpleNamespace

import highspy
import numpy as np
import pyomo.environ as pyo
import pytest
from pyomo.contrib.appsi.base import TerminationCondition
from pyomo.contrib.appsi.solvers.highs import Highs

from domain import ecodan
from domain.dynamics import discretize_zoh
from domain.models import (
    TANK_SENSOR_RESOLUTION_K,
    BoilerThermalModel,
    BuildingThermalModel,
    FloorCircuitModel,
    HeatPumpCOPModel,
)
from domain.mpc import MPCConfig, MPCInput, MPCResult
from domain.physics import (
    CP_WATER_J_PER_KG_K,
    RHO_WATER_KG_PER_L,
    ZONE_SLAB_STATES,
    floor_circuit_conductance_w_per_k,
    lumped_tank_state_space,
    mains_water_temperature_c,
    tank_sensor_temperatures,
    zone_observation,
    zone_observations,
    zone_size,
    zone_state_space,
)
from features import optimizer as optimizer_module
from features.optimizer import (
    MIP_ABSOLUTE_GAP_EUR,
    PLAN_HOLD_EUR,
    W_PER_KW,
    MPCOptimizer,
    TankPlan,
    plan_tank,
    surplus_scenarios,
)

# How far below its target the plan may leave the tank (K): within the
# target's band a few hundredths to a tenth of a degree costs less than the
# heat (see MPCConfig.weight_tank_target_eur_per_k2h), and the setpoint goes out
# rounded to the heat pump's half degree anyway.
TARGET_TOLERANCE_K = 0.25

THERMAL_MODEL = BoilerThermalModel(
    volume_l=200.0,
    ua_w_per_k=0.35,
    q_in_nominal_w=3700.0,
)

# The least heat a zone run moves (W): the compressor at the speed it holds,
# the same whatever the speed line's inputs (see ecodan.least_heat_w).
LEAST_W = 1500.0
COP_MODEL = HeatPumpCOPModel(
    eta_carnot=0.5,
    delta_t_cond=5.0,
    delta_t_evap=10.0,
    q_th_at_power_fit_low_w=3000.0,
    q_th_at_power_fit_high_w=5000.0,
    speed_heat_w=(LEAST_W, 0.0, 0.0, 0.0),
    held_speed_outdoor_c=(0.0,),
    held_speed_hz=(30.0,),
)


def _tank_heat(cop, at_zero_w: float, per_k_w: float = 0.0):
    """cop with hot water's heat at_zero_w + per_k_w * T outdoor (W): its map
    at the 60 Hz it holds and its power lines are given at, the floor's least
    heat half of it (at 30 Hz)."""

    return replace(
        cop,
        speed_heat_w=(0.0, at_zero_w / 60.0, 0.0, per_k_w / 60.0),
        speed_outdoor_c=(0.0,),
        speed_hz=(60.0,),
        reference_speed_hz=60.0,
    )


# Solar rising to a midday peak then falling, 24 steps of 15 minutes (6 hours).
_SOLAR_MIDDAY_W = [500, 1000, 2000, 3000, 3500, 3000, 2000, 1000, 500, 0.0]
# Own sun is only cheaper than the grid where exporting it earns less than
# importing costs; the tests about following the sun are about that case.
NO_EXPORT = MPCConfig(export_price_eur_per_kwh=0.0)


SOLAR_FORECAST_W = [0.0] * 8 + _SOLAR_MIDDAY_W + [0.0] * 6


def _make_input(**overrides) -> MPCInput:
    defaults = dict(
        solar_forecast_w=SOLAR_FORECAST_W,
        ambient_temperature=20.0,
        current_temp_top=30.0,
        current_temp_bottom=28.0,
        boiler_on_current=False,
        target_temperature_top=(10.0,) * len(SOLAR_FORECAST_W),
    )
    defaults.update(overrides)
    return MPCInput(**defaults)


def test_schedules_heating_during_solar_peak_when_sufficient():
    """Regression test for the stated goal: with no draw-off requirement except a
    45 degC deadline that solar alone can satisfy, the optimizer must run the
    boiler during the solar peak (not before, not after) and must not run once
    the target is met - a real bug (see test_boiler_can_turn_off_after_target)
    once made it impossible to ever stop heating once started.
    """

    target = [10.0] * len(SOLAR_FORECAST_W)
    target[18] = 45.0

    data = _make_input(target_temperature_top=tuple(target))

    optimizer = MPCOptimizer(THERMAL_MODEL, MPCConfig())
    result = optimizer.solve(data)

    on_steps = [k for k, v in enumerate(result.schedule) if v == 1]

    assert len(on_steps) > 0
    # The solar peak is at index 12; heating must overlap it, not happen only
    # long before or after it.
    assert min(on_steps) <= 14
    assert max(on_steps) < 18  # done heating before the deadline check

    # The requirement is actually met.
    assert result.temperatures[18] >= 45.0 - 1e-6

    # It must not keep heating past the point the target is satisfied and
    # exceeded (that would just waste money for no benefit).
    assert result.schedule[-1] == 0


def test_boiler_can_turn_off_after_reaching_target():
    """Regression test for a real bug: an equality startup constraint
    (compressor_start[k] == boiler_on[k] - boiler_on[k-1]) forces compressor_start to -1
    on every stop event, which is infeasible against its own binary domain -
    making any schedule that ever turns the boiler back off unsolvable, so the
    optimizer was forced to keep it on forever once started. A schedule that
    turns on, then off again, must be achievable.
    """

    target = [10.0] * len(SOLAR_FORECAST_W)
    target[10] = 40.0  # an early, modest requirement well before the horizon ends

    data = _make_input(target_temperature_top=tuple(target))

    optimizer = MPCOptimizer(THERMAL_MODEL, MPCConfig())
    result = optimizer.solve(data)

    # Must turn off again at some point after turning on - not stay on for the
    # rest of the horizon once started.
    assert 0 in result.schedule
    assert 1 in result.schedule

    first_on = result.schedule.index(1)
    later_off = any(v == 0 for v in result.schedule[first_on:])
    assert later_off


def test_tap_forecast_adds_an_additional_heat_sink_to_the_temperature_trajectory():
    """The tap-draw forecast (see MPCInput.tap_forecast_w) must genuinely affect
    the predicted temperature trajectory as an additional heat sink on top of
    passive UA loss, not just be accepted and ignored.
    """

    low_target = (10.0,) * len(SOLAR_FORECAST_W)
    no_sun = [0.0] * len(SOLAR_FORECAST_W)
    optimizer = MPCOptimizer(THERMAL_MODEL, MPCConfig())

    baseline = optimizer.solve(
        _make_input(solar_forecast_w=no_sun, target_temperature_top=low_target)
    )

    with_draws = optimizer.solve(
        _make_input(
            solar_forecast_w=no_sun,
            target_temperature_top=low_target,
            # Small enough that the resulting drop stays well above the 10 degC
            # floor (starting ~29 degC) - isolates the tap term's effect on the
            # trajectory without also triggering a heating-decision difference.
            tap_forecast_w=(300.0,) * len(SOLAR_FORECAST_W),
        )
    )

    # The target is already below the starting temperature, so the boiler need
    # not run at all either way - this isolates the tap term's effect on the
    # simulated trajectory from any heating-decision difference.
    assert baseline.schedule == with_draws.schedule
    assert all(v == 0 for v in baseline.schedule)
    assert all(
        with_draws.temperatures[k] < baseline.temperatures[k] - 1e-6
        for k in range(1, len(SOLAR_FORECAST_W))
    )


def test_tap_forecast_can_force_additional_heating_before_a_deadline():
    """A large forecasted draw between the last heating opportunity and a
    deadline must force the optimizer to heat more than it would without it -
    the entire point of making tap usage visible to planning.
    """

    target = [10.0] * len(SOLAR_FORECAST_W)
    target[18] = 45.0

    optimizer = MPCOptimizer(THERMAL_MODEL, MPCConfig())
    baseline = optimizer.solve(_make_input(target_temperature_top=tuple(target)))

    tap_forecast = [0.0] * len(SOLAR_FORECAST_W)
    for k in range(13, 18):
        tap_forecast[k] = 5000.0

    with_draw = optimizer.solve(
        _make_input(
            target_temperature_top=tuple(target),
            tap_forecast_w=tuple(tap_forecast),
        )
    )

    assert with_draw.temperatures[18] >= 45.0 - TARGET_TOLERANCE_K
    assert sum(with_draw.schedule) > sum(baseline.schedule)


def test_thermal_dynamics_matches_manual_discretization():
    """The pyomo thermal_dynamics constraints must reproduce exactly the same
    trajectory as directly calling discretize_zoh with the lumped state-space -
    verifies the MPC's own dynamics formulation against the shared physics
    utility, independent of the solver's optimization behavior.
    """

    data = _make_input(boiler_on_current=True)

    # Minimum runtime of 1 so an arbitrary short on/off pattern doesn't conflict
    # with the (unrelated) scheduling constraint this test isn't exercising.
    optimizer = MPCOptimizer(THERMAL_MODEL, MPCConfig(compressor_min_runtime_steps=1))
    model = optimizer._build_model(data)

    # Force a known, arbitrary on/off pattern and re-derive T by hand - one that
    # stays below the tank's (default) maximum, which is not what is tested here.
    pattern = [1, 1, 0, 0, 0, 0] * 4
    pattern = pattern[: len(SOLAR_FORECAST_W)]

    for k, v in enumerate(pattern):
        model.boiler_on[k].fix(v)
        # Heat input is continuous (the compressor modulates), so fix it to the
        # nominal output this test re-derives by hand.
        model.q_heat_pump_kw[k].fix(
            THERMAL_MODEL.q_in_nominal_w / W_PER_KW if v else 0.0
        )

    from pyomo.contrib.appsi.solvers.highs import Highs

    results = Highs().solve(model)

    from pyomo.contrib.appsi.base import TerminationCondition

    assert results.termination_condition == TerminationCondition.optimal

    import pyomo.environ as pyo

    solved_T = [pyo.value(model.T[k]) for k in range(len(pattern))]

    a, b = lumped_tank_state_space(
        THERMAL_MODEL.volume_l,
        THERMAL_MODEL.ua_w_per_k,
    )
    a_d, b_d = discretize_zoh(a, b, MPCConfig().step_hours * 3600.0)

    expected_T = [(data.current_temp_top + data.current_temp_bottom) / 2.0]
    for k in range(len(pattern) - 1):
        q_in = THERMAL_MODEL.q_in_nominal_w if pattern[k] else 0.0
        next_t = (
            a_d[0, 0] * expected_T[-1]
            + b_d[0, 0] * data.ambient_temperature
            + b_d[0, 1] * q_in
        )
        expected_T.append(float(next_t))

    assert np.allclose(solved_T, expected_T, atol=1e-6)


def test_minimum_runtime_is_respected():
    target = [10.0] * len(SOLAR_FORECAST_W)
    target[10] = 40.0

    config = MPCConfig(compressor_min_runtime_steps=4)
    data = _make_input(target_temperature_top=tuple(target))

    optimizer = MPCOptimizer(THERMAL_MODEL, config)
    result = optimizer.solve(data)

    schedule = result.schedule
    k = 0
    while k < len(schedule):
        if schedule[k] == 1 and (k == 0 or schedule[k - 1] == 0):
            run_length = 0
            j = k
            while j < len(schedule) and schedule[j] == 1:
                run_length += 1
                j += 1
            assert run_length >= config.compressor_min_runtime_steps or j == len(
                schedule
            )
            k = j
        else:
            k += 1


def test_the_heat_pump_stays_off_for_a_while_after_a_run():
    """Two targets a few steps apart: the second must be served by the same run
    or a later one, never by a second run within the pause (see
    MPCConfig.heat_pump_min_off_steps)."""

    target = [10.0] * len(SOLAR_FORECAST_W)
    target[8] = 40.0
    target[12] = 45.0

    config = MPCConfig(heat_pump_min_off_steps=4, compressor_min_runtime_steps=1)
    result = MPCOptimizer(THERMAL_MODEL, config).solve(
        _make_input(target_temperature_top=tuple(target))
    )

    schedule = result.schedule
    off_steps = 0

    for k, on in enumerate(schedule):
        if on and k > 0 and schedule[k - 1] == 0:
            assert off_steps >= config.heat_pump_min_off_steps
        off_steps = 0 if on else off_steps + 1


def test_no_run_starts_before_the_pause_since_the_last_one_has_passed():
    """The pause counts from the last real run, not from the horizon's start:
    with half of it gone, only the remaining steps stay off."""

    target = [10.0] * len(SOLAR_FORECAST_W)
    target[6] = 45.0

    config = MPCConfig(heat_pump_min_off_steps=4, compressor_min_runtime_steps=1)
    optimizer = MPCOptimizer(THERMAL_MODEL, config)
    data = _make_input(
        target_temperature_top=tuple(target),
        idle_elapsed_hours=0.5,  # two of the four steps have passed
    )

    schedule = optimizer.solve(data).schedule

    assert schedule[:2] == (0, 0)
    assert any(schedule[2:])


def test_identical_solar_band_matches_planning_on_p50_alone():
    """With p10 = p50 = p90 the expected-cost objective must reduce exactly to
    the single-scenario one (the weights sum to 1) - the band only changes the
    plan when it actually carries uncertainty.
    """

    target = [10.0] * len(SOLAR_FORECAST_W)
    target[18] = 45.0
    optimizer = MPCOptimizer(THERMAL_MODEL, MPCConfig())

    on_p50 = optimizer.solve(_make_input(target_temperature_top=tuple(target)))
    with_band = optimizer.solve(
        _make_input(
            target_temperature_top=tuple(target),
            solar_p10_w=tuple(SOLAR_FORECAST_W),
            solar_p90_w=tuple(SOLAR_FORECAST_W),
        )
    )

    # The solver stops within MIP_ABSOLUTE_GAP_EUR of the optimum, so where
    # plans lie that close together either may come back.
    assert with_band.objective_value == pytest.approx(
        on_p50.objective_value, abs=MIP_ABSOLUTE_GAP_EUR
    )


def test_uncertain_solar_window_loses_to_a_certain_one_with_less_p50():
    """The reason for costing grid import as an expectation: a window whose
    p50 covers the heat pump but whose p10 does not is, on average, more
    expensive than a window with a bit less but certain sun. Planning on p50
    alone picks the uncertain window; the scenario objective must pick the
    certain one.
    """

    horizon = 24
    certain = range(4, 9)
    uncertain = range(12, 17)

    p10, p50, p90 = ([0.0] * horizon for _ in range(3))
    for k in certain:
        p10[k] = p50[k] = p90[k] = 2500.0  # 500 W short of the 3 kW heat pump
    for k in uncertain:
        p10[k], p50[k], p90[k] = 0.0, 3500.0, 7000.0

    target = [10.0] * horizon
    target[20] = 45.0

    optimizer = MPCOptimizer(THERMAL_MODEL, NO_EXPORT)
    common = dict(solar_forecast_w=p50, target_temperature_top=tuple(target))

    on_p50 = optimizer.solve(_make_input(**common))
    with_band = optimizer.solve(
        _make_input(**common, solar_p10_w=tuple(p10), solar_p90_w=tuple(p90))
    )

    # Compare where each plan puts its heating rather than expecting one window
    # to be skipped entirely.
    def steps_in(result, window):
        return sum(result.schedule[k] for k in window)

    assert steps_in(on_p50, uncertain) > steps_in(on_p50, certain)
    assert steps_in(with_band, certain) > steps_in(with_band, uncertain)
    assert with_band.temperatures[20] >= 45.0 - 1e-6


def test_validate_input_rejects_a_solar_band_of_the_wrong_length():
    optimizer = MPCOptimizer(THERMAL_MODEL, MPCConfig())

    with pytest.raises(ValueError):
        optimizer.solve(_make_input(solar_p10_w=(0.0, 0.0), solar_p90_w=(0.0, 0.0)))

    with pytest.raises(ValueError):
        optimizer.solve(_make_input(solar_p10_w=tuple(SOLAR_FORECAST_W)))


def test_baseload_takes_its_share_of_the_sun_first():
    """Only solar beyond the rest of the house's own draw is available to the
    heat pump: with a baseload as large as the solar forecast, heating costs the
    same as with no sun at all."""

    target = [10.0] * len(SOLAR_FORECAST_W)
    target[18] = 45.0
    optimizer = MPCOptimizer(THERMAL_MODEL, MPCConfig())

    no_sun = optimizer.solve(
        _make_input(
            solar_forecast_w=[0.0] * len(SOLAR_FORECAST_W),
            target_temperature_top=tuple(target),
        )
    )
    all_sun_used_by_the_house = optimizer.solve(
        _make_input(
            target_temperature_top=tuple(target),
            baseload_forecast_w=tuple(SOLAR_FORECAST_W),
        )
    )

    assert all_sun_used_by_the_house.objective_value == pytest.approx(
        no_sun.objective_value
    )


def test_validate_input_rejects_a_baseload_forecast_of_the_wrong_length():
    data = _make_input(baseload_forecast_w=(0.0,))

    with pytest.raises(ValueError, match="baseload_forecast_w"):
        MPCOptimizer(THERMAL_MODEL, MPCConfig()).solve(data)


MAX_TANK_C = 60.0
LIMITED_MODEL = dataclasses.replace(THERMAL_MODEL, max_tank_temperature_c=MAX_TANK_C)


def test_planning_never_heats_above_the_tank_maximum():
    """A target above the tank's identified maximum cannot be met by heating past
    it - that shortfall belongs in the slack, not in an impossible plan."""

    target = [10.0] * len(SOLAR_FORECAST_W)
    target[18] = MAX_TANK_C + 10.0

    result = MPCOptimizer(LIMITED_MODEL, MPCConfig()).solve(
        _make_input(target_temperature_top=tuple(target))
    )

    assert max(result.temperatures) <= MAX_TANK_C + 1e-6
    assert any(result.schedule)


def test_a_tank_hotter_than_the_maximum_is_simply_not_heated():
    """A tank above the maximum (e.g. after a manual legionella cycle) must leave
    the plan solvable."""

    result = MPCOptimizer(LIMITED_MODEL, MPCConfig()).solve(
        _make_input(current_temp_top=65.0, current_temp_bottom=65.0)
    )

    assert not any(result.schedule)


def _running_run_input(elapsed_hours: float) -> MPCInput:
    """A run in progress that is not needed (target already met, no sun), so
    stopping it would be cheapest."""

    return _make_input(
        solar_forecast_w=[0.0] * len(SOLAR_FORECAST_W),
        current_temp_top=40.0,
        current_temp_bottom=40.0,
        boiler_on_current=True,
        compressor_elapsed_hours=elapsed_hours,
    )


def test_a_run_just_started_keeps_heating_until_its_minimum_runtime():
    config = MPCConfig()
    result = MPCOptimizer(THERMAL_MODEL, config).solve(_running_run_input(0.1))

    assert result.schedule[: config.compressor_min_runtime_steps] == (1, 1)


def test_a_run_under_way_keeps_the_compressor_from_the_zone_planned_there():
    """The previous plan had the zone where the tank has since started: the
    tank's plan around those runs finishes its own run first."""

    tank = MPCOptimizer(THERMAL_MODEL, MPCConfig())._tank_setting(
        _running_run_input(0.1)
    )
    zone_on = [1] * 4 + [0] * (tank.num_steps - 4)

    plan = plan_tank(tank, zone_on)

    assert tank.running_steps > 0
    assert all(plan.heat_pump_w[: tank.running_steps])


def test_a_run_past_its_minimum_runtime_may_stop():
    result = MPCOptimizer(THERMAL_MODEL, MPCConfig()).solve(_running_run_input(1.0))

    assert result.schedule[0] == 0


def test_a_run_past_its_minimum_runtime_is_finished_not_split():
    """A run under way heats for a later target: it goes on until it has,
    rather than stopping - for the zone, or for sun later on - and heating
    the same target in a second block (real data, 25 Oct 2026)."""

    num_steps = len(SOLAR_FORECAST_W)
    target = [10.0] * (num_steps - 2) + [45.0] * 2
    tank = MPCOptimizer(THERMAL_MODEL, MPCConfig())._tank_setting(
        _make_input(
            current_temp_top=31.0,
            current_temp_bottom=30.0,
            boiler_on_current=True,
            compressor_elapsed_hours=0.6,
            target_temperature_top=tuple(target),
        )
    )
    alone = plan_tank(tank)
    around_zone = plan_tank(tank, [1, 1] + [0] * (num_steps - 2))

    assert tank.running_steps == 0
    assert _blocks([int(w > 0) for w in alone.heat_pump_w]) == 1
    assert alone.heat_pump_w[0] > 0
    assert not any(around_zone.heat_pump_w[: num_steps - 2])


def test_a_run_under_way_with_no_target_left_today_leaves_tomorrows_its_own():
    """A run under way past its day's last target heats for none: it stops
    once its minimum runtime has passed, and tomorrow's target, past this
    evening's draws, gets a block of its own - not the tank heated high
    tonight for it and drawn down all the same (replay, 3 Dec 2026)."""

    num_steps = len(SOLAR_FORECAST_W)
    tomorrow = num_steps // 2
    tank = MPCOptimizer(THERMAL_MODEL, MPCConfig())._tank_setting(
        _make_input(
            solar_forecast_w=[0.0] * num_steps,
            current_temp_top=44.0,
            current_temp_bottom=44.0,
            boiler_on_current=True,
            compressor_elapsed_hours=0.1,
            target_temperature_top=(10.0,) * (num_steps - 2) + (45.0,) * 2,
            tap_forecast_w=tuple(
                8000.0 if tomorrow < k <= tomorrow + 4 else 0.0
                for k in range(num_steps)
            ),
        )
    )
    day = tuple(int(k >= tomorrow) for k in range(num_steps))

    plan = plan_tank(tank, local_day=day)

    assert tank.running_steps > 0
    assert not any(plan.heat_pump_w[tank.running_steps : tomorrow])
    assert plan.temperatures[-2] >= 45.0 - tank.band_k


def _evening_input(target_step: int, **overrides) -> tuple[MPCInput, int]:
    """A floor run under way this evening, the tank warm enough for today; a
    target at `target_step`, tomorrow."""

    num_steps = len(SOLAR_FORECAST_W)
    tomorrow = num_steps // 2
    target = [10.0] * num_steps
    target[target_step] = 45.0

    return _zone_input(
        solar_forecast_w=[0.0] * num_steps,
        target_temperature_top=tuple(target),
        zone_local_day=tuple(int(k >= tomorrow) for k in range(num_steps)),
        space_on_current=True,
        space_elapsed_hours=2.0,
        **overrides,
    ), tomorrow


def test_tomorrows_hot_water_waits_for_tomorrow():
    """Handed over from the evening's floor run the tank needs no start, which
    paid for heating it hotter tonight for tomorrow's target: it waits for its
    own day, also where the previous plan had it tonight (real plan, 19 Dec
    2026)."""

    num_steps = len(SOLAR_FORECAST_W)
    zone_on = (1,) * 4 + (0,) * (num_steps - 4)
    data, tomorrow = _evening_input(
        num_steps - 1,
        previous_space_on=zone_on,
        previous_tank_on=(0,) * 4 + (1,) * 6 + (0,) * (num_steps - 10),
    )
    optimizer = MPCOptimizer(
        THERMAL_MODEL, MPCConfig(), cop_model=COP_MODEL, building_model=BUILDING_MODEL
    )
    tank = optimizer._tank_setting(data)
    alone = plan_tank(tank, zone_on, local_day=data.zone_local_day)

    # Without days to tell apart, tonight: the start saved.
    assert any(plan_tank(tank, zone_on).heat_pump_w[:tomorrow])
    assert not any(alone.heat_pump_w[:tomorrow])

    for program in (True, False):
        result = optimizer.solve(data, program=program)

        assert not any(result.schedule[:tomorrow])
        assert any(result.schedule[tomorrow:])
        assert result.tank_below_band_k == pytest.approx(0.0, abs=1e-3)


def test_the_schedules_off_is_no_hot_water_for_tonight():
    """Between the targets the schedule asks 10 degC, which taps would draw a
    tank left alone under: still nothing to heat for the evening before."""

    num_steps = len(SOLAR_FORECAST_W)
    data, tomorrow = _evening_input(
        num_steps - 1,
        tap_forecast_w=(3000.0,) * (num_steps // 2) + (0.0,) * (num_steps // 2),
        mains_water_temperature=6.0,
    )
    tank = MPCOptimizer(THERMAL_MODEL, MPCConfig())._tank_setting(data)

    assert tank.floor_c[tomorrow] < 10.0
    assert not any(tank.may_begin(data.zone_local_day, False)[:tomorrow])


def test_hot_water_due_early_tomorrow_is_made_the_evening_before():
    """A target too soon after midnight to be met from then on."""

    num_steps = len(SOLAR_FORECAST_W)
    data, tomorrow = _evening_input(num_steps // 2 + 1)
    tank = MPCOptimizer(THERMAL_MODEL, MPCConfig())._tank_setting(data)
    plan = plan_tank(tank, local_day=data.zone_local_day)

    assert any(plan.heat_pump_w[:tomorrow])
    assert plan.temperatures[tomorrow + 1] >= 45.0 - tank.band_k


def test_cooling_leaves_the_evening_to_the_hot_water():
    """The day's cooling comes first, however late it ends."""

    data, _ = _evening_input(len(SOLAR_FORECAST_W) - 1)
    tank = MPCOptimizer(THERMAL_MODEL, MPCConfig())._tank_setting(data)

    assert all(tank.may_begin(data.zone_local_day, True))
    assert not all(tank.may_begin(data.zone_local_day, False))


def test_a_tank_plan_after_another_is_the_plan_made_afresh():
    """plan_tank keeps the values of its last plan past where the zones
    differ: the plan around a zone is the same after any other - also after
    one that handed the compressor to the tank where this one starts it."""

    num_steps = len(SOLAR_FORECAST_W)
    data = _make_input(target_temperature_top=(10.0,) * 20 + (50.0,) * 4)
    optimizer = MPCOptimizer(THERMAL_MODEL, MPCConfig(), cop_model=COP_MODEL)
    zones = [[1] * run + [0] * (num_steps - run) for run in (12, 2)] + [[0] * num_steps]
    tank = optimizer._tank_setting(data)

    for zone in zones + zones[::-1]:
        assert plan_tank(tank, zone) == plan_tank(optimizer._tank_setting(data), zone)


def test_the_tank_does_not_take_the_compressor_back_from_the_zone():
    """A block that hands the compressor to the zone does not come back in
    that run: the next block waits until the compressor has paused."""

    num_steps = len(SOLAR_FORECAST_W)
    target = [10.0] * 2 + [36.0] * 4 + [10.0] * 2 + [45.0] * (num_steps - 8)
    tank = MPCOptimizer(THERMAL_MODEL, MPCConfig())._tank_setting(
        _make_input(
            solar_forecast_w=[0.0] * num_steps,
            target_temperature_top=tuple(target),
            idle_elapsed_hours=5.0,
        )
    )
    zone_on = [0, 0, 1, 1, 1, 1] + [0] * (num_steps - 6)
    heated = [int(w > 0) for w in plan_tank(tank, zone_on).heat_pump_w]
    min_off = MPCConfig().heat_pump_min_off_steps

    assert heated[:2] == [1, 1]
    assert not any(heated[2 : 6 + min_off])


def test_the_solve_starts_from_the_previous_plan_and_still_finds_the_best():
    """A solve stopped at its time limit publishes its best plan so far, so it
    starts from the previous one: loaded beyond the first step as it was, and
    left behind where a better plan exists - here a run before the sun."""

    target = [10.0] * len(SOLAR_FORECAST_W)
    target[18] = 45.0
    previous = tuple(int(k in (2, 3, 4)) for k in range(len(SOLAR_FORECAST_W)))
    data = _make_input(target_temperature_top=tuple(target), previous_tank_on=previous)
    optimizer = MPCOptimizer(THERMAL_MODEL, NO_EXPORT)

    model = optimizer._build_model(data)
    solver = optimizer._solver()
    solver.set_instance(model)
    assert optimizer._warm_start(model, data, solver)
    assert [round(model.tank_heating[k].value) for k in model.K][1:] == list(
        previous[1:]
    )

    warm = optimizer.solve(data)
    cold = optimizer.solve(replace(data, previous_tank_on=()))

    assert warm.schedule == cold.schedule
    assert not any(warm.schedule[:8])


def test_the_plan_is_solved_apart_from_its_warm_start(monkeypatch):
    """The warm start runs on a HiGHS instance of its own, and the plan on one
    that has run nothing before. On the instance a warm start had just run on
    - its previous plan no longer held - HiGHS proved a plan optimal at the
    root that was not, on a model identical to a fresh instance's (real data:
    0.4674 EUR against an optimum of 0.4656). Not reproduced on a small model,
    so what is guarded is that the instance is never shared again. With the
    zone: the tank alone is not solved by HiGHS at all (see plan_tank)."""

    runs = []
    run = highspy.Highs.run

    def recorded(highs):
        runs.append(highs)
        return run(highs)

    monkeypatch.setattr(highspy.Highs, "run", recorded)
    # The plan's search after the program runs instances of its own.
    monkeypatch.setattr(
        MPCOptimizer, "_search", lambda self, *args: (None, float("inf"), False)
    )

    target = [10.0] * len(SOLAR_FORECAST_W)
    target[18] = 45.0
    # One that holds and one that does not: a single step is shorter than
    # the compressor's minimum runtime.
    for previous in ((2, 3, 4), (5,)):
        runs.clear()
        MPCOptimizer(THERMAL_MODEL, NO_EXPORT, building_model=BUILDING_MODEL).solve(
            _zone_input(
                target_temperature_top=tuple(target),
                previous_tank_on=tuple(
                    int(k in previous) for k in range(len(SOLAR_FORECAST_W))
                ),
            )
        )

        # The relaxation that proposes the tank's plans runs first (see
        # MPCOptimizer._relaxed_zone): the warm start and the plan are last.
        *_, warm_start, plan = runs
        assert warm_start is not plan


def test_validate_input_rejects_mismatched_target_length():
    data = _make_input(target_temperature_top=(10.0, 10.0))  # wrong length

    optimizer = MPCOptimizer(THERMAL_MODEL, MPCConfig())

    with pytest.raises(ValueError):
        optimizer.solve(data)


def test_validate_input_rejects_a_forecast_with_a_gap():
    """A NaN reaching the solver hangs the job for good (see _validate_input)."""

    forecast = [5.0] * len(SOLAR_FORECAST_W)
    forecast[3] = float("nan")

    with pytest.raises(ValueError, match="outdoor_temperature_forecast"):
        MPCOptimizer(THERMAL_MODEL, MPCConfig()).solve(
            _make_input(outdoor_temperature_forecast=tuple(forecast))
        )


def test_no_heating_scheduled_when_target_already_below_current():
    """If the whole horizon's requirement is already satisfied by the current
    temperature, the optimizer must not spend grid money heating anyway - heat
    beyond what the targets need has no value.
    """

    data = _make_input(
        solar_forecast_w=[0.0] * len(SOLAR_FORECAST_W),
        current_temp_top=50.0,
        current_temp_bottom=50.0,
        target_temperature_top=(10.0,) * len(SOLAR_FORECAST_W),
    )

    optimizer = MPCOptimizer(THERMAL_MODEL, MPCConfig())
    result = optimizer.solve(data)

    assert all(v == 0 for v in result.schedule)


def test_grid_heat_is_never_bought_just_to_store_it_even_from_a_cold_tank():
    """Heat beyond what the targets need has no value, so even a tank colder
    than its surroundings - where grid heat is cheapest - is not heated."""

    data = _make_input(
        solar_forecast_w=[0.0] * len(SOLAR_FORECAST_W),
        current_temp_top=15.0,
        current_temp_bottom=15.0,
        outdoor_temperature_forecast=(20.0,) * len(SOLAR_FORECAST_W),
    )

    result = MPCOptimizer(THERMAL_MODEL, MPCConfig(), COP_MODEL).solve(data)

    assert all(v == 0 for v in result.schedule)


def test_nothing_is_heated_without_a_target_even_on_surplus_sun():
    """Heat left in the tank at the horizon end has no value (see
    MPCOptimizer._build_model), so without a target even free sun is not
    stored: a start still costs something."""

    optimizer = MPCOptimizer(THERMAL_MODEL, MPCConfig())
    result = optimizer.solve(_make_input())

    assert max(SOLAR_FORECAST_W) > MPCConfig().boiler_electrical_power_w
    assert not any(result.schedule)


def test_electrical_power_matches_the_line_the_objective_was_built_from():
    """MPCResult.electrical_power_w (the reported schedule) must be computed
    from exactly the same (alpha, beta) line the objective itself uses to
    cost active_power_w[k] (see _power_line_coefficients) evaluated at the
    solved T[k] - not a separate, display-only estimate. This is the
    consistency the whole linear-in-T reformulation exists for.
    """

    target = [10.0] * len(SOLAR_FORECAST_W)
    target[10] = 40.0

    outdoor_forecast = (5.0,) * len(SOLAR_FORECAST_W)

    data = _make_input(
        target_temperature_top=tuple(target),
        outdoor_temperature_forecast=outdoor_forecast,
    )

    optimizer = MPCOptimizer(THERMAL_MODEL, MPCConfig(), cop_model=COP_MODEL)
    result = optimizer.solve(data)

    alpha, beta = optimizer._power_line_coefficients(5.0)
    on_steps = [k for k, on in enumerate(result.schedule) if on]
    assert on_steps

    for k in on_steps:
        used = result.heat_w[k] / THERMAL_MODEL.q_in_nominal_w
        expected_power_w = (alpha + beta * result.temperatures[k]) * used
        assert result.electrical_power_w[k] == pytest.approx(expected_power_w)

    # Differs meaningfully from the flat fallback, proving the model is
    # actually driving the value, not coincidentally matching it.
    first = on_steps[0]
    assert result.electrical_power_w[first] != pytest.approx(
        MPCConfig().boiler_electrical_power_w
        * result.heat_w[first]
        / THERMAL_MODEL.q_in_nominal_w
    )


def test_power_line_evaluates_cop_at_the_real_supply_reference_not_margin_shifted():
    """Regression test for a real bug: q_th_at_power_fit_low_w/high_w were
    measured at rows whose *real* T_supply was near POWER_FIT_T_LOW_C/
    HIGH_C (see HeatPumpCOPIdentifier.calibrate()), so COP must be evaluated
    directly at those same values - adding the T[k]->T_supply margin a
    second time there evaluates COP at a hotter, never-actually-measured
    T_supply, understating COP and so overstating power.
    """

    # A measured plate-exchanger margin, nonzero to actually exercise the fix.
    optimizer = MPCOptimizer(
        replace(THERMAL_MODEL, supply_margin_k=5.0), MPCConfig(), cop_model=COP_MODEL
    )
    alpha, beta = optimizer._power_line_coefficients(5.0)

    margin = 5.0 + optimizer._half_step_rise_k

    t_k_high = HeatPumpCOPModel.POWER_FIT_T_HIGH_C - margin
    power_at_high = alpha + beta * t_k_high

    expected_cop = COP_MODEL.cop(5.0, HeatPumpCOPModel.POWER_FIT_T_HIGH_C)
    expected_power_at_high = COP_MODEL.q_th_at_power_fit_high_w / expected_cop

    assert power_at_high == pytest.approx(expected_power_at_high)


def test_reported_electrical_power_rises_as_tank_heats_through_a_run():
    """The whole point of reporting from T[k] instead of a fixed reference is
    that reported electrical draw should visibly rise across a multi-step
    compressor run as the tank heats up - the behavior confirmed on real
    data (P_el rising through a DHW cycle as T_supply rises) that a single
    flat reference cannot reproduce.
    """

    target = [10.0] * len(SOLAR_FORECAST_W)
    target[16] = 45.0

    outdoor_forecast = (10.0,) * len(SOLAR_FORECAST_W)

    data = _make_input(
        target_temperature_top=tuple(target),
        outdoor_temperature_forecast=outdoor_forecast,
    )

    optimizer = MPCOptimizer(
        THERMAL_MODEL, MPCConfig(compressor_min_runtime_steps=4), cop_model=COP_MODEL
    )
    result = optimizer.solve(data)

    on_steps = [k for k, v in enumerate(result.schedule) if v == 1]
    assert len(on_steps) >= 2
    assert on_steps == list(range(on_steps[0], on_steps[-1] + 1))  # one contiguous run

    # The full steps only: the run's last one is used for just the part the
    # target needs, and draws for that part alone.
    on_steps_power = [result.electrical_power_w[k] for k in on_steps[:-1]]
    # Strictly increasing across the run: later steps have a hotter tank
    # (T[k] rises monotonically while heating), hence a lower COP and higher
    # reported electrical draw.
    assert all(
        on_steps_power[i] < on_steps_power[i + 1]
        for i in range(len(on_steps_power) - 1)
    )


def _flat_power_w(result) -> list[float]:
    return [
        MPCConfig().boiler_electrical_power_w * heat / THERMAL_MODEL.q_in_nominal_w
        for heat in result.heat_w
    ]


def test_electrical_power_falls_back_to_flat_assumption_without_cop_model():
    target = [10.0] * len(SOLAR_FORECAST_W)
    target[10] = 40.0
    data = _make_input(target_temperature_top=tuple(target))
    optimizer = MPCOptimizer(THERMAL_MODEL, MPCConfig())
    result = optimizer.solve(data)

    assert any(result.schedule)
    assert list(result.electrical_power_w) == pytest.approx(_flat_power_w(result))


def test_electrical_power_falls_back_without_outdoor_forecast_even_with_cop_model():
    target = [10.0] * len(SOLAR_FORECAST_W)
    target[10] = 40.0
    # No outdoor_temperature_forecast.
    data = _make_input(target_temperature_top=tuple(target))

    optimizer = MPCOptimizer(THERMAL_MODEL, MPCConfig(), cop_model=COP_MODEL)
    result = optimizer.solve(data)

    assert any(result.schedule)
    assert list(result.electrical_power_w) == pytest.approx(_flat_power_w(result))


def test_cop_clamped_to_sanity_range_for_implausible_inputs():
    """An outdoor/target combination outside anything the model was fit on
    must not translate into an absurd electrical-power estimate - COP is
    clamped to HeatPumpCOPModel's own [MIN_COP, MAX_COP] sanity range
    before the linear (alpha, beta) fit is built (see
    _power_line_coefficients), so the fit itself never sees an implausible
    endpoint.
    """

    target = [10.0] * len(SOLAR_FORECAST_W)
    target[10] = 40.0
    # THERMAL_MODEL has no measured supply margin: held at zero.
    margin = 0.0

    # An outdoor forecast this close to POWER_FIT_T_HIGH_C itself (COP is
    # evaluated directly at the real T_supply reference points, no margin -
    # see _power_line_coefficients) pushes the raw formula's COP above any
    # real compressor's achievable efficiency - implausible on purpose, to
    # exercise the clamp.
    outdoor_forecast = (60.0,) * len(SOLAR_FORECAST_W)

    data = _make_input(
        target_temperature_top=tuple(target),
        outdoor_temperature_forecast=outdoor_forecast,
    )

    raw_cop = COP_MODEL.cop(60.0, HeatPumpCOPModel.POWER_FIT_T_HIGH_C)
    assert raw_cop > HeatPumpCOPModel.MAX_COP  # sanity-check the setup

    optimizer = MPCOptimizer(THERMAL_MODEL, MPCConfig(), cop_model=COP_MODEL)
    result = optimizer.solve(data)

    alpha, beta = optimizer._power_line_coefficients(60.0)
    on_steps = [k for k, on in enumerate(result.schedule) if on]
    assert on_steps

    for k in on_steps:
        used = result.heat_w[k] / THERMAL_MODEL.q_in_nominal_w
        expected_power_w = (alpha + beta * result.temperatures[k]) * used
        assert result.electrical_power_w[k] == pytest.approx(expected_power_w)
    # The clamp must actually have engaged for this scenario, i.e. the fit's
    # high endpoint used the clamped, not the implausible raw, COP. The line
    # is valid in T[k] terms, so the high reference point corresponds to
    # T[k] = POWER_FIT_T_HIGH_C - margin (T_supply = T[k] + margin).
    unclamped_power_at_high = COP_MODEL.q_th_at_power_fit_high_w / raw_cop
    t_k_high = HeatPumpCOPModel.POWER_FIT_T_HIGH_C - margin
    clamped_power_at_high = alpha + beta * t_k_high
    assert clamped_power_at_high == pytest.approx(
        COP_MODEL.q_th_at_power_fit_high_w / HeatPumpCOPModel.MAX_COP
    )
    assert clamped_power_at_high != pytest.approx(unclamped_power_at_high)


def test_lumped_state_space_matches_full_tank_capacity():
    c_expected = RHO_WATER_KG_PER_L * THERMAL_MODEL.volume_l * CP_WATER_J_PER_KG_K
    ua_total = THERMAL_MODEL.ua_w_per_k

    a, b = lumped_tank_state_space(THERMAL_MODEL.volume_l, ua_total)

    assert a.shape == (1, 1)
    assert b.shape == (1, 3)
    assert a[0, 0] == pytest.approx(-ua_total / c_expected)
    assert b[0, 0] == pytest.approx(ua_total / c_expected)
    assert b[0, 1] == pytest.approx(1.0 / c_expected)
    # Tap draw is a heat sink, opposite sign to Q_in - same magnitude since
    # both terms are a straight W/C_total conversion.
    assert b[0, 2] == pytest.approx(-1.0 / c_expected)


def test_a_long_horizon_meets_a_late_target():
    """A 48h horizon, the longest the app plans (192 quarter-hour steps), is
    planned at full resolution and still meets a target late on its second
    day."""

    horizon = 192
    target = [10.0] * horizon
    target[168] = 45.0

    data = _make_input(
        solar_forecast_w=[0.0] * horizon,
        target_temperature_top=tuple(target),
        current_temp_top=20.0,
        current_temp_bottom=20.0,
    )

    result = MPCOptimizer(THERMAL_MODEL, MPCConfig()).solve(data)

    assert result.temperatures[168] >= 45.0 - TARGET_TOLERANCE_K
    assert len(result.schedule) == horizon
    assert len(result.temperatures) == horizon


def test_target_holds_through_each_step():
    """A target must hold for the whole step, not just where it starts.

    T[k] is the temperature at the START of step k, so checking only that
    leaves a coasting tank free to sag below the target before the step ends
    (a real plan with one-hour steps met its 18:00 target while dropping under
    it by 18:45).
    """

    horizon = 48
    solar = (0.0,) * horizon

    # A deadline held for a few hours so the tank has to still be above it at
    # the end of a step and not only at its start.
    # Kept clear of the very last step, whose end the model deliberately does
    # not represent - see end_temperature_rule.
    target = [10.0] * horizon
    deadline, closes = horizon - 24, horizon - 8
    for k in range(deadline, closes):
        target[k] = 45.0

    optimizer = MPCOptimizer(THERMAL_MODEL, MPCConfig(), cop_model=COP_MODEL)
    result = optimizer.solve(
        _make_input(
            solar_forecast_w=list(solar),
            target_temperature_top=tuple(target),
        )
    )

    shortfall = [
        target[k] - result.temperatures[k]
        for k in range(deadline, closes)
        if target[k] - result.temperatures[k] > 0.0
    ]

    assert not shortfall, f"plan dips up to {max(shortfall):.3f} K below target"


# The air and, behind it, the screed and internal walls the floor heats.
BUILDING_MODEL = BuildingThermalModel(
    ua_envelope_w_per_k=130.0,
    ua_air_mass_w_per_k=500.0,
    c_air_j_per_k=2.5e6,
    c_mass_j_per_k=37.5e6,
    a_eff_m2=9.0,
    internal_gain_fraction=1.0,
    # Both rooms alike and closely coupled: these tests are about the plan,
    # not how the zone divides.
    a_eff_rest_m2=0.0,
    ua_rooms_w_per_k=500.0,
    living_envelope_fraction=0.5,
    living_area_fraction=0.5,
    closed_shutter_gain_fraction=0.0,
)


def _zone_state(room_c: float, slab_c: float) -> tuple[float, ...]:
    """Both rooms at one temperature and both slabs at another (see
    physics.zone_state_space)."""

    return (room_c, room_c, slab_c, slab_c)


def _zone_input(**overrides) -> MPCInput:
    """A zone starting below a target it has to reach later in the horizon."""

    target = [10.0] * len(SOLAR_FORECAST_W)

    for k in range(len(SOLAR_FORECAST_W) // 2, len(SOLAR_FORECAST_W)):
        target[k] = 20.0

    defaults = dict(
        zone_state=_zone_state(19.5, 19.5),
        zone_target_temperature=tuple(target),
        zone_internal_gain_w=(0.0,) * len(SOLAR_FORECAST_W),
    )
    defaults.update(overrides)
    # The target held exactly, unless a test asks for a band below it.
    defaults.setdefault("zone_minimum_temperature", defaults["zone_target_temperature"])

    return _make_input(**defaults)


def _compressor_starts(result) -> int:
    """Starts of the compressor, whichever demand it was serving."""

    on = [
        max(dhw, space)
        for dhw, space in zip(
            result.schedule,
            result.space_schedule or (0,) * len(result.schedule),
            strict=True,
        )
    ]

    return sum(1 for k, value in enumerate(on) if value and (k == 0 or not on[k - 1]))


def test_the_zone_waits_while_the_booster_finishes_the_tank():
    """The booster finishes the tank with the heat pump in its hot water mode,
    which then serves nothing else: no step both heats the tank, by either
    source, and serves the zone."""

    thermal_model = replace(
        THERMAL_MODEL,
        heat_pump_max_tank_temperature_c=55.0,
        max_tank_temperature_c=60.0,
        booster_heat_w=2000.0,
        booster_electrical_w=2400.0,
    )
    target = [10.0] * len(SOLAR_FORECAST_W)
    target[20] = 59.0
    result = MPCOptimizer(
        thermal_model, MPCConfig(), building_model=BUILDING_MODEL
    ).solve(_zone_input(target_temperature_top=tuple(target)))

    assert max(result.temperatures) > 55.0
    assert any(result.space_schedule)
    assert not any(
        tank and space
        for tank, space in zip(result.schedule, result.space_schedule, strict=True)
    )


def test_without_a_building_model_nothing_about_the_tank_changes():
    """Space heating is opt-in: no model, no second demand, same plan."""

    data = _zone_input(target_temperature_top=(45.0,) * len(SOLAR_FORECAST_W))

    without = MPCOptimizer(THERMAL_MODEL, MPCConfig(), cop_model=COP_MODEL).solve(data)
    assert without.space_schedule == ()
    assert without.zone_temperatures == ()

    # And the tank plan is the one it would have made on its own.
    plain = MPCOptimizer(THERMAL_MODEL, MPCConfig(), cop_model=COP_MODEL).solve(
        _make_input(target_temperature_top=(45.0,) * len(SOLAR_FORECAST_W))
    )
    assert without.schedule == plain.schedule


def test_the_zone_and_the_tank_are_never_served_at_once():
    """One compressor, one three-way valve: sequential is what the hardware does."""

    result = MPCOptimizer(
        THERMAL_MODEL,
        MPCConfig(),
        cop_model=COP_MODEL,
        building_model=BUILDING_MODEL,
    ).solve(_zone_input(target_temperature_top=(45.0,) * len(SOLAR_FORECAST_W)))

    assert result.space_schedule, "expected the zone to be heated at all"

    for dhw, space in zip(result.schedule, result.space_schedule, strict=True):
        assert not (dhw and space), "tank and zone served in the same step"


@pytest.mark.parametrize(("tomorrow", "shift"), [(20, -2), (21, 2)])
def test_a_replan_tries_handing_the_zone_over_to_the_tank_earlier_or_later(
    monkeypatch, tomorrow, shift
):
    """The tank's plans to choose from include the zone handing over a little
    before the previous plan's block one quarter hour, a little after it the
    next: plan_tank only hands over where a zone pattern ends, so a block
    planned in the middle of a run never moved (real data, 15 Nov 2026)."""

    num_steps = len(SOLAR_FORECAST_W)
    target = [10.0] * num_steps
    target[num_steps - 6 : num_steps - 2] = [45.0] * 4
    start = 10
    previous_space_on = tuple(int(k < start) for k in range(num_steps))
    previous_tank_on = tuple(int(start <= k < start + 5) for k in range(num_steps))
    first_steps = []
    choose_tank = MPCOptimizer._choose_tank

    def recording(model, plans):
        first_steps.extend(
            next(
                (k for k, (on, _) in enumerate(optimizer_module._runs(plan)) if on),
                None,
            )
            for plan in plans
        )
        choose_tank(model, plans)

    monkeypatch.setattr(MPCOptimizer, "_choose_tank", staticmethod(recording))
    MPCOptimizer(
        THERMAL_MODEL, MPCConfig(), cop_model=COP_MODEL, building_model=BUILDING_MODEL
    ).solve(
        _zone_input(
            target_temperature_top=tuple(target),
            previous_space_on=previous_space_on,
            previous_tank_on=previous_tank_on,
            zone_local_day=tuple(int(k >= tomorrow) for k in range(num_steps)),
        )
    )

    assert start + shift in first_steps


@pytest.mark.parametrize(("tomorrow", "begun"), [(20, False), (21, False), (21, True)])
def test_a_block_planned_for_now_moves_until_the_heat_pump_begins_it(
    monkeypatch, tomorrow, begun
):
    """The previous plan's block at the quarter under way is not under way
    until the tank's run is, and is tried later either quarter hour - there
    is no earlier: held off by hand, every replan planned hot water for now
    and none tried handing the floor run over later (real data, 17 Nov
    2026)."""

    num_steps = len(SOLAR_FORECAST_W)
    target = [10.0] * num_steps
    target[num_steps - 6 : num_steps - 2] = [45.0] * 4
    zone_ends = []
    plan_tank = optimizer_module.plan_tank

    def recording(tank, zone_on=(), *args):
        zone_ends.extend(
            k for k in range(1, len(zone_on)) if zone_on[k - 1] and not zone_on[k]
        )
        return plan_tank(tank, zone_on, *args)

    monkeypatch.setattr(optimizer_module, "plan_tank", recording)
    MPCOptimizer(
        THERMAL_MODEL, MPCConfig(), cop_model=COP_MODEL, building_model=BUILDING_MODEL
    ).solve(
        _zone_input(
            target_temperature_top=tuple(target),
            boiler_on_current=begun,
            space_on_current=not begun,
            space_elapsed_hours=0.0 if begun else 2.0,
            previous_space_on=(0,) * num_steps,
            previous_tank_on=tuple(int(k < 5) for k in range(num_steps)),
            zone_local_day=tuple(int(k >= tomorrow) for k in range(num_steps)),
        )
    )

    assert (2 in zone_ends) == (not begun)


def test_the_plans_search_is_never_dearer_than_the_programs_plan():
    """The search after the program starts from the program's own plan and
    keeps a move only where it makes the plan cheaper, priced by the same
    program with the plan's on/off steps held - to the program's own cost
    where nothing moved."""

    target = [10.0] * len(SOLAR_FORECAST_W)
    target[18] = 45.0
    data = _zone_input(target_temperature_top=tuple(target))
    optimizer = MPCOptimizer(
        THERMAL_MODEL, MPCConfig(), cop_model=COP_MODEL, building_model=BUILDING_MODEL
    )
    tank = optimizer._tank_setting(data)
    result, chosen, relaxed = optimizer._solve_with_zone(
        data, tank, time.monotonic() + 60
    )
    planned = (
        tuple(int(on) for on in result.space_schedule),
        tuple(on for on, _ in chosen),
        tuple(on for _, on in chosen),
    )
    plan, cost, held = optimizer._search(
        data, tank, time.monotonic() + 5, planned, relaxed
    )

    assert plan is not None
    assert cost <= result.objective_value + (PLAN_HOLD_EUR if held else 1e-6)


def test_a_program_without_a_plan_leaves_the_plan_to_the_search(monkeypatch):
    """A program that finds no plan in its time still gives a plan: the
    search's, priced exactly (3 Dec 2026: a run under way, the solve stopped
    with none and the house stayed on its previous plan)."""

    def no_plan(*_):
        raise RuntimeError("MPC optimization failed")

    monkeypatch.setattr(MPCOptimizer, "_solve_with_zone", no_plan)
    result = MPCOptimizer(
        THERMAL_MODEL, MPCConfig(), cop_model=COP_MODEL, building_model=BUILDING_MODEL
    ).solve(_zone_input())

    assert result.zone_below_band_k == pytest.approx(0.0, abs=1e-3)
    assert any(result.space_schedule)


@pytest.mark.parametrize(("pause", "holds"), [(1, False), (2, True)])
def test_the_compressor_never_pauses_for_a_single_quarter(pause, holds):
    """A pause shorter than MPCConfig.heat_pump_min_off_steps is a start for
    nothing, whatever the compressor served: two floor runs a quarter hour
    apart are no plan, half an hour apart they are (a solve stopped at its
    time limit published the first, 14 Nov 2026)."""

    data = _zone_input()
    model = MPCOptimizer(
        THERMAL_MODEL, MPCConfig(), cop_model=COP_MODEL, building_model=BUILDING_MODEL
    )._build_model(data)
    runs = [1] * 4 + [0] * pause + [1] * 4

    for k in model.K:
        model.boiler_on[k].fix(0)
        model.space_on[k].fix(runs[k] if k < len(runs) else 0)

    solver = Highs()
    solver.config.load_solution = False
    status = solver.solve(model).termination_condition

    assert (status == TerminationCondition.optimal) == holds, status


@pytest.mark.parametrize(("pause", "holds"), [(1, False), (2, True)])
def test_a_run_under_way_never_pauses_for_a_single_quarter(pause, holds):
    """Stopped now, a run under way stays off as long as any other: off for
    the rest of the quarter hour running and on again the next was a start
    for nothing (24 Nov 2026, the new start's excess heat bought with it)."""

    data = replace(_zone_input(), space_on_current=True, space_elapsed_hours=1.0)
    model = MPCOptimizer(
        THERMAL_MODEL, MPCConfig(), cop_model=COP_MODEL, building_model=BUILDING_MODEL
    )._build_model(data)
    runs = [0] * pause + [1] * 4

    for k in model.K:
        model.boiler_on[k].fix(0)
        model.space_on[k].fix(runs[k] if k < len(runs) else 0)

    solver = Highs()
    solver.config.load_solution = False
    status = solver.solve(model).termination_condition

    assert (status == TerminationCondition.optimal) == holds, status


@pytest.mark.parametrize(("pause", "holds"), [(0, True), (1, False), (2, True)])
def test_a_given_start_is_never_put_off_a_single_quarter(pause, holds):
    """A start the previous plan gave for now, the compressor not running
    yet, is started now or put off as long as any stop: put off a quarter
    hour at each solve, the start came 50 minutes late (27 Nov 2026)."""

    num_steps = len(SOLAR_FORECAST_W)
    data = replace(_zone_input(), previous_space_on=(1,) * 4 + (0,) * (num_steps - 4))
    model = MPCOptimizer(
        THERMAL_MODEL, MPCConfig(), cop_model=COP_MODEL, building_model=BUILDING_MODEL
    )._build_model(data)
    runs = [0] * pause + [1] * 4

    for k in model.K:
        model.boiler_on[k].fix(0)
        model.space_on[k].fix(runs[k] if k < len(runs) else 0)

    solver = Highs()
    solver.config.load_solution = False
    status = solver.solve(model).termination_condition

    assert (status == TerminationCondition.optimal) == holds, status


@pytest.mark.parametrize("given_hours", [None, 0.1, 2.0])
@pytest.mark.parametrize("serves", ["tank", "zone"])
def test_a_given_start_is_not_put_off_for_a_cheaper_hour(serves, given_hours):
    """A start given but not taken up by the heat pump yet counts as made: an
    hour somewhat cheaper later on, which a start still to be given waits
    for, does not take it back (1 Jan 2027: the zone on and off three times in
    two hours)."""

    num_steps = len(SOLAR_FORECAST_W)
    field = "space_given_hours" if serves == "zone" else "tank_given_hours"
    wanted = [10.0] * num_steps
    wanted[-1] = 45.0 if serves == "tank" else 19.7
    data = replace(
        _make_input(target_temperature_top=tuple(wanted))
        if serves == "tank"
        else _zone_input(zone_target_temperature=tuple(wanted)),
        solar_forecast_w=[0.0] * num_steps,
        import_price_eur_per_kwh=(0.24,) * 4 + (0.22,) * (num_steps - 4),
        idle_elapsed_hours=5.0,
        **{field: given_hours},
    )
    result = MPCOptimizer(
        replace(THERMAL_MODEL, q_in_ramp_seconds=900.0),
        MPCConfig(),
        cop_model=COP_MODEL,
        building_model=BUILDING_MODEL if serves == "zone" else None,
    ).solve(data)
    on = result.schedule if serves == "tank" else result.space_schedule

    assert on[0] == (given_hours is not None)


@pytest.mark.parametrize("under_way", [False, True])
def test_a_pause_is_filled_where_cheaper_with_no_time_left(under_way):
    """A plan with a floor run off for half an hour and on again - what a
    solve stopped at its time limit can hand on (27 Nov 2026) - comes out of
    the search filled where that is cheaper than the start, though no time
    is left for its moves. Likewise where the run before the pause is the
    one under way (1 Jan 2027)."""

    num_steps = len(SOLAR_FORECAST_W)
    paused = (int(not under_way),) * 4 + (0,) * 2 + (1,) * 4 + (0,) * (num_steps - 10)
    filled = (1,) * 10 + (0,) * (num_steps - 10)
    off = (0,) * num_steps
    data = replace(
        _zone_input(),
        previous_space_on=paused,
        previous_tank_on=off,
        space_on_current=under_way,
        space_elapsed_hours=2.0 * under_way,
        compressor_elapsed_hours=2.0 * under_way,
    )
    optimizer = MPCOptimizer(
        THERMAL_MODEL, MPCConfig(), cop_model=COP_MODEL, building_model=BUILDING_MODEL
    )
    tank = optimizer._tank_setting(data)
    filled_cost = optimizer._held_result(data, tank, (filled, off, off)).objective_value
    paused_cost = optimizer._held_result(data, tank, (paused, off, off)).objective_value

    assert filled_cost < paused_cost

    plan, cost, held = optimizer._search(
        data, tank, time.monotonic(), (paused, off, off)
    )

    assert plan is not None
    assert held and plan[0] == filled
    assert cost == pytest.approx(filled_cost)


def test_a_plan_that_misses_the_band_is_never_handed_on(monkeypatch):
    """A solve stopped at its time limit can hand on a plan that misses the
    zone's band where a run would meet it - the floor off, or broken off too
    soon (2 Dec 2026: 68.7 EUR against 1.30). The program's relaxation is no
    help then: it spreads the zone over the whole horizon at a fifth on,
    every step under any share that would make a run of it. With no time
    left for any move, the search still comes back with a plan that meets
    the band: the run a thermostat that sees ahead would make."""

    num_steps = len(SOLAR_FORECAST_W)
    off = (0,) * num_steps
    monkeypatch.setattr(
        MPCOptimizer, "_relaxed_zone", staticmethod(lambda *_: [0.2] * num_steps)
    )
    data = replace(_zone_input(), previous_space_on=off, previous_tank_on=off)
    optimizer = MPCOptimizer(
        THERMAL_MODEL, MPCConfig(), cop_model=COP_MODEL, building_model=BUILDING_MODEL
    )
    tank = optimizer._tank_setting(data)
    missed = optimizer._held_result(data, tank, (off, off, off))

    assert missed.zone_below_band_k > 0.1

    plan, cost, held = optimizer._search(data, tank, time.monotonic(), (off, off, off))
    result = optimizer._held_result(data, tank, plan)

    assert any(plan[0])
    assert result.zone_below_band_k == pytest.approx(0.0, abs=1e-3)
    assert cost < missed.objective_value


def test_a_run_under_way_goes_on_where_the_previous_plan_ends_too_soon():
    """At midnight the horizon grows by a day the previous plan has nothing
    for: it misses that day's band, and a plan made from no runs at all stops
    the run under way (2 Jan 2027). With no time left for any move, its run is
    kept and the day after met by one of its own."""

    num_steps = 64
    off = (0,) * num_steps
    previous = (1,) * 8 + (0,) * (num_steps - 8)
    data = _cold_day(
        steps=num_steps,
        outdoor_temperature_forecast=(14.0,) * num_steps,
        zone_state=_zone_state(20.1, 20.6),
        zone_target_temperature=(19.0,) * 50 + (20.0,) * (num_steps - 50),
        space_on_current=True,
        space_elapsed_hours=2.0,
        compressor_elapsed_hours=2.0,
        previous_space_on=previous,
        previous_tank_on=off,
    )
    optimizer = MPCOptimizer(
        THERMAL_MODEL,
        MPCConfig(),
        cop_model=COP_MODEL,
        building_model=TWO_NODE,
        floor_circuit_model=HEATING,
        space_cop_model=COP_MODEL,
    )
    tank = optimizer._tank_setting(data)

    assert optimizer._held_result(data, tank, (previous, off, off)).zone_below_band_k

    plan, _, _ = optimizer._search(data, tank, time.monotonic(), (off, off, off))

    assert plan[0][:9] == previous[:9]
    assert any(plan[0][9:])
    assert optimizer._held_result(data, tank, plan).zone_below_band_k < 1e-3


@pytest.mark.parametrize("sun", [False, True])
def test_the_heat_left_at_the_end_counts_for_the_night_after(sun):
    """The heat a plan leaves at its end is worth what the house, left alone,
    falls short of by dawn after it - not only of the target at the end:
    judged at the end, a room ending warm enough made it worth nothing, and
    the evening's plan ran the floor down into the frost morning after (real
    data, 23-27 Nov 2026). The night borrows the plan's last day's hours;
    without sun to tell its dawn by, the end itself."""

    num_steps = 24  # two days of two hours
    target = [10.0] * num_steps
    target[16] = 20.0  # the last day's dawn
    sun_w = [0.0] * num_steps

    if sun:
        sun_w[4:8] = sun_w[16:20] = [500.0] * 4

    data = _zone_input(
        solar_forecast_w=[0.0] * num_steps,
        target_temperature_top=(10.0,) * num_steps,
        outdoor_temperature_forecast=(0.0,) * num_steps,
        zone_state=_zone_state(20.5, 21.0),
        zone_target_temperature=tuple(target),
        zone_minimum_temperature=tuple(target),
        zone_internal_gain_w=(0.0,) * num_steps,
        zone_living_sun_w=tuple(sun_w),
        zone_rest_sun_w=(0.0,) * num_steps,
    )
    model = MPCOptimizer(
        THERMAL_MODEL,
        MPCConfig(step_hours=2.0),
        cop_model=COP_MODEL,
        building_model=BUILDING_MODEL,
    )._build_model(data)

    assert (model.zone_end_heat_kwh.ub > 0.0) == sun


def test_the_heat_left_at_the_end_counts_for_the_day_after_too():
    """Heat still in the house at dawn beyond the room's shortfall then holds
    the room up through the day after and saves its run: capped at dawn's
    shortfall alone, a plan running on its last day lost the credit for heat
    that a long run the day before, losing more of it to the night, kept -
    and heated on today (real data, 2 Dec 2026)."""

    num_steps = 24  # two days of two hours

    def credit_kwh(day_after_c: float) -> float:
        target = [10.0] * num_steps
        target[16] = 20.0  # the last day's dawn
        target[17:22] = [day_after_c] * 5
        sun_w = [0.0] * num_steps
        sun_w[4:8] = sun_w[16:20] = [500.0] * 4
        data = _zone_input(
            solar_forecast_w=[0.0] * num_steps,
            target_temperature_top=(10.0,) * num_steps,
            outdoor_temperature_forecast=(0.0,) * num_steps,
            zone_state=_zone_state(20.5, 21.0),
            zone_target_temperature=tuple(target),
            zone_minimum_temperature=tuple(target),
            zone_internal_gain_w=(0.0,) * num_steps,
            zone_living_sun_w=tuple(sun_w),
            zone_rest_sun_w=(0.0,) * num_steps,
        )
        model = MPCOptimizer(
            THERMAL_MODEL,
            MPCConfig(step_hours=2.0),
            cop_model=COP_MODEL,
            building_model=BUILDING_MODEL,
        )._build_model(data)

        return model.zone_end_heat_kwh.ub

    assert credit_kwh(20.0) > credit_kwh(10.0) > 0.0


@pytest.mark.parametrize("defrosts", [False, True])
def test_the_heat_left_at_the_end_is_worth_its_defrosts_too(defrosts):
    """Heat left in the floor saves the next plan the electricity for it and
    for what the defrosts take back from the floor meanwhile: priced at the
    compressor's COP alone, the heat was worth some 20% too little in the
    frost (27 Nov 2026)."""

    space_cop_model = (
        replace(
            COP_MODEL,
            defrost_max_rate_per_h=1.3,
            defrost_half_outdoor_c=2.0,
            defrost_width_k=1.0,
            defrost_heat_j=0.5 * 3.6e6,
        )
        if defrosts
        else COP_MODEL
    )
    num_steps = len(SOLAR_FORECAST_W)
    optimizer = MPCOptimizer(
        THERMAL_MODEL,
        MPCConfig(),
        cop_model=COP_MODEL,
        building_model=BUILDING_MODEL,
        space_cop_model=space_cop_model,
    )
    data = _zone_input(outdoor_temperature_forecast=(-3.0,) * num_steps)
    model = optimizer._build_model(data)
    compressor_eur_per_kwh = optimizer.prices(data)[0][-1] / model.space_cop[-1]

    if defrosts:
        assert model.zone_end_eur_per_kwh > compressor_eur_per_kwh
    else:
        assert model.zone_end_eur_per_kwh == pytest.approx(compressor_eur_per_kwh)


@pytest.mark.parametrize("short_at_dawn", [True, False])
def test_the_heat_left_at_the_end_is_priced_where_the_next_plan_makes_it(
    short_at_dawn,
):
    """Heat left in the floor saves the next plan making it at the cheapest
    step before the house left alone first falls short: at dawn on a frost
    morning that falls short then, in the day's warmth on a day that holds
    until the evening - priced at dawn's cold there, a last day's run went on
    two hours to store it (real data, 11 Dec 2026)."""

    num_steps = 24  # two days of two hours
    target = [10.0] * num_steps
    target[16 if short_at_dawn else 22] = 20.0  # the last day's dawn or evening
    sun_w = [0.0] * num_steps
    sun_w[4:8] = sun_w[16:20] = [500.0] * 4
    data = _zone_input(
        solar_forecast_w=[0.0] * num_steps,
        target_temperature_top=(10.0,) * num_steps,
        outdoor_temperature_forecast=(0.0,) * 16
        + (0.0, 2.0, 4.0, 6.0, 8.0, 8.0, 6.0, 4.0),
        zone_state=_zone_state(20.5, 21.0),
        zone_target_temperature=tuple(target),
        zone_minimum_temperature=tuple(target),
        zone_internal_gain_w=(0.0,) * num_steps,
        zone_living_sun_w=tuple(sun_w),
        zone_rest_sun_w=(0.0,) * num_steps,
    )
    optimizer = MPCOptimizer(
        THERMAL_MODEL,
        MPCConfig(step_hours=2.0),
        cop_model=COP_MODEL,
        building_model=BUILDING_MODEL,
    )
    model = optimizer._build_model(data)
    dawn_eur_per_kwh = optimizer.prices(data)[0][16] / model.space_cop[16]

    assert model.zone_end_heat_kwh.ub > 0.0

    if short_at_dawn:
        assert model.zone_end_eur_per_kwh == pytest.approx(dawn_eur_per_kwh)
    else:
        assert model.zone_end_eur_per_kwh < dawn_eur_per_kwh


def test_both_demands_are_served_in_one_compressor_start():
    """The point of counting compressor starts rather than boiler starts.

    Nothing rewards chaining the two demands - it simply stops costing extra,
    because the compressor never stops while the valve switches. A plan that
    heats the tank and the zone in two separate runs pays a second start for
    nothing.
    """

    result = MPCOptimizer(
        THERMAL_MODEL,
        MPCConfig(),
        cop_model=COP_MODEL,
        building_model=BUILDING_MODEL,
    ).solve(_zone_input(target_temperature_top=(45.0,) * len(SOLAR_FORECAST_W)))

    assert any(result.schedule), "expected the tank to be heated"
    assert any(result.space_schedule), "expected the zone to be heated"
    assert _compressor_starts(result) == 1


def test_a_floor_run_under_way_goes_on_without_a_start():
    """A zone that needs heat now is served by the run already under way:
    stopping it to start again pays a start for nothing (real data, 11 Oct:
    the floor planned off for half an hour in the middle of its run)."""

    optimizer = MPCOptimizer(
        THERMAL_MODEL,
        MPCConfig(),
        cop_model=COP_MODEL,
        building_model=BUILDING_MODEL,
    )
    data = _zone_input(zone_target_temperature=(20.0,) * len(SOLAR_FORECAST_W))
    idle = optimizer.solve(data)
    running = optimizer.solve(replace(data, space_on_current=True))

    assert running.space_schedule[0] == 1
    assert running.objective_value < idle.objective_value


def test_the_zone_reaches_its_target():
    result = MPCOptimizer(
        THERMAL_MODEL,
        MPCConfig(),
        cop_model=COP_MODEL,
        building_model=BUILDING_MODEL,
    ).solve(_zone_input())

    data = _zone_input()

    for k, target in enumerate(data.zone_target_temperature):
        assert result.zone_temperatures[k] >= target - 1e-6


def test_heating_the_zone_is_not_free():
    """It draws through the same compressor, so it has to be costed."""

    optimizer = MPCOptimizer(
        THERMAL_MODEL,
        MPCConfig(),
        cop_model=COP_MODEL,
        building_model=BUILDING_MODEL,
    )

    heated = optimizer.solve(_zone_input())
    # The same zone with nothing asked of it.
    idle = optimizer.solve(
        _zone_input(zone_target_temperature=(10.0,) * len(SOLAR_FORECAST_W))
    )

    assert sum(heated.space_heat_w) > 0.0
    assert sum(idle.space_heat_w) == pytest.approx(0.0, abs=1e-6)
    assert heated.objective_value > idle.objective_value


def _blocks(schedule) -> int:
    return sum(
        1
        for k, value in enumerate(schedule)
        if value and (k == 0 or not schedule[k - 1])
    )


def test_the_tank_does_not_get_a_second_turn_within_one_run():
    """Once the tank stops it has reached its target, so it will not need
    heating again before the compressor stops.

    Without this the plan flapped the three-way valve - five steps of tank, six
    of zone, then a single step of tank. That single step delivers almost
    nothing: a DHW start spends an estimated 0.4-0.5 kWh reheating the loops and
    plate exchanger before the tank gains at all.
    """

    result = MPCOptimizer(
        THERMAL_MODEL,
        MPCConfig(),
        cop_model=COP_MODEL,
        building_model=BUILDING_MODEL,
    ).solve(_zone_input(target_temperature_top=(45.0,) * len(SOLAR_FORECAST_W)))

    assert _blocks(result.schedule) == 1, "the tank was served in more than one block"
    assert _compressor_starts(result) == 1

    # Both demands still met, so the rule did not simply forbid one of them.
    assert max(result.temperatures) >= 45.0 - TARGET_TOLERANCE_K
    assert result.zone_temperatures[-1] >= 20.0 - 1e-6


def test_heating_hands_the_compressor_from_the_zone_to_the_tank():
    """A heating run of the zone and the tank share one compressor run in
    either order: the zone first, then the tank, with no stop in between - a
    stop pays a start and brings up the same loop after it (real data, 11
    Oct: tank, zone, a stop and then the tank again). Not a run the tank
    handed to the zone: hot water is finished in one block, never resumed
    after the zone within the same run (real plan, 24 Nov 2026: hot water to
    40 degC, the floor 45 minutes, hot water on to 48)."""

    target = [10.0] * len(SOLAR_FORECAST_W)
    target[16] = 45.0
    optimizer = MPCOptimizer(
        THERMAL_MODEL,
        MPCConfig(),
        cop_model=COP_MODEL,
        building_model=BUILDING_MODEL,
    )
    data = _zone_input(
        zone_target_temperature=(20.0,) * len(SOLAR_FORECAST_W),
        target_temperature_top=tuple(target),
        space_on_current=True,
        space_elapsed_hours=1.0,
    )
    result = optimizer.solve(data)
    zone = [k for k, on in enumerate(result.space_schedule) if on]
    tank = [k for k, on in enumerate(result.schedule) if on]

    assert zone and tank and min(zone) < min(tank)
    assert _compressor_starts(result) == 1, "the run under way stopped"

    handed = optimizer.solve(replace(data, space_elapsed_hours=0.0))
    tank = [k for k, on in enumerate(handed.schedule) if on]

    assert tank and _compressor_starts(handed) == 2, "the tank took the run back"


def test_the_tanks_start_up_follows_the_outdoor_temperature():
    """With the start-up's shortfall as a line in the outdoor temperature,
    a step starting the compressor delivers the heat line less that shortfall
    there - more short when colder; without a forecast, the single ramp."""

    cop_model = replace(
        _tank_heat(COP_MODEL, 5400.0, 50.0),
        start_ramp_seconds=884.0,
        start_shortfall_at_zero_outdoor_j=1100.0 * 3600.0,
        start_shortfall_per_outdoor_j_per_k=-17.0 * 3600.0,
    )
    optimizer = MPCOptimizer(THERMAL_MODEL, MPCConfig(), cop_model=cop_model)

    for outdoor_c in (12.0, 20.0):
        heat_w = 5400.0 + 50.0 * outdoor_c
        shortfall_j = (1100.0 - 17.0 * outdoor_c) * 3600.0
        assert heat_w * 1800.0 * optimizer._ramp_fraction(0.5, outdoor_c) == (
            pytest.approx(heat_w * 1800.0 - shortfall_j)
        )

    assert optimizer._ramp_fraction(0.25, 12.0) < optimizer._ramp_fraction(0.25, 20.0)
    assert optimizer._ramp_fraction(0.25, None) == pytest.approx(1.0 - 884.0 / 1800.0)


def test_a_tank_handed_the_compressor_by_the_zone_carries_no_ramp():
    """The ramp is the compressor's own rise to full output: a tank block that
    starts it heats less in its first step, one the zone hands over to heats in
    full, at the power line - as the zone does after the tank. Costed with a
    start's ramp, a hand-over came out dearer than a start, and the plan put
    the tank before the zone, hours ahead of its target (real plan, 17 Oct
    2026: hot water from 8:30 for 18:00, the zone after it)."""

    target = [10.0] * len(SOLAR_FORECAST_W)
    target[10] = 45.0
    data = _zone_input(target_temperature_top=tuple(target))
    optimizer = MPCOptimizer(
        THERMAL_MODEL,
        MPCConfig(),
        cop_model=replace(COP_MODEL, start_ramp_seconds=875.0),
        building_model=BUILDING_MODEL,
    )
    tank = optimizer._tank_setting(data)
    handed = 5
    after_zone = plan_tank(tank, [1] * handed + [0] * (tank.num_steps - handed))
    started = plan_tank(tank)

    first = [
        next(k for k, w in enumerate(plan.heat_pump_w) if w > 0)
        for plan in (after_zone, started)
    ]

    assert first[0] == handed
    assert after_zone.heat_pump_w[handed] == pytest.approx(tank.heat_w[handed])
    assert started.heat_pump_w[first[1]] == pytest.approx(
        tank.ramp[first[1]] * tank.heat_w[first[1]]
    )


def test_a_zone_run_under_way_hands_the_compressor_to_the_tank_now():
    """A floor run under way that stops now hands the compressor to the tank
    in the same step, without its ramp, rather than pausing it the minimum
    off time for a start of its own (real plan, 28 Nov 2026 10:50); a block
    a quarter hour later stays a pause for nothing."""

    num_steps = len(SOLAR_FORECAST_W)
    target = [10.0] * num_steps
    target[4] = 45.0
    tank = MPCOptimizer(
        THERMAL_MODEL,
        MPCConfig(),
        cop_model=replace(COP_MODEL, start_ramp_seconds=875.0),
        building_model=BUILDING_MODEL,
    )._tank_setting(
        _make_input(
            solar_forecast_w=[0.0] * num_steps,
            target_temperature_top=tuple(target),
            space_on_current=True,
            space_elapsed_hours=2.0,
            idle_elapsed_hours=5.0,
        )
    )
    heated = [int(w > 0) for w in plan_tank(tank).heat_pump_w]

    assert tank.compressor_busy
    assert heated[0] == 1
    assert plan_tank(tank).heat_pump_w[0] == pytest.approx(tank.heat_w[0])


@pytest.mark.parametrize("handover_h", (None, 0.1))
def test_a_zone_run_handed_over_by_the_tank_loses_its_defrosts_heat(handover_h):
    """The floor loses it 10 to 40 minutes after the hand-over, each step the
    part of that it holds while the run is on: a run handed over in the plan,
    and one handed over 6 minutes ago."""

    loss_j = 0.3 * 3.6e6
    target = [10.0] * len(SOLAR_FORECAST_W)
    target[10] = 45.0
    data = _zone_input(
        target_temperature_top=tuple(target),
        outdoor_temperature_forecast=(0.0,) * len(SOLAR_FORECAST_W),
        # Cold enough to go on with the run under way, where there is one.
        zone_target_temperature=(20.0,) * len(SOLAR_FORECAST_W),
        zone_state=_zone_state(18.0, 18.0),
        space_on_current=handover_h is not None,
        space_handover_hours=handover_h,
    )
    result = MPCOptimizer(
        THERMAL_MODEL,
        MPCConfig(),
        cop_model=COP_MODEL,
        building_model=BUILDING_MODEL,
        space_cop_model=replace(
            COP_MODEL,
            start_ramp_seconds=0.0,
            defrost_heat_j=loss_j,
            start_defrost_max=1.0,
            start_defrost_half_outdoor_c=30.0,
            handover_defrost_s=(600.0, 2400.0),
        ),
    ).solve(data)
    on, tank = result.space_schedule, result.schedule
    lost_j, since_min = [], None if handover_h is None else 60.0 * handover_h

    for k in range(len(on)):
        if not on[k]:
            since_min = 0.0 if tank[k] else None

        if not on[k] or since_min is None:
            lost_j.append(0.0)
            continue

        within = min(since_min + 15.0, 40.0) - max(since_min, 10.0)
        lost_j.append(loss_j * max(0.0, within) / 30.0)
        since_min += 15.0

    assert handover_h is None or on[0]

    assert any(lost_j), "expected the tank to hand the run to the zone"

    a_d, b_d = discretize_zoh(*zone_state_space(BUILDING_MODEL), 900.0)
    state = np.array(data.zone_state, dtype=float)

    for k in range(len(on) - 1):
        floor_w = result.space_heat_w[k] - lost_j[k] / 900.0
        state = a_d @ state + b_d @ np.array(
            [0.0, 0.0, 0.0, 0.0, floor_w, 0.0, 0.0, 0.0, 0.0, 0.0]
        )

        assert float(zone_observation(BUILDING_MODEL) @ state) == pytest.approx(
            result.zone_temperatures[k + 1], abs=1e-4
        )


def test_a_zone_run_handed_over_by_the_tank_takes_the_loops_heat():
    """The water in the heat pump and its pipes, at the tank's temperature as
    the valve turns, flows on into the floor: the first step of a zone run the
    tank hands over takes that heat on top of the compressor's, and no other
    step does."""

    handover_j = 0.25 * 3.6e6
    target = [10.0] * len(SOLAR_FORECAST_W)
    target[10] = 45.0
    data = _zone_input(target_temperature_top=tuple(target))
    result = MPCOptimizer(
        THERMAL_MODEL,
        MPCConfig(),
        cop_model=COP_MODEL,
        building_model=BUILDING_MODEL,
        space_cop_model=replace(
            COP_MODEL, start_ramp_seconds=0.0, handover_heat_j=handover_j
        ),
    ).solve(data)
    handed = [
        k
        for k in range(1, len(result.schedule))
        if result.space_schedule[k] and result.schedule[k - 1]
    ]

    assert handed, "expected the tank to hand the run to the zone"

    a_d, b_d = discretize_zoh(*zone_state_space(BUILDING_MODEL), 900.0)
    state = np.array(data.zone_state, dtype=float)

    for k in range(len(result.schedule) - 1):
        floor_w = result.space_heat_w[k] + handover_j / 900.0 * (k in handed)
        state = a_d @ state + b_d @ np.array(
            [data.ambient_temperature, 0.0, 0.0, 0.0, floor_w, 0.0, 0.0, 0.0, 0.0, 0.0]
        )

        assert float(zone_observation(BUILDING_MODEL) @ state) == pytest.approx(
            result.zone_temperatures[k + 1], abs=1e-4
        )


def test_hot_water_is_heated_in_one_block_the_booster_finishing_it():
    """The heat pump to its limit and the booster on from there, one block
    before the target - not a block before a zone run and the booster's after
    it, with a second start (real data, 11 Oct)."""

    thermal_model = replace(
        THERMAL_MODEL,
        heat_pump_max_tank_temperature_c=55.0,
        max_tank_temperature_c=60.0,
        booster_heat_w=2000.0,
        booster_electrical_w=2400.0,
    )
    target = [10.0] * len(SOLAR_FORECAST_W)
    target[20] = 59.0
    result = MPCOptimizer(
        thermal_model,
        MPCConfig(),
        cop_model=COP_MODEL,
        building_model=BUILDING_MODEL,
    ).solve(_zone_input(target_temperature_top=tuple(target)))

    assert max(result.temperatures) > 55.0
    assert any(result.space_schedule)
    assert _blocks(result.schedule) == 1
    assert _compressor_starts(result) == 1


def test_the_zone_may_still_be_served_before_and_after_the_tank():
    """The restriction is on the tank, not on the valve.

    The heat pump interrupts space heating for a tank that calls and returns to
    it afterwards, so the zone may be served in more than one block within a
    run - only the tank may not.
    """

    optimizer = MPCOptimizer(
        THERMAL_MODEL,
        MPCConfig(),
        cop_model=COP_MODEL,
        building_model=BUILDING_MODEL,
    )
    result = optimizer.solve(
        _zone_input(target_temperature_top=(45.0,) * len(SOLAR_FORECAST_W))
    )

    # Nothing in the model forbids it; this only records that the tank's rule
    # was not accidentally applied to the zone as well.
    assert not hasattr(optimizer, "_space_done")
    assert _blocks(result.space_schedule) >= 1


@pytest.mark.parametrize("tank_steps, feasible", [(1, False), (2, True)])
def test_the_tank_part_of_a_zone_run_lasts_the_minimum_runtime(tank_steps, feasible):
    """The zone made up the compressor's minimum runtime, so a single quarter of
    hot water followed by a quarter of zone was a valid plan (real data, 4 Oct:
    one quarter at 20:45 from a solve stopped at its time limit)."""

    optimizer = MPCOptimizer(
        THERMAL_MODEL, MPCConfig(), cop_model=COP_MODEL, building_model=BUILDING_MODEL
    )
    model = optimizer._build_model(_zone_input())
    first = 8

    for k in range(first - 1, first + tank_steps + 1):
        model.boiler_on[k].fix(int(first <= k < first + tank_steps))

    solver = Highs()
    solver.config.load_solution = False
    results = solver.solve(model)

    assert (results.best_feasible_objective is not None) == feasible


def test_the_two_node_zone_is_brought_to_its_target():
    """The MPC plans against whichever structure it was handed.

    The air reaches the target and holds it. It arrives slightly late, because
    the compressor's heat enters the screed and reaches the air only through
    the coupling - that lag is the structure telling the truth about floor
    heating, not the plan giving up, so the transient shortfall is bounded
    rather than forbidden.
    """

    data = _zone_input(zone_state=_zone_state(19.5, 19.5))

    result = MPCOptimizer(
        THERMAL_MODEL,
        MPCConfig(),
        cop_model=COP_MODEL,
        building_model=BUILDING_MODEL,
    ).solve(data)

    assert any(result.space_schedule), "expected the zone to be heated"

    shortfall = max(
        target - temperature
        for temperature, target in zip(
            result.zone_temperatures, data.zone_target_temperature, strict=True
        )
    )

    assert shortfall < 0.25, f"zone dips {shortfall:.3f} K below target"
    assert result.zone_temperatures[-1] >= data.zone_target_temperature[-1] - 1e-6


def test_a_two_node_zone_is_not_planned_without_its_mass_temperature():
    """Nothing measures the screed, so a plan that needs it must be given the
    filter's estimate. Guessing it would silently decide whether the floor is
    charged or cold, which is the whole question the second state answers.
    """

    result = MPCOptimizer(
        THERMAL_MODEL,
        MPCConfig(),
        cop_model=COP_MODEL,
        building_model=BUILDING_MODEL,
    ).solve(_zone_input(zone_state=()))

    assert result.space_schedule == ()
    assert result.zone_temperatures == ()


def test_a_charged_screed_needs_less_heating_than_a_cold_one():
    """The effect the second state exists for.

    Same air temperature, same comfort target, same weather - only the heat
    already stored in the floor differs."""

    optimizer = MPCOptimizer(
        THERMAL_MODEL,
        MPCConfig(),
        cop_model=COP_MODEL,
        building_model=BUILDING_MODEL,
    )

    cold = optimizer.solve(_zone_input(zone_state=_zone_state(19.5, 18.0)))
    charged = optimizer.solve(_zone_input(zone_state=_zone_state(19.5, 24.0)))

    assert sum(charged.space_heat_w) < sum(cold.space_heat_w)


def test_solar_gain_displaces_heating_in_the_two_node_zone():
    """The sun warms the room node, and so displaces heating the compressor
    would otherwise have to deliver."""

    optimizer = MPCOptimizer(
        THERMAL_MODEL,
        MPCConfig(),
        cop_model=COP_MODEL,
        building_model=BUILDING_MODEL,
    )

    steps = len(SOLAR_FORECAST_W)
    dark = optimizer.solve(_zone_input(zone_state=_zone_state(19.5, 19.5)))
    sunny = optimizer.solve(
        _zone_input(
            zone_state=_zone_state(19.5, 19.5),
            zone_living_gain_w=(2000.0,) * steps,
        )
    )

    assert sum(sunny.space_heat_w) < sum(dark.space_heat_w)


def test_a_run_delivers_less_heat_in_the_step_it_starts_in():
    """A compressor takes minutes to reach full output, so the step it starts
    in carries only part of it - and the steps after it carry all of it."""

    ramped = replace(
        THERMAL_MODEL,
        q_in_steady_w=6000.0,
        q_in_ramp_seconds=900.0,
    )
    optimizer = MPCOptimizer(ramped, MPCConfig(), cop_model=COP_MODEL)

    target = [10.0] * len(SOLAR_FORECAST_W)
    target[18] = 45.0
    result = optimizer.solve(_make_input(target_temperature_top=tuple(target)))

    heating = [k for k, on in enumerate(result.schedule) if on]
    assert heating, "expected the tank to be heated"

    first = heating[0]
    # Half the ramp is still missing over a step as long as the ramp itself.
    assert result.heat_w[first] == pytest.approx(0.5 * 6000.0, rel=0.02)
    assert result.heat_w[first + 1] == pytest.approx(6000.0, rel=0.02)


def test_without_an_identified_ramp_every_step_is_a_full_one():
    """The constant-output model this replaced: no ramp, no reduction."""

    optimizer = MPCOptimizer(THERMAL_MODEL, MPCConfig(), cop_model=COP_MODEL)

    target = [10.0] * len(SOLAR_FORECAST_W)
    target[18] = 45.0
    result = optimizer.solve(_make_input(target_temperature_top=tuple(target)))

    heating = [k for k, on in enumerate(result.schedule) if on]

    assert result.heat_w[heating[0]] == pytest.approx(
        THERMAL_MODEL.q_in_nominal_w, rel=0.02
    )


def test_a_higher_ceiling_buffers_the_sun_in_the_floor_and_the_ceiling_bends():
    """Room above the target is what a floor buffer is charged into: with it the
    plan moves heat into the sunny hours. Past the heating ceiling the room
    costs comfort, squared, so the plan goes a few tenths beyond it at most."""

    steps = 96
    hour = (np.arange(steps) * 0.25 + 6.0) % 24.0
    sun = np.clip(4000.0 * np.sin(np.pi * (hour - 8.0) / 9.0), 0.0, None)
    sun[(hour < 8.0) | (hour > 17.0)] = 0.0
    sunny = sun > 500.0
    model = BuildingThermalModel(
        ua_envelope_w_per_k=80.0,
        ua_air_mass_w_per_k=650.0,
        c_air_j_per_k=2.6e6,
        c_mass_j_per_k=35.0e6,
        a_eff_m2=3.0,
        internal_gain_fraction=0.6,
        a_eff_rest_m2=0.0,
        ua_rooms_w_per_k=500.0,
        living_envelope_fraction=0.5,
        living_area_fraction=0.5,
        closed_shutter_gain_fraction=0.0,
    )
    data = _make_input(
        solar_forecast_w=list(sun),
        target_temperature_top=(10.0,) * steps,
        outdoor_temperature_forecast=(5.0,) * steps,
        zone_state=_zone_state(20.1, 20.4),
        zone_target_temperature=tuple(np.where(hour < 22.0, 20.0, 18.0)),
        zone_minimum_temperature=tuple(np.where(hour < 22.0, 20.0, 18.0)),
        zone_internal_gain_w=(150.0,) * steps,
    )
    optimizer = MPCOptimizer(
        THERMAL_MODEL, NO_EXPORT, cop_model=COP_MODEL, building_model=model
    )

    def sunny_heat(ceiling_c: float):
        result = optimizer.solve(
            replace(data, zone_maximum_temperature=(ceiling_c,) * steps)
        )
        assert max(result.zone_temperatures) <= ceiling_c + 0.3

        return float(np.asarray(result.space_heat_w)[sunny].sum())

    assert sunny_heat(22.0) > 1.3 * sunny_heat(20.3)


def _cold_day(steps: int = 96, **overrides):
    hour = (np.arange(steps) * 0.25 + 6.0) % 24.0
    defaults = dict(
        solar_forecast_w=[0.0] * steps,
        target_temperature_top=(10.0,) * steps,
        outdoor_temperature_forecast=(5.0,) * steps,
        zone_state=_zone_state(20.1, 20.2),
        zone_target_temperature=tuple(np.where(hour < 22.0, 20.0, 18.0)),
        zone_maximum_temperature=(21.5,) * steps,
        zone_internal_gain_w=(150.0,) * steps,
    )
    defaults.update(overrides)
    defaults.setdefault("zone_minimum_temperature", defaults["zone_target_temperature"])

    return _make_input(**defaults)


TWO_NODE = BuildingThermalModel(
    ua_envelope_w_per_k=80.0,
    ua_air_mass_w_per_k=650.0,
    c_air_j_per_k=2.6e6,
    c_mass_j_per_k=35.0e6,
    a_eff_m2=3.0,
    internal_gain_fraction=0.6,
    # Both rooms alike and closely coupled: these tests are about the plan,
    # not how the zone divides.
    a_eff_rest_m2=0.0,
    ua_rooms_w_per_k=500.0,
    living_envelope_fraction=0.5,
    living_area_fraction=0.5,
    closed_shutter_gain_fraction=0.0,
)


def test_space_runs_are_as_long_and_as_strong_as_the_heat_pump_makes_them():
    """Once its heating runs are known, the plan decides when the zone is heated
    but not how much: the heat follows from the curve and the floor, and a run
    lasts at least the compressor's own minimum runtime."""

    space = FloorCircuitModel(
        supply_at_zero_outdoor_c=28.0,
        supply_per_outdoor_k=-0.4,
        conductance_w_per_k=400.0,
    )
    result = MPCOptimizer(
        THERMAL_MODEL,
        MPCConfig(),
        cop_model=COP_MODEL,
        building_model=TWO_NODE,
        floor_circuit_model=space,
    ).solve(_cold_day())

    on = list(result.space_schedule)
    heat = np.asarray(result.space_heat_w)

    assert any(on), "expected the zone to be heated"
    # What a floor near room temperature takes from the curve's 26 degC water
    # (400 W/K over about 6 K), not the compressor's full output.
    assert heat.max() < 400.0 * (26.0 - 19.5)
    assert heat.max() < THERMAL_MODEL.q_in_nominal_w

    runs = []
    for k, value in enumerate(on):
        if value and (k == 0 or not on[k - 1]):
            runs.append(1)
        elif value:
            runs[-1] += 1

    # A run cut off by the end of the horizon may be shorter.
    assert all(
        length >= MPCConfig().compressor_min_runtime_steps for length in runs[:-1]
    )


def test_a_run_into_a_screed_falls_off_as_it_warms():
    """On its own curve the heat pump holds its supply; the water heats the
    screed first, so a run delivers less each step as that warms."""

    building = replace(
        TWO_NODE, screed_capacity_j_per_k=4.0e6, screed_to_slab_w_per_k=800.0
    )
    space = FloorCircuitModel(
        supply_at_zero_outdoor_c=28.0,
        supply_per_outdoor_k=0.0,
        conductance_w_per_k=600.0,
    )
    day = _cold_day()
    # The screeds at their slabs' temperature, nothing having heated them.
    day = replace(day, zone_state=day.zone_state + day.zone_state[2:4])
    result = MPCOptimizer(
        THERMAL_MODEL,
        MPCConfig(),
        cop_model=COP_MODEL,
        building_model=building,
        floor_circuit_model=space,
    ).solve(day)

    on = list(result.space_schedule)
    heat = np.asarray(result.space_heat_w)
    first = on.index(1)
    last = first

    while last + 1 < len(on) and on[last + 1] and heat[last + 1] > 0.0:
        last += 1

    # From its second step: the first is the horizon's first, a start part of
    # a quarter hour.
    assert last - first >= 3, "expected a run of several steps"
    assert np.all(np.diff(heat[first + 1 : last + 1]) <= 1e-6)
    assert heat[last] < heat[first + 1] - 300.0


HEATING = FloorCircuitModel(
    supply_at_zero_outdoor_c=28.0,
    supply_per_outdoor_k=-0.4,
    conductance_w_per_k=400.0,
)


def _heat(space_cop_model=COP_MODEL):
    # The slabs settled above the air by the air's loss over ua_air_mass:
    # (80 W/K x 15.1 K - 90 W) / 650 W/K = 1.7 K at 5 degC outdoors.
    return MPCOptimizer(
        THERMAL_MODEL,
        MPCConfig(),
        cop_model=COP_MODEL,
        building_model=TWO_NODE,
        floor_circuit_model=HEATING,
        space_cop_model=space_cop_model,
    ).solve(_cold_day(steps=48, zone_state=_zone_state(20.1, 21.8)))


def test_negative_prices_leave_a_plan_that_draws_what_its_heat_takes():
    """Paid to draw (EPEX below zero on a sunny spring day), the program had no
    bound on the power and found no plan at all."""

    steps = 24
    cheap = range(8, 16)
    result = MPCOptimizer(
        THERMAL_MODEL,
        MPCConfig(),
        cop_model=COP_MODEL,
        building_model=TWO_NODE,
        floor_circuit_model=HEATING,
        space_cop_model=COP_MODEL,
    ).solve(
        _cold_day(
            steps=steps,
            import_price_eur_per_kwh=tuple(
                -0.05 if k in cheap else 0.25 for k in range(steps)
            ),
            export_price_eur_per_kwh=tuple(
                -0.20 if k in cheap else 0.07 for k in range(steps)
            ),
        )
    )
    drawn_w = np.add(result.electrical_power_w, result.space_electrical_w)

    assert any(result.space_schedule[k] for k in cheap)
    assert np.array(result.electricity_step_kwh) == pytest.approx(
        drawn_w * 0.25 / 1000.0, abs=1e-3
    )


def test_paid_to_draw_the_tank_starts_no_run_its_limit_leaves_no_room_for():
    """Heated on to its limit, a second run's minimum runtime no longer fits
    under it: between two grid points that start was taken as feasible, and
    the plan found no step on from it."""

    steps, limit_c, zone_from = 24, 45.0, 19
    paid = range(9, 18)
    optimizer = MPCOptimizer(
        replace(THERMAL_MODEL, max_tank_temperature_c=limit_c),
        MPCConfig(compressor_min_runtime_steps=4),
        cop_model=COP_MODEL,
    )
    tank = optimizer._tank_setting(
        _make_input(
            solar_forecast_w=[0.0] * steps,
            current_temp_top=21.0,
            current_temp_bottom=21.0,
            import_price_eur_per_kwh=tuple(
                -0.05 if k in paid else 0.25 for k in range(steps)
            ),
            export_price_eur_per_kwh=tuple(
                -0.20 if k in paid else 0.07 for k in range(steps)
            ),
            idle_elapsed_hours=5.0,
        )
    )
    plan = plan_tank(tank, [int(k >= zone_from) for k in range(steps)])

    assert any(plan.heat_pump_w)
    assert max(plan.temperatures) <= limit_c + 1e-6


def test_a_plan_takes_the_envelope_of_each_step():
    """An envelope given per step (MPCInput.zone_envelope_w_per_k) is planned
    as a building with that envelope."""

    leakier = TWO_NODE.ua_envelope_w_per_k + 40.0

    def plan(building, **overrides):
        return MPCOptimizer(
            THERMAL_MODEL,
            MPCConfig(),
            cop_model=COP_MODEL,
            building_model=building,
            floor_circuit_model=HEATING,
            space_cop_model=COP_MODEL,
        ).solve(_cold_day(steps=24, **overrides))

    scheduled = plan(TWO_NODE, zone_envelope_w_per_k=(leakier,) * 24)
    constant = plan(replace(TWO_NODE, ua_envelope_w_per_k=leakier))

    assert scheduled.zone_temperatures == pytest.approx(constant.zone_temperatures)
    assert scheduled.space_heat_w == pytest.approx(constant.space_heat_w, abs=1.0)


def test_a_plan_through_the_living_rooms_loops_alone_heats_its_floor():
    """With the rest's loops closed (MPCInput.zone_floor_open) the plan's floor
    heat lands under the living room alone, and the circuit passes what the
    open pipes do at the flow through them: the supply is that floor plus
    Q / G. Per step: open first, the rest's loops closing within the run."""

    share = TWO_NODE.living_area_fraction
    circuit = replace(HEATING, pipe_ua_w_per_k=480.0, flow_lpm=18.0)
    closed = [k >= 8 for k in range(48)]
    data = _cold_day(
        steps=48,
        zone_floor_open=tuple((share, 0.0 if shut else 1.0 - share) for shut in closed),
        zone_loop_flows=((share, 16.0), (1.0, 18.0)),
    )
    result = MPCOptimizer(
        THERMAL_MODEL,
        MPCConfig(),
        cop_model=COP_MODEL,
        building_model=TWO_NODE,
        floor_circuit_model=circuit,
        space_cop_model=COP_MODEL,
    ).solve(data)
    conductance = np.array(
        [
            floor_circuit_conductance_w_per_k(circuit, share, 16.0)
            if shut
            else floor_circuit_conductance_w_per_k(circuit, 1.0, 18.0)
            for shut in closed
        ]
    )
    heat = np.asarray(result.space_heat_w)
    living_floor = np.asarray(result.zone_mass_temperatures)
    on = heat > 1.0

    assert (on & np.array(closed)).any(), "expected heat with the rest closed"
    assert (on & ~np.array(closed)).any(), "expected heat with the rest open"
    assert np.asarray(result.space_supply_c)[on] == pytest.approx(
        living_floor[on] + heat[on] / conductance[on]
    )

    a_d, b_d = discretize_zoh(*zone_state_space(TWO_NODE), 900.0)
    state = np.array(data.zone_state)

    for k in range(len(heat) - 1):
        moved = (1.0 - share) * heat[k] if closed[k] else 0.0
        state = a_d @ state + b_d @ np.array(
            [5.0, 150.0, 0.0, 0.0, heat[k], moved, 0.0, 0.0, 0.0, 0.0]
        )
        assert living_floor[k + 1] == pytest.approx(state[2], abs=1e-4)


def test_a_rest_rooms_loops_open_while_it_is_below_its_setpoint_in_the_plans_own_runs():
    """A rest room's loops are open in the steps the room - carried along the
    rest's drift and the rest's rise from the plan's own runs - is below its
    thermostat's setpoint, at the flow through the loops open: shut above it
    now, open once it has cooled, shut again within the run that warms it,
    where left alone it would have stayed open."""

    share = TWO_NODE.living_area_fraction
    steps = 48
    outdoor_c = 12.0
    a_d, b_d = discretize_zoh(*zone_state_space(TWO_NODE), 900.0)
    data = _cold_day(
        steps=steps,
        outdoor_temperature_forecast=(outdoor_c,) * steps,
        zone_loop_flows=((share, 16.0), (1.0, 18.0)),
    )
    unheated = [np.array(data.zone_state)]

    for _ in range(steps - 1):
        unheated.append(
            a_d @ unheated[-1]
            + b_d @ np.array([outdoor_c, 150.0, 0, 0, 0, 0, 0, 0, 0, 0])
        )

    rest_row = zone_observations(TWO_NODE)[1]
    drift_k = np.array([rest_row @ (state - unheated[0]) for state in unheated])
    headroom_k = -0.05
    result = MPCOptimizer(
        THERMAL_MODEL,
        MPCConfig(),
        cop_model=COP_MODEL,
        building_model=TWO_NODE,
        floor_circuit_model=replace(HEATING, pipe_ua_w_per_k=480.0, flow_lpm=18.0),
        space_cop_model=COP_MODEL,
    ).solve(replace(data, zone_rest_rooms=((1.0 - share, headroom_k, 1.0),)))
    on = np.array(result.space_schedule) > 0.5
    flow = np.array(result.zone_floor_flow_lpm)

    assert flow[0] == pytest.approx(16.0)
    assert np.any(on & np.isclose(flow, 18.0))
    assert np.any(on & np.isclose(flow, 16.0) & (drift_k < headroom_k))


def test_the_search_prices_the_programs_plan_as_it_is_kept():
    """The search prices the program's plan through the loops its own runs
    leave open, as the plan is kept: left alone, a rest room stayed open all
    run and a run going on too long looked the cheaper (real data, 18 Dec 2026:
    5 ct)."""

    steps = 48
    share = TWO_NODE.living_area_fraction
    off = (0,) * steps
    plan = (tuple(int(8 <= k < 28) for k in range(steps)), off, off)
    data = _cold_day(
        steps=steps,
        outdoor_temperature_forecast=(12.0,) * steps,
        zone_state=_zone_state(19.5, 20.5),
        zone_minimum_temperature=(17.0,) * steps,
        zone_loop_flows=((share, 16.0), (1.0, 18.0)),
        zone_rest_rooms=((1.0 - share, 0.05, 1.0),),
        previous_space_on=plan[0],
    )
    optimizer = MPCOptimizer(
        THERMAL_MODEL,
        MPCConfig(),
        cop_model=COP_MODEL,
        building_model=TWO_NODE,
        floor_circuit_model=replace(HEATING, pipe_ua_w_per_k=480.0, flow_lpm=18.0),
        space_cop_model=COP_MODEL,
    )
    tank = optimizer._tank_setting(data)
    searched, cost, _ = optimizer._search(data, tank, time.monotonic(), plan)

    assert searched == plan
    assert cost == pytest.approx(
        optimizer._held_result(data, tank, plan).objective_value, abs=1e-4
    )


def test_the_search_moves_heat_from_today_to_tomorrow():
    """A plan that heats on today and too short tomorrow is put right by the
    search itself, tomorrow's run grown for today's: with moves on today's
    runs only, every solve after held such a plan (replay of 14 Dec 2026)."""

    num_steps = 96
    off = (0,) * num_steps
    # The day turns at step 48; the next one is to be as warm as this one.
    data = _cold_day(
        steps=num_steps,
        outdoor_temperature_forecast=(12.0,) * num_steps,
        zone_state=_zone_state(20.0, 20.5),
        zone_target_temperature=(20.0,) * num_steps,
        zone_minimum_temperature=(17.0,) * num_steps,
        zone_maximum_temperature=(20.5,) * num_steps,
        zone_local_day=tuple(int(k >= 48) for k in range(num_steps)),
    )
    optimizer = MPCOptimizer(
        THERMAL_MODEL,
        MPCConfig(),
        cop_model=COP_MODEL,
        building_model=TWO_NODE,
        floor_circuit_model=HEATING,
        space_cop_model=COP_MODEL,
    )
    tank = optimizer._tank_setting(data)
    long = (
        tuple(int(8 <= k < 32 or 60 <= k < 64) for k in range(num_steps)),
        off,
        off,
    )
    data = replace(data, previous_space_on=long[0])
    plan, cost, _ = optimizer._search(data, tank, time.monotonic() + 10, long)

    assert sum(plan[0][:48]) < sum(long[0][:48])
    assert sum(plan[0][48:]) > sum(long[0][48:])
    assert cost < optimizer._held_result(data, tank, long).objective_value


def _search_day(**overrides):
    """Two days of 12 h each, the optimizer for them and its tank, for a
    search from a plan of one's own."""

    num_steps = 96
    data = _cold_day(
        steps=num_steps,
        outdoor_temperature_forecast=(12.0,) * num_steps,
        zone_state=_zone_state(20.0, 20.5),
        zone_target_temperature=(20.0,) * num_steps,
        zone_minimum_temperature=(18.0,) * num_steps,
        zone_maximum_temperature=(21.5,) * num_steps,
        zone_local_day=tuple(int(k >= 48) for k in range(num_steps)),
        **overrides,
    )
    optimizer = MPCOptimizer(
        THERMAL_MODEL,
        MPCConfig(),
        cop_model=COP_MODEL,
        building_model=TWO_NODE,
        floor_circuit_model=HEATING,
        space_cop_model=COP_MODEL,
    )

    return data, optimizer, optimizer._tank_setting(data)


def _on(*spans, steps=96):
    return tuple(int(any(a <= k < b for a, b in spans)) for k in range(steps))


def _ticking(monkeypatch):
    """A clock a second on at every look: the same moves on any machine."""

    ticks = itertools.count()
    monkeypatch.setattr(
        optimizer_module, "time", SimpleNamespace(monotonic=lambda: float(next(ticks)))
    )


def test_the_search_moves_the_floor_and_its_hot_water_together(monkeypatch):
    """Power turns cheap in the afternoon: the run and the hot water it hands
    over to move there in one go, each alone dearer on the way."""

    price = tuple(0.1 if k % 48 in range(24, 42) else 0.3 for k in range(96))
    data, optimizer, tank = _search_day(import_price_eur_per_kwh=price)
    early = (_on((2, 12), (70, 80)), _on((12, 17)), _on())
    _ticking(monkeypatch)
    plan, cost, _ = optimizer._search(data, tank, 120.0, early)

    assert any(plan[1][:48])
    block = plan[1].index(1)
    assert block >= 24 and plan[0][block - 1]
    assert cost < optimizer._held_result(data, tank, early).objective_value


def test_the_search_finds_the_cheaper_of_two_valleys(monkeypatch):
    """Power cheap in the morning and the afternoon, each a valley of its own
    for the hot water, a dearer hour between: the search finds a plan as cheap
    as the afternoon's, tomorrow's run starting later with it (1 Jan 2027: the
    floor at 07:00 rather than 09:30)."""

    price = tuple(
        0.15 if k % 48 in (*range(6, 18), *range(28, 42)) else 0.3 for k in range(96)
    )
    data, optimizer, tank = _search_day(import_price_eur_per_kwh=price)
    early = (_on((2, 12), (70, 80)), _on((12, 17)), _on())
    afternoon = (_on((3, 31), (76, 80)), _on((31, 33)), _on())
    _ticking(monkeypatch)
    _, cost, _ = optimizer._search(data, tank, 160.0, early)

    known = optimizer._held_result(data, tank, afternoon).objective_value
    assert cost < known + PLAN_HOLD_EUR


def test_the_search_starts_a_run_up_to_tomorrows_hot_water(monkeypatch):
    """A plan heating long today and not at all tomorrow trades with the floor
    up to tomorrow's hot water, where it has no run yet to lengthen."""

    data, optimizer, tank = _search_day()
    long = (_on((4, 36)), _on((75, 80)), _on())
    _ticking(monkeypatch)
    plan, _, _ = optimizer._search(data, tank, 400.0, long)

    assert plan[1][75] and plan[0][74]
    assert sum(plan[0][:48]) < 31


def test_a_plan_presolve_calls_infeasible_is_solved_without_it(monkeypatch):
    """HiGHS's presolve called a plan of the search infeasible that holds, and
    the program's dearer one was kept (22 Dec 2026)."""

    data, optimizer, tank = _search_day()
    plan = (_on((4, 20), (60, 76)), _on(), _on())
    expected = optimizer._held_result(data, tank, plan)
    solve, tried = Highs.solve, []

    def failing(self, model, **kwargs):
        tried.append(self.highs_options["presolve"])
        results = solve(self, model, **kwargs)

        if tried[-1] != "off":
            results.termination_condition = TerminationCondition.infeasible

        return results

    monkeypatch.setattr(Highs, "solve", failing)
    result = optimizer._held_result(data, tank, plan)

    assert tried == ["choose", "off"]
    assert result.objective_value == pytest.approx(expected.objective_value, abs=1e-6)


def test_a_plan_is_carried_on_without_the_program(monkeypatch):
    """Without the program the previous plan is priced, moved where that is
    cheaper and kept; a plan that misses the zone's band is the program's to
    solve after all."""

    num_steps = 48
    data = _cold_day(
        steps=num_steps,
        outdoor_temperature_forecast=(12.0,) * num_steps,
        zone_state=_zone_state(20.0, 20.5),
        zone_minimum_temperature=(17.0,) * num_steps,
    )
    optimizer = MPCOptimizer(
        THERMAL_MODEL,
        MPCConfig(),
        cop_model=COP_MODEL,
        building_model=TWO_NODE,
        floor_circuit_model=HEATING,
        space_cop_model=COP_MODEL,
    )
    solved = optimizer.solve(data)
    programs = []
    program = MPCOptimizer._solve_with_zone

    def counted(self, *args):
        programs.append(args)
        return program(self, *args)

    monkeypatch.setattr(MPCOptimizer, "_solve_with_zone", counted)
    previous = replace(
        data,
        previous_space_on=tuple(solved.space_schedule),
        previous_tank_on=tuple(solved.schedule),
    )
    carried = optimizer.solve(previous, program=False)

    assert not programs
    assert carried.objective_value <= solved.objective_value + PLAN_HOLD_EUR

    # Found, but short of a promise, or not holding any more: no plan to
    # carry on.
    held = MPCOptimizer._held_result

    for missed in ({"zone_below_band_k": 0.2}, {"tank_below_band_k": 0.2}, None):
        programs.clear()

        def missing(self, *args, missed=missed):
            if programs:
                return held(self, *args)

            return missed and replace(held(self, *args), **missed)

        monkeypatch.setattr(MPCOptimizer, "_held_result", missing)
        again = optimizer.solve(previous, program=False)

        assert len(programs) == 1
        assert max(again.zone_below_band_k, again.tank_below_band_k) < 1e-3


def test_a_plan_sound_on_the_searchs_prices_only_is_not_kept(monkeypatch):
    """The search prices through the loops the program's runs leave open. A
    plan, the previous one held to or not, that misses the band through its
    own is not taken over the program's, and is searched from once more,
    through those (replay, 1 Jan 2027: 65.5 EUR kept over 1.21)."""

    optimizer = MPCOptimizer(THERMAL_MODEL, MPCConfig())
    data = _make_input()
    program, short, mended = (((k,), (0,), (0,)) for k in range(3))

    def priced(eur, missed_k):
        return replace(
            optimizer.solve(data), objective_value=eur, zone_below_band_k=missed_k
        )

    sound = priced(1.21, 0.0)
    results = {short: priced(65.5, 0.05), mended: priced(1.10, 0.0)}
    found = {program: short, short: mended}
    monkeypatch.setattr(optimizer, "_held_result", lambda *args: results[args[2]])
    monkeypatch.setattr(
        optimizer, "_search", lambda *args: (found[args[3]], 1.08, True)
    )

    assert optimizer._searched(data, None, 0.0, program, sound) == results[mended]

    found[short] = short

    assert optimizer._searched(data, None, 0.0, program, sound) == sound


def test_a_run_too_long_is_shortened_before_the_time_goes_into_the_seeds(monkeypatch):
    """The small moves on the program's plan come before the search's own
    starting plans, whose tank plans take a slow host all the time it has: at
    its time limit every morning, it moved nothing (18 Dec 2026). The clock
    here runs out at the first of those tank plans."""

    num_steps = 48
    off = (0,) * num_steps
    long = (tuple(int(4 <= k < 40) for k in range(num_steps)), off, off)
    data = _cold_day(
        steps=num_steps,
        outdoor_temperature_forecast=(12.0,) * num_steps,
        zone_state=_zone_state(20.0, 20.5),
        zone_minimum_temperature=(17.0,) * num_steps,
        zone_maximum_temperature=(20.5,) * num_steps,
        previous_space_on=long[0],
    )
    optimizer = MPCOptimizer(
        THERMAL_MODEL,
        MPCConfig(),
        cop_model=COP_MODEL,
        building_model=TWO_NODE,
        floor_circuit_model=HEATING,
        space_cop_model=COP_MODEL,
    )
    tank = optimizer._tank_setting(data)
    clock = [0.0]

    # No seed is of any use: the tank heated throughout.
    def slow_seed(plan):
        clock[0] = 1.0
        return ((1, 1),) * num_steps

    monkeypatch.setattr(
        optimizer_module, "time", SimpleNamespace(monotonic=lambda: clock[0])
    )
    monkeypatch.setattr(optimizer_module, "_runs", slow_seed)
    plan, cost, _ = optimizer._search(data, tank, 0.5, long, [1.0] * num_steps)
    kept = optimizer._held_result(data, tank, long).objective_value

    assert cost < kept - 0.01
    assert 0 < sum(plan[0]) < sum(long[0])


@pytest.mark.parametrize(
    ("zone_steps", "feasible"), [(1, False), (2, False), (3, False), (4, True)]
)
def test_a_run_the_zone_starts_serves_the_zone_an_hour_before_the_tank(
    zone_steps, feasible
):
    """A run the zone starts serves the zone an hour before the tank takes it
    over (MPCConfig.zone_min_runtime_steps): no half hour on the floor ahead
    of hot water (user, 14 Nov 2026)."""

    from pyomo.contrib.appsi.base import TerminationCondition

    steps = 24
    target = [10.0] * steps
    target[-1] = 45.0
    data = _cold_day(steps=steps, target_temperature_top=tuple(target))
    optimizer = MPCOptimizer(
        THERMAL_MODEL,
        MPCConfig(),
        cop_model=COP_MODEL,
        building_model=TWO_NODE,
        floor_circuit_model=HEATING,
        space_cop_model=COP_MODEL,
    )
    model = optimizer._build_model(data, optimizer._tank_setting(data))
    first = 4

    for k in model.K:
        zone = first <= k < first + zone_steps
        model.space_on[k].fix(int(zone))
        model.boiler_on[k].fix(int(first + zone_steps <= k < first + zone_steps + 4))

    results = optimizer._solver().solve(model)
    solved = results.termination_condition == TerminationCondition.optimal

    assert solved == feasible


def test_a_floor_run_under_way_keeps_the_zone_its_minimum_runtime(caplog):
    """A floor run the zone started keeps the compressor for the minimum
    runtime from its start, as one the plan starts does: hot water does not
    take it over minutes into it (real data, 1 Nov 2026: a run started by hand
    at the thermostat planned over to the tank 9 minutes in). The previous
    plan, which did not have that run, still starts the solve."""

    steps = 24
    target = [10.0] * 4 + [45.0] * (steps - 4)
    day = replace(
        _cold_day(steps=steps, target_temperature_top=tuple(target)),
        current_temp_top=35.0,
        current_temp_bottom=35.0,
        zone_state=_zone_state(20.8, 21.0),
        idle_elapsed_hours=5.0,
        space_on_current=True,
    )
    optimizer = MPCOptimizer(
        THERMAL_MODEL,
        MPCConfig(),
        cop_model=COP_MODEL,
        building_model=TWO_NODE,
        floor_circuit_model=HEATING,
        space_cop_model=COP_MODEL,
    )
    # Without a start on the zone - a run the tank handed over - the zone
    # may stop now, but the run has heated the tank (tank_in_run): the tank
    # again only after the compressor's least pause, not the next quarter
    # hour after a stop now; ten minutes into a run the zone started, not
    # before the half hour is up.
    free = optimizer.solve(day)

    with caplog.at_level("INFO", logger="features.optimizer"):
        held = optimizer.solve(
            replace(day, space_elapsed_hours=10 / 60, previous_space_on=(0,) * steps)
        )

    assert "Previous plan does not hold" not in caplog.text
    min_off = MPCConfig().heat_pump_min_off_steps
    assert free.space_schedule[0] == 0
    assert not any(free.schedule[:min_off])
    assert free.schedule[min_off] == 1
    assert held.space_schedule[:2] == (1, 1)
    assert held.schedule[:2] == (0, 0)


def test_a_run_the_zone_opens_draws_the_starts_measured_power():
    """The compressor's start-up is the same in every mode, so a run the zone
    opens draws the start's measured power over its first step, as the tank's
    does - its running draw above the least heat's on top - and from the next
    step on its running draw."""

    start_w = 900.0
    cop = replace(COP_MODEL, start_step_power_w=start_w)
    data = _cold_day(steps=48)
    result = MPCOptimizer(
        THERMAL_MODEL,
        MPCConfig(),
        cop_model=COP_MODEL,
        building_model=TWO_NODE,
        floor_circuit_model=HEATING,
        space_cop_model=cop,
    ).solve(data)
    on = list(result.space_schedule)
    first = on.index(1)

    before = (
        result.schedule[first - 1]
        if first
        else data.boiler_on_current or data.space_on_current
    )

    assert not before, "expected the zone to start the compressor"
    assert on[first + 1], "expected the run to go on"

    def draw(k: int, heat_w: float, supply_c: float) -> float:
        return heat_w / float(
            cop.clamped_cop(data.outdoor_temperature_forecast[k], supply_c)
        )

    heat = result.space_heat_w
    supply = result.space_supply_c
    # The floor the water delivers against, nothing heated before this run.
    sink_c = supply[first] - heat[first] / HEATING.conductance_w_per_k
    least_w = LEAST_W
    expected_w = (
        start_w
        + draw(first, heat[first], supply[first])
        - draw(first, least_w, sink_c + least_w / HEATING.conductance_w_per_k)
    )

    assert result.space_electrical_w[first] == pytest.approx(expected_w, rel=0.02)
    assert result.space_electrical_w[first + 1] == pytest.approx(
        draw(first + 1, heat[first + 1], supply[first + 1]), rel=0.02
    )


def test_a_runs_heat_never_rises():
    """The plan chooses the supply, and with it the heat - but within a run
    only ever holds or lowers it, as the heat pump at its setpoint does."""

    result = _heat()
    on = list(result.space_schedule)
    heat = np.asarray(result.space_heat_w)

    assert any(on), "expected the zone to be heated"

    for k in range(len(on) - 1):
        if on[k] and on[k + 1]:
            assert heat[k + 1] <= heat[k] + 1e-6


def test_with_the_bias_steering_a_run_heats_at_its_least_but_into_export():
    """Where the bias steers the heat (MPCInput.zone_auto_adaptive) a run heats
    at the compressor's least - comfort from a longer run, not more power -
    or, rising, at the heat solar the house would otherwise export buys, as
    the bias does: a sun the floor's least draw takes all of adds nothing."""

    hour = np.arange(48) * 0.25 + 6.0
    optimizer = MPCOptimizer(
        THERMAL_MODEL,
        MPCConfig(),
        cop_model=COP_MODEL,
        building_model=TWO_NODE,
        floor_circuit_model=HEATING,
        space_cop_model=COP_MODEL,
    )
    least_w = LEAST_W

    def plan(peak_w: float, steered: bool = True):
        sun_w = np.clip((hour - 8.0) / 4.0, 0.0, 1.0) * peak_w
        result = optimizer.solve(
            _cold_day(
                steps=48, solar_forecast_w=list(sun_w), zone_auto_adaptive=steered
            )
        )
        on = np.asarray(result.space_schedule, dtype=bool)
        heat = np.asarray(result.space_heat_w)
        above = on & (heat > least_w + 1.0)
        power = np.asarray(result.space_electrical_w)

        # The sun's heat is priced at the floor left unheated; the floor the
        # run warms takes a few watts more (1-2%).
        assert not steered or (power[above] <= 1.02 * sun_w[above] + 1.0).all()

        return on, heat, above

    # No sun: the least throughout, steered or not.
    assert not plan(0.0)[2].any()
    assert not plan(0.0, steered=False)[2].any()

    # Sun beyond the least's ~0.35 kW draw: more, only where it pays for it;
    # 250 W, which that draw takes all of: nothing more. Without the bias
    # nothing asks for the sun's heat: the least.
    assert plan(1500.0)[2].any()
    assert not plan(250.0)[2].any()
    assert not plan(1500.0, steered=False)[2].any()


def test_a_steered_run_rises_no_more_than_its_suns_heat():
    """The bias holds the larger of the least and the sun's heat, so a run's
    heat rises by no more than the sun's heat does: under a level sun no plan
    takes more in one quarter hour than in the one before (14 Nov 2026: up
    and down by 0.4-0.6 kW, the supply by a degree)."""

    hour = np.arange(48) * 0.25 + 6.0
    model = MPCOptimizer(
        THERMAL_MODEL,
        MPCConfig(),
        cop_model=COP_MODEL,
        building_model=TWO_NODE,
        floor_circuit_model=replace(HEATING, min_supply_c=28.0),
        space_cop_model=COP_MODEL,
    )._build_model(
        _cold_day(
            steps=48,
            solar_forecast_w=list(np.where(hour >= 9.0, 700.0, 0.0)),
            zone_auto_adaptive=True,
        )
    )
    k = int(np.flatnonzero(hour == 11.0)[0])

    for i in model.K:
        model.space_on[i].fix(int(k - 8 <= i <= k + 8))
        model.boiler_on[i].fix(0)

    model.objective.deactivate()
    model.rise = pyo.Objective(
        expr=model.q_space_w[k + 1] - model.q_space_w[k], sense=pyo.maximize
    )
    solver = Highs()
    solver.config.load_solution = False

    # A few watts: the sun's heat itself creeps up as the floor warms.
    assert solver.solve(model).best_feasible_objective <= 10.0


def test_in_the_cold_the_plan_expects_no_sun_the_bias_cannot_ask_for():
    """Below the controller's cold-widened least rise the bias leaves a run at
    its least (domain.ecodan.setpoint_bias_k): at -5 degC that rise at 18
    L/min is more than 1 kW of sun buys, so the plan expects the least; at
    5 degC it is not."""

    hour = np.arange(48) * 0.25 + 6.0
    sun_w = list(np.clip((hour - 8.0) / 4.0, 0.0, 1.0) * 1000.0)
    optimizer = MPCOptimizer(
        THERMAL_MODEL,
        MPCConfig(),
        cop_model=COP_MODEL,
        building_model=TWO_NODE,
        floor_circuit_model=HEATING,
        space_cop_model=COP_MODEL,
    )

    def most_w(outdoor_c: float) -> float:
        result = optimizer.solve(
            _cold_day(
                steps=48,
                solar_forecast_w=sun_w,
                outdoor_temperature_forecast=(outdoor_c,) * 48,
                zone_loop_flows=((1.0, 18.0),),
                zone_auto_adaptive=True,
            )
        )
        return max(result.space_heat_w)

    # The least at 18 L/min: the base rise, more than the held speed's heat.
    least_w = ecodan.least_heat_w(COP_MODEL, 0.0, 18.0)

    assert least_w > LEAST_W
    assert most_w(-5.0) <= least_w + 1.0
    assert most_w(5.0) > least_w + 1000.0


def test_a_steered_runs_sun_heat_does_not_follow_the_baseloads_quarter_hours():
    """The bias follows the surplus over 10-20 minutes past a deadband, and the
    baseload forecast's shape within an hour is noise (13 Nov 2026: 0.5-1 kW
    up and down per quarter hour): steady sun with a load alternating by
    quarter hour plans a steady run."""

    steps = 48
    baseload_w = tuple(300.0 if k % 2 else 600.0 for k in range(steps))
    result = MPCOptimizer(
        THERMAL_MODEL,
        MPCConfig(),
        cop_model=COP_MODEL,
        building_model=TWO_NODE,
        floor_circuit_model=HEATING,
        space_cop_model=COP_MODEL,
    ).solve(
        _cold_day(
            steps=steps,
            solar_forecast_w=[1300.0] * steps,
            baseload_forecast_w=baseload_w,
            outdoor_temperature_forecast=(5.0,) * steps,
            zone_state=_zone_state(19.8, 19.8),
            zone_auto_adaptive=True,
            space_on_current=True,
        )
    )
    heat = np.asarray(result.space_heat_w)
    on = np.asarray(result.space_schedule, dtype=bool)
    run = heat[2:8][on[2:8]]

    assert len(run) >= 4, "expected a run in the sun"
    assert run.max() - run.min() < 100.0


def test_a_steered_run_expects_the_sun_the_bias_holds():
    """The bias rises only to a surplus held 20 minutes, so the plan expects
    the least of this step's and the one before's under the forecast's
    spread: less sun's heat with a wide band than with a narrow one, and none
    in the first sunny step after a dark one."""

    steps = 48
    sun_w = [0.0] * 4 + [800.0] * (steps - 4)

    def heat(p10_w: float, p90_w: float) -> np.ndarray:
        return np.asarray(
            MPCOptimizer(
                THERMAL_MODEL,
                MPCConfig(),
                cop_model=COP_MODEL,
                building_model=TWO_NODE,
                floor_circuit_model=HEATING,
                space_cop_model=COP_MODEL,
            )
            .solve(
                _cold_day(
                    steps=steps,
                    solar_forecast_w=sun_w,
                    solar_p10_w=tuple(max(s - p10_w, 0.0) for s in sun_w),
                    solar_p90_w=tuple(s + p90_w if s else 0.0 for s in sun_w),
                    outdoor_temperature_forecast=(5.0,) * steps,
                    zone_state=_zone_state(19.8, 19.8),
                    zone_auto_adaptive=True,
                    space_on_current=True,
                )
            )
            .space_heat_w
        )

    narrow, wide = heat(50.0, 50.0), heat(400.0, 400.0)

    assert narrow[4] < narrow[6] - 500.0, "expected no sun's heat before it held"
    assert wide[6:10].mean() < narrow[6:10].mean() - 300.0


def test_a_steered_run_goes_on_at_its_least_once_the_sun_has_gone():
    """The bias lowers the supply with the heat once the sun's heat ends; the
    controller never asks below the loop's water, so the run goes on - not
    stopped a quarter hour and started again (13 Nov 2026)."""

    steps = 48
    sun_w = [3000.0] * 2 + [0.0] * (steps - 2)
    result = MPCOptimizer(
        THERMAL_MODEL,
        MPCConfig(),
        cop_model=COP_MODEL,
        building_model=TWO_NODE,
        floor_circuit_model=HEATING,
        space_cop_model=COP_MODEL,
    ).solve(
        _cold_day(
            steps=steps,
            solar_forecast_w=sun_w,
            outdoor_temperature_forecast=(0.0,) * steps,
            zone_state=_zone_state(19.8, 19.8),
            zone_auto_adaptive=True,
            space_on_current=True,
        )
    )
    on = result.space_schedule
    supply = result.space_supply_c

    assert on[0] and on[1] and on[2], "expected the run to go on past the sun"
    assert supply[2] < supply[1] - 0.5, "expected the supply to fall after it"


def test_a_steered_run_stays_at_its_least_where_that_leaves_the_band():
    """Started just above a band that a run at its least cannot hold - the
    floor slower than the room - the plan reports how far the zone falls
    below it and still heats at the least: earlier or longer, not harder
    (user, 24 Nov 2026)."""

    optimizer = MPCOptimizer(
        THERMAL_MODEL,
        MPCConfig(),
        cop_model=COP_MODEL,
        building_model=TWO_NODE,
        floor_circuit_model=HEATING,
        space_cop_model=COP_MODEL,
    )
    least = optimizer.solve(_cold_day(steps=48, zone_auto_adaptive=True))

    assert least.zone_below_band_k > 0.1
    assert max(least.space_heat_w) <= LEAST_W + 1.0


def test_the_floor_is_planned_no_further_than_the_compressor_gives():
    """The zone's heat stays within the compressor's own output at each step's
    outdoor temperature, as its tank runs measure it, though the sun's surplus
    the bias takes would buy more."""

    data = _cold_day(steps=48, solar_forecast_w=[8000.0] * 48, zone_auto_adaptive=True)

    def heat(cop_model):
        return np.asarray(
            MPCOptimizer(
                THERMAL_MODEL,
                MPCConfig(),
                cop_model=cop_model,
                building_model=TWO_NODE,
                floor_circuit_model=HEATING,
                space_cop_model=COP_MODEL,
            )
            .solve(data)
            .space_heat_w
        )

    small = _tank_heat(COP_MODEL, 2000.0, 60.0)
    most_w = small.heat_input_w(np.asarray(data.outdoor_temperature_forecast))

    assert (heat(COP_MODEL) > most_w + 1.0).any()
    assert (heat(small) <= most_w + 1e-6).all()


def test_the_plan_chooses_the_heating_supply():
    """Holding the supply it is given, the heat pump heats the floor as the plan
    chooses: never less than its least, drawing the heat over the COP at the
    supply that takes, T_mass + Q / G - and a run's supply never falls, which
    would stop the compressor."""

    result = _heat()
    heat = np.asarray(result.space_heat_w)
    on = np.asarray(result.space_schedule, dtype=bool)
    supply = np.asarray(result.space_supply_c)

    assert on.any(), "expected the zone to be heated"
    assert (heat[on] >= LEAST_W - 1e-3).all()
    assert heat[~on] == pytest.approx(0.0, abs=1e-6)

    power = np.asarray(result.space_electrical_w)
    cop = COP_MODEL.clamped_cop(5.0, supply[on])
    assert power[on] == pytest.approx(heat[on] / cop, rel=0.01)

    for k in range(len(on) - 1):
        if on[k] and on[k + 1]:
            assert supply[k + 1] >= supply[k] - 1e-6


def test_a_run_moves_its_least_whatever_the_controllers_floor():
    """With or without the auto-adaptive bias a run moves its least, and a
    start's excess, whatever supply that takes - the controller's own floor
    (its least flow temperature) left to the start's excess (user's rule, 26
    Nov 2026)."""

    floored = replace(HEATING, min_supply_c=28.5)

    def solve(steered: bool):
        return MPCOptimizer(
            THERMAL_MODEL,
            MPCConfig(),
            cop_model=COP_MODEL,
            building_model=TWO_NODE,
            floor_circuit_model=floored,
            space_cop_model=COP_MODEL,
        ).solve(
            # Gains that leave the zone wanting less than that.
            _cold_day(
                steps=48,
                outdoor_temperature_forecast=(0.0,) * 48,
                zone_internal_gain_w=(800.0,) * 48,
                zone_auto_adaptive=steered,
            )
        )

    for steered in (False, True):
        result = solve(steered)
        on = np.asarray(result.space_schedule, dtype=bool)

        assert on.any(), "expected the zone to be heated"
        assert np.asarray(result.space_heat_w)[on] == pytest.approx(
            np.asarray(result.space_least_heat_w)[on], abs=1.0
        )


def test_without_a_heating_cop_model_the_plan_keeps_to_the_curve():
    """A flat COP would price a warmer supply the same as a cooler one, so
    without the heating model the plan heats on the curve's supply."""

    result = _heat(space_cop_model=None)
    on = np.asarray(result.space_schedule, dtype=bool)

    assert on.any(), "expected the zone to be heated"
    assert np.asarray(result.space_supply_c)[on] == pytest.approx(HEATING.supply_c(5.0))


def _mild_day(below_k: float, sun_w: float = 0.0, weight: float = 0.5):
    """A mild day begun just under the target, with or without sun through
    the glazing from 10:00 to 16:00, planned with a band below_k deep."""

    steps = 96
    hour = (np.arange(steps) * 0.25 + 6.0) % 24.0
    target = np.where(hour < 22.0, 20.0, 18.0)
    data = _cold_day(
        steps,
        outdoor_temperature_forecast=(12.0,) * steps,
        # The slabs settled above the air by the air's loss over ua_air_mass:
        # (80 W/K x 7.6 K - 90 W) / 650 W/K = 0.8 K.
        zone_state=_zone_state(19.6, 20.4),
        zone_minimum_temperature=tuple(target - below_k),
        zone_living_gain_w=tuple(np.where((hour >= 10.0) & (hour < 16.0), sun_w, 0.0)),
    )
    result = MPCOptimizer(
        THERMAL_MODEL,
        MPCConfig(weight_comfort_eur_per_k2h=weight),
        cop_model=COP_MODEL,
        building_model=TWO_NODE,
    ).solve(data)

    return hour, target, result


def test_a_band_lets_the_morning_dip_that_the_sun_brings_back():
    """Held to its target, the zone is heated in the morning; with a band
    below it the plan lets the morning dip go where the sun brings the zone
    back - never past the band's edge - and heats far less then: what it
    still heats is kept through the sunny hours for the evening, the
    ceiling it passes priced as comfort."""

    hour, target, exact = _mild_day(0.0, sun_w=2000.0)
    _, _, banded = _mild_day(1.0, sun_w=2000.0)
    morning = hour < 10.0
    exact_morning_w = np.asarray(exact.space_heat_w)[morning].sum()

    assert exact_morning_w > 0.0
    assert np.asarray(banded.space_heat_w)[morning].sum() < 0.5 * exact_morning_w
    assert sum(banded.space_heat_w) < sum(exact.space_heat_w)
    assert (np.asarray(banded.zone_temperatures) >= target - 1.0 - 1e-6).all()


def test_the_comfort_weight_holds_the_zone_near_its_target():
    """Without a price on comfort the plan lets the zone sit at the band's
    edge; with one, a day without sun is held near the target - the dip is
    squared, so most of it costs more than the heat that prevents it."""

    _, target, free = _mild_day(1.0, weight=0.0)
    _, _, priced = _mild_day(1.0)

    def shortfall(result):
        return np.maximum(target - np.asarray(result.zone_temperatures), 0.0)

    assert shortfall(free).max() == pytest.approx(1.0, abs=0.01)
    # No more than the zone starts below its target.
    assert shortfall(priced).max() <= 0.4 + 1e-6
    assert shortfall(priced).mean() < 0.25 * shortfall(free).mean()


def test_a_warm_house_is_not_heated():
    """A zone that needs no heat over the whole horizon is left alone. On the
    installation's own floor - two screed layers, eight states - a plan
    without a floor run came out infeasible, its bounds lying exactly on the
    unheated trajectory, and the plan forced a run into a warm house at the
    band's slack price (see ZONE_BOUND_MARGIN_K)."""

    building = BuildingThermalModel(
        ua_envelope_w_per_k=84.8,
        ua_air_mass_w_per_k=924.0,
        c_air_j_per_k=18.8e6,
        c_mass_j_per_k=40.7e6,
        a_eff_m2=3.0,
        internal_gain_fraction=0.6,
        a_eff_rest_m2=1.6,
        ua_rooms_w_per_k=1.0,
        living_envelope_fraction=0.5,
        living_area_fraction=0.5,
        closed_shutter_gain_fraction=0.24,
        screed_capacity_j_per_k=20.4e6,
        screed_to_slab_w_per_k=886.0,
        screed_layer_w_per_k=609.0,
        ua_ceiling_w_per_k=158.0,
    )
    steps = 96
    result = MPCOptimizer(
        THERMAL_MODEL,
        MPCConfig(),
        cop_model=COP_MODEL,
        building_model=building,
        floor_circuit_model=HEATING,
        space_cop_model=replace(COP_MODEL, speed_heat_w=(3000.0, 0.0, 0.0, 0.0)),
    ).solve(
        _make_input(
            solar_forecast_w=[0.0] * steps,
            target_temperature_top=(10.0,) * steps,
            outdoor_temperature_forecast=(18.0,) * steps,
            zone_state=(21.5,) * zone_size(building),
            zone_target_temperature=(19.5,) * steps,
            zone_minimum_temperature=(19.0,) * steps,
            zone_maximum_temperature=(21.0,) * steps,
            zone_internal_gain_w=(300.0,) * steps,
        )
    )

    assert not any(result.space_schedule)
    assert result.objective_value < 0.01


def test_cooling_is_free_below_its_target_and_priced_above():
    """The mirror of heating: a zone above its wanted temperature is cooled
    towards it - priced, rather than left at the band's edge - but not past
    it, which costs energy and buys no comfort."""

    def zone(weight: float) -> np.ndarray:
        result = MPCOptimizer(
            THERMAL_MODEL,
            MPCConfig(weight_comfort_eur_per_k2h=weight),
            cop_model=COP_MODEL,
            building_model=TWO_NODE,
            floor_circuit_model=COOLING,
            space_cop_model=replace(COP_MODEL, cooling=True),
        ).solve(
            _hot_day(
                # The slabs a degree below the air, a little more than the
                # air's gain over ua_air_mass ((80 W/K x 5 K + 90 W) / 650
                # W/K = 0.75 K): the air at the ceiling stays there from the
                # first quarter, before any cooling has reached it.
                zone_state=_zone_state(25.0, 24.0),
                zone_target_temperature=(23.0,) * HOT_DAY_STEPS,
                zone_minimum_temperature=(20.0,) * HOT_DAY_STEPS,
                zone_maximum_temperature=(25.0,) * HOT_DAY_STEPS,
            )
        )

        return np.asarray(result.zone_temperatures)

    free, priced = zone(0.0), zone(0.5)

    assert free.max() <= 25.0 + 1e-6
    assert priced.mean() < free.mean() - 1.0
    assert priced.min() >= 23.0 - 0.05


def test_space_heating_is_costed_with_the_heating_cop_once_there_is_one():
    """The heat pump's own heating runs, not its hot water ones, say what a
    floor run costs - but the hot water fit stands in until there are any."""

    heating_cop = replace(COP_MODEL, eta_carnot=COP_MODEL.eta_carnot / 2.0)

    def space_cop(**models):
        optimizer = MPCOptimizer(
            THERMAL_MODEL,
            MPCConfig(),
            cop_model=COP_MODEL,
            building_model=TWO_NODE,
            **models,
        )

        return optimizer._space_cop(5.0)

    assert space_cop(space_cop_model=heating_cop) < space_cop()
    assert space_cop() == pytest.approx(
        COP_MODEL.clamped_cop(5.0, MPCOptimizer.SPACE_HEATING_SUPPLY_C)
    )


def test_net_metering_does_not_heat_today_for_a_cloudy_tomorrow():
    """Under net metering own sun earns what grid power costs, so heat stored
    today for a cloudier tomorrow is paid in full today and partly lost by
    tomorrow. Priced as free, the sun made exactly that worth doing."""

    # Today and tomorrow morning: longer only slowed the solve.
    steps = 144
    hour = np.arange(steps) * 0.25
    sun = np.clip(2500.0 * np.sin(np.pi * ((hour % 24.0) - 7.0) / 12.0), 0.0, None)
    # Too little sun tomorrow to heat on: with 30% of today's, it still
    # covered tomorrow's run too, heating on either day was free, and which of
    # the two equal plans came out was up to the solver.
    sun[hour >= 24.0] *= 0.05
    target = [10.0] * steps
    target[18 * 4] = 45.0
    target[34 * 4] = 45.0
    # 5 kWh drawn tomorrow at 7:00, more than even a full tank holds above
    # tomorrow's target: tomorrow runs either way, so heat stored today saves
    # no start, only grid power. Without it, today's tank held tomorrow's
    # target by itself, storing more saved nothing, and which of the two equal
    # plans came out was up to the solver's version (it differed on CI).
    tap = [0.0] * steps
    tap[31 * 4 : 32 * 4] = [5000.0] * 4

    def run_end(config: MPCConfig) -> float:
        result = MPCOptimizer(THERMAL_MODEL, config, cop_model=COP_MODEL).solve(
            _make_input(
                solar_forecast_w=list(sun),
                target_temperature_top=tuple(target),
                outdoor_temperature_forecast=(15.0,) * steps,
                tap_forecast_w=tuple(tap),
            )
        )
        on = [k for k, value in enumerate(result.schedule[:96]) if value]
        return result.temperatures[on[-1] + 1]

    # Net metering: an exported kWh credited at the import price. At the
    # default export price instead own sun costs less than a third of grid
    # power, and storing today's sun for tomorrow is then really cheaper.
    net_metering = MPCConfig(
        export_price_eur_per_kwh=MPCConfig().import_price_eur_per_kwh
    )

    assert run_end(net_metering) < run_end(NO_EXPORT) - 0.5


def test_the_solver_log_stays_out_of_info(caplog):
    """HiGHS's progress lines are for debugging: at INFO only the plan's own
    lines should show."""

    with caplog.at_level("INFO"):
        MPCOptimizer(THERMAL_MODEL, MPCConfig()).solve(_make_input())

    assert not [r for r in caplog.records if r.name.startswith("pyomo")]


# A compressor ramping up over its first minutes (see _ramp_fraction).
STARTING_MODEL = replace(THERMAL_MODEL, q_in_ramp_seconds=420.0, supply_margin_k=9.6)
# The electrical power it draws meanwhile, measured (see
# HeatPumpCOPModel.start_step_power_w).
STARTING_COP_MODEL = replace(COP_MODEL, start_step_power_w=750.0)


@pytest.mark.parametrize(
    ("thermal_model", "cop_model"),
    [(THERMAL_MODEL, COP_MODEL), (STARTING_MODEL, STARTING_COP_MODEL)],
)
def test_the_reported_energy_is_what_the_objective_priced(thermal_model, cop_model):
    """The electricity and its grid part a result reports cost exactly the
    objective, less its starts: a plan log built on them ranks plans the way the
    optimizer does. Also with a start step drawing its measured power."""

    # The target held hard: a comfort cost within its band is no energy.
    config = MPCConfig(tank_target_band_k=0.0)
    target = [10.0] * len(SOLAR_FORECAST_W)
    target[18] = 45.0
    result = MPCOptimizer(thermal_model, config, cop_model=cop_model).solve(
        _make_input(
            target_temperature_top=tuple(target),
            outdoor_temperature_forecast=(5.0,) * len(SOLAR_FORECAST_W),
        )
    )
    starts = sum(
        1
        for k, on in enumerate(result.schedule)
        if on and (k == 0 or not result.schedule[k - 1])
    )
    energy_eur = (
        config.import_price_eur_per_kwh - config.export_price_eur_per_kwh
    ) * result.grid_kwh + config.export_price_eur_per_kwh * result.electricity_kwh

    assert result.electricity_kwh > 0.0
    assert energy_eur + config.weight_switching * starts == pytest.approx(
        result.objective_value, abs=1e-6
    )


def test_a_runs_first_step_draws_its_measured_power():
    """The start step draws what runs were measured to draw there, not the
    power line over the ramp's heat; the step after it the power line again."""

    target = [10.0] * len(SOLAR_FORECAST_W)
    target[18] = 45.0
    optimizer = MPCOptimizer(STARTING_MODEL, MPCConfig(), cop_model=STARTING_COP_MODEL)
    result = optimizer.solve(
        _make_input(
            target_temperature_top=tuple(target),
            outdoor_temperature_forecast=(5.0,) * len(SOLAR_FORECAST_W),
        )
    )
    alpha, beta = optimizer._power_line_coefficients(5.0)
    first = result.schedule.index(1)
    second_w = (alpha + beta * result.temperatures[first + 1]) * (
        result.heat_w[first + 1] / optimizer._heat_w
    )

    assert result.electrical_power_w[first] == pytest.approx(750.0)
    assert result.electrical_power_w[first + 1] == pytest.approx(second_w)


def test_a_later_runs_first_step_draws_its_measured_power_too():
    """A run after another starts from a tank still warm from it, far above
    the tank left unheated: its start step still draws the measured power,
    which hardly follows the tank (real plan, 1 Nov 2026: +370 W)."""

    steps = len(SOLAR_FORECAST_W)
    target = [10.0] * steps
    target[4] = target[-1] = 45.0
    tap = [0.0] * steps
    tap[6] = 12000.0
    optimizer = MPCOptimizer(STARTING_MODEL, MPCConfig(), cop_model=STARTING_COP_MODEL)
    result = optimizer.solve(
        _make_input(
            target_temperature_top=tuple(target),
            tap_forecast_w=tuple(tap),
            outdoor_temperature_forecast=(5.0,) * steps,
        )
    )
    starts = [
        k
        for k, on in enumerate(result.schedule)
        if on and (k == 0 or not result.schedule[k - 1])
    ]
    ramp = optimizer._ramp_fraction(0.25, 5.0)

    assert len(starts) == 2, result.schedule
    assert result.heat_w[starts[1]] == pytest.approx(ramp * optimizer._heat_at(5.0))
    assert result.electrical_power_w[starts[1]] == pytest.approx(750.0)


def test_a_run_the_zone_handed_over_is_on_no_ramp():
    """Three minutes into a DHW run the floor handed over, the compressor at
    speed already: its next quarter on the full heat and power line, as a
    hand-over the plan makes. Started from off, it is on both ramps."""

    cop = replace(STARTING_COP_MODEL, start_power_ramp_seconds=1200.0)
    steps = len(SOLAR_FORECAST_W)
    optimizer = MPCOptimizer(STARTING_MODEL, MPCConfig(), cop_model=cop)
    data = _make_input(
        outdoor_temperature_forecast=(5.0,) * steps,
        boiler_on_current=True,
        compressor_elapsed_hours=0.05,
    )
    cold = optimizer._tank_setting(data)
    handed = optimizer._tank_setting(replace(data, compressor_handed_over=True))

    assert cold.power_share[0] < 1.0
    assert cold.heat_w[0] < optimizer._heat_at(5.0)
    assert handed.power_share == [1.0] * steps
    assert handed.heat_w[0] == pytest.approx(optimizer._heat_at(5.0))


@pytest.mark.parametrize(
    ("elapsed_h", "defrost_ended_h", "into_rise_h"),
    [(0.05, None, 0.05), (1.0, 0.0, 0.1)],
)
def test_a_run_under_way_draws_what_is_left_of_its_powers_rise(
    elapsed_h, defrost_ended_h, into_rise_h
):
    """Three minutes into a run its power is still rising (here over 20
    minutes), and its next quarter draws that rise's mean share of the power
    line; a defrost's restart resumes the rise 6 minutes into it. Past the
    rise, the line."""

    rise_s = 1200.0
    cop = replace(
        STARTING_COP_MODEL,
        start_power_ramp_seconds=rise_s,
        defrost_power_offset_seconds=360.0,
    )
    steps = len(SOLAR_FORECAST_W)
    target = [10.0] * steps
    target[3] = 50.0
    optimizer = MPCOptimizer(STARTING_MODEL, MPCConfig(), cop_model=cop)
    data = _make_input(
        target_temperature_top=tuple(target),
        outdoor_temperature_forecast=(5.0,) * steps,
        boiler_on_current=True,
        compressor_elapsed_hours=elapsed_h,
        defrost_ended_hours=defrost_ended_h,
    )
    tank = optimizer._tank_setting(data)
    result = optimizer.solve(data)

    def share(hours: float) -> float:
        return hours * MPCOptimizer._ramp_share(hours, rise_s)

    end_h = into_rise_h + 0.25
    rising = (share(end_h) - share(into_rise_h)) / 0.25
    alpha, beta = tank.power_lines[0]

    assert tank.power_share[0] == pytest.approx(rising)
    assert tank.power_share[2:] == [1.0] * (steps - 2)
    assert result.schedule[0]
    assert result.electrical_power_w[0] == pytest.approx(
        (alpha + beta * result.temperatures[0])
        * rising
        * result.heat_w[0]
        / tank.heat_w[0]
    )


OVERSHOOT_MODEL = replace(THERMAL_MODEL, setpoint_overshoot_k=1.75)


def _run_end(result) -> float:
    """The tank after the first planned run."""

    first = result.schedule.index(1)
    end = first + result.schedule[first:].index(0)

    return result.temperatures[end]


def test_a_planned_run_ends_its_setpoint_overshoot_above_what_the_target_needs():
    """The heat pump stops on its setpoint and the tank settles above it: a run
    planned for a 45 degC target ends that much higher, as it really does."""

    target = [10.0] * len(SOLAR_FORECAST_W)
    target[18] = 45.0
    data = _make_input(target_temperature_top=tuple(target))

    without = MPCOptimizer(THERMAL_MODEL, MPCConfig()).solve(data)
    with_overshoot = MPCOptimizer(OVERSHOOT_MODEL, MPCConfig()).solve(data)

    assert with_overshoot.temperatures[18] >= 45.0 + 1.75 - 1e-6
    assert _run_end(with_overshoot) == pytest.approx(_run_end(without) + 1.75, abs=0.3)


def test_heat_already_in_the_tank_counts_in_full():
    """A tank that holds its target with less than the overshoot to spare is
    not topped up: the overshoot only applies to the end of a run the plan
    makes."""

    target = [10.0] * len(SOLAR_FORECAST_W)
    target[6] = 45.0
    data = _make_input(
        target_temperature_top=tuple(target),
        current_temp_top=45.6,
        current_temp_bottom=45.6,
    )

    result = MPCOptimizer(OVERSHOOT_MODEL, MPCConfig()).solve(data)

    assert not any(result.schedule)


def test_a_colder_day_heats_the_tank_slower():
    """The heat pump gives less heat the colder the outdoor air, so the same
    target takes more of the plan's run on a cold day."""

    target = [10.0] * len(SOLAR_FORECAST_W)
    target[18] = 45.0
    cop_model = _tank_heat(COP_MODEL, 3000.0, 60.0)

    def run_steps(outdoor_c: float) -> int:
        return sum(
            MPCOptimizer(THERMAL_MODEL, MPCConfig(), cop_model=cop_model)
            .solve(
                _make_input(
                    target_temperature_top=tuple(target),
                    outdoor_temperature_forecast=(outdoor_c,) * len(SOLAR_FORECAST_W),
                )
            )
            .schedule
        )

    assert run_steps(0.0) > run_steps(20.0)


def test_a_run_under_way_starts_from_the_heat_it_has_put_in():
    """Half an hour into a run the sensors lag the tank: the plan starts from
    the tank mixed before the run plus the run's own heat since, ramp and
    standing loss included - not from the sensors."""

    model = replace(STARTING_MODEL, heat_pump_max_tank_temperature_c=55.0)
    optimizer = MPCOptimizer(model, MPCConfig())
    data = _make_input(
        current_temp_top=42.0,
        current_temp_bottom=41.5,
        boiler_on_current=True,
        compressor_elapsed_hours=0.5,
        run_start_temp_top=34.0,
        run_start_temp_bottom=34.0,
    )
    a_d, b_d = discretize_zoh(
        *lumped_tank_state_space(model.volume_l, model.ua_w_per_k),
        1800.0,
    )
    heat_w = model.q_in_nominal_w * (1.0 - 420.0 / (2.0 * 1800.0))
    expected_c = a_d[0, 0] * 34.0 + b_d[0, 0] * 20.0 + b_d[0, 1] * heat_w

    assert optimizer._initial_temperature(data) == pytest.approx(expected_c)
    assert optimizer._initial_temperature(
        replace(data, run_start_temp_top=None, run_start_temp_bottom=None)
    ) == pytest.approx(41.75)
    assert optimizer._initial_temperature(
        replace(data, compressor_elapsed_hours=5.0)
    ) == pytest.approx(55.0)


def test_a_run_under_way_is_traced_by_the_same_heat_from_its_start():
    """Through the run, the same balance: the tank before it at its start,
    rising with the ramp, up to the plan's own start now."""

    optimizer = MPCOptimizer(STARTING_MODEL, MPCConfig())
    data = _make_input(
        boiler_on_current=True,
        compressor_elapsed_hours=0.5,
        run_start_temp_top=34.0,
        run_start_temp_bottom=34.0,
    )
    traced = [
        optimizer.run_temperature(data, hours) for hours in (0.0, 0.05, 0.25, 0.5)
    ]

    assert traced[0] == pytest.approx(34.0)
    assert traced == sorted(traced)
    # Slower within the ramp than after it.
    assert (traced[1] - traced[0]) / 0.05 < (traced[3] - traced[2]) / 0.25
    assert traced[-1] == pytest.approx(optimizer._initial_temperature(data))
    assert (
        optimizer.run_temperature(replace(data, boiler_on_current=False), 0.25) is None
    )


def test_a_run_under_way_is_traced_by_its_measured_heat_where_there_is_one():
    """The heat its calorimetry measured in place of the plan's ramp: 7 kW for
    half an hour, over the tank's own loss."""

    model = STARTING_MODEL
    optimizer = MPCOptimizer(model, MPCConfig())
    data = _make_input(
        boiler_on_current=True,
        compressor_elapsed_hours=0.5,
        run_start_temp_top=34.0,
        run_start_temp_bottom=34.0,
    )
    a_d, b_d = discretize_zoh(
        *lumped_tank_state_space(model.volume_l, model.ua_w_per_k),
        1800.0,
    )

    assert optimizer.run_temperature(data, 0.5, 7000.0 * 1800.0) == pytest.approx(
        a_d[0, 0] * 34.0 + b_d[0, 0] * 20.0 + b_d[0, 1] * 7000.0
    )
    assert optimizer.run_temperature(data, 0.0, 0.0) == pytest.approx(34.0)


def _hot_water_soon(due: int = 4, **overrides) -> MPCInput:
    """A cold tank wanted hot at step `due`, too soon to wait."""

    target = [10.0] * len(SOLAR_FORECAST_W)
    target[due] = 45.0

    return _make_input(
        current_temp_top=30.0,
        current_temp_bottom=30.0,
        target_temperature_top=tuple(target),
        idle_elapsed_hours=5.0,
        **overrides,
    )


def test_a_plan_made_mid_quarter_heats_only_what_is_left_of_it():
    """Ten minutes into a quarter the tank already holds that quarter's heat
    so far; the plan's first step is the five minutes left, so the tank at the
    quarter's end is the tank now plus five minutes of heat - not a quarter's."""

    optimizer = MPCOptimizer(THERMAL_MODEL, MPCConfig())
    data = _hot_water_soon(
        boiler_on_current=True,
        compressor_elapsed_hours=1.0,
        first_step_hours=5.0 / 60.0,
    )
    result = optimizer.solve(data)

    a_d, b_d = discretize_zoh(
        *lumped_tank_state_space(
            THERMAL_MODEL.volume_l,
            THERMAL_MODEL.ua_w_per_k,
        ),
        300.0,
    )
    expected_c = (
        a_d[0, 0] * 30.0 + b_d[0, 0] * 20.0 + b_d[0, 1] * THERMAL_MODEL.q_in_nominal_w
    )

    assert result.schedule[0] == 1
    assert result.temperatures[0] == pytest.approx(30.0)
    assert result.temperatures[1] == pytest.approx(expected_c, abs=0.01)


def test_a_run_started_mid_quarter_ramps_up_in_what_is_left_of_it():
    """Started ten minutes into a quarter, a run has five minutes of it left,
    all of them on its 300 s ramp: half the steady heat over that part."""

    ramped = replace(THERMAL_MODEL, q_in_steady_w=6000.0, q_in_ramp_seconds=300.0)
    result = MPCOptimizer(ramped, MPCConfig()).solve(
        _hot_water_soon(due=2, first_step_hours=5.0 / 60.0)
    )

    assert result.schedule[0] == 1
    assert result.heat_w[0] == pytest.approx(3000.0, rel=0.02)
    assert result.heat_w[1] == pytest.approx(6000.0, rel=0.02)


HOT_DAY_STEPS = 48


def _hot_day(**overrides):
    """Twelve hours at 30 degC outdoors, a zone above its ceiling."""

    steps = HOT_DAY_STEPS
    defaults = dict(
        solar_forecast_w=[0.0] * steps,
        target_temperature_top=(10.0,) * steps,
        outdoor_temperature_forecast=(30.0,) * steps,
        zone_state=_zone_state(24.0, 23.5),
        zone_target_temperature=(22.5,) * steps,
        zone_minimum_temperature=(18.0,) * steps,
        zone_maximum_temperature=(22.5,) * steps,
        zone_internal_gain_w=(150.0,) * steps,
        zone_cooling=True,
    )
    defaults.update(overrides)

    return _make_input(**defaults)


COOLING = FloorCircuitModel(
    supply_at_zero_outdoor_c=16.0,
    supply_per_outdoor_k=-0.1,
    conductance_w_per_k=719.0,
)
# Cooling's least (W).
COOLING_LEAST_W = 3500.0


def _cool(data):
    return MPCOptimizer(
        THERMAL_MODEL,
        MPCConfig(),
        cop_model=COP_MODEL,
        building_model=TWO_NODE,
        floor_circuit_model=COOLING,
        space_cop_model=replace(
            COP_MODEL, cooling=True, speed_heat_w=(COOLING_LEAST_W, 0.0, 0.0, 0.0)
        ),
    ).solve(data)


def test_cooling_keeps_the_floor_above_the_dew_point():
    """A warm zone is cooled, never by less than the compressor's least, and
    the floor's mass - supply less Q / G - stays above the dew point bound."""

    result = _cool(_hot_day(zone_mass_minimum_c=(21.0,) * HOT_DAY_STEPS))
    heat = np.asarray(result.space_heat_w)
    on = np.asarray(result.space_schedule, dtype=bool)

    assert on.any(), "expected the zone to be cooled"
    assert (heat <= 1e-6).all()
    assert (-heat[on] >= COOLING_LEAST_W - 1e-3).all()
    # What it draws is positive, and less than the heat it moves (EER > 1).
    power = np.asarray(result.space_electrical_w)
    assert (power[on] > 0.0).all()
    assert (power[on] < -heat[on]).all()
    # The heat over the EER at the supply it runs at - colder water for more
    # cooling costing more per kWh of it.
    eer = replace(COP_MODEL, cooling=True).clamped_cop(
        30.0, np.asarray(result.space_supply_c)[on]
    )
    assert power[on] == pytest.approx(-heat[on] / eer, rel=0.01)
    assert power[~on] == pytest.approx(0.0, abs=1e-6)

    supply = np.asarray(result.space_supply_c)[on]
    mass = supply - heat[on] / COOLING.conductance_w_per_k
    assert (mass >= 21.0 - 1e-6).all()


def test_a_cooling_run_takes_its_ramp_from_the_floor_in_the_step_it_starts():
    """The compressor needs its ramp to reach the heat it runs at, so the
    quarter a run starts in takes that heat less the ramp's shortfall from the
    floor: 1 - 530 / 1800 of it."""

    ramp_s = 530.0
    data = _hot_day()
    result = MPCOptimizer(
        THERMAL_MODEL,
        MPCConfig(),
        cop_model=COP_MODEL,
        building_model=TWO_NODE,
        floor_circuit_model=COOLING,
        space_cop_model=replace(COP_MODEL, cooling=True, start_ramp_seconds=ramp_s),
    ).solve(data)

    assert result.space_schedule[0] == 1, "expected a run to start now"

    a_d, b_d = discretize_zoh(*zone_state_space(TWO_NODE), 900.0)

    # The floor's heat enters the slabs: one quarter on, the living room's
    # slab shows it, its air barely yet.
    def slab_after(floor_w: float) -> float:
        state = a_d @ np.array(data.zone_state) + b_d @ np.array(
            [30.0, 150.0, 0.0, 0.0, floor_w, 0.0, 0.0, 0.0, 0.0, 0.0]
        )

        return float(state[ZONE_SLAB_STATES[0]])

    heat_w = result.space_heat_w[0]
    share = 1.0 - ramp_s / (2.0 * 900.0)

    assert result.zone_mass_temperatures[1] == pytest.approx(
        slab_after(share * heat_w), abs=1e-4
    )
    assert abs(slab_after(heat_w) - slab_after(share * heat_w)) > 1e-2


def test_a_day_is_cooled_before_its_hot_water():
    """Hot water warms the attic, so a day's cooling comes first: no cooling
    after the tank is heated that day, and none at all on a day it already
    was - until local midnight."""

    half = HOT_DAY_STEPS // 2
    target = [10.0] * HOT_DAY_STEPS
    # Late enough for the tank to be heated after the day's cooling - which
    # would otherwise run a quarter past the tank's start.
    target[3 * HOT_DAY_STEPS // 4] = 45.0
    result = _cool(
        _hot_day(
            target_temperature_top=tuple(target),
            zone_local_day=(0,) * HOT_DAY_STEPS,
        )
    )
    tank = np.flatnonzero(result.schedule)
    zone = np.flatnonzero(result.space_schedule)

    assert tank.size and zone.size, "expected both the tank and the zone served"
    assert zone.max() < tank.min()

    # Heated earlier today: no cooling before midnight, halfway, and after it.
    result = _cool(
        _hot_day(
            zone_local_day=(0,) * half + (1,) * half,
            dhw_earlier_today=True,
        )
    )
    zone = np.flatnonzero(result.space_schedule)

    assert zone.size, "expected the next day cooled"
    assert zone.min() >= half


def test_the_floor_follows_a_dew_point_forecast_step_by_step():
    """A dew point forecast to rise halfway holds the mass above each step's
    own bound: low early, high late."""

    half = HOT_DAY_STEPS // 2
    bound = (20.0,) * half + (23.5,) * half
    result = _cool(_hot_day(zone_mass_minimum_c=bound))
    heat = np.asarray(result.space_heat_w)
    on = np.asarray(result.space_schedule, dtype=bool)

    assert on.any(), "expected the zone to be cooled"

    mass = np.asarray(result.space_supply_c) - heat / COOLING.conductance_w_per_k
    assert (mass[on] >= np.asarray(bound)[on] - 1e-6).all()


def test_the_supply_never_rises_within_a_cooling_run():
    """Raising the setpoint over the loop's water stops the compressor, so a
    run cools at a falling or steady supply. Free to choose each step's heat,
    the plan otherwise ran at the dew point bound, then at its least - the
    supply stepping up (19.07 to 19.15 degC here, 15.2 to 16.2 in a real
    plan)."""

    result = _cool(
        _hot_day(
            zone_mass_minimum_c=(15.0,) * HOT_DAY_STEPS,
            zone_supply_minimum_c=(19.0,) * HOT_DAY_STEPS,
        )
    )
    on = np.asarray(result.space_schedule, dtype=bool)
    supply = np.asarray(result.space_supply_c)

    assert on.any(), "expected the zone to be cooled"

    for k in range(len(on) - 1):
        if on[k] and on[k + 1]:
            assert supply[k + 1] <= supply[k] + 1e-6


def test_uninsulated_pipes_rule_out_a_supply_below_the_dew_point():
    """With the supply held above a high dew point, the floor cannot take the
    compressor's least - at most 719 W/K over the ~3.4 K from a mass that
    warms to ~24.4 degC - so no supply does both and the zone is not cooled."""

    result = _cool(
        _hot_day(
            zone_mass_minimum_c=(19.0,) * HOT_DAY_STEPS,
            zone_supply_minimum_c=(21.0,) * HOT_DAY_STEPS,
        )
    )

    assert not any(result.space_schedule)


def test_a_run_the_zone_opens_is_not_charged_the_tanks_ramp():
    """The start-up ramp is the tank's: a compressor run that begins on the
    floor, with no hot water wanted, can still be planned."""

    result = MPCOptimizer(
        THERMAL_MODEL,
        MPCConfig(),
        cop_model=replace(COP_MODEL, start_ramp_seconds=800.0),
        building_model=TWO_NODE,
    ).solve(_cold_day())

    assert any(result.space_schedule), "expected the zone to be heated"
    assert not any(result.schedule)


def test_without_sun_the_run_goes_to_the_low_tariff():
    """No sun, a 45 degC target at the end, and a low tariff for the first
    three hours: heating then and holding the heat is cheaper than heating
    just in time at the high one."""

    horizon = len(SOLAR_FORECAST_W)
    target = [10.0] * horizon
    target[-1] = 45.0
    low_steps = horizon // 2

    result = MPCOptimizer(THERMAL_MODEL, NO_EXPORT).solve(
        _make_input(
            solar_forecast_w=[0.0] * horizon,
            target_temperature_top=tuple(target),
            import_price_eur_per_kwh=(0.10,) * low_steps
            + (0.40,) * (horizon - low_steps),
        )
    )

    on_steps = [k for k, on in enumerate(result.schedule) if on]

    assert on_steps
    assert max(on_steps) < low_steps


def test_the_surplus_scenarios_combine_the_solar_and_baseload_bands():
    """Little sun meeting much load sets the low end, the spreads of the two
    independent errors adding in quadrature per side; without a band there is
    one scenario."""

    data = _make_input(
        solar_forecast_w=[1000.0, 100.0],
        solar_p10_w=(800.0, 50.0),
        solar_p90_w=(1200.0, 150.0),
        baseload_forecast_w=(200.0, 200.0),
        baseload_p10_w=(150.0, 150.0),
        baseload_p90_w=(500.0, 500.0),
        target_temperature_top=(10.0, 10.0),
    )

    (w_low, low), (w_mid, mid), (w_high, high) = surplus_scenarios(data)

    assert (w_low, w_mid, w_high) == (0.3, 0.4, 0.3)
    assert mid == pytest.approx([800.0, 0.0])
    assert low == pytest.approx([800.0 - np.hypot(200.0, 300.0), 0.0])
    assert high == pytest.approx([800.0 + np.hypot(200.0, 50.0), 0.0])

    [(weight, only)] = surplus_scenarios(
        replace(
            data, solar_p10_w=(), solar_p90_w=(), baseload_p10_w=(), baseload_p90_w=()
        )
    )

    assert weight == 1.0 and only == pytest.approx([800.0, 0.0])


TANK_BOOSTER_MODEL = replace(
    THERMAL_MODEL,
    heat_pump_max_tank_temperature_c=55.0,
    max_tank_temperature_c=60.0,
    booster_heat_w=2000.0,
    booster_electrical_w=2400.0,
)


def _program_cost(optimizer: MPCOptimizer, data, plan=None) -> float:
    """The tank's plan as the mixed integer program costs it: its own optimum,
    or with the heat pump's and the booster's on/off fixed to `plan`."""

    model = optimizer._build_model(data)

    if plan is not None:
        for k in model.K:
            model.boiler_on[k].fix(int(plan.heat_pump_w[k] > 0.0))

            if not model.booster_on[k].fixed:
                model.booster_on[k].fix(int(plan.booster_w[k] > 0.0))

    solver = Highs()
    solver.highs_options = {"mip_abs_gap": MIP_ABSOLUTE_GAP_EUR, "mip_rel_gap": 0.0}
    solver.config.load_solution = False

    return solver.solve(model).best_feasible_objective


@pytest.mark.parametrize(
    ("thermal_model", "target_c"),
    [(THERMAL_MODEL, 45.0), (TANK_BOOSTER_MODEL, 59.0)],
    ids=["heat pump", "booster"],
)
def test_the_tanks_own_plan_is_the_programs_optimum(thermal_model, target_c):
    """Dynamic programming over the tank finds the plan the mixed integer
    program proves optimal: the same runs, costed the same by the program -
    with the sun, the power line and a start's ramp, and the booster finishing
    a run above the heat pump's limit."""

    target = [10.0] * len(SOLAR_FORECAST_W)
    target[20] = target_c
    data = _make_input(
        target_temperature_top=tuple(target),
        outdoor_temperature_forecast=(5.0,) * len(SOLAR_FORECAST_W),
    )
    optimizer = MPCOptimizer(thermal_model, MPCConfig(), cop_model=COP_MODEL)
    plan = plan_tank(optimizer._tank_setting(data))

    assert any(plan.heat_pump_w)
    assert _program_cost(optimizer, data, plan) == pytest.approx(
        _program_cost(optimizer, data), abs=MIP_ABSOLUTE_GAP_EUR
    )


def test_a_tank_plan_holds_its_blocks_but_may_end_each_a_step_sooner():
    """The program takes a tank plan's runs as they are but for each heat pump
    block's last step, which it may leave off: a plan made around a zone run
    that starts a quarter after the block could end held the block on into
    that quarter, which the zone could have taken over instead."""

    import pyomo.environ as pyo

    steps = 8
    plan = TankPlan(
        heat_pump_w=(0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0),
        booster_w=(0.0,) * steps,
        temperatures=(40.0,) * steps,
        starts=(0,) * steps,
        cost_eur=(0.0,) * steps,
    )
    model = pyo.ConcreteModel()
    model.K = pyo.RangeSet(0, steps - 1)
    model.boiler_on = pyo.Var(model.K, domain=pyo.Binary)
    model.booster_on = pyo.Var(model.K, domain=pyo.Binary)
    MPCOptimizer._choose_tank(model, [plan])

    for sense, expected in (
        (pyo.minimize, [0, 1, 1, 0, 0, 1, 0, 0]),
        (pyo.maximize, [0, 1, 1, 1, 0, 1, 1, 0]),
    ):
        model.objective = pyo.Objective(
            expr=sum(model.boiler_on[k] for k in model.K), sense=sense
        )
        Highs().solve(model)
        model.del_component(model.objective)

        assert [round(pyo.value(model.boiler_on[k])) for k in model.K] == expected


def test_taps_cannot_cool_the_tank_below_the_mains():
    """A draw replaces hot water with cold from the mains: forecast to draw far
    more than the tank holds, it ends at the mains' temperature, and from there
    the room warms it - not cooled on past it into the cold water's own."""

    horizon = len(SOLAR_FORECAST_W)
    heavy = [0.0] * horizon
    heavy[2:6] = [20000.0] * 4
    data = _make_input(
        target_temperature_top=(10.0,) * horizon,
        tap_forecast_w=tuple(heavy),
        mains_water_temperature=15.0,
    )
    optimizer = MPCOptimizer(THERMAL_MODEL, MPCConfig())

    result = optimizer.solve(data)
    unbounded = optimizer.solve(replace(data, mains_water_temperature=None))

    assert not any(result.schedule)
    assert min(result.temperatures) == pytest.approx(15.0, abs=1e-6)
    assert result.temperatures[-1] > 15.0
    assert min(unbounded.temperatures) < 15.0


def test_a_tank_heated_to_its_target_has_the_draws_after_it():
    """The mains only hold back draws of a tank left unheated: emptied by an
    early draw and heated to a later target, the draw after that target is
    planned in full."""

    horizon = len(SOLAR_FORECAST_W)
    taps = [0.0] * horizon
    taps[2:6] = [20000.0] * 4
    taps[20] = 3000.0
    target = [10.0] * horizon
    target[18] = 45.0
    data = _make_input(
        target_temperature_top=tuple(target),
        tap_forecast_w=tuple(taps),
        mains_water_temperature=15.0,
    )
    optimizer = MPCOptimizer(THERMAL_MODEL, MPCConfig())

    tap_w = optimizer._tank_setting(data).tap_w
    result = optimizer.solve(data)

    assert sum(tap_w[2:6]) < sum(taps[2:6])
    assert tap_w[20] == pytest.approx(3000.0)
    assert result.temperatures[21] < result.temperatures[20] - 1.0


def test_the_mains_follow_the_year_damped_and_late():
    """Coldest in late winter, warmest in late summer, a few degrees either
    side of the year's mean air - below the lowest the tank's bottom sensor
    read in the largest draws (Aug-Oct 2026: 17.5, 17.8, 16.5 degC)."""

    february, august = mains_water_temperature_c(46), mains_water_temperature_c(227)

    assert 9.0 < february < 11.5
    assert 16.0 < august < 17.5
    assert all(
        mains_water_temperature_c(day) < bound
        for day, bound in ((227, 17.5), (258, 17.8), (288, 16.5))
    )


# Fitted on Jun - Oct 2026 (see BoilerThermalIdentifier._identify_thermocline).
THERMOCLINE_MODEL = replace(
    THERMAL_MODEL,
    top_sensor_volume_l=139.0,
    bottom_sensor_volume_l=104.0,
    thermocline_width_l=34.0,
)


def test_the_sensors_hold_until_the_drawn_water_reaches_them():
    """A draw lets mains water in at the bottom: a mixed tank reads its
    temperature at both sensors, a fifth of its heat drawn the bottom has
    hardly moved, and the bottom goes before the top."""

    def read(mixed_c: float) -> tuple[float, float]:
        top_c, bottom_c = tank_sensor_temperatures(
            THERMOCLINE_MODEL, 48.0, mixed_c, 15.0
        )
        return float(top_c), float(bottom_c)

    # Within a sensor step: the front's tail reaches below the tank's bottom.
    assert read(48.0) == pytest.approx((48.0, 48.0), abs=TANK_SENSOR_RESOLUTION_K)
    assert read(48.0 - 33.0 / 5.0)[1] > 46.0
    top_c, bottom_c = read(48.0 - 33.0 * 0.6)
    assert bottom_c < 30.0 < top_c


def test_the_planned_sensors_start_at_their_readings_and_a_run_stirs_them():
    """The plan's sensors start from the hot water their readings show and
    read the tank itself once a run has stirred it."""

    top_c, bottom_c = (
        float(c) for c in tank_sensor_temperatures(THERMOCLINE_MODEL, 50.0, 30.0, 15.0)
    )
    data = _make_input(
        current_temp_top=top_c,
        current_temp_bottom=bottom_c,
        mains_water_temperature=15.0,
    )
    result = MPCResult(
        schedule=(0, 1, 0, 0),
        temperatures=(30.0, 29.9, 45.0, 44.9),
        electrical_power_w=(0.0,) * 4,
        heat_w=(0.0,) * 4,
        objective_value=0.0,
        termination_condition="optimal",
    )

    top, bottom = MPCOptimizer(THERMOCLINE_MODEL, MPCConfig()).sensor_temperatures(
        data, result
    )

    assert (top[0], bottom[0]) == pytest.approx((top_c, bottom_c), abs=0.05)
    assert bottom[1] < top[1]
    assert (top[2], bottom[2]) == pytest.approx(
        (45.0, 45.0), abs=TANK_SENSOR_RESOLUTION_K
    )
    assert top[3] == pytest.approx(bottom[3], abs=0.1)


def test_after_a_draw_the_planned_sensors_start_at_both_readings():
    """A draw can leave a front thinner or thicker than a rest's, which one
    hot water fitted to both sensors cannot meet: with the hot water the
    last run left (MPCInput.hot_water_c) the plan starts at both readings,
    relaxes towards the rest's fit, and reads the tank once a run stirs it."""

    top_c, bottom_c = (
        float(c)
        for c in tank_sensor_temperatures(
            replace(THERMOCLINE_MODEL, thermocline_width_l=20.0), 48.0, 30.0, 15.0
        )
    )
    data = _make_input(
        current_temp_top=top_c,
        current_temp_bottom=bottom_c,
        mains_water_temperature=15.0,
        hot_water_c=48.0,
    )
    result = MPCResult(
        schedule=(0, 0, 0, 1, 0),
        # The plan's tank mixed from the sensors otherwise: a degree apart.
        temperatures=(29.0, 28.9, 28.8, 28.7, 45.0),
        electrical_power_w=(0.0,) * 5,
        heat_w=(0.0,) * 5,
        objective_value=0.0,
        termination_condition="optimal",
    )
    optimizer = MPCOptimizer(THERMOCLINE_MODEL, MPCConfig())

    top, bottom = optimizer.sensor_temperatures(data, result)
    one = optimizer.sensor_temperatures(replace(data, hot_water_c=None), result)

    assert (top[0], bottom[0]) == pytest.approx((top_c, bottom_c), abs=0.01)
    assert abs(one[0][0] - top_c) + abs(one[1][0] - bottom_c) > 0.5
    assert (top[4], bottom[4]) == pytest.approx(
        (45.0, 45.0), abs=TANK_SENSOR_RESOLUTION_K
    )


def test_an_emptied_tanks_sensors_warm_from_the_hot_water_above():
    """Both sensors in the cold side of the front, the bottom at the mains:
    conduction warms them overnight, though the tank gains no heat (real data,
    23 December 2026: 23.0/12.5 degC read, 23.75/15.0 nine hours on)."""

    steps = 36
    data = _make_input(
        current_temp_top=23.0,
        current_temp_bottom=12.5,
        ambient_temperature=20.5,
        mains_water_temperature=11.7,
        hot_water_c=46.6,
    )
    result = MPCResult(
        schedule=(0,) * steps,
        temperatures=(20.0,) * (steps + 1),
        electrical_power_w=(0.0,) * steps,
        heat_w=(0.0,) * steps,
        objective_value=0.0,
        termination_condition="optimal",
    )

    top, bottom = MPCOptimizer(THERMOCLINE_MODEL, MPCConfig()).sensor_temperatures(
        data, result
    )

    assert (top[0], bottom[0]) == pytest.approx((23.0, 12.5), abs=0.01)
    assert (top[-1], bottom[-1]) == pytest.approx((23.75, 15.0), abs=1.0)
    assert np.all(np.diff(bottom) > 0.0)


def test_no_planned_sensors_without_a_thermocline():
    result = MPCResult(
        schedule=(0,),
        temperatures=(30.0,),
        electrical_power_w=(0.0,),
        heat_w=(0.0,),
        objective_value=0.0,
        termination_condition="optimal",
    )
    data = _make_input(mains_water_temperature=15.0)

    assert MPCOptimizer(THERMAL_MODEL, MPCConfig()).sensor_temperatures(
        data, result
    ) == ((), ())


def test_heat_left_in_the_floor_at_the_end_is_worth_what_it_saves(monkeypatch):
    """The heat a plan leaves in the zone at its end, up to what the zone
    left alone would fall short of its wanted temperature, is worth what the
    next plan would pay to make it: a plan ends with a warmer floor than one
    that counts it as nothing - and leaves none where the zone ends warm
    enough anyway (see test_heating_the_zone_is_not_free).

    At a flat price that heat is worth what it costs, so it decides only where
    comfort at the end nearly pays for a run already: a zone held at 18 degC
    that wants 20 in the plan's last hour. A zone heated through the day ends
    with its floor above the shortfall's cap, and both plans were the same."""

    steps = 48
    target = [18.0] * steps
    target[-4:] = [20.0] * 4

    def plan():
        return MPCOptimizer(
            THERMAL_MODEL,
            MPCConfig(),
            cop_model=COP_MODEL,
            building_model=TWO_NODE,
            floor_circuit_model=HEATING,
            space_cop_model=COP_MODEL,
        ).solve(
            _cold_day(
                steps=steps,
                outdoor_temperature_forecast=(12.0,) * steps,
                # The slabs settled above the air by the air's loss over
                # ua_air_mass: (80 W/K x 6.3 K - 90 W) / 650 W/K = 0.6 K.
                zone_state=_zone_state(18.3, 18.9),
                zone_target_temperature=tuple(target),
                zone_minimum_temperature=(18.0,) * steps,
            )
        )

    valued = plan()
    monkeypatch.setattr(
        optimizer_module,
        "zone_heat_capacities",
        lambda model: np.zeros(zone_size(model)),
    )
    worthless = plan()

    assert valued.zone_mass_temperatures[-1] > worthless.zone_mass_temperatures[-1]


def test_a_run_above_todays_target_still_lets_a_later_block_heat():
    """A run under way that has taken the tank above the next target ends
    resting until that target, not until a later one it would then have to
    heat for as well (real data, 31 Oct 2026: planned on to the heat pump's
    limit, 15.9 K short the next evening). A heavy draw between the targets
    leaves the second one to a block of its own."""

    horizon = len(SOLAR_FORECAST_W)
    target = [10.0] * horizon
    target[6] = target[horizon - 2] = 45.0
    tap = [0.0] * horizon
    tap[8:12] = [8000.0] * 4
    data = _make_input(
        target_temperature_top=tuple(target),
        tap_forecast_w=tuple(tap),
        current_temp_top=47.0,
        current_temp_bottom=47.0,
        boiler_on_current=True,
        compressor_elapsed_hours=1.0,
    )
    optimizer = MPCOptimizer(THERMAL_MODEL, MPCConfig(), cop_model=COP_MODEL)
    plan = plan_tank(optimizer._tank_setting(data))

    assert not any(plan.heat_pump_w[:6])
    assert any(plan.heat_pump_w[12:])
    assert plan.temperatures[horizon - 1] >= 45.0 - 0.01


def test_a_run_under_way_is_planned_on_the_rest_of_its_ramp():
    """Three minutes into a run, its next quarter delivers what the ramp has
    left, not full heat; past the ramp, full heat. After a defrost the rise
    starts again, by the share of a start's shortfall it repeats."""

    cop = replace(COP_MODEL, start_ramp_seconds=900.0)
    optimizer = MPCOptimizer(THERMAL_MODEL, MPCConfig(), cop_model=cop)
    data = _make_input(boiler_on_current=True, compressor_elapsed_hours=0.05)
    full_w = optimizer._heat_at(None)

    def delivered_h(hours: float, ramp_s: float = 900.0) -> float:
        return hours * MPCOptimizer._ramp_share(hours, ramp_s)

    heat_w = optimizer._tank_setting(data).heat_w

    assert heat_w[0] == pytest.approx(
        full_w * (delivered_h(0.3) - delivered_h(0.05)) / 0.25
    )
    assert heat_w[1] == pytest.approx(full_w)

    restarted = replace(data, compressor_elapsed_hours=1.0, defrost_ended_hours=0.0)
    heat_w = optimizer._tank_setting(restarted).heat_w
    assert heat_w[0] == pytest.approx(full_w * delivered_h(0.25) / 0.25)

    halved = MPCOptimizer(
        THERMAL_MODEL, MPCConfig(), cop_model=replace(cop, defrost_restart_share=0.5)
    )
    assert halved._tank_setting(restarted).heat_w[0] == pytest.approx(
        full_w * delivered_h(0.25, 450.0) / 0.25
    )


def test_a_start_from_rest_plans_its_own_defrost_in_its_ramp():
    """A start from rest is expected to defrost in its start-up (see
    HeatPumpCOPModel.start_defrost_j): its ramp is longer by that heat, for a
    run three minutes in too - not after a defrost, whose restart repeats a
    share of a start without one, nor past the start-up without one."""

    cop = replace(
        _tank_heat(COP_MODEL, 6000.0),
        start_shortfall_at_zero_outdoor_j=1.2 * 3.6e6,
        defrost_heat_j=0.55 * 3.6e6,
        start_defrost_max=1.0,
        start_defrost_half_outdoor_c=12.0,
    )
    clear = replace(cop, start_defrost_max=0.0)
    outdoor = (5.0,) * len(SOLAR_FORECAST_W)

    def heat_w(model: HeatPumpCOPModel, **current) -> float:
        data = _make_input(outdoor_temperature_forecast=outdoor, **current)

        return (
            MPCOptimizer(THERMAL_MODEL, MPCConfig(), cop_model=model)
            ._tank_setting(data)
            .heat_w[0]
        )

    ramp_s = THERMAL_MODEL.ramp_seconds_at(cop, 5.0)
    assert ramp_s - THERMAL_MODEL.ramp_seconds_at(clear, 5.0) == pytest.approx(
        2.0 * cop.start_defrost_j(5.0) / cop.heat_input_w(5.0)
    )
    assert THERMAL_MODEL.ramp_seconds_at(cop, 5.0, start_defrost=False) == (
        THERMAL_MODEL.ramp_seconds_at(clear, 5.0)
    )

    starting = dict(boiler_on_current=True, compressor_elapsed_hours=0.05)
    assert heat_w(cop, **starting) < heat_w(clear, **starting)

    for under_way in (
        dict(boiler_on_current=True, compressor_elapsed_hours=0.3),
        dict(
            boiler_on_current=True,
            compressor_elapsed_hours=1.0,
            defrost_ended_hours=0.0,
        ),
    ):
        assert heat_w(cop, **under_way) == pytest.approx(heat_w(clear, **under_way))


def test_a_tank_a_tenth_short_of_its_target_starts_no_run():
    """Within its band a target is comfort traded against a run: a tenth of
    a degree short is not worth a start, two degrees are (see
    MPCConfig.weight_tank_target_eur_per_k2h)."""

    optimizer = MPCOptimizer(THERMAL_MODEL, MPCConfig())
    warm = dict(current_temp_top=45.0, current_temp_bottom=45.0)
    unheated = optimizer.solve(_make_input(**warm)).temperatures

    def schedule(short_k: float) -> tuple[int, ...]:
        target = [10.0] * len(SOLAR_FORECAST_W)
        target[8] = target[9] = unheated[10] + short_k

        return optimizer.solve(
            _make_input(**warm, target_temperature_top=tuple(target))
        ).schedule

    assert not any(schedule(0.1))
    assert any(schedule(2.0))


def test_the_least_heat_rises_with_the_speed_runs_hold_in_the_cold():
    """Heating, runs hold a higher compressor speed in colder air
    (HeatPumpCOPModel.held_speed_hz), so a run moves no less than that
    speed's heat - above the floor's runs' least - however little the zone
    wants."""

    least = replace(
        COP_MODEL,
        speed_heat_w=(600.0, 75.0, -5.0, 2.0),
        held_speed_outdoor_c=(4.0, 8.0),
        held_speed_hz=(36.0, 26.0),
    )
    optimizer = MPCOptimizer(
        THERMAL_MODEL,
        MPCConfig(),
        cop_model=COP_MODEL,
        building_model=TWO_NODE,
        floor_circuit_model=HEATING,
        space_cop_model=least,
    )
    result = optimizer.solve(
        _cold_day(
            steps=48,
            outdoor_temperature_forecast=(0.0,) * 48,
            zone_internal_gain_w=(800.0,) * 48,
            zone_auto_adaptive=True,
        )
    )
    on = np.asarray(result.space_schedule, dtype=bool)
    least_w = ecodan.least_heat_w(least, 0.0, 0.0)

    assert least_w > LEAST_W
    assert optimizer.least_heat_w(0.0) == least_w
    assert optimizer.least_heat_w(0.0, cooling=True) == 0.0
    assert on.any(), "expected the zone to be heated"
    assert (np.asarray(result.space_heat_w)[on] >= least_w - 1e-3).all()


def test_in_frost_the_least_is_the_controllers_rise_the_coil_needs_more_speed_for():
    """The controller holds its least rise over the return, not the
    compressor's speed: where a frosting coil moves less heat at the held
    speed, the least is the rise's heat at the floor's flow; where the held
    speed moves more, that."""

    frosting = replace(
        COP_MODEL,
        speed_heat_w=(600.0, 75.0, -5.0, 2.0),
        held_speed_outdoor_c=(0.0, 10.0),
        held_speed_hz=(35.0, 30.0),
        frost_heat_loss=0.3,
        defrost_max_rate_per_h=1.3,
        frost_share_outdoor_c=(0.0, 4.0),
        frost_shares=(1.0, 0.0),
    )
    circuit = replace(HEATING, flow_lpm=18.0)
    optimizer = MPCOptimizer(
        THERMAL_MODEL,
        MPCConfig(),
        cop_model=COP_MODEL,
        building_model=TWO_NODE,
        floor_circuit_model=circuit,
        space_cop_model=frosting,
    )
    rise_w = ecodan.rise_heat_w(ecodan.MIN_RISE_K, 18.0, frosting.supply_overshoot)

    # Frosting at 0 degC the held speed moves 0.7 x 3.2 kW = 2.2 kW.
    assert ecodan.least_heat_w(frosting, 0.0, 0.0) < rise_w
    assert optimizer.least_heat_w(0.0) == pytest.approx(rise_w)
    # At 10 degC, clear, the held speed moves more than the rise brings.
    assert ecodan.least_heat_w(frosting, 10.0, 0.0) > rise_w
    assert optimizer.least_heat_w(10.0) == pytest.approx(
        ecodan.least_heat_w(frosting, 10.0, 0.0)
    )


def test_the_least_rise_follows_the_flow_through_the_open_loops():
    """Fewer loops open take less flow, and the controller's least rise over
    the return then less heat; the plan takes each step's own flow."""

    model = replace(
        COP_MODEL,
        speed_heat_w=(0.0, 10.0, 0.0, 0.0),
        held_speed_outdoor_c=(0.0, 10.0),
        held_speed_hz=(35.0, 30.0),
    )
    optimizer = MPCOptimizer(
        THERMAL_MODEL,
        MPCConfig(),
        cop_model=COP_MODEL,
        building_model=TWO_NODE,
        floor_circuit_model=replace(HEATING, flow_lpm=20.0),
        space_cop_model=model,
    )
    result = optimizer.solve(_cold_day(steps=48, zone_loop_flows=((1.0, 16.0),)))
    on = np.asarray(result.space_schedule, dtype=bool)

    assert on.any()
    assert np.asarray(result.space_heat_w)[on] == pytest.approx(
        ecodan.rise_heat_w(ecodan.MIN_RISE_K, 16.0), abs=1.0
    )


def test_a_run_from_off_moves_what_the_supply_floor_brings_into_a_cold_floor():
    """The controller holds the supply at its floor however low it is asked:
    into a cold floor a run started from off moves G (supply - floor), falling
    to its least as the floor warms, from the step after the one it starts in;
    through a G that brings no more than the least, the least. A run under way
    the zone started goes on from the floor as it is now."""

    model = replace(
        COP_MODEL,
        speed_heat_w=(600.0, 75.0, -5.0, 2.0),
        held_speed_outdoor_c=(4.0, 8.0),
        held_speed_hz=(26.0, 26.0),
    )
    least_w = ecodan.least_heat_w(model, 5.0, 0.0)
    # Over a 20 degC floor 800 W more than the least.
    supply_c = 20.2 + (least_w + 800.0) / HEATING.conductance_w_per_k

    def solve(conductance_w_per_k: float, **overrides):
        return MPCOptimizer(
            THERMAL_MODEL,
            MPCConfig(),
            cop_model=COP_MODEL,
            building_model=TWO_NODE,
            floor_circuit_model=replace(
                HEATING,
                conductance_w_per_k=conductance_w_per_k,
                min_supply_c=supply_c,
            ),
            space_cop_model=model,
        ).solve(_cold_day(steps=48, **overrides))

    result = solve(HEATING.conductance_w_per_k)
    on = np.asarray(result.space_schedule, dtype=bool)
    heat = np.asarray(result.space_heat_w)
    first = int(np.argmax(on))

    assert on.any() and not result.schedule[first], "expected a zone run from off"
    assert on[first : first + 3].all()
    assert heat[first] == pytest.approx(least_w, abs=1.0)
    assert least_w + 200.0 < heat[first + 2] < heat[first + 1]
    assert heat[on] == pytest.approx(np.asarray(result.space_least_heat_w)[on], abs=1.0)

    weak = solve(0.5 * HEATING.conductance_w_per_k)
    on = np.asarray(weak.space_schedule, dtype=bool)

    assert np.asarray(weak.space_heat_w)[on] == pytest.approx(least_w, abs=1.0)

    under_way = solve(
        HEATING.conductance_w_per_k, space_on_current=True, space_elapsed_hours=0.5
    )

    assert under_way.space_schedule[0]
    assert under_way.space_heat_w[0] == pytest.approx(least_w + 800.0, abs=100.0)


def test_a_start_meets_the_floor_the_plan_has_warmed():
    """A start's excess is the plan's own floor's: a run that warmed the floor
    hours before leaves a later start less to lift than the floor left alone
    would, and the plan moves exactly what that floor asks for (3 Dec 2026: a
    start a day ahead planned 1.4 kW above the least for 6 hours, its floor
    missing today's run)."""

    model = replace(
        COP_MODEL,
        speed_heat_w=(600.0, 75.0, -5.0, 2.0),
        held_speed_outdoor_c=(4.0, 8.0),
        held_speed_hz=(26.0, 26.0),
    )
    # Over a 20 degC floor 800 W more than the least.
    supply_c = (
        20.2
        + (ecodan.least_heat_w(model, 5.0, 0.0) + 800.0) / HEATING.conductance_w_per_k
    )
    optimizer = MPCOptimizer(
        THERMAL_MODEL,
        MPCConfig(),
        cop_model=COP_MODEL,
        building_model=TWO_NODE,
        floor_circuit_model=replace(HEATING, min_supply_c=supply_c),
        space_cop_model=model,
    )

    def second_start_w(first_run: bool, tank_first: bool = False) -> float:
        built = optimizer._build_model(_cold_day(steps=48), held=True)

        for k in built.K:
            built.space_on[k].fix(int(first_run and 4 <= k < 16 or 24 <= k < 32))
            built.boiler_on[k].fix(int(tank_first and 21 <= k < 24))

        Highs().solve(built)

        return pyo.value(built.q_space_w[25])

    assert second_start_w(True) < second_start_w(False) - 100.0
    # A run the tank hands to the zone meets the same floor as a start (3 Dec
    # 2026: counted from starts only, the plan put the tank first to run the
    # zone on its cold floor at the least).
    assert second_start_w(False, tank_first=True) == pytest.approx(
        second_start_w(False), abs=10.0
    )

    # In frost the floor takes the defrosts' loss too: a run's floor stays
    # cold for longer, and the supply floor lifts its heat all the while
    # (3 Dec 2026: the start's window closed hours early, the plan's supply
    # 0.25 K under the floor's least). Over the 20 degC floor 400 W more than
    # the least, for a window that ends within the run.
    frost_supply_c = (
        20.2
        + (ecodan.least_heat_w(model, 5.0, 0.0) + 400.0) / HEATING.conductance_w_per_k
    )
    frosting = MPCOptimizer(
        THERMAL_MODEL,
        MPCConfig(),
        cop_model=COP_MODEL,
        building_model=TWO_NODE,
        floor_circuit_model=replace(HEATING, min_supply_c=frost_supply_c),
        space_cop_model=replace(
            model,
            defrost_max_rate_per_h=2.0,
            defrost_half_outdoor_c=6.0,
            defrost_width_k=1.0,
            defrost_heat_j=1.8e6,
        ),
    )
    built = frosting._build_model(_cold_day(steps=48), held=True)

    for k in built.K:
        built.space_on[k].fix(int(4 <= k < 40))
        built.boiler_on[k].fix(0)

    Highs().solve(built)

    assert min(pyo.value(built.space_supply_c[k]) for k in range(5, 40)) >= (
        frost_supply_c - 0.01
    )

    # The search prices a plan with a cold start at its exact cost: the
    # floor's choices left to the relaxation, its run's heat sat between the
    # least and the floor's lift, a plan 2 ct under its cost (3 Dec 2026).
    data = _cold_day(steps=48)
    tank = optimizer._tank_setting(data)
    off = (0,) * 48
    plan = (tuple(int(4 <= k < 16) for k in range(48)), off, off)
    searched, cost, _ = optimizer._search(data, tank, time.monotonic(), plan)

    # To 0.01 ct: HiGHS's own LP tolerances part the two by 1e-5 EUR (1.16).
    assert cost == pytest.approx(
        optimizer._held_result(data, tank, searched).objective_value, abs=1e-4
    )


def test_in_frost_a_run_heats_the_tank_less_by_what_defrosts_take_back():
    """The tank's heat per step is the heat line less the mean heat defrosts
    take back at that step's outdoor temperature (see
    HeatPumpCOPModel.defrost_heat_w): nothing in mild air, most in frost."""

    frosting = replace(
        COP_MODEL,
        defrost_max_rate_per_h=2.0,
        defrost_half_outdoor_c=0.0,
        defrost_width_k=1.0,
        defrost_heat_j=1.8e6,
    )
    outdoor = tuple(-2.0 if k < 4 else 12.0 for k in range(len(SOLAR_FORECAST_W)))
    data = _make_input(outdoor_temperature_forecast=outdoor)
    plain = MPCOptimizer(THERMAL_MODEL, MPCConfig(), cop_model=COP_MODEL)
    frosted = MPCOptimizer(THERMAL_MODEL, MPCConfig(), cop_model=frosting)

    lost = [
        a - b
        for a, b in zip(
            plain._tank_setting(data).heat_w,
            frosted._tank_setting(data).heat_w,
            strict=True,
        )
    ]

    assert lost[0] == pytest.approx(frosting.defrost_heat_w(-2.0))
    assert lost[0] > 5.0 * lost[-1] > 0.0


def test_in_frost_the_floor_gets_less_heat_by_what_defrosts_take_back():
    """What defrosts take from the floor's water is the floor's loss, at the
    compressor's own draw: the same draw per heat it moves, and more of that
    heat for the same comfort on a frosting coil (1.5 defrosts an hour at
    the cold day's 5 degC)."""

    frosting = replace(
        COP_MODEL,
        defrost_max_rate_per_h=2.0,
        defrost_half_outdoor_c=6.0,
        defrost_width_k=1.0,
        defrost_heat_j=1.8e6,
    )

    def per_heat(result):
        return sum(result.space_electrical_w) / sum(result.space_heat_w)

    frosted, plain = _heat(frosting), _heat()

    # Within the floors' lift: the frosting floor's longer runs end warmer.
    assert per_heat(frosted) == pytest.approx(per_heat(plain), rel=0.02)
    assert sum(frosted.space_heat_w) > 1.02 * sum(plain.space_heat_w)
