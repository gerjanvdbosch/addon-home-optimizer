from dataclasses import replace
from datetime import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from app.optimization import Optimization
from app.state import StateManager
from domain.sensors import SensorReference
from features.saving import RUNS, DayRuns, bill, price_blind_electricity

DAY = 96
NIGHT_CHEAP = np.where(np.arange(DAY) < 24, 0.10, 0.30)
EXPORT = np.full(DAY, 0.05)


class _Cop:
    """A COP rising with the outdoor temperature."""

    def clamped_cop(self, outdoor_c, supply_c):
        return 3.0 + 0.1 * outdoor_c


def _run(start: int, steps: int = 8, due: int = DAY, decay=0.0, cop=None, outdoor=None):
    electricity = np.zeros(DAY)
    electricity[start : start + steps] = 0.5

    return DayRuns(
        electricity_kwh=electricity,
        outdoor_c=np.zeros(DAY) if outdoor is None else outdoor,
        supply_c=np.full(DAY, 30.0),
        cop_model=cop,
        decay_per_s=decay,
        due=due,
    )


def _saved(idle: np.ndarray, runs: list[DayRuns], prices=NIGHT_CHEAP) -> float:
    actual = sum(run.electricity_kwh for run in runs)
    blind = price_blind_electricity(idle, runs, prices, EXPORT)

    return bill(idle + blind, prices, EXPORT) - bill(idle + actual, prices, EXPORT)


def test_a_run_on_own_sun_saves_nothing_by_the_price():
    """Summer: the sun at noon draws the run at any price, so running there is
    no saving, and the cheap night instead costs what the sun then earns."""

    sun = np.zeros(DAY)
    sun[44:56] = -0.6

    assert _saved(sun, [_run(44)]) == pytest.approx(0.0)
    assert _saved(sun, [_run(4)]) == pytest.approx(8 * 0.5 * (0.05 - 0.10))

    # A heat pump that does not know of the sun either takes it by chance only.
    late = [_run(44, decay=-1.0 / (100.0 * 3600.0))]
    unaware = price_blind_electricity(np.zeros(DAY), late, NIGHT_CHEAP, EXPORT)

    assert np.flatnonzero(unaware).tolist() == list(range(DAY - 8, DAY))


def test_without_sun_the_warm_hour_and_the_storage_loss_set_the_hour():
    """Winter: the same heat at the warmest hours, on their COP; stored ahead
    in the night it takes more electricity, which the cheap hour must outweigh."""

    outdoor = np.zeros(DAY)
    outdoor[52:60] = 5.0
    run = _run(4, cop=_Cop(), outdoor=outdoor)
    blind = price_blind_electricity(np.zeros(DAY), [run], NIGHT_CHEAP, EXPORT)

    assert np.flatnonzero(blind).tolist() == list(range(52, 60))
    assert blind.sum() == pytest.approx(4.0 * 3.0 / 3.5)

    # Nothing but the loss: as late as the heat is due, less by its decay.
    due = 72
    lossy = _run(4, due=due, decay=-1.0 / (100.0 * 3600.0))
    blind = price_blind_electricity(np.zeros(DAY), [lossy], NIGHT_CHEAP, EXPORT)

    assert np.flatnonzero(blind).tolist() == list(range(due - 8, due))
    assert blind.sum() == pytest.approx(4.0 * np.exp(-(due - 8 - 4) / 4.0 / 100.0))


def test_flat_prices_leave_nothing_to_save_and_modes_do_not_overlap():
    decay = -1.0 / (100.0 * 3600.0)
    tank, floor = _run(64, due=72, decay=decay), _run(56, due=72, decay=decay)
    flat = np.full(DAY, 0.27)

    assert _saved(np.full(DAY, 0.1), [tank, floor], flat) == pytest.approx(0.0)
    assert _saved(np.zeros(DAY), []) == 0.0

    # Due before it can have run: left as it ran.
    assert _saved(np.zeros(DAY), [_run(80, due=4)]) == pytest.approx(0.0)


def test_at_flat_prices_knowing_the_sun_never_costs():
    """The hot water first would take the noon sun from the longer floor run,
    which then no longer fits beside it before it is due."""

    sun, flat = np.zeros(DAY), np.full(DAY, 0.27)
    sun[36:64] = -0.4
    decay = -1.0 / (100.0 * 3600.0)
    runs = [_run(48, steps=5, due=72, decay=decay), _run(20, 32, due=68, decay=decay)]
    unaware, aware = (
        bill(sun + price_blind_electricity(house, runs, flat, EXPORT), flat, EXPORT)
        for house in (np.zeros(DAY), sun)
    )

    assert aware <= unaware + 1e-9
    # Whichever is named first.
    assert price_blind_electricity(sun, runs[::-1], flat, EXPORT) == pytest.approx(
        price_blind_electricity(sun, runs, flat, EXPORT)
    )


def test_a_thermostat_asks_for_its_run_whatever_the_hour_costs():
    """The hot water makes way for it; near midnight as late as it still fits."""

    tank, cooling = _run(40, due=72), _run(30)
    tank = replace(tank, decay_per_s=-1.0 / (100.0 * 3600.0))

    for asked, start, tank_start in ((50, 50, 64), (60, 60, 52), (95, DAY - 8, 64)):
        blind = price_blind_electricity(
            np.zeros(DAY), [tank, replace(cooling, asked=asked)], NIGHT_CHEAP, EXPORT
        )
        expected = {*range(tank_start, tank_start + 8), *range(start, start + 8)}

        assert set(np.flatnonzero(blind).tolist()) == expected


def test_the_days_runs_are_due_by_the_configured_hours():
    """The tank and the room by the hour each schedule wants the most, cooling
    from when the room is warmer than wanted, or the warmest it got."""

    quarters = pd.date_range(
        "2026-11-06", periods=96, freq="15min", tz="Europe/Amsterdam"
    )
    room = np.full(96, 22.0)
    room[:4], room[52:56], room[70] = 26.0, 24.5, 25.5
    readings = pd.DataFrame(
        {"time": quarters, "outdoor": 10.0, "supply": 30.0, "room": room}
    )
    measured = pd.DataFrame(0.0, index=range(96), columns=RUNS)
    measured["time"], measured.loc[40:44, "cooling"] = quarters, 0.1
    sensor = SensorReference(entity_id="sensor")
    config = SimpleNamespace(
        heat_pump=SimpleNamespace(
            outdoor_temperature=sensor,
            supply_temperature=sensor,
            boiler=SimpleNamespace(
                target_temperature=[(time(6, 30), 48.0), (time(7), 10.0)]
            ),
        ),
        building=SimpleNamespace(
            thermostat=SimpleNamespace(temperature=sensor),
            comfort=lambda cooling: (
                ([(time(0), 24.0)], [], [])
                if cooling
                else ([(time(0), 18.0), (time(15, 15), 21.0)], [], [])
            ),
        ),
    )
    optimization = Optimization(
        loader=SimpleNamespace(load=lambda *args: readings),  # type: ignore[arg-type]
        state_manager=SimpleNamespace(  # type: ignore[arg-type]
            resolve_schedule=lambda *args: StateManager.resolve_schedule(None, *args)
        ),
        config_repository=None,  # type: ignore[arg-type]
        models_path=Path("."),
        home_assistant=None,  # type: ignore[arg-type]
    )
    optimizer = SimpleNamespace(
        thermal_model=SimpleNamespace(volume_l=200.0, ua_w_per_k=2.0),
        building_model=None,
        cop_model=None,
        space_cop_model=None,
    )

    def runs():
        return optimization.day_runs(  # type: ignore[arg-type]
            config, optimizer, measured, quarters[0], quarters[-1]
        )

    dhw, heating, cooling = runs()

    assert (dhw.due, dhw.asked) == (26, None)
    assert (heating.due, heating.asked) == (61, None)
    assert (cooling.due, cooling.asked) == (96, 52)

    readings["room"] = np.minimum(room, 23.0) + np.where(np.arange(96) == 70, 0.5, 0.0)
    assert runs()[2].asked == 70
