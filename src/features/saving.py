from dataclasses import dataclass, replace
from itertools import accumulate, permutations

import numpy as np
import pandas as pd

from domain.config import Config
from domain.dataset import DatasetDefinition
from domain.models import HeatPumpCOPModel
from domain.mpc import MPCConfig
from domain.physics import lumped_tank_state_space, zone_state_space
from features.dataset import DatasetBuilder
from features.optimizer import MPCOptimizer

# The modes the compressor runs in, each moving heat.
RUNS = ("dhw", "heating", "cooling")


@dataclass(frozen=True)
class DayRuns:
    """One mode's runs of a day, per quarter hour."""

    electricity_kwh: np.ndarray
    outdoor_c: np.ndarray
    supply_c: np.ndarray
    # None where none is calibrated: the same COP at any hour.
    cop_model: HeatPumpCOPModel | None
    # How fast heat stored ahead leaks away again (1/s, < 0).
    decay_per_s: float
    # The quarter hour the heat has to be in by; the day's end without one.
    due: int
    # The quarter hour a thermostat starts them at; None leaves the hour to what
    # it costs.
    asked: int | None = None

    def moved(self, on: np.ndarray, at: np.ndarray) -> np.ndarray:
        """The electricity (kWh) of the quarter hours `on`, their heat moved at
        `at` instead."""

        kept = np.exp(self.decay_per_s * (at - on) * MPCConfig().step_hours * 3600.0)
        electricity = self.electricity_kwh[on] * kept

        if self.cop_model is None:
            return electricity

        supply = self.supply_c[on]

        return (
            electricity
            * self.cop_model.clamped_cop(self.outdoor_c[on], supply)
            / self.cop_model.clamped_cop(self.outdoor_c[at], supply)
        )


def bill(
    grid_kwh: np.ndarray, import_price: np.ndarray, export_price: np.ndarray
) -> float:
    """What the grid costs (EUR), netted within each step."""

    return float(
        (grid_kwh * np.where(grid_kwh > 0.0, import_price, export_price)).sum()
    )


def price_blind_electricity(
    idle_kwh: np.ndarray,
    runs: list[DayRuns],
    import_price: np.ndarray,
    export_price: np.ndarray,
) -> np.ndarray:
    """The electricity (kWh per quarter hour) the day's runs would have drawn
    without knowing the hours' prices: the same heat, each mode in one run,
    together where they are cheapest at the day's mean prices beside the rest of
    the house (idle_kwh: import less export). Own sun, a warm hour's COP and the
    heat lost by storing it ahead then set the hour, but for runs a thermostat
    asks for (see DayRuns.asked). Blind to own sun as well with a house drawing
    nothing (idle_kwh 0).

    One compressor: the runs do not overlap, so what each adds to the bill adds
    up, and the best arrangement follows from the best ones ending earlier. A
    run keeps its shape and its supply; its COP follows the outdoor temperature.
    Runs that do not fit in the day together are left as they ran."""

    size = len(idle_kwh)
    mean_prices = [np.full(size, p.mean()) for p in (import_price, export_price)]
    idle_eur = bill(idle_kwh, *mean_prices)
    # Per run its electricity by the quarter hour it starts at, and its cost.
    options: list[dict[int, tuple[float, np.ndarray]]] = []
    ran = [run for run in runs if run.electricity_kwh.any()]

    for run in ran:
        on = np.flatnonzero(run.electricity_kwh)
        starts = (
            range(run.due - on.size + 1)
            if run.asked is None
            else [min(run.asked, size - on.size)]
        )
        options.append({})

        for start in starts:
            at = np.arange(start, start + on.size)
            drawn = np.zeros(size)
            drawn[at] = run.moved(on, at)
            cost = bill(idle_kwh + drawn, *mean_prices) - idle_eur
            options[-1][start] = (cost, drawn)

    def arranged(order: tuple[int, ...]) -> tuple[float, tuple[int, ...]]:
        # The cheapest start of each run so far, all done by each quarter hour.
        best: list[tuple[float, tuple[int, ...]]] = [(0.0, ())] * (size + 1)

        for i in order:
            steps = np.count_nonzero(ran[i].electricity_kwh)
            ending = [(np.inf, ())] * (size + 1)

            for start, (cost, _) in options[i].items():
                before, starts = best[start]
                ending[start + steps] = (before + cost, (*starts, start))

            best = list(accumulate(ending, min))

        return best[size]

    orders = list(permutations(range(len(ran))))
    (cost, starts), order = min((arranged(order), order) for order in orders)

    if not np.isfinite(cost):
        return sum(run.electricity_kwh for run in ran)

    return sum(
        (options[i][start][1] for i, start in zip(order, starts, strict=True)),
        np.zeros(size),
    )


def run_readings(config: Config) -> DatasetDefinition:
    """What sets a run's hour beside the prices and the sun: the outdoor and
    supply temperature its COP follows, the room's that asks for cooling."""

    builder = DatasetBuilder()

    for name, sensor in (
        ("outdoor", config.heat_pump.outdoor_temperature),
        ("supply", config.heat_pump.supply_temperature),
        ("room", config.building.thermostat.temperature),
    ):
        builder = builder.timeseries(
            name, sensor, aggregation="time_mean", interval="15m"
        )

    return builder.build()


def runs_per_mode(
    measured: pd.DataFrame,
    readings: pd.DataFrame,
    optimizer: MPCOptimizer,
    tank_wanted_c: np.ndarray,
    heating_wanted_c: np.ndarray | None,
    cooling_wanted_c: np.ndarray | None,
) -> list[DayRuns]:
    """A finished day's runs per mode from its quarter hours (see
    Optimization.measured_energy), their readings (see run_readings) and the
    temperatures wanted, the tank's first. Heat has to be in by the hour the
    most of it is wanted, the tank's and the room's. Cooling is not made ahead
    without a plan: a thermostat asks for it once the room is warmer than
    wanted, or, where cooling ahead kept it from that, at the warmest it still
    got."""

    size = len(measured)
    readings = (
        readings.set_index(pd.DatetimeIndex(readings["time"]))[
            ["outdoor", "supply", "room"]
        ]
        .astype(float)
        .reindex(pd.DatetimeIndex(measured["time"]))
        .ffill()
        .bfill()
    )

    def due(wanted_c: np.ndarray | None) -> int:
        # A flat schedule has no such hour: the day's end.
        return size if wanted_c is None else int(np.argmax(wanted_c)) or size

    cooled = np.flatnonzero(measured["cooling"].to_numpy() > 0.0)
    asked = None

    if cooling_wanted_c is not None and cooled.size:
        room = readings["room"].to_numpy()
        # From the low the night left, not the evening before's warmth.
        low = int(np.argmin(room[: cooled[0] + 1]))
        warm = room[low:] > cooling_wanted_c[low:]
        asked = low + int(np.argmax(warm if warm.any() else room[low:]))

    boiler, building = optimizer.thermal_model, optimizer.building_model
    tank_decay = lumped_tank_state_space(boiler.volume_l, boiler.ua_w_per_k)[0][0, 0]
    # The house's slowest mode: what is left of heat once it has spread.
    zone_decay = (
        float(np.linalg.eigvals(zone_state_space(building)[0]).real.max())
        if building is not None
        else 0.0
    )
    cops_known = bool(readings[["outdoor", "supply"]].notna().all(axis=None))

    def runs(
        mode: str,
        cop_model: HeatPumpCOPModel | None,
        decay_per_s: float,
        until: int,
        asked: int | None = None,
    ) -> DayRuns:
        return DayRuns(
            electricity_kwh=measured[mode].to_numpy(dtype=float),
            outdoor_c=readings["outdoor"].to_numpy(),
            supply_c=readings["supply"].to_numpy(),
            cop_model=cop_model if cops_known else None,
            decay_per_s=decay_per_s,
            due=until,
            asked=asked,
        )

    # The zone's COP model is of the mode it is in now.
    zone_cop = optimizer.space_cop_model
    heating_cop = zone_cop if zone_cop and not zone_cop.cooling else None
    cooling_cop = zone_cop if zone_cop and zone_cop.cooling else None

    return [
        runs("dhw", optimizer.cop_model, tank_decay, due(tank_wanted_c)),
        runs("heating", heating_cop, zone_decay, due(heating_wanted_c)),
        runs("cooling", cooling_cop, zone_decay, size, asked),
    ]


def day_saving(
    measured: pd.DataFrame,
    runs: list[DayRuns],
    import_price: np.ndarray,
    export_price: np.ndarray,
) -> dict[str, float]:
    """What a finished day's runs add to the month (see HeatPumpMonth), from
    its quarter hours (see Optimization.measured_energy) and their prices.
    Standby left out, as in the day's COP: no run's, so no timing's.

    All from the whole house's bill: the runs cost what they added to it, own
    sun what it would have earned exported. The day's sensors share a step's
    sun among its consumers instead (see Optimization.costed), so there the
    runs cost less. The saving nets both bills within the quarter hour: the
    blind runs are not known by the minute."""

    prices = (import_price, export_price)
    net, idle = (
        (measured[f"{meter}import"] - measured[f"{meter}export"]).to_numpy()
        for meter in ("", "idle_")
    )
    # Knowing the sun takes a plan, which cools ahead on it too.
    planned = [replace(run, asked=None) for run in runs]
    blind_eur, price_blind_eur = (
        bill(idle + price_blind_electricity(house, drawn, *prices), *prices)
        for house, drawn in ((np.zeros(len(idle)), runs), (idle, planned))
    )

    return {
        "electricity_kwh": float(measured[list(RUNS)].sum().sum()),
        "solar_kwh": float((measured["idle_export"] - measured["export"]).sum()),
        "thermal_kwh": float(measured[[f"{m}_heat" for m in RUNS]].sum().sum()),
        "cost_eur": float(
            (measured["import"] - measured["idle_import"]) @ import_price
            - (measured["export"] - measured["idle_export"]) @ export_price
        ),
        "saved_eur": blind_eur - bill(net, *prices),
        "saved_solar_eur": blind_eur - price_blind_eur,
    }
