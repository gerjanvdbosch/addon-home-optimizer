"""How this heat pump runs the floor circuit when it is left to itself.

The heat pump chooses its own supply temperature - from its heating curve and
modulation, running long at low power rather than cycling - so the heat a
space-heating run delivers is not a decision a plan can make. What a plan
decides is when the zone is heated; how much heat that brings follows from
the curve and from the floor it heats. This identifies both from its own
heating runs. How long a run lasts is not identified here: a run's length
shows the demand of its day (real cooling runs: 20 min to 5 h), not a limit
of the machine - that is the compressor's own minimum runtime, the same in
every mode (MPCConfig.compressor_min_runtime_steps).

Cooling is the same floor run the other way, identified the same way from
cooling runs: the heat is negative, the supply below the mass, and the supply
is the one the heat pump holds by itself (real data: 0.5 K below its zone
flow setpoint once settled). The conductance is the same pipes in the same
screed, so both fits estimate one physical quantity. It is to the screed the
building model estimates where it has one (see
BuildingThermalIdentifier._fit_screed), which warms within the hour: against
the slabs instead, one conductance read too little heat at a run's start and
too much later (real data, 33 runs: 424 W off on runs left out, 207 W with
the screed).

The conductance is the pipes' UA and the water's cooling along them (see
physics.floor_circuit_conductance_w_per_k): the UA the whole floor's, every
loop open, and where rooms have closed theirs (see Room.climate) the open
loops' share of it by floor area, at the flow the pump then drives through
them. Fewer loops open, more water through each: 26 Oct 2026, 57% of the
floor open, the flow fell from 18.0 to 16.0 L/min only. Over the runs with
loops closed (Oct 2026, 15 settled steps) the heat was predicted 234 W off
(+59 W) this way, 294 W (-232 W) with the conductance by area alone - the
same 234 W on the runs left out with every loop open, the flow there
hardly varying (18.0 +- 0.1 L/min).
"""

import copy
import logging
from dataclasses import replace
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from domain.config import Config, HeatPumpStates
from domain.dataset import DatasetDefinition
from domain.dynamics import discrete_steps
from domain.models import FloorCircuitModel
from domain.physics import (
    floor_circuit_conductance_w_per_k,
    floor_heat_moved_w,
    floor_living_fraction,
    floor_pipe_conductance_w_per_k,
    zone_state_space,
)
from features.boiler import defrost_active
from features.building import BuildingThermalIdentifier
from features.cop import HeatPumpCOPIdentifier
from features.identifier import SystemIdentifier

logger = logging.getLogger(__name__)


class FloorCircuitIdentifier(SystemIdentifier[FloorCircuitModel]):
    # Chronological split, as for every other identifier here - but by whole
    # runs: half a run in each split would validate a run on itself.
    TRAIN_RATIO = 0.80

    # The coolest supply it holds, the same way, over the readings held (see
    # runs): the supply on the controller's floor (real data, Sep-Nov 2026,
    # floor set at 24 degC: 24.9 at 0.10, 24.75 at 0.05, against 24.9 +- 0.15
    # in the quarters asked for exactly the floor). Every settled reading
    # instead, the defrosts' cooled water read 23.1 in frost.
    MIN_SUPPLY_QUANTILE = 0.10
    # How long after a defrost the supply counts as cooled by it.
    DEFROST_RECOVERY = pd.Timedelta(minutes=30)

    # How long the screed between the pipes takes to settle against the water:
    # lateral conduction over half a pipe spacing, (7.5 cm)^2 / 6e-7 m2/s, some
    # 2.5 hours at a usual 15 cm spacing - assumed, this floor's is not known.
    # Before it the water sees screed nearer its own temperature than the mass
    # node's mean, so the conductance a run implies is higher early on (real
    # data, Aug-Oct 2026: about 1300 W/K in the first half hour, 950-1000 W/K
    # after two hours) - and the building reads the screed from the water only
    # until then (see BuildingThermalIdentifier._water_reading).
    SCREED_SETTLE = pd.Timedelta(hours=2)

    def __init__(
        self,
        latitude: float,
        longitude: float,
        models_path: Path,
        key: Literal["heating", "cooling"] = "heating",
    ) -> None:
        super().__init__()
        # Which HeatPumpStates mode this instance fits, as in
        # HeatPumpCOPIdentifier.
        self.key = key
        # The floor's heat lands in the building's thermal mass, which only the
        # building model can estimate - so it is fitted against that estimate,
        # the same state the MPC plans with.
        self.building = BuildingThermalIdentifier(latitude, longitude)
        self.models_path = models_path
        # The configured state labels; overwritten by dataset().
        self.states = HeatPumpStates()

    @property
    def mode(self) -> str:
        return getattr(self.states, self.key)

    @property
    def sign(self) -> float:
        """The sign of the heat this mode brings into the floor."""

        return -1.0 if self.key == "cooling" else 1.0

    @property
    def name(self) -> str:
        return f"space_{self.key}"

    @property
    def label(self) -> str:
        return f"Space {self.key}"

    @property
    def unit(self) -> str:
        return "W"

    def dataset(self, config: Config) -> DatasetDefinition:
        self.states = config.heat_pump.states

        return self.building.dataset(config)

    def runs(self, df: pd.DataFrame) -> pd.DataFrame:
        """Every reading of a run in this mode, with the thermal mass's estimate, the
        run it belongs to, and whether the heat pump had settled by then.

        Past its start-up only (see HeatPumpCOPIdentifier.STARTUP): while the
        compressor ramps up, the heat delivered says nothing about the operating
        point it settles at.
        """

        self.building.load(self.models_path)

        if self.building.model is None:
            raise RuntimeError(
                "The building model must be calibrated before space heating: "
                "the floor's heat is fitted against its estimate of the mass."
            )

        prepared = self.building.prepare(df).reset_index(drop=True)
        # What the water delivers against: the screed it lies in where the
        # building has one, else its slabs (see physics.zone_floor) - of the
        # floors whose loops were open.
        prepared["T_mass"] = self.building.estimate(df)["floor"].to_numpy()
        # The share of the circuit the water ran through, its flow in
        # floor_flow_lpm (see prepare).
        prepared["open"] = prepared["floor_open_living"] + prepared["floor_open_rest"]

        running = prepared["state"] == self.mode
        prepared["run"] = (running & ~running.shift(fill_value=False)).cumsum()
        start = (
            prepared["time"].where(running).groupby(prepared["run"]).transform("min")
        )
        prepared["settled"] = running & (
            prepared["time"] - start >= HeatPumpCOPIdentifier.STARTUP
        )
        # Holding its supply: past the start's own and clear of a defrost.
        thawed = prepared["time"].where(defrost_active(prepared)).ffill()
        prepared["held"] = (
            running
            & (prepared["time"] - start >= HeatPumpCOPIdentifier.HELD_SPEED_SETTLE)
            & ~(prepared["time"] - thawed < self.DEFROST_RECOVERY)
        )

        return prepared.loc[running]

    def fit(self, rows: pd.DataFrame) -> FloorCircuitModel:
        """The model from this mode's run readings (see runs()).

        The supply: flat at the settled readings' mean. Its setpoint is the
        plan's (see MPCOptimizer._add_space_heating), or the heat pump's from
        the room (auto-adaptive), not a weather curve: heating runs since 15
        Sep 2026 held 25.5 degC at 0 degC outdoor and 25.8 at 10, a slope
        whose sign flipped with the weeks fitted on (+0.05 up to 1 Nov, -0.05
        up to 15 Nov) and that read the weeks after no better than the mean
        (1.03 against 1.03 K, 1.32 against 1.18). Cooling's the setpoints the
        plan chose. DHW has none: its supply follows the tank.
        The floor: Q = G (supply - T_mass), a conductance from the supply
        water to the mass, through the origin because no heat flows at no
        temperature difference. It covers both the pipes warming the screed
        and the water cooling on its way through them: G = m_dot c_p (1 -
        exp(-open UA / (m_dot c_p))) (see
        physics.floor_circuit_conductance_w_per_k): the UA the building read
        with its screed, or without one fitted at each reading's open share
        and flow.
        """

        settled = rows[rows["settled"] & (self.sign * rows["Q_floor_w"] > 0.0)]

        if settled.empty:
            raise ValueError(f"{self.label} needs at least one settled run.")

        intercept = float(settled["T_supply"].mean())

        lift = (settled["T_supply"] - settled["T_mass"]).to_numpy(dtype=float)
        heat = settled["Q_floor_w"].to_numpy(dtype=float)
        open_ = settled["open"].to_numpy(dtype=float)
        flow = settled["floor_flow_lpm"].to_numpy(dtype=float)
        held_c = settled.loc[settled["held"], "T_supply"]
        model = FloorCircuitModel(
            supply_at_zero_outdoor_c=intercept,
            supply_per_outdoor_k=0.0,
            conductance_w_per_k=0.0,
            flow_lpm=float(np.median(flow)),
            min_supply_c=(
                float(np.quantile(held_c, self.MIN_SUPPLY_QUANTILE))
                if self.sign > 0.0 and len(held_c)
                else 0.0
            ),
        )

        # The pipes' UA the building read off the runs with its screed, the
        # one water to the one floor (see BuildingThermalModel.
        # screed_pipe_ua_w_per_k): against the rooms' estimate of the screed,
        # which lags a run's own, it came out 6-11% higher, and a plan
        # following the floor put a run's heat 153 W high on average.
        building = self.building.model
        model.pipe_ua_w_per_k = (
            building.screed_pipe_ua_w_per_k if building is not None else 0.0
        )

        def residuals(ua: np.ndarray) -> np.ndarray:
            conductance = floor_circuit_conductance_w_per_k(
                replace(model, pipe_ua_w_per_k=float(ua[0])), open_, flow
            )

            # In kW, so the residuals sit near 1.
            return (conductance * lift - heat) / 1000.0

        # Without a screed, against the slabs: from the conductance by area
        # alone, which UA is never below - the water cooling along the pipes
        # only takes from it.
        if not model.pipe_ua_w_per_k:
            by_area = float(
                np.dot(open_ * lift, heat) / np.dot(open_ * lift, open_ * lift)
            )
            fit = least_squares(residuals, [by_area], bounds=(0.0, np.inf))
            model.pipe_ua_w_per_k = float(fit.x[0])

        model.conductance_w_per_k = float(floor_circuit_conductance_w_per_k(model))

        return model

    def _in_test(self, rows: pd.DataFrame) -> pd.Series:
        """Whether each reading belongs to the runs held out for validation:
        the last fifth of those that settled, but never the only one."""

        runs = rows.loc[rows["settled"], "run"].unique()
        train_runs = max(1, int(len(runs) * self.TRAIN_RATIO))

        return rows["run"].isin(runs[train_runs:])

    def calibrate(self, df: pd.DataFrame) -> FloorCircuitModel:
        rows = self.runs(df)
        train = rows[~self._in_test(rows)]
        self.model = self.fit(train)

        logger.info(
            "%s calibrated: supply = %.1f %+.2f * T_out degC, "
            "G = %.0f W/K (UA %.0f W/K at %.1f L/min), "
            "supply >= %.1f degC",
            self.label,
            self.model.supply_at_zero_outdoor_c,
            self.model.supply_per_outdoor_k,
            self.model.conductance_w_per_k,
            self.model.pipe_ua_w_per_k,
            self.model.flow_lpm,
            self.model.min_supply_c,
        )

        return self.model

    def validate(self, df: pd.DataFrame) -> dict[str, float]:
        """How well the model predicts the heat of runs it was not fitted on,
        the way a plan does (see MPCOptimizer._add_space_heating): each run
        from the building's estimate at its start, read off the thermometers
        and the water up to it (see BuildingThermalIdentifier.read_with_water),
        then followed under Q = G (supply - floor) at the supply the heat pump
        ran, the floor warming by the heat it takes (see _follow_runs). Scored
        where the compressor had settled. The building it follows them by is
        fitted anew on what came before them, as each night's calibration is
        on what came before the next day's: fitted on these runs too, it tuned
        its slow store to them and read their heat low (real data to 14 Dec
        2026, 19 heating runs held out: 300 W off, +50 W, refitted before
        them; 354 W, -244 W fitted on them; a plan refitted each midnight,
        9 Nov - 13 Dec, 131 W, +12 W on the next day's runs). Against the
        rooms' estimate of the floor at each step, which lags a run's own and
        is not what a plan has, the same runs read 436 W, -370 W. The
        heating curve is scored on its own, as the supply it predicts: through
        the heat it mixed the curve's miss into G's (real data, Oct 2026: the
        heat pump's own room-led flow control, not the outdoor temperature,
        set the supply, 642 W off through the curve against 256 W through G)."""

        model = self.get_model()
        rows = self.runs(df)
        test = rows[self._in_test(rows)]
        scored = (test["settled"] & (self.sign * test["Q_floor_w"] > 0.0)).to_numpy()

        if not scored.any():
            raise ValueError(
                "No settled run held out to validate on - the model is "
                "fitted on every run there is."
            )

        # The building as a plan has it: fitted on what came before the runs
        # it follows, as each night's calibration is on what came before the
        # next day's - and its screed's pipes with it. Fitted on these runs
        # too, its slow store was tuned to them.
        identifier = copy.deepcopy(self.building)
        building = identifier.calibrate(
            df[
                pd.to_datetime(df["target_time"], utc=True) < test["time"].min()
            ].reset_index(drop=True)
        )

        if building.screed_pipe_ua_w_per_k:
            model = replace(model, pipe_ua_w_per_k=building.screed_pipe_ua_w_per_k)

        prepared = identifier.prepare(df).reset_index(drop=True)
        inputs = identifier._inputs(building, prepared)
        schedule = identifier._schedule(building, prepared)
        states, against = identifier.read_with_water(
            building, prepared, inputs, schedule, model.pipe_ua_w_per_k
        )
        heat = self._follow_runs(
            test,
            states,
            against,
            *discrete_steps(
                *zone_state_space(building),
                prepared["dt_seconds"].to_numpy(dtype=float),
                schedule,
            ),
            inputs,
            floor_circuit_conductance_w_per_k(
                model,
                test["open"].to_numpy(dtype=float),
                test["floor_flow_lpm"].to_numpy(dtype=float),
            ),
            floor_living_fraction(
                test["floor_open_living"],
                test["floor_open_rest"],
                building.living_area_fraction,
            ),
            building.living_area_fraction,
        )
        test = test[scored]
        supply = test["T_supply"].to_numpy(dtype=float)
        error = heat[scored] - test["Q_floor_w"].to_numpy(dtype=float)
        supply_error = model.supply_c(test["T_out"].to_numpy(dtype=float)) - supply

        metrics = {
            "mae_w": float(np.mean(np.abs(error))),
            "bias_w": float(np.mean(error)),
            "supply_mae_k": float(np.mean(np.abs(supply_error))),
            "runs": float(test["run"].nunique()),
            **self._pipe_conductance(rows),
        }

        logger.info(
            "%s validation: MAE %.0f W, bias %+.0f W over %d runs, the curve's "
            "supply %.2f K off; the water implies %.0f W/K to the mass (%.0f "
            "before the screed settles, %.0f after) over %d runs",
            self.label,
            metrics["mae_w"],
            metrics["bias_w"],
            int(metrics["runs"]),
            metrics["supply_mae_k"],
            metrics["pipe_ua_w_per_k"],
            metrics["pipe_ua_early_w_per_k"],
            metrics["pipe_ua_late_w_per_k"],
            int(metrics["pipe_ua_runs"]),
        )

        return metrics

    @staticmethod
    def _follow_runs(
        rows: pd.DataFrame,
        states: np.ndarray,
        against: np.ndarray,
        a_steps: np.ndarray,
        b_steps: np.ndarray,
        inputs: np.ndarray,
        conductance: np.ndarray,
        living: np.ndarray,
        living_area_fraction: float,
    ) -> np.ndarray:
        """The heat (W) each reading of `rows` (see runs) takes as a plan
        follows its run: from the building's `states` at the run's first
        reading, the zone stepped on (a_steps, b_steps: from each row into
        the next; its `inputs` there) with the floor's heat Q = G (supply -
        floor), G `conductance`, the floor the states' row `against` - the
        heat measured until the compressor settled, which a plan takes from
        its own start. States and steps are indexed by the rows' positions
        in the building's prepared frame; living the share of the water
        under the living room (see physics.floor_living_fraction)."""

        supply = rows["T_supply"].to_numpy(dtype=float)
        measured = rows["Q_floor_w"].to_numpy(dtype=float)
        settled = rows["settled"].to_numpy(dtype=bool)
        first = rows["run"].ne(rows["run"].shift()).to_numpy()
        heat = np.empty(len(rows))

        for i, k in enumerate(rows.index):
            if first[i]:
                state = states[k]

            followed = conductance[i] * (supply[i] - against[k] @ state)
            heat[i] = followed if settled[i] and np.isfinite(followed) else measured[i]

            if k < len(a_steps):
                drive = inputs[k].copy()
                drive[4] = heat[i]
                drive[5] = floor_heat_moved_w(heat[i], living[i], living_area_fraction)
                state = a_steps[k] @ state + b_steps[k] @ drive

        return heat

    def _pipe_conductance(self, rows: pd.DataFrame) -> dict[str, float]:
        """The building model's mass checked against the return, the one sensor
        that sees the floor: the conductance from the water to the mass every
        settled run implies (see physics.floor_pipe_conductance_w_per_k), by
        median, over all runs - a check of the mass estimate, not of this
        model's fit.

        The pipes are the same either way, so heating and cooling should
        agree; a mass estimate off by d K moves them apart, by about
        m_dot c_p (1 / (return - mass) - 1 / (supply - mass)) d each - some
        300 W/K per K in either direction here. Within a run it falls until
        the screed settles (see SCREED_SETTLE): what the mass node, one
        temperature for the whole slab, cannot show, and why the return is
        not an observation of it. The whole floor's, every loop open, as
        FloorCircuitModel.pipe_ua_w_per_k is.
        """

        settled = rows[rows["settled"] & (self.sign * rows["Q_floor_w"] > 0.0)]
        conductance = pd.Series(
            floor_pipe_conductance_w_per_k(
                settled["floor_flow_lpm"].to_numpy(dtype=float),
                settled["T_supply"].to_numpy(dtype=float),
                settled["T_return"].to_numpy(dtype=float),
                settled["T_mass"].to_numpy(dtype=float),
            )
            / settled["open"].to_numpy(dtype=float),
            index=settled.index,
        )
        start = rows["time"].groupby(rows["run"]).transform("min")
        early = (settled["time"] - start[settled.index]) < self.SCREED_SETTLE

        return {
            "pipe_ua_w_per_k": float(conductance.median()),
            "pipe_ua_early_w_per_k": float(conductance[early].median()),
            "pipe_ua_late_w_per_k": float(conductance[~early].median()),
            "pipe_ua_runs": float(settled.loc[conductance.notna(), "run"].nunique()),
        }
