import logging
import math
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, fields, replace

import highspy
import numpy as np
import pyomo.environ as pyo
from pyomo.contrib.appsi.base import TerminationCondition
from pyomo.contrib.appsi.solvers.highs import Highs
from scipy.optimize import minimize_scalar
from scipy.stats import norm

from domain import ecodan
from domain.dynamics import ScheduledSystem, discretize_zoh
from domain.models import (
    BoilerThermalModel,
    BuildingThermalModel,
    FloorCircuitModel,
    HeatPumpCOPModel,
)
from domain.mpc import MPCConfig, MPCInput, MPCResult
from domain.physics import (
    MIXED_TAP_WATER_C,
    ZONE_PIPE_STATES,
    ZONE_SCREED_STATES,
    ZONE_SLAB_STATES,
    floor_circuit_conductance_w_per_k,
    floor_heat_moved_w,
    floor_living_fraction,
    lumped_tank_state_space,
    tank_front,
    tank_sensor_temperatures,
    water_j_per_k,
    zone_floor,
    zone_heat_capacities,
    zone_heat_shortfall_j,
    zone_layers,
    zone_observation,
    zone_observations,
    zone_state_space,
)

logger = logging.getLogger(__name__)

# The tank's maximum water temperature (deg C) until a booster run has shown the
# real one (see BoilerThermalIdentifier._identify_booster) - a typical limit for a
# domestic hot water tank, chosen for this installation.
DEFAULT_MAX_TANK_TEMPERATURE_C = 65.0

# How close to optimal a plan must be proven (EUR). The solver's default
# tolerance is relative to the objective instead, which an unavoidable
# temperature shortfall inflates into the thousands - at 0.01% of that, a plan was
# accepted on real data that kept the heat pump 'on' without heating for 1.5
# hours. A tenth of a cent, not a whole one: heat the sun almost covers costs
# less than a cent, so at one cent a plan with two needless full steps - the
# tank to 57 instead of 45 degC - counted as optimal.
MIP_ABSOLUTE_GAP_EUR = 0.001

# HiGHS scales the objective by 2 to this power inside the solve (and so its
# gap and bound with it). The plan's costs run down to ~1e-6 EUR per W of a
# step, a tenth of a dual tolerance above HiGHS's own (1e-7): its reduced costs
# were that inexact, and fixing variables on them at the root cut off the
# optimal plan. On real data (a cold tank, the house 1 K under its target) one
# of six random seeds proved 1.3987 EUR optimal against a feasible 1.3108 - its
# root bound already 1.3653 - and the cold solve in the app did the same with
# one more tank plan to choose from. Scaled by 2^10, all six found 1.3108, in
# the same time; no setting of cuts, symmetry, restarts or probing did.
OBJECTIVE_SCALE_EXPONENT = 10

# How far (K) the zone's hard bounds taken from its unheated trajectory are
# set past it - numerical, not physical. A zone left alone lies exactly on
# them, and the solver's per-row tolerance (1e-7) does not hold that through
# a chain of some 190 steps of eight states, nor against the end heat's row,
# whose constants are the zone's capacity times its temperature (~3e9 J): a
# plan without any floor run came out infeasible, and the plan forced a 3 kW
# run into a warm house at the comfort band's slack price (backtest, Jun-Oct
# 2026: objectives of 1700-15000 EUR on days that need no heat). Since the
# plan states the zone as its rise above that trajectory (see zone_rise), a
# zone left alone sits on them exactly; a plan heating flat out still lies on
# the flat-out rollout's through the chain. A millikelvin of the whole zone
# (~0.05 kWh) moves no plan.
ZONE_BOUND_MARGIN_K = 1e-3

# How far apart (K) the tangents lie that bound the square of the tank's excess
# over its unheated trajectory from below (see MPCOptimizer._build_model). They
# miss it by at most a quarter of the spacing squared, 1 K^2 at 2 K: on this
# installation's tank (200 l) and power line (some 0.006 per K of heat) about
# a Wh over a 40-hour horizon, a tenth of a cent at most - under
# MIP_ABSOLUTE_GAP_EUR, the tolerance the plan is proven to anyway.
EXCESS_TANGENT_SPACING_K = 2.0

# The same for the square of the zone's distance from its wanted temperature
# (see MPCConfig.weight_comfort_eur_per_k2h): missed by at most a quarter of
# the spacing squared, 0.01 K^2 at 0.2 K - at 0.5 EUR/K^2h half a cent an
# hour, far finer than that price is known. 0.1 K made the same plans on real
# data (13 Oct, a zone started 1-1.5 K under its target) in three times the
# time: 8 s against 2.6.
COMFORT_TANGENT_SPACING_K = 0.2

# Swanson's rule: the standard three-point weights for a distribution's
# expectation from its P10/P50/P90 (exact for a symmetric distribution, close
# for moderately skewed ones). Grid import is costed as this expectation over
# outcomes of the solar surplus, solar less baseload: import cost is convex in
# it (max(0, P_el - surplus)), so costing at P50 alone systematically
# understates the expected cost of relying on uncertain sun and load.
SOLAR_SCENARIO_WEIGHTS = (0.3, 0.4, 0.3)


# The tank planned on its own: the heat pump and the booster heating one
# lumped tank. The tank is one state, so its plan is a shortest path through
# time over that state, the heat pump's mode and how long it has been in it -
# dynamic programming, exact up to the temperature grid, where the same plan as
# a mixed integer program took up to half a minute (real data, a 60 degC day:
# 24.6 s against 0.2 s, the same plan). TankSetting carries the physics and the
# rules from MPCOptimizer to it.

# The spacing of the temperature grid the plan is solved over (K). Each step's
# grid is the previous one's image under the tank's coasting, with the
# temperatures that coast onto a target exactly added, so a tank left alone
# and a target met are never interpolated: what remains is a full step of
# heat landing between two points, its value drawn straight between theirs.
# 0.3 K found the program's plan for the tank on its own too, a fifth sooner,
# but beside the zone a tank plan that made the whole 0.16% dearer; 0.5 K
# missed it on its own already (a 60 degC day 2% dearer).
GRID_K = 0.2

INFEASIBLE = 1e12


# How fast conduction thickens the front between the hot and the cold water of
# a tank at rest (l2/h, see MPCOptimizer.sensor_temperatures): a front that
# conducts stays a normal CDF, its thickness squared growing by twice this an
# hour. Fitted on draw-free rests after draws (Jun-Dec 2026), 30 in the older
# and the newer half alike: still water alone (1.45e-7 m2/s) gives 21 in a tank
# of 0.2 m2 cross-section, its steel wall and slow currents along it the rest.
# Over the newer half (308 starts) the sensors came out 0.26/0.36 K off
# (top/bottom) 3 h on, 0.33/0.54 K at 6 h and 0.45/0.64 K at 9 h, against
# 0.49/0.50, 0.75/0.68 and 0.94/0.83 K for a front relaxing over 6 h towards
# one thickness. The cold water is held at the mains: warming to its
# surroundings on the tank's standing loss as well, it put the bottom sensor
# further off (0.61 against 0.53 K at 6 h).
FRONT_DIFFUSIVITY_L2_PER_H = 30.0

# The steps by which the search moves today's hot water and the floor's run up
# to it together (see paired in MPCOptimizer._search): the hot water every two
# hours over the day with the run's length by an hour, then both finer around
# the two cheapest - by less than the spacing, which steps from one valley into
# the other. Every hour over the day gave the same plans on ten mornings (5 Dec
# 2026 - 1 Jan 2027).
PAIR_SPACING_STEPS = 8
PAIR_LENGTH_STEPS = 4
PAIR_FINE_STEPS = (2, 1)

# How far a replan tries moving the zone's hand-over to the next tank block
# (see MPCOptimizer._solve_with_zone), in steps: half an hour, earlier or
# later. From six moments of two real days and three varied ones, the plan
# came within 0.1 ct (the MIP gap) of the best hand-over a solve weighing
# every one at once found, in at most 17 replans; an hour either way stopped
# half an hour short (15 Nov 2026).
HANDOVER_SHIFTS_STEPS = (-2, 2)
# Up to how far ahead the next tank block's hand-over is moved (h): each try
# costs a solve 2-10 s, and a block further ahead has replans enough to come.
HANDOVER_LEAD_HOURS = 6.0
# The share of the solve's time the plan's search keeps after the program
# (see MPCOptimizer.solve): the previous plan, an hour on, missed its targets
# by a tenth of a kelvin as the house drifted from its forecast - priced at
# the slack's weight, 94 EUR - until a move or two put it right, and a
# program that had taken all the time left it unrepaired (real data, 16 Nov
# 2026: 22 ct dearer). A share, not seconds: a slower host prices fewer plans
# in them, and solves the program slower alike. A third: most mornings the
# program stops at its limit either way, and the search finds more in the time
# (see paired in MPCOptimizer._search).
SEARCH_RESERVE_SHARE = 1 / 3
# How much dearer the previous plan may be than the best found and still
# stay (EUR; see MPCOptimizer._search): plans this close are a tie within the
# model's own uncertainty - the outdoor forecast alone moves a run's cost by
# some 0.7 ct per kelvin per kWh - and switching between them each quarter
# hour only moves the hot water back and forth (replay, 18 Nov 2026: hot
# water at 11:30 planned at 08:00-10:00, at 15:45 at 11:00, today's plans
# within 0.5 ct). The same rule as a run's stop (see Optimization.zone_stopped).
PLAN_HOLD_EUR = 0.005

W_PER_KW = 1000.0
J_PER_KWH = 3.6e6


def _watts(power_kw: pyo.Var) -> pyo.Expression:
    """`power_kw` in W, as the program's equations use it.

    Its powers are variables in kW: in W, the zone's heat entered its dynamics
    with coefficients down to 1e-9 K/W beside unit ones on its temperatures,
    and HiGHS's bound propagation at the root, to its feasibility tolerance,
    proved feasible plans infeasible - 4 of 17 starting states within 0.1 mK
    of a real one (5 Nov 2026), the zone then left out of the plan. In kW none
    was, with the same plans.
    """

    return pyo.Expression(
        power_kw.index_set(), rule=lambda m, *i: W_PER_KW * power_kw[i]
    )


@dataclass(frozen=True)
class TankDynamics:
    """The lumped tank over the plan's steps: how it cools to its surroundings
    and loses heat to taps, before any rule or decision."""

    dt_hours: list[float]
    # The tank's own continuous dynamics (see physics.lumped_tank_state_space).
    a_continuous: np.ndarray
    b_continuous: np.ndarray
    ambient_c: float
    tap_w: tuple[float, ...]
    # What is worked out from the fields alone (the steps' dynamics, and
    # plan_tank's values): frozen, so it never outlives what it came from.
    _cache: dict = field(default_factory=dict, init=False, repr=False, compare=False)

    @property
    def num_steps(self) -> int:
        return len(self.dt_hours)

    @property
    def step_start_h(self) -> np.ndarray:
        return np.cumsum([0.0, *self.dt_hours[:-1]])

    def steps_within(self, hours: float, first: int = 0) -> range:
        """The steps from `first` on that begin within `hours` of it: what a
        duration covers counted in the plan's own steps, the first of which
        may be the rest of a quarter."""

        start_h = self.step_start_h
        end = first

        while end < self.num_steps and start_h[end] - start_h[first] < hours - 1e-9:
            end += 1

        return range(first, end)

    def discretized(self, hours: float) -> tuple[np.ndarray, np.ndarray]:
        """Exact zero-order-hold dynamics over a step of `hours` - the same for
        every step of one length, so computed once per length."""

        if hours not in self._cache:
            self._cache[hours] = discretize_zoh(
                self.a_continuous, self.b_continuous, hours * 3600.0
            )

        return self._cache[hours]

    def step(self, k: int) -> tuple[float, float, float]:
        """Step k's decay, heat gain (K/W) and what ambient and taps do (K):
        T[k + 1] = decay T[k] + passive + gain (heat pump + booster)."""

        if ("step", k) not in self._cache:
            a_d, b_d = self.discretized(self.dt_hours[k])
            self._cache["step", k] = (
                float(a_d[0, 0]),
                float(b_d[0, 1]),
                float(b_d[0, 0] * self.ambient_c + b_d[0, 2] * float(self.tap_w[k])),
            )

        return self._cache["step", k]

    def unheated(self, start_c: float, first: int = 0) -> list[float]:
        """The tank temperature at each step from `first` on with no heating
        from start_c on."""

        temperatures = [start_c]

        for k in range(first, self.num_steps - 1):
            decay, _, passive = self.step(k)
            temperatures.append(decay * temperatures[-1] + passive)

        return temperatures


@dataclass(frozen=True)
class TankSetting(TankDynamics):
    """The tank over the plan's steps as physics and the rules fix it before
    anything is decided (see MPCOptimizer._tank_setting)."""

    # The heat a running heat pump puts in per step (W).
    heat_w: list[float]
    initial_c: float
    # The tank left alone, and heated flat out to what can heat it, per step.
    floor_c: list[float]
    ceiling_c: list[float]
    heat_pump_max_c: float | None
    max_tank_c: float
    heat_pump_limit_c: float
    booster_heat_w: float | None
    # Whether the booster can be of use at all, and in which steps.
    booster_possible: bool
    booster_allowed: list[bool]
    # The target per step (deg C), and what a run ending before it adds (K).
    required_c: list[float]
    overshoot_c: list[float]
    # Electrical power alpha + beta * T for the share of a step the heat pump
    # runs (see MPCOptimizer._power_line_coefficients).
    power_lines: list[tuple[float, float]]
    # The share of a step's heat a run starting in it delivers.
    ramp: list[float]
    start_power_w: float
    # The share of the power line a run under way draws at full use in each
    # step, its power still rising (see MPCOptimizer._tank_setting); 1 where
    # it does not.
    power_share: list[float]
    booster_draw_per_heat: float
    import_price: tuple[float, ...]
    export_price: tuple[float, ...]
    # (weight, surplus W per step) per solar scenario.
    scenarios: list[tuple[float, np.ndarray]]
    weight_switching: float
    # Whether the first step's run was given already (see
    # MPCInput.tank_given_hours): off there, it costs another start.
    given: bool
    # Short of a target: EUR per K^2 per hour within band_k of it, then
    # weight_slack EUR per K (see MPCConfig.weight_tank_target_eur_per_k2h).
    weight_target: float
    band_k: float
    weight_slack: float
    min_runtime_hours: float
    min_off_steps: int
    # Steps from now the heat pump stays off, after a run that just ended.
    idle_steps: int
    # A run under way, and the steps it still has to go on for.
    running: bool
    running_steps: int
    # Whether the compressor runs now for anything else (the zone): a run of
    # the tank cannot start in the first step then.
    compressor_busy: bool

    @property
    def targets(self) -> list[bool]:
        """Per step, whether its target is hot water: warmer than the tank's
        surroundings (see plan_tank). One below them is a schedule's off (10
        degC between the evenings), also where taps would draw a tank left
        alone under it: counted as a target at midnight, it let tomorrow
        evening's hot water be made tonight (real plan, 29 Dec 2026: 22:45 to
        54 degC, see may_begin)."""

        return [required > self.ambient_c for required in self.required_c]

    def may_begin(self, local_day: Sequence[int], cooling: bool) -> list[bool]:
        """Per step, whether a block of the tank may begin: past its day's last
        target not for another day's, which waits for its own day (user rule)
        - unless that day leaves too little time before it.

        Right after the evening's floor run a block needs no start of its own,
        and the start saved (weight_switching) paid for a tank hotter than the
        target by what it loses in a day: hot water at 22:00 to 54 degC, 2.7
        kWh, for 46 at 18:00 the next day, 1.9 kWh then (real plan, 19 Dec
        2026). Cooling, the hot water comes after the day's cooling, however
        late that ends."""

        begin = [True] * self.num_steps

        if cooling or not local_day:
            return begin

        targets, ahead, waits = self.targets, None, False

        for k in range(self.num_steps - 1, -1, -1):
            if targets[k]:
                ahead, waits = k, False
            elif ahead is not None and local_day[k] != local_day[k + 1]:
                tank_c = self.floor_c[k + 1]

                for j in range(k + 1, ahead):
                    decay, gain, passive = self.step(j)
                    ramp = self.ramp[j] if j == k + 1 else 1.0
                    tank_c = decay * tank_c + passive + gain * self.heat_w[j] * ramp

                waits = tank_c >= self.required_c[ahead] + self.overshoot_c[ahead]

            begin[k] = not waits

        return begin


@dataclass(frozen=True)
class TankPlan:
    """Per step: the heat pump's and the booster's heat (W), the tank at the
    step's start (deg C), whether a run starts in it, and what the step costs
    (EUR) - electricity, start and any shortfall against its target."""

    heat_pump_w: tuple[float, ...]
    booster_w: tuple[float, ...]
    temperatures: tuple[float, ...]
    starts: tuple[int, ...]
    cost_eur: tuple[float, ...]


def draw_w(tank: TankSetting, k: int, tank_c, heat_pump_w, booster_w, start):
    """The electrical power step k draws (W) for this much heat from either
    source at tank_c: the power line for the heat pump's share of the step -
    a run's first quarter at its measured power in place of the ramp's share
    (see HeatPumpCOPModel.start_step_power_w), and a run under way for the
    rest of its power's rise (TankSetting.power_share); a hand-over
    from the zone, the compressor at speed, on the power line throughout -
    and the booster's own draw."""

    alpha, beta = tank.power_lines[k]
    share = heat_pump_w / tank.heat_w[k]

    if tank.start_power_w:
        share = share - start * tank.ramp[k]

    heat_pump = (alpha + beta * tank_c) * tank.power_share[k] * share
    heat_pump = heat_pump + start * tank.start_power_w

    return heat_pump + tank.booster_draw_per_heat * booster_w


def grid_w(tank: TankSetting, k: int, power_w, heat_pump_w, booster_w):
    """What of that power comes from the grid (W), expected over the solar
    scenarios: the sun only for the part of the step a source runs."""

    running = heat_pump_w / tank.heat_w[k]

    if tank.booster_heat_w:
        running = running + booster_w / tank.booster_heat_w

    return sum(
        weight * np.maximum(power_w - surplus_w[k] * running, 0.0)
        for weight, surplus_w in tank.scenarios
    )


def step_cost(tank: TankSetting, k: int, tank_c, heat_pump_w, booster_w, start):
    """What step k costs (EUR) for this heat: the grid power at the import
    price, the own sun at the export it forgoes, and a start - one given
    for the first step but put off too."""

    power_w = draw_w(tank, k, tank_c, heat_pump_w, booster_w, start)
    hours_kwh = tank.dt_hours[k] / 1000.0
    export = tank.export_price[k]

    return (
        (tank.import_price[k] - export)
        * grid_w(tank, k, power_w, heat_pump_w, booster_w)
        * hours_kwh
        + export * np.maximum(power_w, 0.0) * hours_kwh
        + tank.weight_switching
        * (start + (k == 0 and tank.given) * (np.asarray(heat_pump_w) <= 0.0))
    )


def shortfall_cost(tank: TankSetting, k: int, tank_c, next_c, ran):
    """What missing step k's target at its start or end costs (EUR)."""

    required = tank.required_c[k] + tank.overshoot_c[k] * ran
    short = np.maximum(required - tank_c, 0.0)

    if k + 1 < tank.num_steps:
        short = np.maximum(short, required - next_c)

    within = np.minimum(short, tank.band_k)

    return tank.weight_target * tank.dt_hours[k] * within**2 + tank.weight_slack * (
        short - within
    )


def _runs(plan: TankPlan) -> tuple[tuple[int, int], ...]:
    """When the plan's heat pump and booster are on, per step."""

    return tuple(
        (int(heat_pump_w > 0.0), int(booster_w > 0.0))
        for heat_pump_w, booster_w in zip(plan.heat_pump_w, plan.booster_w, strict=True)
    )


def _picked(quantity, next_c, best) -> float:
    """quantity of the one tank's action as chosen: of a full step, or at the
    landing point `best` of a run's last."""

    value = np.broadcast_to(np.asarray(quantity, dtype=float), np.shape(next_c))

    return float(value[0] if best is None else value[0, best[0]])


def plan_tank(
    tank: TankSetting,
    zone_on: Sequence[int] = (),
    cooling: bool = False,
    local_day: Sequence[int] = (),
) -> TankPlan:
    """The cheapest plan for the tank, on its own or around the zone's runs
    (zone_on per step, cooling or heating, by local day): the same machine
    serves one demand at a time, and the rules for sharing it are
    _build_model's - so the plan holds there with the zone's runs as given.

    States per step: the tank temperature, the mode - off since how many
    steps, resting after its block until the target it heated for comes,
    the heat pump or the booster on with how many steps of the minimum runtime
    to go - and whether the heat pump has run yet in the plan (a target after
    a run carries its overshoot). The heat pump heats a step
    in full unless it is a run's last, which it uses in part; it starts a run
    with its ramp - one taken over from the zone without - never above its
    limit, and may hand over to the booster
    there - in the step it reaches the limit, the booster taking the rest of
    it - which then heats full steps but its last, up to the boiler's maximum.
    """

    num_steps = tank.num_steps
    min_off = tank.min_off_steps
    min_runs = [
        len(tank.steps_within(tank.min_runtime_hours, k)) for k in range(num_steps)
    ]
    forced_max = max(min_runs + [tank.running_steps, 1])
    booster_w = tank.booster_heat_w or 0.0

    # Where the zone runs, the tank waits: not in the zone's steps. A heating
    # run of the zone and the tank hand the compressor over to each other
    # either way: the run that follows needs no start of its own, though the
    # tank's first step after the zone still brings the loop up to the
    # tank's temperature (see draw_w). Cooling shares no run with the tank at
    # all, so not in the step after or before one either, and a day's cooling
    # comes before its hot water: no tank before a later cooling run that day.
    zone = (list(zone_on) + [0] * num_steps)[:num_steps]
    # Nor while a tank run under way has its minimum runtime to go (see
    # _build_model's running_run): the zone's runs of a plan made before the
    # tank started have no place there (real data, 18 Oct 2026 16:22: a tank
    # run 4 minutes in, the previous plan's zone in its next hour - no plan).
    zone[: tank.running_steps] = [0] * min(tank.running_steps, num_steps)
    later_cooling = [
        cooling
        and bool(local_day)
        and any(
            zone[j] and local_day[j] == local_day[k] for j in range(k + 1, num_steps)
        )
        for k in range(num_steps)
    ]
    booster_free = [not zone[k] and not later_cooling[k] for k in range(num_steps)]
    heat_pump_free = [
        booster_free[k]
        and not (cooling and k > 0 and zone[k - 1])
        and not (cooling and k + 1 < num_steps and zone[k + 1])
        for k in range(num_steps)
    ]
    from_zone = [
        not cooling and (zone[k - 1] if k > 0 else tank.compressor_busy)
        for k in range(num_steps)
    ]
    # Hot water in one block per target: once a block has heated the tank, it
    # rests until the target it heated for comes - a step the tank left alone
    # misses its target in. Not to the end of that target: taps may draw a
    # tank below a long one, and heating again there is a new block's. A
    # target counts where it is above the tank's surroundings, even though the
    # tank holds it now: otherwise a run under way that took the tank
    # above today's target rested until tomorrow's, which it then had to
    # heat for today (real data, 31 Oct 2026 13:45: the run planned on to
    # 55.4 degC, 15.9 K short the next evening).
    targets = tank.targets
    may_begin = tank.may_begin(local_day, cooling)
    # A block heats for its own day's target: past that day's last, the next
    # is another day's hot water, a block of its own. A run under way past
    # its target - one the heat pump started, or run on past its target -
    # rested until the next evening's, the booster to 61 degC tonight and
    # tomorrow's target missed all the same (replay, 3 Dec 2026).
    rest_over = [True] * num_steps
    ahead = False

    for k in range(num_steps - 1, -1, -1):
        rest_over[k] = targets[k] or not ahead
        ahead = (ahead or targets[k]) and not (
            k > 0 and local_day and local_day[k - 1] != local_day[k]
        )
    handover_eur = [
        tank.weight_switching
        if not cooling and k + 1 < num_steps and zone[k + 1] and not zone[k]
        else 0.0
        for k in range(num_steps)
    ]

    # Each step's grid is the previous one's image under coasting, cut below
    # the floor and extended above to what the tank can reach - plus, per
    # target, the temperatures that coast onto it exactly.
    top = max(max(tank.ceiling_c), tank.max_tank_c) + 2 * GRID_K
    grids = [np.arange(tank.initial_c, top, GRID_K)]

    for k in range(num_steps - 1):
        decay, _, passive = tank.step(k)
        spacing = decay * (grids[-1][1] - grids[-1][0])
        grid = decay * grids[-1] + passive
        grid = grid[grid >= tank.floor_c[k + 1] - 1e-6]

        if grid[-1] < top:
            extra = math.ceil((top - grid[-1]) / spacing)
            grid = np.concatenate([grid, grid[-1] + spacing * np.arange(1, extra + 1)])

        grids.append(grid)

    exact: list[list[float]] = [[] for _ in range(num_steps)]

    for j in range(num_steps):
        for required in {tank.required_c[j], tank.required_c[j] + tank.overshoot_c[j]}:
            if required <= tank.floor_c[j]:
                continue

            for end in (j, j + 1):
                temperature = required

                for k in range(min(end, num_steps - 1), -1, -1):
                    if tank.floor_c[k] - 1e-6 <= temperature <= top:
                        exact[k].append(temperature)

                    if k > 0:
                        decay, _, passive = tank.step(k - 1)
                        temperature = (temperature - passive) / decay

    grids = [
        np.unique(np.concatenate([grid, np.array(points)])) if points else grid
        for grid, points in zip(grids, exact, strict=True)
    ]

    modes = (
        [("off", count) for count in range(min_off + 1)]
        + [("rest", count) for count in range(min_off + 1)]
        + [("heat_pump", forced) for forced in range(forced_max + 1)]
        + [("booster", forced) for forced in range(forced_max + 1)]
    )
    # Whether the heat pump has run yet only differs while the tank is off and
    # has been since the plan began: any run sets it. The booster only where
    # it may run at all.
    states = [(("off", count), 0) for count in range(min_off + 1)] + [
        (mode, 1)
        for mode in modes
        if mode[0] != "booster" or (booster_w and any(tank.booster_allowed))
    ]

    def menu(k, tank_c):
        """What each kind of action does at step k from each tank_c, whatever
        the state it is taken in: its heat, next tank and energy cost, worked
        out once and shared by every state that may take it. Per kind: one
        next tank per tank_c (a full step), or a run's last step landing on
        the next grid's own points, the choice of which is the state's."""

        last = k + 1 == num_steps
        decay, gain, passive = tank.step(k)
        heat_w = tank.heat_w[k]
        grid = None if last else grids[k + 1]
        at_limit = k + 1 < num_steps and tank.ceiling_c[k + 1] > tank.heat_pump_limit_c
        coast = decay * tank_c + passive
        # No further than the tank can be heated at all (the boiler's maximum,
        # or the heat pump's limit without a booster).
        ceiling = tank.ceiling_c[k + 1] + 1e-6 if not last else math.inf
        everywhere = np.ones_like(tank_c, dtype=bool)
        kinds = {}

        def step_to(ok, heat_pump, booster, start, next_c):
            """A full step: where it lands between the next grid's points."""

            kind = {
                "ok": ok & (next_c <= ceiling),
                "heat_pump": heat_pump,
                "booster": booster,
                "start": start,
                "next": next_c,
                "energy": step_cost(tank, k, tank_c, heat_pump, booster, start),
            }

            if not last:
                j = np.clip(
                    np.searchsorted(grid, next_c, side="right") - 1, 0, len(grid) - 2
                )
                kind["between"] = (
                    j,
                    np.clip((next_c - grid[j]) / (grid[j + 1] - grid[j]), 0.0, 1.0),
                    next_c > grid[-1] + 1e-9,
                )

            return kind

        def land(low, high, ok, heat_pump_of, booster_of, start, saved=0.0):
            """A run's last step, landing on the next grid's own points between
            low and high - less what ending there saves."""

            high = np.minimum(high, ceiling)

            if last:
                points = low[:, None] + (high - low)[:, None] * np.linspace(0, 1, 41)
                valid = np.ones_like(points, dtype=bool)
                index = None
            else:
                first = np.searchsorted(grid, low - 1e-9)
                span = int(np.max(np.searchsorted(grid, high + 1e-9) - first)) + 2
                index = np.clip(first[:, None] + np.arange(span), 0, len(grid) - 1)
                points = grid[index]
                valid = (points >= low[:, None] - 1e-9) & (
                    points <= high[:, None] + 1e-9
                )

            heat_pump, booster = heat_pump_of(points), booster_of(points)
            at = np.broadcast_to(tank_c[:, None], points.shape)
            ok = valid & ok[:, None]
            # Costed only where it may land - a third of the points, the rest
            # infeasible anyway: the tank's plans 1.5x faster (3 Dec 2026).
            energy = np.zeros(points.shape)
            energy[ok] = (
                step_cost(
                    tank,
                    k,
                    at[ok],
                    np.broadcast_to(heat_pump, points.shape)[ok],
                    np.broadcast_to(booster, points.shape)[ok],
                    start,
                )
                - saved
            )

            return {
                "ok": ok,
                "heat_pump": heat_pump,
                "booster": booster,
                "start": start,
                "next": points,
                "index": index,
                "energy": energy,
            }

        kinds["coast"] = step_to(everywhere, 0.0, 0.0, 0, coast)

        for start in (0, 1):
            # A block's first step: the compressor starting, with its ramp, or
            # taking over from the zone at speed (see _build_model).
            ramped = start and not from_zone[k]
            available = heat_w * (tank.ramp[k] if ramped else 1.0)
            full = coast + gain * available
            ok = everywhere if not at_limit else full <= tank.heat_pump_limit_c + 1e-9
            kinds["heat_pump", start] = step_to(ok, available, 0.0, ramped, full)
            high = np.minimum(full, tank.heat_pump_limit_c) if at_limit else full
            kinds["heat_pump_last", start] = land(
                coast,
                np.maximum(high, coast),
                everywhere,
                lambda points, coast=coast: (points - coast[:, None]) / gain,
                lambda points: np.zeros_like(points),
                ramped,
                handover_eur[k],
            )

            if tank.booster_allowed[k] and booster_w and booster_free[k] and not last:
                to_limit = (tank.heat_pump_limit_c - coast) / gain
                reaches = (to_limit >= 0.0) & (to_limit <= available)
                to_limit = np.clip(to_limit, 0.0, available)
                rest = np.maximum(
                    1.0 - to_limit / heat_w - (1.0 - tank.ramp[k]) * ramped, 0.0
                )
                full_booster = tank.heat_pump_limit_c + gain * booster_w * rest
                kinds["handover", start] = step_to(
                    reaches & (full_booster <= tank.max_tank_c + 1e-9),
                    to_limit,
                    booster_w * rest,
                    ramped,
                    full_booster,
                )
                low = np.full_like(tank_c, tank.heat_pump_limit_c)
                kinds["handover_last", start] = land(
                    low,
                    np.maximum(np.minimum(full_booster, tank.max_tank_c), low),
                    reaches,
                    lambda points, to_limit=to_limit: np.broadcast_to(
                        to_limit[:, None], points.shape
                    ),
                    lambda points: (points - tank.heat_pump_limit_c) / gain,
                    ramped,
                )

        if tank.booster_allowed[k] and booster_w and booster_free[k]:
            # Only above the heat pump's limit, up to the boiler's maximum.
            above = tank_c >= tank.heat_pump_max_c - 1e-9
            full = coast + gain * booster_w
            kinds["booster"] = step_to(
                above & (full <= tank.max_tank_c + 1e-9), 0.0, booster_w, 0, full
            )
            kinds["booster_last"] = land(
                coast,
                np.maximum(np.minimum(full, tank.max_tank_c), coast),
                above,
                lambda points: np.zeros_like(points),
                lambda points, coast=coast: (points - coast[:, None]) / gain,
                0,
            )

        return kinds

    def options(k, mode, ran, tank_c, values, kinds):
        """Per action this state may take: its cost (EUR, with what follows)
        at each tank_c, and (kind, next state)."""

        last = k + 1 == num_steps
        kind, count = mode
        taken = []

        def take(name, state):
            if name not in kinds:
                return

            action = kinds[name]
            full_step = np.ndim(action["next"]) == 1
            short = shortfall_cost(
                tank, k, tank_c if full_step else tank_c[:, None], action["next"], ran
            )

            if full_step:
                if last:
                    following = 0.0
                else:
                    j, w, beyond = action["between"]
                    value = values[state]
                    low, high = value[j], value[j + 1]
                    # Nor where the warmer point has no way on: just under the
                    # limit a run's minimum runtime no longer fits, and paid
                    # to draw a plan heats up to there. On the cooler point
                    # itself, but for rounding, that says nothing.
                    following = np.where(
                        beyond | ((high >= INFEASIBLE / 2) & (w > 1e-6)),
                        INFEASIBLE,
                        np.where(
                            low >= INFEASIBLE / 2,
                            high,
                            np.where(
                                high >= INFEASIBLE / 2, low, low + w * (high - low)
                            ),
                        ),
                    )

                cost = np.where(
                    action["ok"], action["energy"] + short + following, INFEASIBLE
                )
                taken.append((cost, (name, state, None)))
            else:
                following = (
                    0.0 if action["index"] is None else values[state][action["index"]]
                )
                cost = np.where(
                    action["ok"], action["energy"] + short + following, INFEASIBLE
                )
                best = np.argmin(cost, axis=1)
                rows = np.arange(len(tank_c))
                taken.append((cost[rows, best], (name, state, best)))

        # A block ends resting, unless its target has come or its day has none
        # left (see rest_over).
        ended = "off" if rest_over[k] else "rest"

        def heat_pump(start, forced):
            take(("heat_pump", start), (("heat_pump", max(forced - 1, 0)), 1))
            take(("handover", start), (("booster", max(forced - 1, 0)), 1))

            if forced <= 0:
                take(("heat_pump_last", start), ((ended, 0), 1))
                take(("handover_last", start), ((ended, 0), 1))

        # The pause after a block counts only steps the compressor is off: a
        # heating zone run keeps it running, so a block that hands it to the
        # zone cannot take it back within that run (hot water, zone, hot water).
        paused = count if zone[k] and not cooling else min(count + 1, min_off)

        if kind == "rest":
            take("coast", ((ended, paused), ran))
        elif kind == "off":
            take("coast", (("off", paused), ran))

            # A heating run under way hands the compressor to the tank now,
            # no pause between (see from_zone): its stop counts only once the
            # tank has not taken it (real plan, 28 Nov 2026 10:50: the zone
            # off 30 minutes, then hot water as a start of its own).
            if (
                (count >= min_off or (k == 0 and from_zone[0]))
                and k >= tank.idle_steps
                and may_begin[k]
                and not (k == 0 and tank.compressor_busy and cooling)
                and heat_pump_free[k]
            ):
                heat_pump(1, min_runs[k] - 1)
        elif kind == "heat_pump" and heat_pump_free[k]:
            heat_pump(0, count)
        elif kind == "booster":
            take("booster", (("booster", max(count - 1, 0)), ran))

            if count <= 0:
                take("booster_last", ((ended, 0), ran))

        return taken

    # Step k's values depend on the zone from step k - 1 on only, so those of
    # the tank's last plan hold from one step past where its zone last
    # differs: the search plans the tank around zones that differ from the
    # one before only up to a miss ahead (see MPCOptimizer._search's
    # just_in_time) - a frost day's search 49 -> 42 s (3 Dec 2026).
    values: list[dict] = [{} for _ in range(num_steps + 1)]
    first = num_steps
    kept = tank._cache.get("values")

    if kept is not None and kept[:2] == (cooling, tuple(local_day)):
        while first > 0 and zone[first - 1] == kept[2][first - 1]:
            first -= 1

        values[first + 1 :] = kept[3][first + 1 :]

    tank._cache["values"] = (cooling, tuple(local_day), tuple(zone), values)

    for k in range(min(first, num_steps - 1), -1, -1):
        kinds = menu(k, grids[k])

        for mode, ran in states:
            taken = options(k, mode, ran, grids[k], values[k + 1], kinds)
            values[k][mode, ran] = (
                np.min(np.vstack([cost for cost, _ in taken]), axis=0)
                if taken
                else np.full(len(grids[k]), INFEASIBLE)
            )

    # Forward from the tank as it is, exactly: in each step the action that
    # is cheapest together with the next step's values.
    # A run under way is a block under way: past its minimum runtime it may
    # end now, but as any block ends - resting until its target - not as a
    # tank free to start another block for the same target. As a free tank,
    # a run past its minimum runtime was planned off for the zone and on again
    # half an hour later (real data, 25 Oct 2026 12:35: a run 31 minutes in,
    # at 31 of 45 degC).
    if tank.running:
        now = [("heat_pump", max(tank.running_steps - 1, 0))]
        now += [("booster", 0)] if booster_w else []
        now += (
            [("off" if rest_over[0] else "rest", 0)] if tank.running_steps == 0 else []
        )
    elif tank.compressor_busy and not cooling and not zone[0]:
        # A heating run under way that stops now: the compressor's pause
        # counts from now (see _build_model's minimum_off_time).
        now = [("off", 0)]
    else:
        now = [("off", min_off)]

    tank_c = np.array([tank.initial_c])
    ran = int(tank.running)
    heat_pump_w, booster_heat, temperatures, starts, costs = [], [], [], [], []

    for k in range(num_steps):
        kinds = menu(k, tank_c)
        _, (name, (mode, ran_next), best) = min(
            (
                (float(cost[0]), choice)
                for state_mode in now
                for cost, choice in options(
                    k, state_mode, ran, tank_c, values[k + 1], kinds
                )
            ),
            key=lambda option: option[0],
        )
        action = kinds[name]
        heat, booster, next_c = (
            _picked(quantity, action["next"], best)
            for quantity in (action["heat_pump"], action["booster"], action["next"])
        )
        next_c = np.array([next_c])
        start = action["start"]
        costs.append(
            float(np.ravel(step_cost(tank, k, tank_c, heat, booster, start))[0])
            + float(np.ravel(shortfall_cost(tank, k, tank_c, next_c, ran))[0])
        )
        heat_pump_w.append(heat)
        booster_heat.append(booster)
        temperatures.append(float(tank_c[0]))
        starts.append(int(start))
        now, ran, tank_c = [mode], ran_next, next_c

    return TankPlan(
        heat_pump_w=tuple(heat_pump_w),
        booster_w=tuple(booster_heat),
        temperatures=tuple(temperatures),
        starts=tuple(starts),
        cost_eur=tuple(costs),
    )


def surplus_scenarios(data: MPCInput) -> list[tuple[float, np.ndarray]]:
    """The solar surplus the heat pump may use per step (W), as weighted
    scenarios: one, or three with SOLAR_SCENARIO_WEIGHTS where there is a band.
    """

    # Only solar beyond the rest of the house's own draw (the baseload) is
    # available to the heat pump, so the scenarios are of that surplus, solar
    # less baseload: its low end where little sun meets much load. The two
    # forecast errors are taken as independent, so per side the spreads add
    # in quadrature - exact for normal errors, and kept per side because
    # both are skewed.
    solar_p50 = np.asarray(data.solar_forecast_w, dtype=float)
    baseload_p50 = np.asarray(
        data.baseload_forecast_w or (0.0,) * len(data.solar_forecast_w), dtype=float
    )
    surplus_p50 = solar_p50 - baseload_p50

    if data.solar_p10_w or data.baseload_p10_w:
        solar_p10, solar_p90 = (
            np.asarray(band, dtype=float) if band else solar_p50
            for band in (data.solar_p10_w, data.solar_p90_w)
        )
        baseload_p10, baseload_p90 = (
            np.asarray(band, dtype=float) if band else baseload_p50
            for band in (data.baseload_p10_w, data.baseload_p90_w)
        )
        scenarios = zip(
            SOLAR_SCENARIO_WEIGHTS,
            (
                surplus_p50
                - np.hypot(solar_p50 - solar_p10, baseload_p90 - baseload_p50),
                surplus_p50,
                surplus_p50
                + np.hypot(solar_p90 - solar_p50, baseload_p50 - baseload_p10),
            ),
            strict=True,
        )
    else:
        scenarios = [(1.0, surplus_p50)]

    return [(weight, np.clip(surplus, 0.0, None)) for weight, surplus in scenarios]


class MPCOptimizer:
    def __init__(
        self,
        thermal_model: BoilerThermalModel,
        config: MPCConfig,
        cop_model: HeatPumpCOPModel | None = None,
        building_model: BuildingThermalModel | None = None,
        floor_circuit_model: FloorCircuitModel | None = None,
        space_cop_model: HeatPumpCOPModel | None = None,
    ) -> None:
        self.thermal_model = thermal_model
        self.config = config
        # None until a building model has been calibrated AND trusted. Without
        # it no space heating is planned at all and this is the domestic-hot-
        # water optimizer it has always been: the zone's dynamics are the one
        # thing that cannot be guessed at, and planning floor runs against a
        # model that cannot predict their effect would be worse than not
        # planning them.
        self.building_model = building_model
        # None until runs in the zone's mode have shown how the heat pump runs
        # the floor (see features.floor). Until then a plan may put any
        # heat up to the compressor's into the zone, in runs of any length.
        self.floor_circuit_model = floor_circuit_model
        # The COP fitted on the heat pump's own runs in the zone's mode
        # (cop_heating or cop_cooling), None until there are any; heating falls
        # back to cop_model - the same Carnot model, fitted on hot water runs -
        # until then, cooling to the flat assumption, since a heating COP says
        # nothing about the cycle run backwards.
        self.space_cop_model = space_cop_model
        # None until a cop_dhw model has actually been calibrated (see
        # HeatPumpCOPIdentifier) - _power_line_coefficients() falls back to
        # the flat boiler_electrical_power_w assumption until then.
        self.cop_model = cop_model

    def solve(self, data: MPCInput, program: bool = True) -> MPCResult:
        """The optimal plan, or the best one found within
        MPCConfig.solve_time_limit_s. Without `program` the previous plan is
        only carried on, by the search alone: every choice open again takes
        the program minutes, and nothing but a new forecast moves them (see
        Optimization.program_due). The program follows after all where the
        previous plan cannot be carried on (see _carried_on)."""

        self._validate_input(data)

        # The tank on its own is one state over time: planned exactly, and in a
        # fraction of the time, by dynamic programming (see plan_tank). The
        # zone shares its compressor, so with it the plan stays one program.
        tank = self._tank_setting(data)

        if not self._zone_planned(data):
            return self._tank_result(data, tank)

        # One time limit for the whole solve, the search below included: the
        # jobs queue one after another, every five minutes.
        search_s = SEARCH_RESERVE_SHARE * self.config.solve_time_limit_s

        if not program:
            carried = self._carried_on(data, tank, time.monotonic() + search_s)

            if carried is not None:
                return carried

        deadline = time.monotonic() + self.config.solve_time_limit_s
        # A program that found no plan in its time leaves the plan to the
        # search, which prices its starting plans whatever the time: a solve
        # stopped with none left the house on its previous plan (3 Dec 2026,
        # a run under way, 1 of 20 cases).
        try:
            result, chosen, relaxed = self._solve_with_zone(
                data, tank, deadline - search_s
            )
        except RuntimeError as error:
            logger.warning("%s: the search's plans instead", error)
            result, chosen, relaxed = None, (), None

        # Then the plan as runs (see _search), from the program's plan and the
        # previous one, in the time the program left: it finds plans the
        # program's tank plans do not hold - hot water before the floor, 1.3
        # ct cheaper; one 7.8 ct cheaper than the program's optimum (real
        # data, 17 and 18 Nov 2026) - and the previous plan, held to, is
        # never dearer than what a program stopped at its limit found, nor
        # one following another's start the previous plan gave it. Before
        # the program, the search took the time it needed: four plans 16-32
        # ct dearer over nine days (18 Nov 2026). It also replaces a second
        # program round around the zone as settled: 24 replays (1-8 Dec
        # 2026, with and without a previous plan) the same plans without it.
        if result is None:
            planned = self._previous(data, tank)
        else:
            planned = (
                tuple(int(on) for on in result.space_schedule),
                tuple(on for on, _ in chosen),
                tuple(on for _, on in chosen),
            )

        # The floor's lift holds exactly only in a program held to its on/off
        # steps (see _add_space_heating): the program's plan is solved held,
        # priced and kept as that - before the search, in its time.
        if result is not None:
            result = self._held_result(data, tank, planned) or result

        result = self._searched(data, tank, deadline, planned, result, relaxed)

        if result is None:
            raise RuntimeError("Neither the program nor the search found a plan")

        return result

    @staticmethod
    def _previous(data: MPCInput, tank: TankSetting) -> tuple:
        """The previous plan's on/off steps, as _search takes a plan."""

        n = tank.num_steps

        return (
            tuple((list(data.previous_space_on) + [0] * n)[:n]),
            tuple((list(data.previous_tank_on) + [0] * n)[:n]),
            (0,) * n,
        )

    def _carried_on(
        self, data: MPCInput, tank: TankSetting, deadline: float
    ) -> MPCResult | None:
        """The previous plan, moved by the search where that is cheaper; None
        where it no longer holds - the heat pump does something else than it
        had - or what comes of it misses the zone's band or the tank's target:
        its moves are too small to put that right (replay of 14 Dec 2026 8 K
        colder: hot water begun by itself, its block broken off after half an
        hour, the target missed)."""

        planned = self._previous(data, tank)
        result = self._held_result(data, tank, planned)

        if result is None:
            return None

        result = self._searched(data, tank, deadline, planned, result)
        missed_k = max(result.zone_below_band_k, result.tank_below_band_k)

        return result if missed_k <= ZONE_BOUND_MARGIN_K else None

    def _searched(
        self,
        data: MPCInput,
        tank: TankSetting,
        deadline: float,
        planned: tuple,
        result: MPCResult | None,
        relaxed: Sequence[float] | None = None,
    ) -> MPCResult | None:
        """`planned`, solved as `result`, or the plan the search finds from it
        where that is cheaper; the search's alone without a result, None if it
        finds none either."""

        # The search prices every plan through the loops `planned` leaves open,
        # not its own (see _search): a plan far from it met the band there and
        # missed it held to its own. From the plan found once more then, through
        # the loops that one leaves open (replay, 1 Jan 2027).
        for _ in range(2):
            searched, _, held = self._search(data, tank, deadline, planned, relaxed)

            if searched is None:
                break

            # Compared held to their own runs, each closing the rest's loops
            # where its own heat brings the rooms to their setpoints (see
            # _add_space_heating). The previous plan held to on these costs too:
            # on the search's prices alone, one that left the room 0.05 K under
            # its band, 65.5 EUR, was held for 1.08 over the program's at 1.21
            # (replay, 1 Jan 2027).
            found = (
                self._held_result(data, tank, searched)
                if result is None or searched != planned
                else None
            )
            allowance_eur = PLAN_HOLD_EUR if held else -MIP_ABSOLUTE_GAP_EUR

            if found is not None and (
                result is None
                or found.objective_value < result.objective_value + allowance_eur
            ):
                result = found

            if (
                found is None
                or max(found.zone_below_band_k, found.tank_below_band_k)
                <= ZONE_BOUND_MARGIN_K
            ):
                break

            planned = searched

        return result

    def _solve_with_zone(
        self, data: MPCInput, tank: TankSetting, deadline: float
    ) -> tuple[MPCResult, tuple[tuple[int, int], ...], list[float]]:
        """The plan with the zone, the tank's pattern in it (see _runs) and
        how far the program's relaxation runs the zone (see _relaxed_zone),
        searched for until `deadline` (time.monotonic())."""

        model = self._build_model(data, tank)
        started = time.monotonic()
        solver = self._solver()
        # Pyomo's translation of the model into HiGHS took as long as the warm
        # start's own solve and more: once, then.
        solver.set_instance(model)

        # With the zone, the program decides the zone and which of a few of the
        # tank's own plans goes with it (see plan_tank): the tank's alone, and
        # around the zone's runs as the previous plan and the program's
        # relaxation have them - so the zone's need for the compressor is seen
        # by both. The program then searches the zone only: where it decided
        # both, a day with the zone took 15 s to over a minute (real data: the
        # plan within 1% of the optimum, in 1.5-8 s from the previous plan).
        # HiGHS lets go of the interpreter while it solves, so the relaxation
        # solves beside the plans that do not need it: on real data, as long as
        # either of them alone.
        # Every tank plan leaves the steps a floor run under way still holds
        # to the zone (see _zone_held): one that took them could not be chosen.
        held = self._zone_held(data, tank)

        def with_held(runs) -> tuple[int, ...]:
            return tuple(
                max(on, hold)
                for on, hold in zip(
                    (list(runs) + [0] * len(held))[: len(held)], held, strict=True
                )
            )

        def around(runs) -> TankPlan:
            return plan_tank(
                tank, with_held(runs), data.zone_cooling, data.zone_local_day
            )

        with ThreadPoolExecutor(max_workers=1) as pool:
            relaxing = pool.submit(self._relaxed_zone, model, solver)
            previous = tuple(data.previous_space_on)
            plans = [around(())] + ([around(previous)] if any(previous) else [])
            on = relaxing.result()

        relaxed, partly = (tuple(int(x >= share) for x in on) for share in (0.75, 0.25))

        for runs in dict.fromkeys((relaxed, partly)):
            if any(runs) and runs != previous:
                plans.append(around(runs))

        # And around the zone handing the compressor over a little before or
        # after the previous plan's next tank block, not one under way:
        # plan_tank puts a block where the zone's pattern ends, the hand-over
        # saving its start, and the patterns above end a zone run only at the
        # floor's minimum runtime or at its very end, so a block in the middle
        # of a run never moved (real data, 15 Nov 2026: hot water at 10:30 at
        # 4 degC, kept by every replan; at 13:00, 7 degC, 1.3 ct cheaper).
        # One step per replan, one way this quarter hour and the other the
        # next - the quarter's parity read off where tomorrow begins: every
        # hand-over point at once made the solve two to four times as long,
        # the program weighing each against the rest, and both ways each
        # replan still up to half again, most where the hand-over hardly
        # matters (real data, 15 Nov 2026). The zone on up to the hand-over
        # from where the relaxation last runs it that day - it runs the zone
        # in scattered quarters, the one before the hand-over often not among
        # them - and free after it that day; cooling shares no run with the
        # tank (see plan_tank).
        # A block the previous plan starts now is not under way until the heat
        # pump has begun it: held off by hand, every replan planned it for the
        # quarter under way and none moved it, for an hour (17 Nov 2026).
        tank_on = data.previous_tank_on[: tank.num_steps]
        day = data.zone_local_day
        start = next(
            (
                k
                for k in range(len(tank_on))
                if tank_on[k] and not (tank_on[k - 1] if k else data.boiler_on_current)
            ),
            None,
        )
        tomorrow = next((k for k in range(1, len(day)) if day[k] != day[k - 1]), 0)
        # Before now there is no hand-over: such a block is tried later.
        shift = HANDOVER_SHIFTS_STEPS[tomorrow % len(HANDOVER_SHIFTS_STEPS)]
        end = (
            (start + shift if start + shift > 0 else start - shift)
            if start is not None
            and not data.zone_cooling
            and tank.step_start_h[start] < HANDOVER_LEAD_HOURS
            else 0
        )
        last = next(
            (k for k in range(min(end, len(partly)) - 1, -1, -1) if partly[k]), None
        )

        if (
            end < len(partly)
            and last is not None
            and not (day and day[last] != day[end])
        ):
            stop = next(
                (j for j in range(end, len(partly)) if day and day[j] != day[end]),
                len(partly),
            )
            plans.append(
                around(
                    partly[:last]
                    + (1,) * (end - last)
                    + (0,) * (stop - end)
                    + partly[stop:]
                )
            )

        self._choose_tank(model, plans)
        solver.update()
        # The tank is one of those: the previous plan starts the zone's only -
        # or without one, the relaxation's, so the search starts from a plan
        # rather than spending most of its time finding one (real data: 70%
        # of its LP iterations in its own heuristics). With the steps a floor
        # run under way holds: one the previous plan did not have, started by
        # hand, held none, and every replan in its minimum runtime solved cold.
        # HiGHS's own heuristics stay on behind it: off, a solve stopped at
        # its time limit kept the previous plan where the house had left it -
        # a run started by hand on a cold morning, hot water at 09:15 rather
        # than 11:00, 24.6 ct dearer; 47 hourly replans at a Pi's time, 20-23
        # Nov 2026: 43 the same, the dearest 1 ct, 4 s longer on average.
        solver.config.warmstart = self._warm_start(
            model,
            replace(
                data,
                previous_tank_on=(),
                previous_space_on=with_held(previous or relaxed),
            ),
            solver,
        )

        # A start found is part of the solve and shares its time; one that
        # failed takes none of it - the cold solve then needs all of it.
        # At least what the start may take: a solve left less found no plan.
        solver.config.time_limit = max(
            deadline - (time.monotonic() if solver.config.warmstart else started),
            self.config.warm_start_time_limit_s,
        )
        results = solver.solve(model)
        stopped_early = (
            results.termination_condition == TerminationCondition.maxTimeLimit
            and results.best_feasible_objective is not None
        )

        if (
            results.termination_condition != TerminationCondition.optimal
            and not stopped_early
        ):
            raise RuntimeError(
                "MPC optimization failed. Termination condition: "
                f"{results.termination_condition}"
            )

        results.solution_loader.load_vars()

        if stopped_early:
            logger.info(
                "MPC stopped at its %.0f s time limit: best plan %.3f EUR, at most "
                "%.3f EUR from optimal",
                self.config.solve_time_limit_s,
                results.best_feasible_objective,
                # From HiGHS's relative gap: its bound comes back scaled (see
                # OBJECTIVE_SCALE_EXPONENT) up to highspy 1.15 and unscaled
                # from 1.16 (the add-on installs the newest), which divided
                # once more read as "2.031 EUR from optimal" on a 2.033 plan.
                results.best_feasible_objective
                * solver._solver_model.getInfo().mip_gap,
            )

        chosen = tuple(
            (
                round(pyo.value(model.boiler_on[k])),
                round(pyo.value(model.booster_on[k])),
            )
            for k in model.K
        )

        return (
            self._extract_result(model, data, results.termination_condition),
            chosen,
            on,
        )

    def _search(
        self,
        data: MPCInput,
        tank: TankSetting,
        deadline: float,
        planned: tuple,
        relaxed: Sequence[float] | None = None,
    ) -> tuple[tuple | None, float, bool]:
        """The plan as runs: the zone's runs and the tank's blocks searched
        for directly, each plan priced exactly - its on/off steps held, the
        program's other variables, starts and hand-overs among them, then
        follow, and the program left to price the rest, the same physics and
        costs to the cent (real data: an optimal plan priced alike to 1e-9 EUR,
        in 0.15 s, a run moved a quarter in 0.01-0.3 s). Each move kept that
        makes the plan cheaper:

        - each pause between two of the compressor's runs filled with the
          floor, any day - also before the time is up (see closed);
        - each zone run's start and end moved a quarter or two, a run
          dropped; each tank block a quarter earlier, later, longer or
          shorter;
        - today's hot water and the floor's run up to it moved together,
          first of all (see paired);
        - each of today's tank blocks tried every half hour of the day,
          nearest first, the zone off there and through its old place or
          not, up to it or on from it or not - the tank first, last or in
          the middle of a floor run.

        A block is one block wherever it goes, and a plan that breaks one of
        the program's rules - a minimum runtime or pause, a run under way -
        has no price. Starting plans: `planned` - the program's own - the
        previous plan and a few the tank's dynamic program makes, all priced
        whatever the time; searched from the cheapest and from the previous
        plan, the time shared. The plan found as (zone, heat pump, booster)
        on/off per step, its cost - no dearer than `planned` - and whether it
        is the previous plan held, within PLAN_HOLD_EUR of the best."""

        # Through the loops `planned`'s own runs leave open, as the plan found is
        # kept (see _held_result): left alone, the rest's loops stayed open all
        # run and took the heat that really warms the living room past its
        # band, so the longer run looked the cheaper (real data, 18 Dec 2026:
        # on to 18:45 at 1.428 against 1.438 EUR to 18:15, held to their own
        # runs 1.475 against 1.423).
        model = self._build_model(data, tank, held=True, zone_on=planned[0])
        solver = self._solver()
        solver.set_instance(model)
        num_steps = tank.num_steps
        columns = solver._pyomo_var_to_solver_var_map
        sources = (model.space_on, model.boiler_on, model.booster_on)
        free = [
            (source, k, columns[id(variable[k])])
            for source, variable in enumerate(sources)
            for k in range(num_steps)
            if not variable[k].fixed and id(variable[k]) in columns
        ]
        index = np.array([column for _, _, column in free], dtype=np.int32)
        highs = highspy.Highs()
        highs.setOptionValue("output_flag", False)
        relaxation = solver._solver_model.getLp()
        relaxation.integrality_ = []
        # Held, the plan's on/off fixes every other choice but the floor's
        # (see _add_space_heating): those stay choices, so each price is the
        # plan's exact cost. Relaxed, a run's heat sat between the least and
        # the floor's lift, 2 ct (1.6%) under the plan's cost; the relaxation
        # first and the choices only where it left one between its two cases
        # took a frost day's search 49 s against 40 (3 Dec 2026).
        choices = np.array(
            sorted(
                columns[id(variable[k])]
                for name in ("space_lifted", "space_capped")
                for variable in [getattr(model, name, {})]
                for k in variable
                if id(variable[k]) in columns
            ),
            dtype=np.int32,
        )
        highs.passModel(relaxation)
        kinds = [highspy.HighsVarType.kInteger] * len(choices)
        highs.changeColsIntegrality(len(choices), choices, kinds)

        for option, value in solver.highs_options.items():
            highs.setOptionValue(option, value)

        prices: dict[tuple, float] = {}
        # Per plan priced, how far each step misses the zone's band (K): the
        # slack below it heating, the excess above it cooling (see
        # _add_space_heating).
        promise = model.zone_excess if data.zone_cooling else model.zone_slack
        promised = [columns.get(id(promise[k])) for k in range(num_steps)]
        misses: dict[tuple, list[float]] = {}

        def held_to(plan) -> float:
            """The program with the plan's on/off steps held, solved: its
            exact cost, inf where it breaks a rule."""

            values = np.array([float(plan[source][k]) for source, k, _ in free])
            highs.changeColsBounds(len(index), index, values, values)
            # Each from scratch, presolved: with every on/off held much of the
            # program presolves away, faster than the simplex from the plan
            # before (real data, 120 plans: 161 against 201 ms each, the same
            # costs to 6e-9 EUR).
            highs.clearSolver()
            highs.setOptionValue("solver", "simplex")
            highs.run()

            if highs.getModelStatus() != highspy.HighsModelStatus.kOptimal:
                return math.inf

            solution = np.asarray(highs.getSolution().col_value)
            cost = highs.getInfo().objective_function_value
            misses[plan] = [
                solution[column] if column is not None else 0.0 for column in promised
            ]

            return cost

        def price(plan) -> float:
            if plan not in prices:
                # The compressor serves one demand at a time.
                prices[plan] = (
                    math.inf
                    if any(z and (h or b) for z, h, b in zip(*plan, strict=True))
                    else held_to(plan)
                )

            return prices[plan]

        held = self._zone_held(data, tank)
        day = data.zone_local_day or (0,) * num_steps

        patterns: dict[tuple, tuple] = {}

        def around(zone) -> tuple:
            zone = tuple(
                max(on, hold)
                for on, hold in zip(
                    (list(zone) + [0] * num_steps)[:num_steps], held, strict=True
                )
            )

            # A sixth of a frost day's zones come back (3 Dec 2026).
            if zone not in patterns:
                patterns[zone] = _runs(
                    plan_tank(tank, zone, data.zone_cooling, data.zone_local_day)
                )

            pattern = patterns[zone]
            return (
                zone,
                tuple(on for on, _ in pattern),
                tuple(on for _, on in pattern),
            )

        def runs(on) -> list[tuple[int, int]]:
            found, k = [], 0

            while k < len(on):
                if on[k]:
                    end = k

                    while end < len(on) and on[end]:
                        end += 1

                    found.append((k, end))
                    k = end
                else:
                    k += 1

            return found

        def padded(on) -> tuple[int, ...]:
            return tuple((list(on) + [0] * num_steps)[:num_steps])

        min_off = self.config.heat_pump_min_off_steps

        def repaired(plan) -> tuple:
            """The plan with the steps a floor run under way holds (see
            _zone_held) on, and a pause shorter than the compressor's least
            filled with the zone: a plan made before the run, or a move, may
            leave either - and no move of one quarter then reaches a plan that
            holds."""

            zone, heat_pump, booster = plan
            zone = [max(on, hold) for on, hold in zip(zone, held, strict=True)]
            busy = [
                z or h or b for z, h, b in zip(zone, heat_pump, booster, strict=True)
            ]
            found = runs(busy)

            for (_, end), (start, _) in zip(found, found[1:], strict=False):
                if start - end < min_off:
                    zone[end:start] = [1] * (start - end)

            return (tuple(zone), heat_pump, booster)

        def fills(plan):
            """The plan with a pause between two of the compressor's runs -
            floor or tank, any day - filled with the floor, each in turn: a
            stop and start the floor's heat may buy back. The run under way is
            one of them, ended now where the plan has it off: a floor run
            stopped at midnight and on again at 00:30, the start 25 ct dearer
            than running on (replay, 1 Jan 2027)."""

            zone, heat_pump, booster = plan
            found = runs(
                [z or h or b for z, h, b in zip(zone, heat_pump, booster, strict=True)]
            )

            if data.space_on_current or data.boiler_on_current:
                found.insert(0, (0, 0))

            for (_, end), (start, _) in zip(found, found[1:], strict=False):
                yield (
                    zone[:end] + (1,) * (start - end) + zone[start:],
                    heat_pump,
                    booster,
                )

        def closed(plan) -> tuple:
            """The plan with each pause that is cheaper filled (see fills),
            whatever the time: a plan a solve stopped at its limit leaves - a
            floor run off for half an hour after the tank and on again, a
            start 26 ct dearer - was held as the previous plan by every solve
            after with no time left for the moves below, which reach it late
            on a slow host and never past today (replay, 27 Nov 2026)."""

            improved = True

            while improved:
                improved = False

                for candidate in fills(plan):
                    if price(candidate) < price(plan) - 1e-9:
                        plan, improved = candidate, True
                        break

            return plan

        def just_in_time(zone: Sequence[int] = ()) -> tuple:
            """The plan a thermostat that sees ahead makes: the zone off but
            where the band is missed, each miss in turn met by a run that ends
            there, as short as meets the band up to it - the tank planned
            around. No previous plan or program in it, so a plan a solve
            stopped at its limit carried on - one long run where a run each
            day does, or a run broken off and missing the band - is never
            what the plan falls back to: such a plan is a local optimum, as
            the moves below shorten one day's run only with the next day's
            band missed (real data, 2 Dec 2026: the host's plan heated on to
            22:15 and missed 17:00's band, 68.7 EUR, against 1.30 solved
            through; this plan 1.80 before the moves). A miss more heat cannot
            meet is left, and the next looked for past it. Around the runs of
            `zone`, kept, where given."""

            def ending(zone: list[int], v: int, steps: int) -> list[int]:
                return zone[: v - steps] + [1] * steps + zone[v:]

            def met(zone: list[int], v: int) -> tuple[tuple, bool]:
                plan = repaired(around(zone))
                missed = misses.get(plan) if price(plan) < math.inf else None

                return plan, missed is not None and max(
                    missed[: v + 1]
                ) <= ZONE_BOUND_MARGIN_K

            zone = list(padded(zone))
            plan, _ = met(zone, 0)
            after = -1

            while plan in misses:
                v = next(
                    (
                        k
                        for k, miss in enumerate(misses[plan])
                        if k > after and miss > ZONE_BOUND_MARGIN_K and not plan[0][k]
                    ),
                    None,
                )

                if v is None:
                    break

                # The shortest run that meets the band up to v, by bisection:
                # the more heat before v, the less it misses.
                shortest, longest = 1, v
                plan, enough = met(ending(zone, v, longest), v)

                if enough:
                    while shortest < longest:
                        middle = (shortest + longest) // 2

                        if met(ending(zone, v, middle), v)[1]:
                            longest = middle
                        else:
                            shortest = middle + 1

                    plan, _ = met(ending(zone, v, longest), v)
                else:
                    after = v

                zone = list(plan[0])

            return plan

        def paired(plan, until: float) -> tuple:
            """The plan with today's hot water and the floor's run up to it
            moved together: when the floor best starts follows from when the
            hot water comes, and one moved without the other is dearer at
            every step between (real data, 1 Jan 2027: floor 07:00 and hot
            water 11:45, 2.7 ct dearer than 09:15 and 14:15). Coarse over the
            whole day first, then finer around the two cheapest: that day had
            a valley at either plan, half a cent apart. Tomorrow's first run
            starts sooner or later with them: a shorter run today pays only
            where tomorrow's makes up for it, 1 ct of the 2.7."""

            zone, heat_pump, booster = plan
            today = next((k for k in range(num_steps) if day[k] != day[0]), num_steps)
            blocks = runs([h or b for h, b in zip(heat_pump, booster, strict=True)])
            blocks = [run for run in blocks if run[0] < today]

            if (
                len(blocks) != 1
                or blocks[0][1] > today
                or (blocks[0][0] == 0 and data.boiler_on_current)
                or data.zone_cooling
                or not any(zone[:today])
            ):
                return plan

            start, end = blocks[0]
            last = today - (end - start)
            # Tomorrow's first run; none there, none to start sooner.
            later = runs((0,) * today + zone[today:])
            first, stop = later[0] if later else (num_steps, num_steps)
            most_sooner = first - today if first < stop else 0

            def at(block: int, before: int, after: int, sooner: int) -> tuple:
                """Hot water from step `block`, the floor on for `before`
                steps up to it and `after` steps behind it, and tomorrow's
                first run `sooner` steps earlier."""

                tomorrow = (0,) * (first - sooner) + (1,) * (stop - first + sooner)
                bare = (tomorrow + zone[stop:], heat_pump, booster)
                floor, *tank_on = placed(bare, start, end, block)
                done = block + end - start
                return repaired(
                    (
                        floor[: block - before]
                        + (1,) * before
                        + floor[block:done]
                        + (1,) * after
                        + floor[done + after :],
                        *tank_on,
                    )
                )

            def downhill(shape, moves):
                """`shape` moved as long as one of `moves` makes it cheaper."""

                improved = True

                while improved and time.monotonic() < until:
                    improved = False

                    for move in moves:
                        block, before, after, sooner = map(
                            sum, zip(shape, move, strict=True)
                        )
                        block = min(max(block, 0), last)
                        moved = (
                            block,
                            min(max(before, 0), block),
                            min(max(after, 0), last - block),
                            min(max(sooner, first - stop), most_sooner),
                        )

                        if price(at(*moved)) < price(at(*shape)) - 1e-9:
                            shape, improved = moved, True
                            break

                return shape

            before = sum(zone[:today])
            shapes = []

            for block in range(
                start % PAIR_SPACING_STEPS, last + 1, PAIR_SPACING_STEPS
            ):
                if time.monotonic() < until:
                    step = PAIR_LENGTH_STEPS
                    shape = (block, min(before, block), min(1, last - block), 0)
                    shapes.append(downhill(shape, ((0, -step, 0, 0), (0, step, 0, 0))))

            found = [plan]

            for shape in sorted(shapes, key=lambda shape: price(at(*shape)))[:2]:
                for step in PAIR_FINE_STEPS:
                    shape = downhill(
                        shape,
                        (
                            (step, 0, 0, 0),
                            (-step, 0, 0, 0),
                            (step, step, 0, 0),
                            (-step, -step, 0, 0),
                            (0, step, 0, 0),
                            (0, -step, 0, 0),
                            (0, 0, 0, step),
                            (0, 0, 0, -step),
                            (0, -step, 0, step),
                            (0, step, 0, -step),
                            (0, 0, 1, 0),
                            (0, 0, -1, 0),
                        ),
                    )

                found.append(at(*shape))

            return min(found, key=price)

        def placed(plan, start, end, at) -> tuple:
            """The plan with its tank block start:end moved to begin at `at`,
            the zone off there."""

            zone, heat_pump, booster = (list(source) for source in plan)
            length = end - start
            blocks = (heat_pump[start:end], booster[start:end])
            heat_pump[start:end] = booster[start:end] = [0] * length
            heat_pump[at : at + length], booster[at : at + length] = blocks
            zone[at : at + length] = [0] * length

            return (tuple(zone), tuple(heat_pump), tuple(booster))

        def relocated(plan):
            zone = plan[0]
            tank_on = [h or b for h, b in zip(plan[1], plan[2], strict=True)]

            # Today's blocks: tomorrow's has replans enough to come. On the
            # half hour; reshaped moves a block a quarter.
            for start, end in runs(tank_on):
                if (start == 0 and data.boiler_on_current) or day[start] != day[0]:
                    continue

                length = end - start

                # Nearest first: the search has seconds where the program
                # left few.
                for at in sorted(
                    range(start % 2 or 2, num_steps - length + 1, 2),
                    key=lambda at: abs(at - start),
                ):
                    if at == start or day[at] != day[start]:
                        continue

                    if any(held[at : at + length]):
                        continue

                    # The floor through the block's old place, or not; and up
                    # to the block's new place or on from it - a hand-over -
                    # or not.
                    # The floor through the block's old place first, and on
                    # from the block's new place - the tank first - then up to
                    # it, then neither.
                    for refill in (1, 0):
                        if refill and not (
                            (start > 0 and zone[start - 1])
                            or (end < num_steps and zone[end])
                        ):
                            continue

                        moved = placed(plan, start, end, at)

                        if not any(moved[1][start:end] + moved[2][start:end]):
                            moved = (
                                moved[0][:start] + (refill,) * length + moved[0][end:],
                                *moved[1:],
                            )

                        busy = [h or b for h, b in zip(moved[1], moved[2], strict=True)]
                        after = at + length
                        following = next(
                            (
                                k
                                for k in range(after, num_steps)
                                if moved[0][k] or busy[k]
                            ),
                            None,
                        )
                        last = next(
                            (
                                k
                                for k in range(at - 1, -1, -1)
                                if moved[0][k] or busy[k]
                            ),
                            None,
                        )

                        if (
                            following is not None
                            and moved[0][following]
                            and following > after
                        ):
                            yield (
                                moved[0][:after]
                                + (1,) * (following - after)
                                + moved[0][following:],
                                *moved[1:],
                            )

                        if last is not None and moved[0][last] and last + 1 < at:
                            yield (
                                moved[0][: last + 1]
                                + (1,) * (at - last - 1)
                                + moved[0][at:],
                                *moved[1:],
                            )

                        yield moved

        def edged(zone, busy, start, end, steps):
            """The floor's run start:end with either end `steps` further out
            (1) or in (0), clear of the tank's blocks."""

            for first, last, value in (
                (start - steps, start, 1),
                (start, start + steps, 0),
                (end - steps, end, 0),
                (end, end + steps, 1),
            ):
                if first < 0 or last > num_steps or (value and any(busy[first:last])):
                    continue

                yield value, zone[:first] + (value,) * steps + zone[last:]

        def reshaped(plan):
            zone, heat_pump, booster = plan
            busy = [h or b for h, b in zip(heat_pump, booster, strict=True)]
            found = runs(zone)

            for start, end in runs(busy):
                if day[start] != day[0]:
                    continue

                if not (start == 0 and data.boiler_on_current):
                    for at in (start - 1, start + 1):
                        if 0 < at <= num_steps - (end - start) and not any(
                            held[at : at + end - start]
                        ):
                            yield placed(plan, start, end, at)

                for last, value in ((end - 1, 0), (end, 1)):
                    if 0 < last < num_steps and not (value and zone[last]):
                        longer = list(heat_pump)
                        longer[last] = value
                        yield (zone, tuple(longer), booster)

            for start, end in found:
                if day[start] != day[0]:
                    continue

                for steps in (1, 2):
                    for _, moved in edged(zone, busy, start, end, steps):
                        yield (moved, heat_pump, booster)

                moved = list(zone)
                moved[start:end] = [0] * (end - start)
                yield (tuple(moved), heat_pump, booster)

        def traded(plan):
            """Heat moved between today's runs and tomorrow's: one shorter,
            the other as much longer, or a run of tomorrow's alone. Each half
            by itself is dearer - the room or the next day short - so a plan
            that heats on today for a short run tomorrow was held by every
            solve after, 4 ct dearer all morning (replay of 14 Dec 2026)."""

            zone, heat_pump, booster = plan
            busy = [h or b for h, b in zip(heat_pump, booster, strict=True)]
            found = runs(zone)
            today = [run for run in found if day[run[0]] == day[0]]
            later = [run for run in found if day[run[0]] != day[0]]
            # And the floor up to tomorrow's hot water where the plan has none
            # there yet, as a run of no length: a plan heating on today until
            # 21:30 had nothing to trade with, 12 ct dearer (5 Dec 2026).
            later += [
                (start, start)
                for start, _ in runs(busy)
                if day[start] != day[0] and not zone[start - 1]
            ]

            for steps in (4, 2, 1):
                for run in today:
                    for on, moved in edged(zone, busy, *run, steps):
                        for other in later:
                            for off, both in edged(moved, busy, *other, steps):
                                if on != off:
                                    yield (both, heat_pump, booster)

            for steps in (2, 1):
                for run in later:
                    for _, moved in edged(zone, busy, *run, steps):
                        yield (moved, heat_pump, booster)

        # Tomorrow's runs only against today's and by themselves (see traded),
        # its blocks not: they are planned again by the replans to come, and
        # the search spent most of its moves on them
        # (real data, 18 Nov 2026: tomorrow's block moved a quarter at a time,
        # eleven times).
        spent = {moves.__name__: 0.0 for moves in (fills, reshaped, traded, relocated)}

        def descended(
            plan, until: float, order=(fills, reshaped, traded, relocated)
        ) -> tuple:
            """The plan improved a move at a time until no move helps or
            `until`: from each better plan the moves start over, in `order`. The
            few small moves first: the program's plan is too long where its own
            runs close loops the program left open (see _add_space_heating),
            and behind the tank's many places its end was never reached (replay
            of 14 Dec 2026: on to 22:15 at 1.618 EUR, to 21:00 at 1.559)."""

            improved = True

            while improved and time.monotonic() < until:
                improved = False

                for moves in order:
                    began = time.monotonic()

                    for move in moves(plan):
                        if time.monotonic() >= until:
                            break

                        candidate = repaired(move)

                        if price(candidate) < price(plan) - 1e-9:
                            plan, improved = candidate, True
                            break

                    spent[moves.__name__] += time.monotonic() - began

                    if improved:
                        break

            return plan

        # The program's relaxation where it had one (`relaxed`): only seeds
        # come of it, each priced exactly, and solved again on this program
        # it gave the same plans (11 real moments, 13-15 Dec 2026, 1-2 s less).
        on = relaxed if relaxed is not None else self._relaxed_zone(model, solver)
        previous = repaired(
            (
                padded(data.previous_space_on),
                padded(data.previous_tank_on),
                (0,) * num_steps,
            )
        )
        # The small moves on the plans at hand before the seeds below: a price
        # takes 0.05 s, a seed's tank plan 0.2 s, and at its time limit - every
        # morning - the Home Assistant host, three times slower, was through
        # the seeds only as its time was up: no plan moved at all (18 Dec 2026).
        at_hand = descended(
            paired(
                min((repaired(planned), previous), key=price),
                time.monotonic() + (deadline - time.monotonic()) / 2,
            ),
            deadline,
            (fills, reshaped, traded),
        )
        cheapest = min(
            # Also around the previous plan's runs: at midnight the horizon grows
            # by a day that plan has nothing for, and met anew from no runs at all
            # the floor run under way stopped there, up to 14 ct dearer than
            # running on (replay, 2 Jan 2027).
            [at_hand, just_in_time(), just_in_time(data.previous_space_on)]
            + [
                repaired(around(zone))
                for zone in (
                    data.previous_space_on,
                    (),
                    *(tuple(int(x >= share) for x in on) for share in (0.75, 0.25)),
                )
            ],
            key=price,
        )

        if price(cheapest) == math.inf:
            return None, math.inf, False

        cheapest, previous = closed(cheapest), closed(previous)

        # From the cheapest start and from the previous plan, the time shared:
        # an hour on, the previous plan can miss a target by a tenth of a
        # kelvin and cost more than the program's own until a move puts it
        # right - and then cost far less (real data, 14 Nov 2026: 1.97 EUR
        # from the program stopped at its limit, its own start not searched
        # from, 21 ct dearer than the plan before).
        best = cheapest
        starts = list(dict.fromkeys((cheapest, previous)))

        for i, start in enumerate(starts):
            until = time.monotonic() + (deadline - time.monotonic()) / (len(starts) - i)
            best = min(best, descended(start, until), key=price)

        logger.info(
            "Plan searched: %.4f EUR, %d plans priced, %s",
            price(best),
            len(prices),
            {name: round(seconds, 1) for name, seconds in spent.items()},
        )

        held = bool(data.previous_space_on or data.previous_tank_on) and (
            price(previous) <= price(best) + PLAN_HOLD_EUR
        )

        return (previous, price(previous), True) if held else (best, price(best), False)

    def _held_result(
        self, data: MPCInput, tank: TankSetting, plan: tuple
    ) -> MPCResult | None:
        """The plan `_search` found - (zone, heat pump, booster) on/off per
        step - with the program's other variables solved for; None should
        that fail."""

        model = self._build_model(data, tank, held=True, zone_on=plan[0])

        for source, variable in enumerate(
            (model.space_on, model.boiler_on, model.booster_on)
        ):
            for k in model.K:
                if not variable[k].fixed:
                    variable[k].fix(plan[source][k])

        # Every decision held, this takes the time of one relaxation, not the
        # time the search left: held to that, a busy host fell back to the
        # program's plan, 18 ct dearer (replay, 17 Nov 2026).
        # HiGHS's presolve can call a plan infeasible that holds, by the last
        # digits of a bound: without it once more before the plan is dropped
        # (real data, 22 Dec 2026: the search's plan at 1.709 EUR lost to the
        # program's at 1.772).
        for presolve in ("choose", "off"):
            solver = self._solver()
            solver.highs_options["presolve"] = presolve
            solver.config.time_limit = self.config.solve_time_limit_s
            results = solver.solve(model)

            if results.termination_condition == TerminationCondition.optimal:
                break
        else:
            logger.warning("A plan held to its runs did not solve")
            return None

        results.solution_loader.load_vars()

        return self._extract_result(model, data, results.termination_condition)

    @staticmethod
    def _relaxed_zone(model: pyo.ConcreteModel, solver: Highs) -> list[float]:
        """How far the program's relaxation - every decision allowed a
        fraction - runs the zone per step: on a copy of the instance the
        solver holds (see _warm_start). The tank is planned around where it
        runs at least three quarters on, which made a tank plan the program
        chose that no other did (real data, eight days), and around where it
        runs a quarter: a later zone run the relaxation only partly plans,
        which a tank block placed around the first run alone had taken (a
        cold-tank test day: 112 EUR of comfort missed against 18)."""

        highs = highspy.Highs()
        highs.setOptionValue("output_flag", False)
        # By interior point, without the crossover to a vertex: only the
        # zone's values are read, not a basis. The simplex took 25.6 s on one
        # real day (196 000 degenerate iterations), the interior point 0.4 s,
        # and the same zone on all eight inputs compared.
        highs.setOptionValue("solver", "ipm")
        highs.setOptionValue("run_crossover", "off")
        relaxation = solver._solver_model.getLp()
        relaxation.integrality_ = []
        highs.passModel(relaxation)
        highs.run()
        values = highs.getSolution().col_value
        columns = solver._pyomo_var_to_solver_var_map

        return [
            values[columns[id(model.space_on[k])]]
            if id(model.space_on[k]) in columns
            else 0.0
            for k in model.K
        ]

    @staticmethod
    def _choose_tank(model: pyo.ConcreteModel, plans: list[TankPlan]) -> None:
        """The tank's heat pump and booster on or off as in exactly one of
        `plans`, the program to choose which - but for the last step of each
        of the heat pump's blocks there, which the program may also leave off.

        A plan made around a zone run that starts a quarter after the block
        could end holds the block on into that quarter: ending before it left
        the compressor off for a quarter, and handing over saves the zone its
        start. The heat pump then heats the steps before in full and the tank
        ends past its target - though the zone could have started a quarter
        earlier and taken over (real data, 5 Nov 2026 21:30: 50.1 degC
        against 48.7 for the 18:00 target, 2.6 ct dearer). Its rules - a run's
        last step the only one partly used, its minimum runtime - hold either
        way (see _build_model)."""

        patterns = list(dict.fromkeys(_runs(plan) for plan in plans))
        model.tank_plan = pyo.Var(range(len(patterns)), domain=pyo.Binary)
        model.tank_plan_constraint = pyo.ConstraintList()
        model.tank_plan_constraint.add(
            sum(model.tank_plan[i] for i in range(len(patterns))) == 1
        )
        num_steps = len(model.K)

        def held(pattern, k, source):
            """Whether the pattern holds this source on at step k: not the
            heat pump's last step of a block that nothing follows."""

            ends = k + 1 == num_steps or not any(pattern[k + 1])
            return int(pattern[k][source] and not (source == 0 and ends))

        for k in model.K:
            for variable, source in ((model.boiler_on, 0), (model.booster_on, 1)):
                if not variable[k].fixed:
                    on = sum(
                        model.tank_plan[i] * pattern[k][source]
                        for i, pattern in enumerate(patterns)
                    )
                    kept = sum(
                        model.tank_plan[i] * held(pattern, k, source)
                        for i, pattern in enumerate(patterns)
                    )
                    model.tank_plan_constraint.add(variable[k] <= on)
                    model.tank_plan_constraint.add(variable[k] >= kept)

    def _zone_held(self, data: MPCInput, tank: TankSetting) -> tuple[int, ...]:
        """Per step, whether a floor run under way that the zone started still
        holds the compressor: for the floor's minimum runtime from its start
        (MPCConfig.zone_min_runtime_steps), as a run the plan starts does (see
        _build_model) - a rule, as there. Without it
        the tank took over a run minutes into it, priced as a start saved: a
        run started by hand at the thermostat, which no plan stops, was
        planned over to hot water 9 minutes in, and every replan after it
        planned hot water for the quarter under way while the floor ran on
        (real data, 1 Nov 2026). A start given but not taken up yet holds it
        likewise, from when it was given (see MPCInput.space_given_hours)."""

        held = [0] * tank.num_steps
        since_h = (
            data.space_elapsed_hours
            if data.space_on_current and data.space_elapsed_hours > 0.0
            else data.space_given_hours
        )

        if self._zone_planned(data) and since_h is not None:
            minimum_h = self.config.zone_min_runtime_steps * self.config.step_hours

            for k in tank.steps_within(minimum_h - since_h):
                held[k] = 1

        return tuple(held)

    def _zone_planned(self, data: MPCInput) -> bool:
        """Whether the zone is planned beside the tank: with a building model
        and a zone state and target to plan it from (see _add_space_heating)."""

        return (
            self.building_model is not None
            and bool(data.zone_state)
            and bool(data.zone_target_temperature)
        )

    @staticmethod
    def _tank_result(data: MPCInput, tank: TankSetting) -> MPCResult:
        """The tank's own plan (see plan_tank) as the plan's result: its
        draw per step as it was costed, its grid share expected over the solar
        scenarios."""

        plan = plan_tank(tank, local_day=data.zone_local_day)
        power_w, electricity_kwh, grid_kwh = [], [], []

        for k in range(tank.num_steps):
            heat_pump_w, booster_w = plan.heat_pump_w[k], plan.booster_w[k]
            drawn = float(
                draw_w(
                    tank,
                    k,
                    plan.temperatures[k],
                    heat_pump_w,
                    booster_w,
                    plan.starts[k],
                )
            )
            power_w.append(drawn)
            electricity_kwh.append(max(drawn, 0.0) * tank.dt_hours[k] / 1000.0)
            grid_kwh.append(
                float(grid_w(tank, k, drawn, heat_pump_w, booster_w))
                * tank.dt_hours[k]
                / 1000.0
            )

        status = str(TerminationCondition.optimal)

        return MPCResult(
            schedule=tuple(
                int(heat_pump_w > 0.0 or booster_w > 0.0)
                for heat_pump_w, booster_w in zip(
                    plan.heat_pump_w, plan.booster_w, strict=True
                )
            ),
            temperatures=plan.temperatures,
            electrical_power_w=tuple(power_w),
            heat_w=tuple(
                heat_pump_w + booster_w
                for heat_pump_w, booster_w in zip(
                    plan.heat_pump_w, plan.booster_w, strict=True
                )
            ),
            objective_value=sum(plan.cost_eur),
            termination_condition=status,
            electricity_kwh=sum(electricity_kwh),
            grid_kwh=sum(grid_kwh),
            electricity_step_kwh=tuple(electricity_kwh),
        )

    @staticmethod
    def _solver() -> Highs:
        solver = Highs()
        # HiGHS's presolve at its default, on. It was off while the zone was
        # stated on its states themselves (see zone_rise): it then proved
        # dearer plans optimal (real data: 2.076 EUR against 1.802, a cooling
        # day held to 8757 EUR of comfort it did not have to miss). On the
        # rise, 72 solves of three real days and variants found the same plans
        # in 30% less time (1428 -> 997 s, the longest 59 -> 34 s).
        solver.highs_options = {
            "user_objective_scale": OBJECTIVE_SCALE_EXPONENT,
            "mip_abs_gap": MIP_ABSOLUTE_GAP_EUR * 2.0**OBJECTIVE_SCALE_EXPONENT,
            "mip_rel_gap": 0.0,
        }
        solver.config.load_solution = False
        # HiGHS's own progress log, at INFO by default, buried the plan's own
        # lines under dozens per solve: kept, but for debugging.
        solver.config.log_level = logging.DEBUG

        return solver

    def _warm_start(
        self, model: pyo.ConcreteModel, data: MPCInput, solver: Highs
    ) -> bool:
        """Load the previous plan, one quarter on, into the model as the
        solve's starting point; whether there was one that holds.

        A solve stopped at its time limit publishes the best plan found by
        then, and on the Home Assistant host that was at times far from
        optimal: on 2 Oct two runs where one would do and a run before
        sunrise, each 0.23 EUR dearer than the plan the solve before had
        found. Started from that plan, the solve can only improve on it.

        The previous plan's decisions are fixed beyond the first step - the
        one that changed since - and the rest solved for, a small problem,
        so the start meets this plan's constraints and current state. Solved
        on a copy of the HiGHS model the solver holds, not on that one: on an
        instance a warm start had just run on - its previous plan no longer
        held - HiGHS proved a plan optimal at the root that was not, on the
        very same model (real data: 0.4674 EUR against an optimum of 0.4656).
        Through the private side of Pyomo's interface (its HiGHS model and
        column map), which has no public way to either."""

        if not data.previous_tank_on and not data.previous_space_on:
            return False

        highs = highspy.Highs()
        highs.setOptionValue("output_flag", False)
        highs.setOptionValue("time_limit", self.config.warm_start_time_limit_s)
        highs.passModel(solver._solver_model.getModel())
        columns = solver._pyomo_var_to_solver_var_map

        for variable, previous in (
            (model.tank_heating, data.previous_tank_on),
            (model.space_on, data.previous_space_on),
        ):
            for k, on in enumerate(previous[: len(model.K)]):
                if k > 0 and not variable[k].fixed:
                    highs.changeColBounds(columns[id(variable[k])], on, on)

        highs.run()

        if (
            highs.getInfo().primal_solution_status
            != highspy.SolutionStatus.kSolutionStatusFeasible
        ):
            logger.info("Previous plan does not hold: solving cold")
            return False

        start = highs.getSolution().col_value

        for variable_id, column in columns.items():
            solver._vars[variable_id][0].set_value(start[column], skip_validation=True)

        return True

    def _validate_input(self, data: MPCInput) -> None:
        horizon = len(data.solar_forecast_w)

        if horizon < 2:
            raise ValueError("MPC horizon must contain at least 2 steps.")

        # Empty means no forecast (no draws, flat prices, no band around the
        # median); only a series of another length is a bug.
        for name in (
            "import_price_eur_per_kwh",
            "export_price_eur_per_kwh",
            "tap_forecast_w",
            "outdoor_temperature_forecast",
            "solar_p10_w",
            "solar_p90_w",
            "baseload_forecast_w",
            "baseload_p10_w",
            "baseload_p90_w",
        ):
            length = len(getattr(data, name))

            if length and length != horizon:
                raise ValueError(
                    f"{name} must be empty or have the same length as "
                    f"solar_forecast_w ({horizon}), got {length}."
                )

        if len(data.target_temperature_top) != horizon:
            raise ValueError(
                "target_temperature_top must have the same length as "
                f"solar_forecast_w ({horizon}), got "
                f"{len(data.target_temperature_top)}."
            )

        for low, high in (
            ("solar_p10_w", "solar_p90_w"),
            ("baseload_p10_w", "baseload_p90_w"),
        ):
            if bool(getattr(data, low)) != bool(getattr(data, high)):
                raise ValueError(f"{low} and {high} must both be empty or neither.")

        # A NaN in a series - a forecast with a gap - ends up in the program's
        # rows, and HiGHS warns per row into the pipe Pyomo reads its log from
        # on a thread that is waiting for the interpreter HiGHS holds: the job
        # then never returns (replayed on real data, 8 Nov 2026 16:33 UTC, an
        # outdoor forecast of only NaN).
        for name in (f.name for f in fields(data)):
            series = getattr(data, name)

            if (
                isinstance(series, (list, tuple))
                and all(isinstance(value, (int, float)) for value in series)
                and not np.all(np.isfinite(series))
            ):
                raise ValueError(f"{name} has values that are not finite.")

        if any(
            export > import_ for import_, export in zip(*self.prices(data), strict=True)
        ):
            raise ValueError(
                "export_price_eur_per_kwh may not exceed import_price_eur_per_kwh."
            )

        if data.compressor_elapsed_hours < 0:
            raise ValueError("compressor_elapsed_hours cannot be negative.")

        if data.first_step_hours is not None and not (
            0.0 < data.first_step_hours <= self.config.step_hours
        ):
            raise ValueError(
                "first_step_hours must lie within one step, got "
                f"{data.first_step_hours}."
            )

        if self.config.step_hours <= 0:
            raise ValueError("step_hours must be greater than zero.")

        if self.config.boiler_electrical_power_w < 0:
            raise ValueError("boiler_electrical_power_w cannot be negative.")

        if self.config.compressor_min_runtime_steps < 1:
            raise ValueError("compressor_min_runtime_steps must be at least 1.")

    def prices(self, data: MPCInput) -> tuple[tuple[float, ...], tuple[float, ...]]:
        """The import and export price per step (EUR/kWh): the input's
        own, or the config's flat ones where it carries none."""

        horizon = len(data.solar_forecast_w)

        return (
            data.import_price_eur_per_kwh
            or (self.config.import_price_eur_per_kwh,) * horizon,
            data.export_price_eur_per_kwh
            or (self.config.export_price_eur_per_kwh,) * horizon,
        )

    def _tank_setting(self, data: MPCInput) -> TankSetting:
        """The tank over the plan's steps as physics and the rules fix it, for
        the plan as a whole (_build_model) and the tank's own (plan_tank)."""

        num_steps = len(data.solar_forecast_w)
        # Every step a quarter hour, the resolution the heat pump is driven at,
        # but the first: the plan starts now, partway into it.
        dt_hours = [self.config.step_hours] * num_steps

        if data.first_step_hours is not None:
            dt_hours[0] = data.first_step_hours

        # Only the heat input depends on boiler_on, not the loss, so the exact
        # zero-order-hold dynamics depend only on each step's own duration.
        a, b = lumped_tank_state_space(
            self.thermal_model.volume_l, self.thermal_model.ua_w_per_k
        )
        ambient_c = float(data.ambient_temperature)
        tap_w = data.tap_forecast_w or (0.0,) * num_steps
        dynamics = TankDynamics(dt_hours, a, b, ambient_c, tuple(tap_w))
        steps_within = dynamics.steps_within
        discretized = dynamics.discretized
        # When each step begins, in hours from now.
        step_start_h = dynamics.step_start_h

        solar_scenarios = surplus_scenarios(data)
        outdoor_c = list(data.outdoor_temperature_forecast)
        # The heat line is the compressor's own, outside defrosts (see
        # HeatPumpCOPModel.heat_input_w): less what defrosts past the
        # start-up take back from the water, as a mean over the running time
        # at the tank's own rate (see HeatPumpCOPModel.defrost_heat_w); a
        # start's own defrost is in its ramp (see BoilerThermalModel.
        # ramp_seconds_at).
        heat_w = [
            self._heat_at(outdoor_c[k] if outdoor_c else None)
            - (
                self.cop_model.defrost_heat_w(outdoor_c[k] if outdoor_c else None)
                if self.cop_model is not None
                else 0.0
            )
            for k in range(num_steps)
        ]

        def rising(begin_h: float, dt_h: float, ramp_s: float) -> float:
            """The mean over [begin_h, begin_h + dt_h] of a linear rise from 0
            at 0 to 1 at ramp_s (see _ramp_share)."""

            end_h = begin_h + dt_h

            return (
                end_h * self._ramp_share(end_h, ramp_s)
                - begin_h * self._ramp_share(begin_h, ramp_s)
            ) / dt_h

        # A run under way is still on its ramp (see _ramp_fraction): from its
        # start, or from a defrost in it, after which the compressor rises
        # again - by a share of a start's shortfall (see HeatPumpCOPModel.
        # defrost_restart_share). At full heat, its next quarter came out
        # 1.3 K too warm from 5-10 minutes into a run, 0.15 K on the ramp
        # (136 runs, Aug-Oct 2026), and right after a defrost 2.4 K, 1.1 K on
        # the restart's (5 runs).
        #
        # Its power rises longer (see HeatPumpCOPModel.start_power_ramp_seconds),
        # and the part of the power line it draws at full use is what is left
        # of that rise in the step. On the line itself, a replan 3, 6 and 10
        # minutes into a run costed its next quarter 685, 515 and 282 W too
        # high, the quarter after a defrost some 500 W (real data, 97 cold
        # starts and 5 defrosts Jul-Oct 2026).
        # A run the zone handed over is at speed and on neither, until a
        # defrost brings its compressor down.
        power_share = [1.0] * num_steps
        restarted = data.defrost_ended_hours is not None
        running_c = data.boiler_on_current and data.compressor_elapsed_hours > 0.0
        cop = self.cop_model

        if running_c and (restarted or not data.compressor_handed_over):
            since_h = (
                data.defrost_ended_hours if restarted else data.compressor_elapsed_hours
            )
            share = (cop and cop.defrost_restart_share or 1.0) if restarted else 1.0
            power_since_h = since_h + (
                (cop and cop.defrost_power_offset_seconds or 0.0) / 3600.0
                if restarted
                else 0.0
            )
            power_ramp_s = (cop and cop.start_power_ramp_seconds) or 0.0
            # A start's own defrost comes within its start-up: not in a
            # restart, nor in a run past its start-up without one.
            start_defrost = (
                not restarted and since_h * 3600.0 < HeatPumpCOPModel.START_UP_SECONDS
            )

            for k in range(num_steps):
                ramp_s = share * (
                    self._ramp_seconds(
                        outdoor_c[k] if outdoor_c else None, start_defrost
                    )
                    or 0.0
                )
                begin_h = since_h + step_start_h[k]
                power_begin_h = power_since_h + step_start_h[k]

                if begin_h * 3600.0 < ramp_s:
                    heat_w[k] *= rising(begin_h, dt_hours[k], ramp_s)

                if power_begin_h * 3600.0 < power_ramp_s:
                    power_share[k] = rising(power_begin_h, dt_hours[k], power_ramp_s)
        target_c = data.target_temperature_top
        heat_pump_max_c = self.thermal_model.heat_pump_max_tank_temperature_c
        identified_max_c = self.thermal_model.max_tank_temperature_c
        max_tank_c = (
            identified_max_c
            if identified_max_c is not None
            else DEFAULT_MAX_TANK_TEMPERATURE_C
        )
        booster_heat_w = self.thermal_model.booster_heat_w

        initial_temperature = self._initial_temperature(data)

        # A draw replaces hot water with cold from the mains, so taps cannot
        # take the tank below the mains' temperature, however much the forecast
        # expects: held there along the tank left unheated, where it would get
        # that cold first - a heated tank has heat to give. The forecast is the
        # heat draws took from the tanks it was learned on (real plan, 16 Oct
        # 2026: an emptied tank at 25 degC at 12.3 degC by the next morning's
        # run, the mains at 15.5 and the tank measured at 19.5).
        # A target the tank can reach by then is heated to, so the tank left
        # unheated starts again from it: held to a tank never heated again, the
        # next day's evening showers were cut to nothing after a run at noon
        # (real plan, 18 Oct 2026: 1.07 of 4.47 kWh drawn).
        # The forecast is water mixed to MIXED_TAP_WATER_C (V40). A draw takes
        # it from the top: hotter water there, and the draw is mixed with the
        # mains and takes its full heat until that hot water is gone (the mains
        # cap above). Cooler, and the draw takes the hot side only, so its heat
        # is V40 * (top - mains): a tank emptied to the mains and warming to its
        # surroundings again loses almost nothing to it (real plan, 29 Oct
        # 2026: draws took the planned tank 0.9 K down to the mains in three
        # hours while the sensors, top at 15.5 degC, kept warming). The top
        # (outlet) is followed from its sensor, cooling like the tank and
        # never below the tank's mean.
        max_heat_w = max(max(heat_w), booster_heat_w or 0.0)
        heat_pump_limit_c = (
            min(heat_pump_max_c, max_tank_c)
            if heat_pump_max_c is not None
            else max_tank_c
        )

        if data.mains_water_temperature is not None:
            tap_w = list(tap_w)
            tank_c = ceiling_c = initial_temperature
            outlet_c = max(float(data.current_temp_top), initial_temperature)
            mains_c = data.mains_water_temperature
            hottest_c = max(
                initial_temperature,
                max_tank_c if booster_heat_w is not None else heat_pump_limit_c,
            )

            for k in range(num_steps):
                tank_c = max(tank_c, min(float(target_c[k]), ceiling_c))
                a_d, b_d = discretized(dt_hours[k])
                outlet_c = max(outlet_c, tank_c)
                usable = (outlet_c - mains_c) / (MIXED_TAP_WATER_C - mains_c)
                coast_c = float(a_d[0, 0] * tank_c + b_d[0, 0] * ambient_c)
                floor_c = min(mains_c, coast_c)
                tap_w[k] = min(
                    float(tap_w[k]) * float(np.clip(usable, 0.0, 1.0)),
                    (coast_c - floor_c) / -b_d[0, 2],
                )
                tank_c = coast_c + b_d[0, 2] * tap_w[k]
                outlet_c = float(a_d[0, 0] * outlet_c + b_d[0, 0] * ambient_c)
                ceiling_c = min(
                    hottest_c,
                    float(
                        a_d[0, 0] * ceiling_c
                        + b_d[0, 0] * ambient_c
                        + b_d[0, 1] * max_heat_w
                        + b_d[0, 2] * tap_w[k]
                    ),
                )

            dynamics = replace(dynamics, tap_w=tuple(tap_w))

        unheated = dynamics.unheated

        # The booster only matters where the tank may need to be above the heat
        # pump's limit: it is the only source that heats there. That is so for a
        # target above what a tank at that limit now would have cooled to by
        # then - a run that ends at the limit, even any earlier (sunnier) one,
        # cannot hold such a target without it. Below that, with a tank that
        # starts below the limit too, running the booster could only ever cost
        # money. Leaving it out of the model there is what keeps the solve quick:
        # its 112 extra decisions over a 40-hour horizon took the real model from
        # 6 to 34 seconds. Only counting targets above the limit itself left out
        # a midday run on the sun with a booster finish (real data: a 55 degC
        # target at 18:00 against a 55.4 degC limit was heated in the evening on
        # grid power, a third dearer).
        booster_possible = (
            booster_heat_w is not None
            and heat_pump_max_c is not None
            and (
                initial_temperature > heat_pump_max_c
                or any(
                    target > limit
                    for target, limit in zip(
                        target_c, unheated(heat_pump_max_c), strict=True
                    )
                )
            )
        )

        # And only in the steps it can serve such a target from: where a tank at
        # the heat pump's limit would have cooled below it by then, but one at
        # the boiler's maximum not yet - and the steps before, that the booster
        # needs to lift the tank from the one to the other. Earlier, whatever it
        # heats is lost again before the target; after it, the tank only cools.
        # A 60 degC disinfection target otherwise gave the booster a decision in
        # every step of the horizon and doubled the solve time. A tank already
        # above the limit keeps it everywhere: a booster run may be under way.
        booster_useful = [False] * num_steps

        if booster_possible and heat_pump_max_c is not None:
            if initial_temperature > heat_pump_max_c:
                booster_useful = [True] * num_steps
            else:
                holds = []

                for k in range(num_steps):
                    from_limit = unheated(heat_pump_max_c, k)
                    from_maximum = unheated(max_tank_c, k)
                    holds.append(
                        any(
                            from_limit[j - k] < float(target_c[j])
                            and (j == k + 1 or from_maximum[j - k] >= target_c[j])
                            for j in range(k + 1, num_steps)
                        )
                    )

                lift_j = water_j_per_k(self.thermal_model.volume_l) * max(
                    max_tank_c - heat_pump_max_c, 0.0
                )
                lift_steps = math.ceil(
                    lift_j / (booster_heat_w * self.config.step_hours * 3600.0)
                )
                booster_useful = [
                    any(holds[k : k + lift_steps + 1]) for k in range(num_steps)
                ]

        # The tank cannot get hotter than whichever source can heat it: the
        # boiler's maximum, where the tank's thermostat cuts the booster out, or
        # the heat pump's own limit without it - nor colder at the start than it
        # already is.
        if booster_possible:
            reachable_c = max_tank_c
        elif heat_pump_max_c is not None:
            reachable_c = min(heat_pump_max_c, max_tank_c)
        else:
            reachable_c = max_tank_c
        t_upper = max(initial_temperature, reachable_c)

        # Per-step temperature bounds that follow from those dynamics alone. The
        # step response is monotone in the heat input (A_d, B_d > 0) and heat input
        # is never negative, so the trajectory with no heating at all is a floor
        # for every step, and the one with full heat every step - capped at the
        # ceiling above - is a ceiling. They describe exactly the same model, but
        # the big-M constraints below are built from them: with one loose range
        # for every step, the solver's relaxation could run the booster at a
        # fraction everywhere and had to branch on nearly every step of it.
        t_floor = unheated(initial_temperature)
        t_ceiling = [initial_temperature]

        for k in range(num_steps - 1):
            decay, gain, passive = dynamics.step(k)
            heated = decay * t_ceiling[-1] + passive + gain * max_heat_w
            t_ceiling.append(min(t_upper, heated))

        # A heat pump run does not end where the plan stops it: it settles
        # setpoint_overshoot_k above its setpoint (see the target rule in
        # _build_model), where the target and that overshoot fit under the
        # step's ceiling and the heat pump's own limit.
        overshoot_k = self.thermal_model.setpoint_overshoot_k or 0.0
        required_c = [min(float(target_c[k]), t_ceiling[k]) for k in range(num_steps)]
        overshoot_c = [
            0.0
            if required_c[k] + overshoot_k
            > min(t_ceiling[k], heat_pump_max_c or math.inf)
            else overshoot_k
            for k in range(num_steps)
        ]
        # The booster where it can be of use (see booster_useful), and where
        # the tank can be at the heat pump's limit by the step's end at all.
        booster_allowed = [
            booster_useful[k]
            and heat_pump_max_c is not None
            and t_ceiling[min(k + 1, num_steps - 1)] >= heat_pump_max_c
            for k in range(num_steps)
        ]
        min_runtime_hours = (
            self.config.compressor_min_runtime_steps * self.config.step_hours
        )
        # A run under way below the heat pump's limit keeps heating until its
        # minimum runtime has passed (see the running_run rule).
        running_steps = (
            len(steps_within(min_runtime_hours - data.compressor_elapsed_hours))
            if data.boiler_on_current
            and data.compressor_elapsed_hours > 0.0
            and not (
                heat_pump_max_c is not None and initial_temperature >= heat_pump_max_c
            )
            else 0
        )
        import_price, export_price = self.prices(data)

        return TankSetting(
            dt_hours=dt_hours,
            a_continuous=a,
            b_continuous=b,
            ambient_c=ambient_c,
            tap_w=tuple(tap_w),
            heat_w=heat_w,
            initial_c=initial_temperature,
            floor_c=t_floor,
            ceiling_c=t_ceiling,
            heat_pump_max_c=heat_pump_max_c,
            max_tank_c=max_tank_c,
            heat_pump_limit_c=heat_pump_limit_c,
            booster_heat_w=booster_heat_w,
            booster_possible=booster_possible,
            booster_allowed=booster_allowed,
            required_c=required_c,
            overshoot_c=overshoot_c,
            power_lines=[
                self._power_line_coefficients(outdoor_c[k] if outdoor_c else None)
                for k in range(num_steps)
            ],
            ramp=[
                self._ramp_fraction(hours, outdoor_c[k] if outdoor_c else None)
                for k, hours in enumerate(dt_hours)
            ],
            start_power_w=(
                self.cop_model.start_step_power_w if self.cop_model else 0.0
            ),
            power_share=power_share,
            booster_draw_per_heat=self._booster_draw_per_heat,
            import_price=tuple(import_price),
            export_price=tuple(export_price),
            scenarios=solar_scenarios,
            weight_switching=self.config.weight_switching,
            given=data.tank_given_hours is not None,
            weight_target=self.config.weight_tank_target_eur_per_k2h,
            band_k=self.config.tank_target_band_k,
            weight_slack=self.config.weight_temperature_slack,
            min_runtime_hours=min_runtime_hours,
            min_off_steps=self.config.heat_pump_min_off_steps,
            idle_steps=(
                0
                if data.boiler_on_current
                else len(
                    steps_within(
                        self.config.heat_pump_min_off_steps * self.config.step_hours
                        - data.idle_elapsed_hours
                    )
                )
            ),
            running=bool(data.boiler_on_current),
            running_steps=running_steps,
            compressor_busy=bool(data.space_on_current and not data.boiler_on_current),
        )

    def _build_model(
        self,
        data: MPCInput,
        tank: TankSetting | None = None,
        held: bool = False,
        zone_on: Sequence[int] | None = None,
    ) -> pyo.ConcreteModel:
        """The program; `held` for one whose on/off steps will be held, and
        `zone_on` the zone's they will be held to where they are known (see
        _add_space_heating)."""
        tank = tank or self._tank_setting(data)
        num_steps = tank.num_steps
        dt_hours = tank.dt_hours
        steps_within = tank.steps_within
        unheated = tank.unheated
        solar_scenarios = tank.scenarios
        outdoor_c = list(data.outdoor_temperature_forecast)
        heat_w = tank.heat_w
        target_c = data.target_temperature_top
        heat_pump_max_c = tank.heat_pump_max_c
        max_tank_c = tank.max_tank_c
        booster_heat_w = tank.booster_heat_w
        initial_temperature = tank.initial_c
        booster_possible = tank.booster_possible
        t_floor = tank.floor_c
        t_ceiling = tank.ceiling_c

        model = pyo.ConcreteModel()
        model.K = pyo.RangeSet(0, num_steps - 1)

        model.T = pyo.Var(model.K, bounds=lambda m, k: (t_floor[k], t_ceiling[k]))

        model.boiler_on = pyo.Var(model.K, domain=pyo.Binary)

        model.compressor_start = pyo.Var(model.K, domain=pyo.Binary)

        # Heat pump heat (W): continuous up to q_in_nominal_w while on. Below
        # that, a step is only partly used: the heat pump stops by itself once
        # the tank reaches its setpoint (published per run - see
        # app.optimization), or modulates down near its tank limit (real data:
        # ~7 kW at 36-47 degC, ~3 kW at 55 degC).
        model.q_heat_pump_kw = pyo.Var(
            model.K, bounds=lambda m, k: (0.0, heat_w[k] / W_PER_KW)
        )
        model.q_heat_pump_w = _watts(model.q_heat_pump_kw)

        # The booster heater is a resistive element: it cannot modulate, so while
        # it runs it heats at its identified rating. Its heat per step is still
        # continuous, for the same reason as the heat pump's: the tank's
        # thermostat cuts it out at the boiler's maximum partway through a step,
        # and it takes over from the heat pump partway through one (see
        # heat_source_constraints). As a whole-step decision it could do
        # neither: it overshot the maximum, and a heat pump reaching its limit
        # early in a step left the rest of that step empty before the booster
        # started - a gap the real run never has.
        model.booster_on = pyo.Var(model.K, domain=pyo.Binary)
        model.q_booster_kw = pyo.Var(
            model.K, bounds=(0.0, (booster_heat_w or 0.0) / W_PER_KW)
        )
        model.q_booster_w = _watts(model.q_booster_kw)

        # Whether anything heats the tank in a step, 0 or 1 even in a step both
        # sources share: the bounds below leave no other value once boiler_on
        # and booster_on are decided, so it needs no integrality of its own.
        model.tank_heating = pyo.Var(model.K, bounds=(0.0, 1.0))

        model.slack = pyo.Var(model.K, domain=pyo.NonNegativeReals)

        # Always declared, fixed to zero when no space heating is planned, so
        # compressor() below can name it unconditionally. Fixed rather than
        # merely bounded: a variable the solver presolves away comes back
        # without a value at all.
        model.space_on = pyo.Var(model.K, domain=pyo.Binary)

        # initial_temperature (above) is the tank mixed: the heat it holds, cold
        # layer below the sensors included (see
        # BoilerThermalModel.mixed_temperature). The sensors' plain average
        # overstated it by up to 11 K after tapping, and runs were planned
        # accordingly short - half the real electricity on a warm tank.
        model.initial_temperature = pyo.Constraint(
            expr=model.T[0] == float(initial_temperature)
        )

        # A target above a step's ceiling cannot be met by any plan; that part of
        # the shortfall is the same constant whatever is decided, so it is left
        # out and the slack only measures what planning can still change. The
        # optimum is the same plan - but an unreachable legionella target had
        # inflated the objective into the thousands, and proving a plan to the
        # cent against that took the solver half a minute.
        # A heat pump run does not end where the plan stops it: it stops on its
        # setpoint and then settles setpoint_overshoot_k above it (see
        # BoilerThermalModel), and that heat is part of what the run costs and
        # how long it takes. So a target after a planned run is met with that
        # much to spare - the setpoint published is the run's planned end less
        # it (see app.optimization) - while heat already in the tank counts in
        # full: a later replan that finds the tank a fraction of a degree
        # warmer than needed sees a buffer, not a reason for another run. ran[k]
        # is whether the heat pump heats the tank at or before step k's start:
        # the bounds leave it 0 or 1 once the runs are decided. Not where the
        # booster finishes the tank: its thermostat, not a setpoint, ends it.
        model.ran = pyo.Var(model.K, bounds=(0.0, 1.0))
        model.ran_constraint = pyo.ConstraintList()
        model.ran_constraint.add(model.ran[0] >= int(data.boiler_on_current))

        for k in range(1, num_steps):
            model.ran_constraint.add(model.ran[k] >= model.ran[k - 1])
            model.ran_constraint.add(model.ran[k] >= model.boiler_on[k - 1])

        def required(m: pyo.ConcreteModel, k: int):
            return tank.required_c[k] + tank.overshoot_c[k] * m.ran[k]

        def temperature_rule(m: pyo.ConcreteModel, k: int):
            return m.T[k] + m.slack[k] >= required(m, k)

        model.temperature_constraint = pyo.Constraint(
            model.K,
            rule=temperature_rule,
        )

        # T[k] is the temperature at the START of step k, so the rule above only
        # checks a step's warmest moment while the tank is coasting: the plan
        # could meet a target at a step's start while the tank sags below it by
        # the step's end (seen on this installation with one-hour steps, 0.25 K
        # by 18:45 against an 18:00 target; some 0.03 K over a quarter hour).
        #
        # Requiring the same target at the step's end closes it. With constant
        # inputs a first-order tank moves monotonically within a step, so its
        # extremes are the two endpoints: constraining both bounds the whole
        # step, whether it is heating or coasting.
        def end_temperature_rule(m: pyo.ConcreteModel, k: int):
            # The final step has no T[k + 1]: the state vector describes the
            # starts of num_steps intervals, so the very end of the horizon is
            # not represented. Left that way on purpose - it is the far edge of
            # a look-ahead that is re-solved many times before it is ever acted
            # on, and a terminal state would add a variable and a constraint to
            # bound a moment no decision depends on.
            if k + 1 > max(m.K):
                return pyo.Constraint.Skip

            return m.T[k + 1] + m.slack[k] >= required(m, k)

        model.end_temperature_constraint = pyo.Constraint(
            model.K,
            rule=end_temperature_rule,
        )

        # The shortfall within the band (see
        # MPCConfig.weight_tank_target_eur_per_k2h) and its square, bounded from
        # below by tangents; beyond the band the slack costs per kelvin.
        band_k = self.config.tank_target_band_k
        model.slack_in = pyo.Var(model.K, bounds=(0.0, band_k))
        model.slack_k2 = pyo.Var(model.K, domain=pyo.NonNegativeReals)
        model.slack_tangents = pyo.ConstraintList()

        for k in range(num_steps):
            model.slack_tangents.add(model.slack_in[k] <= model.slack[k])

            for point_k in np.arange(
                COMFORT_TANGENT_SPACING_K,
                band_k + COMFORT_TANGENT_SPACING_K / 2,
                COMFORT_TANGENT_SPACING_K,
            ):
                model.slack_tangents.add(
                    model.slack_k2[k] >= 2.0 * point_k * model.slack_in[k] - point_k**2
                )

        # The compressor runs now if it serves either demand: a plan that goes
        # on heating the zone it is heating already makes no start.
        initial_compressor_on = int(data.boiler_on_current or data.space_on_current)

        # Inequality, not equality: compressor_start must be 1 on a real 0->1
        # transition (RHS=1, forcing compressor_start[k]>=1), but on a 1->0 stop the
        # RHS is -1 and compressor_start[k]=0 already satisfies ">=-1" trivially. An
        # equality here would force compressor_start=-1 on every stop, which is
        # infeasible against its own binary domain - making any schedule that
        # ever turns the boiler back off unsolvable, and forcing it to stay on
        # forever once started (confirmed: this was the actual cause of an
        # apparently-wasteful "never stops heating" result before this fix).
        # weight_switching in the objective still drives it to 0 except at real
        # starts, since setting it higher only adds cost.
        # Two different questions, deliberately not one helper.
        #
        # heating() answers "was anything putting heat into the tank", which is
        # what the booster's continuation rule needs: it may only take over from
        # a run already under way, and a booster step must be able to follow
        # another booster step.
        #
        # compressor() answers "was the compressor running", which is what a
        # start costs. It covers BOTH demands: the heat pump serves the tank or
        # the zone from the same compressor, never at once, so switching the
        # three-way valve mid-run is not a second start. That is what lets one
        # run cover both - nothing rewards chaining them, it simply stops
        # costing extra. The booster is resistive, so it runs with the compressor
        # off; a handover from compressor to booster is therefore the end of a
        # compressor run, and anything that needs the compressor afterwards is a
        # genuine second start. Counting the booster as compressor heating hid
        # exactly that. The two were the same expression before, which also made
        # a booster-only run look like a compressor start - it cannot occur at
        # all (see the continuation rule in heat_source_constraints), so nothing
        # is lost by no longer pricing it.
        def heating(m: pyo.ConcreteModel, k: int):
            return m.tank_heating[k]

        model.tank_heating_constraint = pyo.ConstraintList()

        for k in range(num_steps):
            model.tank_heating_constraint.add(
                model.tank_heating[k] >= model.boiler_on[k]
            )
            model.tank_heating_constraint.add(
                model.tank_heating[k] >= model.booster_on[k]
            )
            model.tank_heating_constraint.add(
                model.tank_heating[k] <= model.boiler_on[k] + model.booster_on[k]
            )

        def compressor(m: pyo.ConcreteModel, k: int):
            return m.boiler_on[k] + m.space_on[k]

        def startup_rule(m: pyo.ConcreteModel, k: int):
            if k == 0:
                return m.compressor_start[k] >= (
                    compressor(m, k) - initial_compressor_on
                )

            return m.compressor_start[k] >= (compressor(m, k) - compressor(m, k - 1))

        model.startup_constraint = pyo.Constraint(
            model.K,
            rule=startup_rule,
        )

        # And no more than that: a start is a start. The rule above only forces
        # one on a real 0->1 transition, which was enough while a start merely
        # cost weight_switching, but the ramp below hangs its lower heat on this
        # very variable - a plan could otherwise claim a start it does not make
        # to excuse itself from a full step of heat.
        model.start_exact = pyo.ConstraintList()

        for k in range(num_steps):
            previous = initial_compressor_on if k == 0 else compressor(model, k - 1)
            model.start_exact.add(model.compressor_start[k] <= compressor(model, k))
            model.start_exact.add(model.compressor_start[k] <= 1 - previous)

        # A tank block begins (tank_start): with a start of the compressor, or
        # handed over from a heating run of the zone in the step before
        # (tank_handover, the exact product of the two binaries). The ramp
        # (see _ramp_fraction) hangs on the blocks that start the compressor,
        # tank_start - tank_handover, not on every start - a run the zone opens
        # heats no tank, and charged the ramp regardless, the tank's heat in
        # that step was bounded below zero. A hand-over carries none, as a run
        # the tank hands to the zone does not (see _add_space_heating): the
        # ramp is the compressor's own rise to full output, timed on the heat
        # it delivers into the water, and handed over it is at speed already.
        # The loop coming up to the tank's temperature is no more a loss there
        # than after a start, where the ramp and the tank were identified with
        # it inside: on this installation it rests at 24 degC (120 starts,
        # Jun-Oct 2026), the floor's supply, and takes some 0.45 kWh either way.
        # Costed as a start's ramp at full output instead, a hand-over came out
        # some 6 ct dearer than a start, and the tank went before the zone
        # rather than after it, hours ahead of its target (17 Oct 2026). Only a
        # start draws the start's measured power (start_step_power_w). Cooling
        # hands over to no tank (see _add_space_heating).
        model.tank_start = pyo.Var(model.K, bounds=(0.0, 1.0))
        may_begin = tank.may_begin(data.zone_local_day, data.zone_cooling)
        model.tank_handover = pyo.Var(model.K, bounds=(0.0, 1.0))

        for k in range(num_steps):
            previous_on = (
                int(data.boiler_on_current) if k == 0 else model.boiler_on[k - 1]
            )
            zone_before = (
                int(data.space_on_current) if k == 0 else model.space_on[k - 1]
            )

            if data.zone_cooling:
                model.tank_handover[k].fix(0.0)
            else:
                for bound in (
                    model.tank_handover[k] <= model.boiler_on[k],
                    model.tank_handover[k] <= zone_before,
                    model.tank_handover[k] >= model.boiler_on[k] + zone_before - 1,
                ):
                    model.start_exact.add(bound)

            model.start_exact.add(
                model.tank_start[k]
                <= model.compressor_start[k] + model.tank_handover[k]
            )
            model.start_exact.add(model.tank_start[k] <= model.boiler_on[k])
            model.start_exact.add(model.tank_start[k] >= model.tank_handover[k])
            model.start_exact.add(
                model.tank_start[k]
                >= model.compressor_start[k] + model.boiler_on[k] - 1
            )
            # Each step the tank comes on in is such a block - the same plans,
            # but in the solver's relaxation the product above let a tenth of a
            # run come on with no start at all.
            model.start_exact.add(
                model.tank_start[k] >= model.boiler_on[k] - previous_on
            )

            if not may_begin[k]:
                model.tank_start[k].fix(0.0)

        # A DHW run is finished in one block, never resumed after the zone
        # within the same compressor run (user rule): tank_in_run marks that
        # the run has served the tank, held through the zone's steps and let
        # go where the compressor stops, and a hand-over back to the tank needs
        # it clear. plan_tank keeps to this only around the zone it is given;
        # the program also picks plans made around other zone runs, and filled
        # the pause between two of their blocks with the floor - hot water to
        # 40 degC, the floor 45 minutes, hot water on to 48 (real plan, 24 Nov
        # 2026). Continuous: the bounds leave it no other value once the
        # binaries are decided, so _search prices such plans infeasible too.
        # A floor run under way that the tank handed over (space_elapsed_hours
        # 0) has served it already.
        model.tank_in_run = pyo.Var(model.K, bounds=(0.0, 1.0))
        model.tank_once_per_run = pyo.ConstraintList()

        for k in range(num_steps):
            if k == 0:
                previous_in_run = int(
                    data.boiler_on_current
                    or (data.space_on_current and data.space_elapsed_hours == 0.0)
                )
                zone_before = int(data.space_on_current)
            else:
                previous_in_run = model.tank_in_run[k - 1]
                zone_before = model.space_on[k - 1]

            model.tank_once_per_run.add(model.tank_in_run[k] >= model.boiler_on[k])
            model.tank_once_per_run.add(
                model.tank_in_run[k] >= previous_in_run + compressor(model, k) - 1
            )
            model.tank_once_per_run.add(
                model.boiler_on[k] + zone_before + previous_in_run <= 2
            )

        self._add_space_heating(model, data, dt_hours, outdoor_c, held, zone_on)

        model.minimum_runtime = pyo.ConstraintList()

        min_runtime = self.config.compressor_min_runtime_steps

        for start in range(num_steps):
            for k in steps_within(min_runtime * self.config.step_hours, start):
                # A compressor start buys compressor time, and space heating
                # is compressor time: the heat pump serves the zone or the tank
                # from the same machine. Leaving space_on out meant a plan that
                # started on the zone could only satisfy this by heating the
                # tank - two steps of DHW with no target at all, seen in a
                # zone-only scenario.
                #
                # The booster stays in, but for a physical reason rather than
                # the old one. It is resistive and runs with the compressor off,
                # so its time does not protect the compressor from cycling. It
                # is admitted here only because heat_source_constraints already
                # gates it on the tank having reached the heat pump's own limit:
                # where it can run at all, the compressor has nothing left to
                # give and the run is over on the machine's terms, not the
                # planner's. Dropping it made a tank one degree under that limit
                # refuse to start and pay the slack instead.
                model.minimum_runtime.add(
                    compressor(model, k) + model.booster_on[k]
                    >= model.compressor_start[start]
                )

            # The tank's own part of a run lasts as long, also where the zone
            # makes up the rest of the compressor's time: turning the valve to
            # the tank first reheats the loops and plate exchanger to tank
            # temperature (an estimated 0.4-0.5 kWh), a hand-over the plan does
            # not price.
            # Without this, one quarter of hot water tacked onto a zone run met
            # the rule above. The booster counts for the same reason as there.
            previous_tank = (
                int(data.boiler_on_current)
                if start == 0
                else model.boiler_on[start - 1]
            )

            for k in steps_within(min_runtime * self.config.step_hours, start):
                model.minimum_runtime.add(
                    heating(model, k) >= model.boiler_on[start] - previous_tank
                )

            # Likewise a run the zone starts serves the zone its own minimum
            # runtime (MPCConfig.zone_min_runtime_steps) - a rule, not
            # physics: priced alone, a quarter hour on the floor ahead of a hot
            # water run came out level with starting on the tank (real plan, 1
            # Nov 2026: 0.07 ct, within the solver's gap), half an hour within
            # 1 ct of an hour (14 Nov 2026), and the user wants no such run. A
            # zone the tank hands over to may run one.
            if hasattr(model, "space_on"):
                zone_start = (
                    model.compressor_start[start]
                    - model.tank_start[start]
                    + model.tank_handover[start]
                )

                for k in steps_within(
                    self.config.zone_min_runtime_steps * self.config.step_hours, start
                ):
                    model.minimum_runtime.add(model.space_on[k] >= zone_start)

        # A run already heating keeps heating until its minimum runtime has
        # passed. Otherwise the next replan, minutes after the start, can plan it
        # off at step 0 while the heat pump finishes the run anyway - the plan,
        # and anything acting on it, would flip for nothing. Only a compressor
        # run below the heat pump's limit: once the booster has taken over (no
        # compressor time, see MPCInput.compressor_elapsed_hours), or the tank
        # is at that limit - a setpoint set by hand above it - the compressor
        # has nothing left to give and the booster's thermostat ends the run.
        # Forcing it on for a whole minimum runtime pushed a tank near its
        # maximum past the cut-out: no plan at all (real data, 5 Oct: a run set
        # to 60 degC by hand, at 59.5 degC).
        remaining = steps_within(
            min_runtime * self.config.step_hours - data.compressor_elapsed_hours
        )
        at_limit = (
            heat_pump_max_c is not None and initial_temperature >= heat_pump_max_c
        )
        model.running_run = pyo.ConstraintList()

        if (
            data.boiler_on_current
            and data.compressor_elapsed_hours > 0.0
            and not at_limit
        ):
            for k in remaining:
                model.running_run.add(heating(model, k) >= 1)

        # A floor run under way likewise, on the zone (see _zone_held).
        for k, hold in enumerate(self._zone_held(data, tank)):
            if hold:
                model.running_run.add(model.space_on[k] >= 1)

        # The heat pump stays off for heat_pump_min_off_steps after a run ends,
        # and does not start at all until that long after the last real run
        # ended.
        model.minimum_off_time = pyo.ConstraintList()
        min_off = self.config.heat_pump_min_off_steps

        # The compressor likewise, whichever it served: a stop between two
        # floor runs, or a floor run and the tank, is a start the pause buys
        # back at once. Priced alone, a solve stopped at its time limit on the
        # Home Assistant host published a floor run off for one quarter hour
        # and on again (14 Nov 2026), and the user wants no such run, optimal
        # or not. Cooling's own stop to reverse for the tank is no such pause
        # (see _add_space_heating): there the floor's runs alone.
        def running(m: pyo.ConcreteModel, k: int):
            return m.space_on[k] if data.zone_cooling else compressor(m, k)

        # Before the first step (k -1) what runs now: a run under way stopped
        # now is a stop too. Left out, the plan stopped the floor run for the
        # rest of the quarter hour running and started it again the next -
        # off five minutes, the new start's excess heat keeping the room in
        # its band where the run held to its least did not (24 Nov 2026,
        # 14:25 and 14:40).
        # A start the previous plan gave for now likewise, though the
        # compressor has not taken it up yet: the thermostats the blueprint
        # raised ask for heat, and lowered again for a quarter hour they
        # only put the start off. Left out, each solve in the start's quarter
        # hour put it off to the next, near ties, the status off and on again
        # every quarter hour - the start 50 minutes late (27 Nov 2026, 05:15).
        # Its starting cost stays: the start has not happened yet. Wider than
        # an open start (see MPCInput.space_given_hours): where the heat pump
        # stopped ahead of the plan - 20 times in 50 days - none is open, but
        # the plan is still on, and off a quarter hour it would flip alike.
        planned_on = int(
            bool(data.previous_space_on[:1] and data.previous_space_on[0])
            or (
                not data.zone_cooling
                and bool(data.previous_tank_on[:1] and data.previous_tank_on[0])
            )
        )
        now_on = {
            heating: int(data.boiler_on_current),
            running: max(
                planned_on,
                int(data.space_on_current)
                if data.zone_cooling
                else initial_compressor_on,
            ),
        }

        def on(source, k: int):
            return now_on[source] if k < 0 else source(model, k)

        for stop in range(-1, num_steps):
            for offset in range(1, min_off + 1):
                k = stop + offset

                if k >= num_steps:
                    continue

                for source in (heating, running):
                    model.minimum_off_time.add(
                        source(model, k)
                        <= 1 - (on(source, stop) - on(source, stop + 1))
                    )

        if not data.boiler_on_current:
            for k in steps_within(
                min_off * self.config.step_hours - data.idle_elapsed_hours
            ):
                model.minimum_off_time.add(heating(model, k) == 0)

        model.thermal_dynamics = pyo.ConstraintList()

        for k in range(num_steps - 1):
            decay, gain, passive = tank.step(k)

            model.thermal_dynamics.add(
                model.T[k + 1]
                == decay * model.T[k]
                + passive
                + gain * model.q_heat_pump_w[k]
                + gain * model.q_booster_w[k]
            )

        # The heat pump cannot lift the tank past its own limit; above it only
        # the booster heats, never together with the compressor (real data: 0 Hz
        # throughout). Both identified from booster runs (see
        # BoilerThermalIdentifier._identify_booster) - until one has been
        # observed, planning stays heat-pump-only and unlimited, as before.
        model.heat_source_constraints = pyo.ConstraintList()
        heat_pump_limit_c = tank.heat_pump_limit_c

        # The tank temperature while each source runs, 0 otherwise: the products
        # T * boiler_on and T * booster_on, linearized exactly for on/off
        # decisions within the step's floor and ceiling (McCormick). The limits
        # below are stated on these - exact for a real plan, and tight in the
        # solver's relaxation. Stated on T itself with a big-M instead, a heat
        # pump at a fraction of 'on' could heat past its limit there, so the
        # relaxation never needed the dearer booster: its bound stayed near 0
        # against a real optimum of 0.45 EUR, and a booster day took half a
        # minute to prove - the booster decisions being the hard part.
        model.heat_pump_temperature = pyo.Var(model.K)

        def add_product(running_c, decision, k: int) -> None:
            for bound in (
                running_c <= t_ceiling[k] * decision,
                running_c >= t_floor[k] * decision,
                running_c <= model.T[k] - t_floor[k] * (1 - decision),
                running_c >= model.T[k] - t_ceiling[k] * (1 - decision),
            ):
                model.heat_source_constraints.add(bound)

        # Where a heat pump run ends, in step k (on[k] - on[k + 1] +
        # tank_start[k + 1], 0 or 1 in a real plan, see the rule for a run's
        # full steps below), the booster may take over in that step or from the
        # next: once.
        model.handover_in = pyo.Var(model.K, bounds=(0.0, 1.0))
        model.handover_next = pyo.Var(model.K, bounds=(0.0, 1.0))

        for k in range(num_steps):
            ends = (
                model.boiler_on[k] - model.boiler_on[k + 1] + model.tank_start[k + 1]
                if k + 1 < num_steps
                else model.boiler_on[k]
            )
            model.heat_source_constraints.add(
                model.handover_in[k] + model.handover_next[k] <= ends
            )

        def busy(k: int):
            """The part of step k the tank's sources run. A heat pump starting
            in it runs longer than its heat alone says: the ramp's shortfall
            (see _ramp_fraction) is time, not heat. Only used where the booster
            may run."""

            return (
                model.q_heat_pump_w[k] / heat_w[k]
                + (1.0 - tank.ramp[k]) * (model.tank_start[k] - model.tank_handover[k])
                + model.q_booster_w[k] / booster_heat_w
            )

        for k in range(num_steps):
            on = model.boiler_on[k]

            # What this step can deliver: full output, less the part of it the
            # compressor spends coming up to speed if it starts here (see
            # _ramp_fraction).
            available = heat_w[k] * (
                on
                - (1.0 - tank.ramp[k]) * (model.tank_start[k] - model.tank_handover[k])
            )

            model.heat_source_constraints.add(model.q_heat_pump_w[k] <= available)
            add_product(model.heat_pump_temperature[k], on, k)

            # The heat pump runs at its own power until the setpoint and then
            # stops, so a step it still runs after is a full one: only a run's
            # last step is partly used. Otherwise the plan could spread a run's
            # heat over part-used steps to follow the sun, which the heat pump
            # never does. With the minimum runtime this also keeps a run from
            # delivering less than one full step.
            #
            # A run stops after step k where on[k] - on[k + 1] + tank_start[k + 1]
            # is 1, and nowhere else: tank_start marks every block's first
            # step. The same plans as 1 - on[k + 1], but in the
            # solver's relaxation a fraction of 'on' held over many steps then
            # stops only as far as it also starts, and pays for that start
            # (unit commitment's start/stop formulation). On 1 - on[k + 1] the
            # relaxation kept the tank at 0.175 'on' for 15 hours without
            # heating or starting: a bound 0.29 EUR under the plan, and 40 s to
            # prove it.
            if k + 1 < num_steps:
                model.heat_source_constraints.add(
                    model.q_heat_pump_w[k]
                    >= available
                    - heat_w[k]
                    * (
                        model.boiler_on[k]
                        - model.boiler_on[k + 1]
                        + model.tank_start[k + 1]
                    )
                )

            # The heat pump modulates, so it stops exactly at its limit: the tank
            # temperature after a step it runs in - the dynamics below, times on -
            # stays under it. Skipped where the step's ceiling already rules that
            # out.
            if k + 1 < num_steps and t_ceiling[k + 1] > heat_pump_limit_c:
                decay, gain, passive = tank.step(k)
                model.heat_source_constraints.add(
                    decay * model.heat_pump_temperature[k]
                    + passive * on
                    + gain * model.q_heat_pump_w[k]
                    <= heat_pump_limit_c * on
                )

            # Fixed, not merely bounded to zero: a variable the solver can
            # presolve away comes back without a value at all. Also where the
            # ceiling at the step's end shows the tank cannot pass the heat
            # pump's limit by then - the booster could not run there in any plan.
            last = k + 1 == num_steps
            if not tank.booster_allowed[k]:
                model.booster_on[k].fix(0)
                model.q_booster_kw[k].fix(0.0)
                continue

            booster = model.booster_on[k]
            model.heat_source_constraints.add(
                model.q_booster_w[k] <= booster_heat_w * booster
            )
            # One tank, one source at a time: a step the two share is a
            # handover, the heat pump for the part up to its limit and the
            # booster for the rest.
            model.heat_source_constraints.add(busy(k) <= 1)
            # The booster only heats above the heat pump's limit: on its own, a
            # step starts there; sharing one, the heat pump's part reaches it.
            # Each slack is exactly the room between this step's own bound and
            # that edge, so a rule says nothing unless the case it covers holds.
            model.heat_source_constraints.add(
                model.T[k]
                >= heat_pump_max_c
                - max(heat_pump_max_c - t_floor[k], 0.0) * (1 - booster + on)
            )

            # And only as the continuation of a run already heating: the booster
            # takes over from a compressor that cannot lift the tank any further,
            # it never starts a DHW run by itself. As a flow: a booster run goes
            # on from itself or begins where a heat pump run ends - in that run's
            # last step or the one after - and each run hands over once. Stated
            # as following any heating step, the booster counted as its own
            # predecessor, and in the solver's relaxation a heat pump run 0.19
            # 'on' grew into a booster 0.78 'on' without a start of its own.
            if k == 0:
                previous = float(data.boiler_on_current)
            else:
                previous = model.booster_on[k - 1] + model.handover_next[k - 1]
            model.heat_source_constraints.add(
                booster <= previous + model.handover_in[k]
            )

            # Both sources heat until their setpoint, so a step the booster runs
            # in on its own follows one with no idle time left - the run is one
            # piece, as it really is.
            if k > 0:
                model.heat_source_constraints.add(busy(k - 1) >= booster - on)

            if last:
                continue

            decay, gain, passive = tank.step(k)
            model.heat_source_constraints.add(
                decay * model.heat_pump_temperature[k]
                + passive * on
                + gain * model.q_heat_pump_w[k]
                >= heat_pump_limit_c * on
                - max(heat_pump_limit_c - decay * t_floor[k] - passive, 0.0)
                * (1 - booster)
            )
            # The tank's thermostat cuts the booster out at the boiler's maximum.
            model.heat_source_constraints.add(
                model.T[k + 1]
                <= max_tank_c + max(t_ceiling[k + 1] - max_tank_c, 0.0) * (1 - booster)
            )
            # Once it has taken over, the compressor run is over.
            model.heat_source_constraints.add(model.boiler_on[k + 1] + booster <= 1)

        # A run's steps before its last are full, so a run cannot reach a step
        # its own heat would lift the tank past that step's ceiling at, even
        # from the tank unheated: the heat pump heats the tank at step k only
        # if a run that can still be on there started since (-1 being the run
        # under way). Every real plan meets this already; it is here for the
        # solver's relaxation, where a tenth of 'on' held for five hours - a
        # run the tank could never take - otherwise came with a tenth of one
        # start (unit commitment's maximum up time).
        run_starts = ([-1] if data.boiler_on_current else []) + list(range(num_steps))
        reaching: list[list[int]] = [[] for _ in range(num_steps)]

        for j in run_starts:
            rise_k = 0.0

            for k in range(max(j, 0), num_steps):
                if rise_k > t_ceiling[k] - t_floor[k] + 1e-6:
                    break

                reaching[k].append(j)
                decay, gain, _ = tank.step(k)
                ramp = tank.ramp[k] if k == j else 1.0
                rise_k = decay * rise_k + gain * heat_w[k] * ramp

        model.run_length = pyo.ConstraintList()

        for k in range(num_steps):
            model.run_length.add(
                model.boiler_on[k]
                <= sum(1 if j < 0 else model.tank_start[j] for j in reaching[k])
            )

        # Heat above the heat pump's limit can only come from the booster: the
        # tank's excess over that limit at any step is at most what it held at
        # the start plus the booster heat put in since - losses and taps only
        # lower it. Every real plan meets this already; it is here for the
        # solver's relaxation, where a heat pump at a small fraction of 'on' in
        # every step could otherwise heat past its limit a little at a time
        # and never need the booster at all (real data: a lower bound of 0.39
        # EUR against a 0.81 EUR legionella plan, and 30 s without proving it).
        if booster_possible:
            heat_capacity_j_per_k = water_j_per_k(self.thermal_model.volume_l)
            # In kelvin of the tank's: in joules the row's coefficients ran to
            # 1e6 and its bound to 5e7, far from the rest of the model's.
            booster_k = 0.0

            for k in range(num_steps - 1):
                booster_k = (
                    booster_k
                    + model.q_booster_w[k]
                    * dt_hours[k]
                    * 3600.0
                    / heat_capacity_j_per_k
                )

                if t_ceiling[k + 1] > heat_pump_limit_c:
                    model.heat_source_constraints.add(
                        model.T[k + 1] - heat_pump_limit_c
                        <= max(initial_temperature - heat_pump_limit_c, 0.0) + booster_k
                    )

        # A target the tank cannot hold without heating needs a run: if even the
        # hottest the tank can be at step m, left unheated, has cooled below
        # the target by step k, something heats in between - the tank already
        # heating at m, or a tank block that begins after it (tank_start, on a
        # start or handed over from the zone): the booster only takes one
        # over. Stated for the latest such m, the
        # strongest. Every real plan meets this already; in the solver's
        # relaxation a heat pump a little 'on' in every step otherwise heated
        # without ever paying for a start (real data: 0.25 starts against the 2
        # a legionella plan really makes), and with any start or the zone
        # counted, a zone run met it in place of the tank's own (a lower bound
        # one start short on a day with both).
        model.run_needed = pyo.ConstraintList()
        # The tank is linear, so its excess over the unheated trajectory only
        # decays: left alone from x at step m, it is t_floor[k] + (x -
        # t_floor[m]) * kept[k] / kept[m] at step k.
        kept = np.cumprod([1.0] + [tank.step(j)[0] for j in range(num_steps - 1)])

        for k in range(1, num_steps):
            target = min(float(target_c[k]), t_ceiling[k])

            if target <= t_floor[k]:
                continue

            for m in range(k - 1, -1, -1):
                cooled_c = t_floor[k] + (t_ceiling[m] - t_floor[m]) * kept[k] / kept[m]

                if cooled_c < target:
                    # Or the plan misses the target: unheated, by at least this.
                    model.run_needed.add(
                        sum(model.tank_start[j] for j in range(m + 1, k))
                        + model.tank_heating[m]
                        + model.slack[k] / (target - cooled_c)
                        >= 1
                    )
                    break

        # The same from the tank as it is now, the strongest of them: a tank
        # that cannot hold the first target it would miss from its present
        # temperature needs a tank block that begins before it, unless the
        # tank heats now (the booster only takes over a run). The rule
        # above starts
        # from the hottest the tank could be, so it only asks for heating
        # shortly before the target, and the relaxation met it with a little of
        # 'on' spread over many steps (real data, 8 Oct 2026: 0.34 starts
        # against the 1 the plan makes, a lower bound of 0.48 EUR against 0.70).
        if not data.boiler_on_current:
            cooled = unheated(initial_temperature)

            for k in range(1, num_steps):
                target = min(float(target_c[k]), t_ceiling[k])

                if target > t_floor[k] and cooled[k] < target:
                    model.run_needed.add(
                        sum(model.tank_start[j] for j in range(k))
                        + model.slack[k] / (target - cooled[k])
                        >= 1
                    )
                    break

            # Every target the tank misses unheated comes after a run, and so
            # with the run's overshoot (see required). In the solver's
            # relaxation a run a fraction 'on' owed only that fraction of it: a
            # tank heated 0.3 kWh short of any real plan's on real data.
            for k in range(1, num_steps):
                target = min(float(target_c[k]), t_ceiling[k])

                if target > t_floor[k] and cooled[k] < target:
                    model.ran_constraint.add(
                        model.ran[k] + model.slack[k] / (target - cooled[k]) >= 1
                    )

        # active_power_w[k, s] is the grid draw at step k if solar scenario s
        # comes true: max(0, electrical power - solar). One schedule is shared by
        # all scenarios (the plan cannot know which one will happen; replanning
        # every step corrects course once it does), and only the cost differs
        # between them.
        #
        # The heat pump draws alpha + beta * T (see _power_line_coefficients)
        # for the share u = q / heat_w of the step it runs, so a step draws
        # alpha * u + beta * T * u: beta * T_floor * u for the tank unheated,
        # and beta * (T - T_floor) * u for how much warmer it is.
        # heat_pump_excess_share, (T - T_floor) * u, is held between its
        # McCormick envelopes over the step's range, with T * on the exact
        # product heat_pump_temperature: exact for a full step (u = on) and an
        # idle one (u = 0), loose for a run's partly used first and last steps.
        #
        # What those envelopes cannot see is how much warmer than unheated the
        # tank is, and in the solver's relaxation a fraction of 'on' was
        # priced at the unheated tank: 2.6 against the 3.3 kWh of any real
        # plan, and 40 s to prove one. A balance of the tank itself pins it.
        # Its excess over the unheated trajectory, x = T - T_floor (K), grows
        # only with the heat put in - taps, ambient and the tank now are in
        # that trajectory - as x[k + 1] = a x[k] + b q[k]. So the heat times
        # the step's mean excess is
        #     q[k] (x[k] + b q[k] / 2a) = (x[k + 1]^2 - a^2 x[k]^2) / 2ab,
        # the discrete form of x q = d(C x^2 / 2)/dt + UA x^2: heat put into
        # a tank already warmer grows its excess's C x^2 / 2 and makes up what
        # the excess loses. Weighted by the line's slope per unit heat and
        # summed from now (x = 0) it telescopes into x^2 at weights that are
        # not negative - a convex function, held by its tangents - which the
        # steps' beta * (T - T_floor) * u must add up to at every step:
        # exact over the plan, only the split between a run's partly used
        # steps left to the envelopes. With it the relaxation prices heat at
        # the tank it heats: a real day's plan proven in 4 s instead of 44.
        model.heat_pump_excess_share = pyo.Var(model.K, domain=pyo.NonNegativeReals)
        model.heat_pump_power_constraint = pyo.ConstraintList()

        model.S = pyo.RangeSet(0, len(solar_scenarios) - 1)
        model.active_power_kw = pyo.Var(model.K, model.S, domain=pyo.NonNegativeReals)
        model.active_power_w = _watts(model.active_power_kw)

        model.active_power_constraint = pyo.ConstraintList()

        power_lines = tank.power_lines

        # The heat pump's whole draw per step, sun or grid - see _build_objective.
        # Never below zero: the power line is a linear fit, and on inputs far
        # outside what it was fitted on it can dip below zero at a cold tank,
        # which no compressor does.
        model.draw_kw = pyo.Var(model.K, domain=pyo.NonNegativeReals)
        model.draw_w = _watts(model.draw_kw)

        start_power_w = self.cop_model.start_step_power_w if self.cop_model else 0.0
        model.start_temperature = pyo.Var(model.K)

        for k in range(num_steps):
            share = model.q_heat_pump_w[k] / heat_w[k]
            excess_share = model.heat_pump_excess_share[k]
            # (T - T_floor) * on, exact like heat_pump_temperature.
            excess_on = model.heat_pump_temperature[k] - t_floor[k] * model.boiler_on[k]
            range_k = t_ceiling[k] - t_floor[k]

            for bound in (
                excess_share >= excess_on - range_k * (model.boiler_on[k] - share),
                excess_share <= range_k * share,
                excess_share <= excess_on,
            ):
                model.heat_pump_power_constraint.add(bound)

        # The tangents of x^2 (EXCESS_TANGENT_SPACING_K apart) and, per step,
        # how far the steps so far book more than the balance above asks of
        # them: never less than nothing. In Wh, where its coefficients stay
        # near 1. The weights are beta / heat_w per step, held where they rise
        # faster than the excess decays (an evening cooling down) to a rate it
        # does, the convex bound's condition - a weaker bound there, never a
        # wrong one, and none where the line does not rise with T at all - a
        # flat fallback without a COP model. x is T - T_floor itself, not a
        # balance of its own: a second chain of dynamics beside T's, driven by
        # the same heat, had the solver's presolve cut off the optimal plan.
        if any(beta > 0.0 for _, beta in power_lines):
            model.excess_squared_k2 = pyo.Var(model.K, domain=pyo.NonNegativeReals)
            model.excess_surplus_wh = pyo.Var(model.K, domain=pyo.NonNegativeReals)
            model.excess_constraint = pyo.ConstraintList()

            # Nothing heated yet: no excess - and its square fixed too, which the
            # tangents only bound from below and the first step's balance takes
            # away, so a free one booked a surplus out of nothing.
            model.excess_squared_k2[0].fix(0.0)
            model.excess_surplus_wh[0].fix(0.0)
            weight_wh_per_k2 = math.inf

            for k in range(1, num_steps):
                for point_k in np.arange(
                    0.0,
                    t_ceiling[k] - t_floor[k] + EXCESS_TANGENT_SPACING_K,
                    EXCESS_TANGENT_SPACING_K,
                ):
                    model.excess_constraint.add(
                        model.excess_squared_k2[k]
                        >= 2.0 * point_k * (model.T[k] - t_floor[k]) - point_k**2
                    )

            for k in range(num_steps - 1):
                decay, rise_k_per_w, _ = tank.step(k)
                weight_wh_per_k2 = min(
                    max(power_lines[k][1], 0.0)
                    / heat_w[k]
                    * dt_hours[k]
                    / (2.0 * decay * rise_k_per_w),
                    weight_wh_per_k2 / decay**2,
                )
                # The step's heat times its mean excess: the heat pump's as the
                # envelopes book it (heat_w * (T - T_floor) * u, its own rise in
                # full: q^2 <= heat_w * q), the booster's - which raises x too -
                # at the most it can be, the step's ceiling; against the
                # balance's x[k + 1]^2 - a^2 x[k]^2.
                booster_excess_k = t_ceiling[k] - t_floor[k]
                booster_excess_k += (
                    rise_k_per_w * (booster_heat_w or 0.0) / (2.0 * decay)
                )
                booked_wh = (
                    weight_wh_per_k2
                    * 2.0
                    * decay
                    * rise_k_per_w
                    * (
                        heat_w[k] * model.heat_pump_excess_share[k]
                        + rise_k_per_w
                        * heat_w[k]
                        / (2.0 * decay)
                        * model.q_heat_pump_w[k]
                        + booster_excess_k * model.q_booster_w[k]
                    )
                )
                model.excess_constraint.add(
                    model.excess_surplus_wh[k + 1]
                    == model.excess_surplus_wh[k]
                    + booked_wh
                    - weight_wh_per_k2
                    * (
                        model.excess_squared_k2[k + 1]
                        - decay**2 * model.excess_squared_k2[k]
                    )
                )

        for k in range(num_steps):
            alpha, beta = power_lines[k]
            share = model.q_heat_pump_w[k] / heat_w[k]
            heat_pump_power_w = alpha * share + beta * (
                t_floor[k] * share + model.heat_pump_excess_share[k]
            )
            # A run under way, its power still rising, as draw_w.
            heat_pump_power_w = tank.power_share[k] * heat_pump_power_w

            # A run's first step draws its measured power (see
            # HeatPumpCOPModel.start_step_power_w) in place of the power line
            # over the ramp's share of the step, at the tank it starts from:
            # T * start, exact for the binaries. That power hardly follows the
            # tank (real data, 122 cold starts Jun-Oct 2026: 7 W/K, flat 699 W
            # within 51 W). Taken at the tank unheated instead, a later run's
            # start was charged the line's rise from there - the tank a day
            # after a run 3 against 25 degC, +370 W - and the plan opened it
            # with a quarter hour on the floor (real plan, 1 Nov 2026). A
            # hand-over from the zone runs on the power line.
            if start_power_w:
                ramp = tank.ramp[k]
                cold_start = model.tank_start[k] - model.tank_handover[k]
                add_product(model.start_temperature[k], cold_start, k)
                heat_pump_power_w += (
                    start_power_w - ramp * alpha
                ) * cold_start - ramp * beta * model.start_temperature[k]

            # The booster draws more than it heats the tank (see
            # BoilerThermalModel.booster_electrical_w).
            #
            # For a real plan the grid draw is max(0, power - sun) of whichever
            # source runs (never both), for the part of the step it runs, 0 while
            # neither does: a heat pump running only part of a step uses only
            # that part's sun, the rest is exported. Counting the whole step's sun
            # made a partly used step's heat look free up to the sun's power.
            #
            # It is stated as power - sun * running: the same for a real plan, and
            # the tightest linear form in the solver's relaxation, where a
            # fraction of a source may only count on the same fraction of the
            # sun. Setting each
            # source against the whole sun separately let a few percent of both
            # run on it for free there, and the relaxation's bound stayed so far
            # below any real plan that a booster day took up to a minute.
            electrical_w = (
                heat_pump_power_w + self._booster_draw_per_heat * model.q_booster_w[k]
            )
            running = model.q_heat_pump_w[k] / heat_w[k]
            if booster_heat_w:
                running = running + model.q_booster_w[k] / booster_heat_w

            # Space heating draws through the same compressor. Its efficiency
            # is a per-step constant rather than a line in the zone's
            # temperature: the supply temperature a floor circuit runs at is
            # set by the weather compensation curve, not by the room, so there
            # is no tank-like relationship to follow here - and fitting one
            # would need the heating COP model a heating season has to produce.
            #
            # Cooling moves heat the other way, so its magnitude is what draws.
            if hasattr(model, "q_space_w"):
                moved_w = model.space_sign * model.q_space_w[k]
                electrical_w = electrical_w + (
                    model.space_power_w[k]
                    if hasattr(model, "space_power_w")
                    else moved_w / model.space_cop[k]
                )
                running = running + moved_w / self._heat_w

            # Paid to draw, the plan would book any draw above it: held to it.
            if tank.export_price[k] < 0.0:
                model.draw_kw[k].domain = pyo.Reals
                model.active_power_constraint.add(model.draw_w[k] == electrical_w)
            else:
                model.active_power_constraint.add(model.draw_w[k] >= electrical_w)

            for s, (_, solar_w) in enumerate(solar_scenarios):
                solar_available_w = max(0.0, float(solar_w[k]))

                model.active_power_constraint.add(
                    model.active_power_w[k, s]
                    >= electrical_w - solar_available_w * running
                )

        # Heat left in the tank when the horizon ends has no value here, so the
        # plan heats only as far as the targets it can see need. A value priced
        # as the grid heat it would save later made the plan fill a run's last,
        # mostly grid-powered step for less than a cent (real data: 51 instead of
        # 46 degC ahead of a 45 degC target) - while this household's runs
        # mostly have sun, so later heat is rarely pure grid heat. Heat needed
        # after tomorrow's targets is planned once it comes within the horizon;
        # surplus sun is not stored for demand beyond it.
        import_price, export_price = self.prices(data)
        # A start given for now but not taken up yet counts as made: put off,
        # it costs another. Free to put off, any later hour a cent cheaper
        # took it back: the zone went on and off three times in two hours (1
        # Jan 2027). Given on the zone, the tank may take the compressor over
        # (see _zone_held).
        put_off = 0
        if data.tank_given_hours is not None:
            put_off = 1 - model.boiler_on[0]
        elif data.space_given_hours is not None:
            put_off = 1 - compressor(model, 0)

        model.objective = pyo.Objective(
            expr=self._build_objective(
                model,
                dt_hours,
                [weight for weight, _ in solar_scenarios],
                import_price,
                export_price,
            )
            + self.config.weight_switching * put_off,
            sense=pyo.minimize,
        )

        model.dt_hours = dt_hours
        model.t_floor = t_floor
        model.tank = tank
        model.mpc_scenario_weights = [weight for weight, _ in solar_scenarios]

        return model

    @property
    def _booster_draw_per_heat(self) -> float:
        """Electrical W drawn per W of booster heat: its identified draw over
        its heat (see BoilerThermalModel.booster_electrical_w), 1 without it."""

        model = self.thermal_model

        if not model.booster_electrical_w or not model.booster_heat_w:
            return 1.0

        return model.booster_electrical_w / model.booster_heat_w

    @property
    def _heat_w(self) -> float:
        """The heat the compressor delivers once it is up to speed (W; at an
        outdoor temperature see _heat_at). The calorimetric measurement where
        runs have shown it, the ODE's own fitted constant otherwise - that one
        is an average over whole runs, including their ramp, so it understates
        a running compressor.
        """

        return self.thermal_model.q_in_steady_w or self.thermal_model.q_in_nominal_w

    def _heat_at(self, outdoor_c: float | None) -> float:
        """See BoilerThermalModel.heat_at."""

        return self.thermal_model.heat_at(self.cop_model, outdoor_c)

    def _initial_temperature(self, data: MPCInput) -> float:
        """The tank the plan starts from now (deg C) - its first step runs from
        now (see MPCInput.first_step_hours): mixed from its sensors (see
        BoilerThermalModel.mixed_temperature), or while a DHW run is under way
        the tank mixed just before it began plus the heat the run has put in
        since, less the standing loss - as its calorimetry measured it (see
        MPCInput.run_heat_j), or without that the same ramp and heat input the
        plan runs on. The sensors lag that heat while the tank is heating (real
        data, 28 Sep: 42.0/41.5 degC half an hour into a run, 41.0 mixed,
        against 44 degC by the run's own heat balance), and a plan started
        from them saw the run go on a quarter hour longer than it did. Taps
        during the run are not known and left out. At most the heat pump's
        own limit: beyond it the booster, not this estimate, takes over."""

        heated_c = self.run_temperature(
            data, data.compressor_elapsed_hours, data.run_heat_j
        )

        if heated_c is not None:
            return heated_c

        return self.thermal_model.mixed_temperature(
            data.current_temp_top,
            data.current_temp_bottom,
            data.ambient_temperature,
            data.current_stratification_k,
        )

    def run_temperature(
        self, data: MPCInput, elapsed_hours: float, heat_j: float | None = None
    ) -> float | None:
        """The tank elapsed_hours into the DHW run under way (deg C) by the
        run's heat balance (see _initial_temperature), None without such a
        run or the tank before it. heat_j is the heat the run's calorimetry
        measured going in by then (J); None takes the plan's own ramp and heat
        input. The plan's ran 2-4 K warmer than the measured heat over a run
        whose compressor came up slower than its ramp (21 Oct 2026)."""

        if (
            not data.boiler_on_current
            or data.run_start_temp_top is None
            or data.run_start_temp_bottom is None
            or data.compressor_elapsed_hours <= 0.0
        ):
            return None

        start_c = self.thermal_model.mixed_temperature(
            data.run_start_temp_top,
            data.run_start_temp_bottom,
            data.run_start_ambient_c
            if data.run_start_ambient_c is not None
            else data.ambient_temperature,
            data.run_start_stratification_k,
        )
        outdoor_c = (
            data.outdoor_temperature_forecast[0]
            if data.outdoor_temperature_forecast
            else None
        )
        # The mean heat over the time run so far, its ramp included.
        if heat_j is None:
            heat_w = self._heat_at(outdoor_c) * self._ramp_fraction(
                elapsed_hours, outdoor_c
            )
        else:
            heat_w = heat_j / max(elapsed_hours * 3600.0, 1.0)
        a_d, b_d = discretize_zoh(
            *lumped_tank_state_space(
                self.thermal_model.volume_l,
                self.thermal_model.ua_w_per_k,
            ),
            elapsed_hours * 3600.0,
        )
        estimate_c = float(
            a_d[0, 0] * start_c
            + b_d[0, 0] * float(data.ambient_temperature)
            + b_d[0, 1] * heat_w
        )
        limit_c = self.thermal_model.heat_pump_max_tank_temperature_c

        return min(estimate_c, limit_c) if limit_c is not None else estimate_c

    def sensor_temperatures(
        self, data: MPCInput, result: MPCResult
    ) -> tuple[tuple[float, ...], tuple[float, ...]]:
        """The tank's top and bottom sensors along the plan (deg C, see
        physics.tank_sensor_temperatures): the plan's tank, its hot water
        cooling on the standing loss and stirred to the tank's temperature by
        each run. From the hot water the sensors read now, or through a run
        under way the tank itself, which it stirs. Empty without a
        thermocline identified or the mains temperature.

        The hot water read from both sensors, not the top alone: where the
        front had passed the top, the top put it too cold and the bottom 2 K
        too warm an hour on (replayed with the tap forecast from every second
        hour, Sep - Oct 2026, 480 starts), 0.3 K reading both. An hour on the
        sensors are 0.9 K off, six hours on 2.5 (top) and 3.6 K (bottom), as
        the forecast's draws fall at other times than the real ones; the
        sensors held as they are, 4.4 and 7.5 K."""

        model = self.thermal_model
        mains_c = data.mains_water_temperature

        if model.thermocline_width_l is None or mains_c is None:
            return (), ()

        tank_c = np.asarray(result.temperatures, dtype=float)
        hottest_c = model.max_tank_temperature_c or DEFAULT_MAX_TANK_TEMPERATURE_C
        lowest_c = max(float(data.current_temp_top), float(tank_c[0]))

        def misfit(hot_c: float) -> float:
            top_c, bottom_c = tank_sensor_temperatures(model, hot_c, tank_c[0], mains_c)

            return float(
                (top_c - data.current_temp_top) ** 2
                + (bottom_c - data.current_temp_bottom) ** 2
            )

        a, b = lumped_tank_state_space(model.volume_l, model.ua_w_per_k)

        def coasted(hot: float, hours: float) -> float:
            a_d, b_d = discretize_zoh(a, b, hours * 3600.0)
            return float(a_d[0, 0] * hot + b_d[0, 0] * data.ambient_temperature)

        # Through a rest the hot water is what the last run stirred the tank
        # to, cooled since on the standing loss (see MPCInput.hot_water_c):
        # with it both sensors give the front's place and thickness, as a
        # draw left it (see tank_front), and the plan's sensors start where
        # they read. Conduction thickens that front (see
        # FRONT_DIFFUSIVITY_L2_PER_H) - an emptied tank's sensors, both in its
        # cold side, warm from the hot water above them - until a run stirs it
        # away.
        front = None

        if not data.boiler_on_current and data.hot_water_c is not None:
            hot_now = max(
                coasted(data.hot_water_c, data.idle_elapsed_hours),
                float(data.current_temp_top),
            )
            front = tank_front(
                model, hot_now, data.current_temp_top, data.current_temp_bottom, mains_c
            )

        if data.boiler_on_current or lowest_c >= hottest_c:
            start_c = float(tank_c[0]) if data.boiler_on_current else lowest_c
        else:
            start_c = float(
                minimize_scalar(
                    misfit, bounds=(lowest_c, hottest_c), method="bounded"
                ).x
            )

        hours = [
            data.first_step_hours
            if k == 0 and data.first_step_hours is not None
            else self.config.step_hours
            for k in range(len(tank_c) - 1)
        ]

        def hot_from(hot: float) -> np.ndarray:
            hot_c = [hot]

            for k, step_hours in enumerate(hours):
                hot_c.append(
                    float(tank_c[k + 1])
                    if result.schedule[k]
                    else max(coasted(hot_c[-1], step_hours), float(tank_c[k + 1]))
                )

            return np.array(hot_c)

        hot_c = hot_from(start_c)
        mixed_c = tank_c
        width_l = float(model.thermocline_width_l)

        if front is not None:
            elapsed_h = np.concatenate([[0.0], np.cumsum(hours)])
            # Until the first run, which stirs it.
            stirred = next((k + 1 for k, on in enumerate(result.schedule) if on), None)
            rest = np.arange(len(tank_c)) < (stirred or len(tank_c))
            # Only draws move the front: what the plan's tank loses beyond its
            # standing loss, mains water in for hot. The cold water is held at
            # the mains (see FRONT_DIFFUSIVITY_L2_PER_H).
            drawn_k = [
                coasted(tank_c[k], step_hours) - tank_c[k + 1]
                for k, step_hours in enumerate(hours)
            ]
            front_hot_c = hot_from(hot_now)
            span_k = front_hot_c - mains_c
            cold_share = (hot_now - front[0]) / span_k[0] + np.concatenate(
                [[0.0], np.cumsum(drawn_k / span_k[:-1])]
            )

            hot_c = np.where(rest, front_hot_c, hot_c)
            mixed_c = np.where(rest, front_hot_c - cold_share * span_k, tank_c)
            width_l = np.where(
                rest,
                np.sqrt(front[1] ** 2 + 2.0 * FRONT_DIFFUSIVITY_L2_PER_H * elapsed_h),
                width_l,
            )

        top_c, bottom_c = tank_sensor_temperatures(
            model, hot_c, mixed_c, mains_c, width_l
        )

        return tuple(top_c.tolist()), tuple(bottom_c.tolist())

    def _ramp_fraction(self, dt_hours: float, outdoor_c: float | None) -> float:
        """Share of _heat_at a step delivers when the compressor starts in it.

        A compressor rising linearly to full output over its ramp delivers half
        of it while still rising, so a step shorter than the ramp carries
        dt / 2T of it and a longer one all but T / 2T of its own length. 1
        without an identified ramp, which is the constant-output model this
        replaced.
        """

        return self._ramp_share(dt_hours, self._ramp_seconds(outdoor_c))

    def _ramp_seconds(
        self, outdoor_c: float | None, start_defrost: bool = True
    ) -> float | None:
        """How long a starting compressor takes to its heat (s), see
        _ramp_fraction and BoilerThermalModel.ramp_seconds_at."""

        return self.thermal_model.ramp_seconds_at(
            self.cop_model, outdoor_c, start_defrost
        )

    @staticmethod
    def _ramp_share(dt_hours: float, ramp_seconds: float | None) -> float:
        """See _ramp_fraction: the share of a step's heat a compressor
        starting in it delivers, over a ramp of ramp_seconds."""

        if not ramp_seconds:
            return 1.0

        dt_seconds = dt_hours * 3600.0

        if dt_seconds <= ramp_seconds:
            return dt_seconds / (2.0 * ramp_seconds)

        return 1.0 - ramp_seconds / (2.0 * dt_seconds)

    def _power_line_coefficients(self, T_outdoor: float | None) -> tuple[float, float]:
        """Coefficients (alpha, beta) of a linear approximation
        electrical_power_w[k] = alpha + beta * T for step k, where T stands
        for the MPC's own tank temperature at that step (model.T[k]).

        The true relationship (via HeatPumpCOPModel.cop(), a ratio of
        temperatures) is concave in T, not linear - and a concave function
        cannot be represented by inequality "tangent cut" constraints under
        minimization the way a convex one can (tangent lines of a concave
        function are upper bounds; minimizing gives the solver no pressure
        to rise to meet them, so it would just drive the variable to 0
        instead of the true curve). Representing it exactly would need a
        real piecewise-linear formulation (SOS2 or binary-selected
        segments), adding real complexity. Real data on this installation
        confirmed electrical power is very close to linear in supply
        temperature over a DHW cycle's normal active-heating range
        (HeatPumpCOPModel.POWER_FIT_T_LOW_C to ...HIGH_C) - so a single
        secant line through the two ends of that range is an adequate, much
        simpler stand-in, and (being a genuine straight line, not a bound)
        is usable directly inside the objective, exactly as used for
        reporting (see _extract_result) - the same numbers the optimizer
        actually costs with are the ones shown.

        Q_th at each reference point comes from the calibrated
        q_th_at_power_fit_low_w/high_w (a line fitted to real calorimetric
        thermal output so it reproduces measured electrical power - see
        HeatPumpCOPIdentifier._fit_q_th_line()), not BoilerThermalModel's fixed
        q_in_nominal_w: real data confirmed Q_th is not constant across a
        compressor run (it rises from a low start, peaks mid-cycle, then
        falls as the compressor modulates down approaching setpoint), and
        q_in_nominal_w - the mean over whole runs, ramp included -
        understated real electrical draw through the
        middle of a cycle by using a constant well below the true mid-cycle
        Q_th.

        T[k] (rather than a single fixed reference temperature) is what
        this line is ultimately evaluated against: the heat pump's actual
        supply temperature physically tracks the tank it is currently
        charging (it must stay hotter to keep pushing heat in), which is
        exactly what T[k] represents, already decision-consistent with the
        rest of the model. The margin between T[k] and the real supply
        temperature is the plate exchanger's approach measured on the boiler's
        own runs (BoilerThermalModel.supply_margin_k; 0 where not measured).
        POWER_FIT_T_LOW_C/HIGH_C are real T_supply values
        (q_th_at_power_fit_low_w/high_w are that fitted line evaluated at
        those *real* T_supply values - see
        HeatPumpCOPIdentifier._fit_q_th_line()), so COP is evaluated directly
        at those values, with no margin added there - the margin only enters
        when re-expressing the resulting (T_supply -> power) line in T[k]
        terms below (T_supply = T[k] + margin, so T[k] = T_supply - margin
        at each reference point); adding it a second time inside the COP
        evaluation itself would evaluate COP at an unrealistically hot,
        never-measured T_supply, understating COP and so overstating power.

        Falls back to (boiler_electrical_power_w, 0.0) - flat, independent
        of T - when no calibrated model or outdoor-temperature forecast
        exists for this step.
        """

        if self.cop_model is None or T_outdoor is None:
            return self.config.boiler_electrical_power_w, 0.0

        margin = (self.thermal_model.supply_margin_k or 0.0) + self._half_step_rise_k

        power_low, power_high = map(
            float, self.cop_model.planned_power_at_reference_points(T_outdoor)
        )

        fit_range_c = (
            HeatPumpCOPModel.POWER_FIT_T_HIGH_C - HeatPumpCOPModel.POWER_FIT_T_LOW_C
        )
        beta = (power_high - power_low) / fit_range_c

        # power_low is valid at real T_supply=POWER_FIT_T_LOW_C, i.e. at
        # T[k] = POWER_FIT_T_LOW_C - margin (since T_supply = T[k] +
        # margin) - alpha must be anchored there, not at
        # POWER_FIT_T_LOW_C itself, for the line to be correct in T[k]
        # terms (beta is unaffected: margin is a constant shift common to
        # both endpoints, so it cancels out of their difference).
        t_k_low = HeatPumpCOPModel.POWER_FIT_T_LOW_C - margin
        alpha = power_low - beta * t_k_low

        return alpha, beta

    @property
    def _half_step_rise_k(self) -> float:
        """Half the rise of the tank over a step the heat pump runs through
        (K). T[k] is the tank at the start of the step, but the supply follows
        the tank as it warms, so the step draws as at its middle - the point
        the supply margin is measured against (see
        BoilerThermalIdentifier._identify_supply_margin). 0 without a measured
        margin."""

        if self.thermal_model.supply_margin_k is None:
            return 0.0

        return (
            self._heat_w
            * self.config.step_hours
            * 3600.0
            / (2.0 * water_j_per_k(self.thermal_model.volume_l))
        )

    # Typical floor-heating supply temperature. Space heating runs the
    # compressor far below a DHW cycle, which is most of why its efficiency
    # differs - see HeatPumpCOPIdentifier, where each mode gets its own fit.
    # Used only to evaluate a calibrated COP at a representative operating
    # point; a temperature-dependent line like the boiler's would need the
    # heating COP model that only a heating season can produce.
    SPACE_HEATING_SUPPLY_C = 35.0

    def _space_cop(self, outdoor_c: float | None, cooling: bool = False) -> float:
        """Coefficient of performance for the zone at one step: the heat moved
        per unit of electricity, taken from the water while cooling."""

        cop_model = self.space_cop_model or (None if cooling else self.cop_model)

        if cop_model is None or outdoor_c is None:
            # Same fallback the tank uses: a flat electrical assumption over
            # its nominal heat output.
            return self._heat_w / max(self.config.boiler_electrical_power_w, 1.0)

        # At the supply the heat pump's own heating curve runs at, once known.
        supply_c = (
            self.floor_circuit_model.supply_c(outdoor_c)
            if self.floor_circuit_model is not None
            else self.SPACE_HEATING_SUPPLY_C
        )

        # At the least heat, where its runs sit (see
        # HeatPumpCOPModel.approach_per_heat_k_per_w).
        heat_w = (
            self.least_heat_w(outdoor_c)
            if self.floor_circuit_model is not None and not cooling
            else None
        )

        return float(cop_model.clamped_cop(outdoor_c, supply_c, heat_w))

    def least_heat_w(
        self,
        outdoor_c: float,
        cooling: bool = False,
        flow_lpm: float | None = None,
        water_c: float | None = None,
    ) -> float:
        """The least heat (W, a magnitude) a zone run of this mode moves at
        this outdoor temperature, at this flow (default the floor circuit's)
        and, cooling, the floor's water at water_c: its mode's COP model's
        (see domain.ecodan.least_heat_w). 0.0 without a floor circuit
        model or the mode's COP model: no least known."""

        circuit = self.floor_circuit_model
        model = self.space_cop_model

        if circuit is None or model is None or model.cooling != cooling:
            return 0.0

        return ecodan.least_heat_w(
            model, outdoor_c, flow_lpm or circuit.flow_lpm, water_c
        )

    def _add_space_heating(
        self,
        model: pyo.ConcreteModel,
        data: MPCInput,
        dt_hours: list[float],
        outdoor_c: Sequence[float] | None,
        held: bool = False,
        zone_on: Sequence[int] | None = None,
    ) -> None:
        """Adds the zone as a second demand on the same compressor, heated or,
        with data.zone_cooling, cooled: the same floor and the same balance,
        with the heat into it negative.

        Without a building model, or without a zone temperature to start from,
        space_on stays fixed at zero and the model is exactly the
        domestic-hot-water one it was before. That is deliberate: the zone's
        dynamics are the one thing here that cannot be guessed at, and planning
        floor runs against a model that cannot predict their effect would be
        worse than not planning them at all (see features/building.py for the
        metrics that decide when it can).
        """

        num_steps = len(dt_hours)
        building = self.building_model

        # The unmeasured slabs are as much a required initial condition as the
        # measured rooms: a plan started with a cold screed is a different plan
        # from one started with a charged one. Missing them means the filter
        # has not run, which is not something to paper over with a guess - the
        # zone is simply not planned, exactly as when no model has been
        # calibrated.
        if not self._zone_planned(data):
            for k in range(num_steps):
                model.space_on[k].fix(0)

            return

        target_c = data.zone_target_temperature
        minimum_c = data.zone_minimum_temperature or None
        maximum_c = data.zone_maximum_temperature or None
        none_w = (0.0,) * num_steps
        internal_gain_w = data.zone_internal_gain_w or none_w
        living_gain_w = data.zone_living_gain_w or none_w
        rest_gain_w = data.zone_rest_gain_w or none_w
        living_air_gain_w = data.zone_living_air_gain_w or none_w
        living_sun_w = data.zone_living_sun_w or none_w
        rest_sun_w = data.zone_rest_sun_w or none_w
        # Only read where the living room's floor lies on the ground.
        ground_c = data.zone_ground_c or none_w

        if building.ua_ground_w_per_k and not data.zone_ground_c:
            raise ValueError(
                "The living room's floor lies on the ground: the plan needs the "
                "ground's temperature (MPCInput.zone_ground_c)."
            )

        zone_outdoor_c = [
            float(outdoor_c[k]) if outdoor_c else float(data.ambient_temperature)
            for k in range(num_steps)
        ]
        # The most heat each step: the compressor's own output at the step's
        # outdoor temperature, as its tank runs measure it at the speed the
        # unit allows there (see BoilerThermalModel.heat_at) - the same
        # compressor, and at the floor's cooler supply no less (real data, Oct-
        # Dec 2026: the floor's most 4.7-5.9 kW at -5 to 0 degC and 6.2-6.8 at
        # 5-10 degC, the tank's 4.9-5.6 and 6.2-6.3). Above the heat the
        # floor's runs moved most the COP model holds (the power within 1% at
        # 5.1-6.5 kW, read in bands of the heat the speed gives - in bands of
        # the measured heat its 0.5 K rise steps sort a low reading low and
        # made it look 20% off), so no range of its own bounds it.
        most_heat_w = [self._heat_at(outdoor) for outdoor in zone_outdoor_c]
        model.space_most_heat_w = most_heat_w
        # Where one bound serves every step.
        max_heat_w = max(most_heat_w)
        cooling = bool(data.zone_cooling)
        # The sign of the heat the zone's mode brings into the floor.
        sign = -1.0 if cooling else 1.0
        model.space_sign = sign

        a, b = zone_state_space(building)
        observation = zone_observation(building)
        num_states = a.shape[0]
        # The loops the plan's runs go through each step (see
        # MPCInput.zone_floor_open, zone_rest_rooms; set below the rollouts).
        area_share = building.living_area_fraction
        floor_open = data.zone_floor_open or (
            ((area_share, 1.0 - area_share),) * num_steps
        )
        initial = np.array([float(t) for t in data.zone_state])

        if len(initial) != num_states:
            raise ValueError(
                f"The zone's state has {len(initial)} values, the building "
                f"model {num_states}: estimate it with this model."
            )

        # The rooms - air, furnishings, internal walls - and the slabs the
        # floor's heat lands in (see BuildingThermalModel).
        model.ZONE_STATES = pyo.RangeSet(0, num_states - 1)
        # The zone's rise above its unheated trajectory (K, see unheated
        # below), the floor's heat's own response: the zone is linear, so its
        # states are that trajectory - every other input rolled out beforehand
        # - plus the rise, exactly. Stated on the states themselves, the rows
        # carried the outdoor, gain and sun terms and the end heat a difference
        # of two sums of some 1e9 J: coefficients from 7e-9 to 2e7 and right-
        # hand sides from 4e-9 to 1e9, on which HiGHS proved dearer plans
        # optimal (real data, 5 Nov 2026).
        model.zone_rise = pyo.Var(model.K, model.ZONE_STATES)
        max_heat_kw = max_heat_w / W_PER_KW
        model.q_space_kw = pyo.Var(
            model.K, bounds=(-max_heat_kw, 0.0) if cooling else (0.0, max_heat_kw)
        )
        model.q_space_w = _watts(model.q_space_kw)
        model.zone_slack = pyo.Var(model.K, domain=pyo.NonNegativeReals)
        model.zone_excess = pyo.Var(model.K, domain=pyo.NonNegativeReals)
        model.zone_discomfort_k = pyo.Var(model.K, domain=pyo.NonNegativeReals)
        model.zone_discomfort_k2 = pyo.Var(model.K, domain=pyo.NonNegativeReals)
        model.zone_excess_k2 = pyo.Var(model.K, domain=pyo.NonNegativeReals)

        model.zone_constraints = pyo.ConstraintList()

        for i in model.ZONE_STATES:
            model.zone_rise[0, i].fix(0.0)

        # Evaluated at a representative floor-circuit supply temperature and
        # the outdoor temperature of each step, so a cold day costs what a cold
        # day costs. Falls back to the flat assumption while no COP model has
        # been calibrated, exactly as the tank does.
        model.space_cop = [
            self._space_cop(float(outdoor_c[k]) if outdoor_c else None, cooling)
            for k in range(num_steps)
        ]

        # A run the zone opens starts the compressor, and the compressor does
        # not move its heat at once: as for the tank (see _ramp_fraction), the
        # step it starts in delivers its heat less the ramp's shortfall (real
        # cooling data, 30 runs: 68% over the first quarter hour, a 530 s
        # linear ramp's 71%). q_space_w stays the heat the heat pump runs at -
        # what its supply, its least heat and its draw follow - so the start
        # step is priced at running power: the ramp costs heat, hardly power
        # (real data: 79% of running power over that quarter). A run the tank
        # hands over carries no ramp: the compressor is already at speed.
        ramp_seconds = (
            self.space_cop_model.start_ramp_seconds
            if self.space_cop_model is not None
            and self.space_cop_model.cooling == cooling
            else 0.0
        )

        # Handed over by hot water, the zone also takes the heat in the water
        # of the heat pump and the pipes it shares with the tank, which flows
        # on into the floor at the tank's temperature rather than cooling where
        # it stands as after a run that stops (see
        # HeatPumpCOPModel.handover_heat_j): in the first step of the run, on
        # top of the compressor's. Cooling hands over to no tank.
        handover_j = (
            self.space_cop_model.handover_heat_j
            if self.space_cop_model is not None and not cooling
            else 0.0
        )

        # What defrosts take back from the floor's water while it heats, as a
        # mean over the running time (see HeatPumpCOPModel.defrost_heat_w):
        # the floor's loss, at the compressor's own draw. Held at its least the
        # compressor does not make it good (24 Nov 2026, 14:15-17:45 at 0-4
        # degC, five defrosts: 9.9 kWh into the floor against 11.0 planned,
        # 2.8 kWh drawn against 2.9). Heating only: cooling's outdoor coil is
        # the condenser.
        defrost_w = [
            self.space_cop_model.defrost_heat_w(
                float(outdoor_c[k]) if outdoor_c else None
            )
            if self.space_cop_model is not None and not cooling
            else 0.0
            for k in range(num_steps)
        ]

        # The heat a hand-over's own defrost takes back, at each step's outdoor
        # temperature (J; see HeatPumpCOPModel.handover_defrosts).
        handover_defrost_j = [
            self.space_cop_model.handover_defrosts(float(outdoor_c[k]))
            * self.space_cop_model.defrost_heat_j
            if self.space_cop_model is not None and not cooling and outdoor_c
            else 0.0
            for k in range(num_steps)
        ]

        def floor_w(k: int):
            """The heat the floor takes in step k (W)."""

            heat_w = model.q_space_w[k] - defrost_w[k] * model.space_on[k]

            if ramp_seconds:
                share = self._ramp_share(dt_hours[k], ramp_seconds)
                heat_w = heat_w - sign * (1.0 - share) * model.space_ramp_w[k]

            if handover_j:
                heat_w = (
                    heat_w
                    + handover_j / (dt_hours[k] * 3600.0) * (model.zone_from_tank[k])
                )

            return heat_w - sum(w * on for w, on in handover_defrost_w[k])

        def both(name: str, a, b):
            """a * b, exact for the binaries."""

            product = pyo.Var(bounds=(0.0, 1.0))
            model.add_component(name, product)

            for bound in (product <= a, product <= b, product >= a + b - 1):
                model.zone_constraints.add(bound)

            return product

        if handover_j or any(handover_defrost_j):
            # space_on * boiler_on the step before, exact for the binaries.
            # Not in the step under way: with no step before it in the plan,
            # its heat would lie above the flat-out rollout below, which bounds
            # every plan - a later hand-over follows a step the zone is off in,
            # and brings less than a step of it.
            model.zone_from_tank = pyo.Var(model.K, bounds=(0.0, 1.0))
            model.zone_from_tank[0].fix(0.0)

            for k in range(1, num_steps):
                for bound in (
                    model.zone_from_tank[k] <= model.space_on[k],
                    model.zone_from_tank[k] <= model.boiler_on[k - 1],
                    model.zone_from_tank[k]
                    >= model.space_on[k] + model.boiler_on[k - 1] - 1,
                ):
                    model.zone_constraints.add(bound)

        # That defrost per step, as (W, on) terms: the part of the time it comes
        # in (see HeatPumpCOPModel.handover_defrost_s) that falls in the step.
        # A run stopped before then keeps the tank's loop heat and does
        # without, and one going on makes up for it - which of the two, or no
        # run, the rooms' need decides. The run hot water hands over in the
        # step under way, or did just before it, by its own time.
        handover_defrost_w: list[list[tuple]] = [[] for _ in range(num_steps)]
        since_h = 0.0 if data.boiler_on_current else data.space_handover_hours
        handovers = []

        if any(handover_defrost_j):
            handovers = [(k, 0.0, model.zone_from_tank[k]) for k in range(1, num_steps)]

            if since_h is not None:
                handovers.append((0, since_h, model.space_on[0]))

        for start, after_h, handed_over in handovers:
            for k in range(start, num_steps):
                if after_h * 3600.0 >= self.space_cop_model.handover_defrost_s[1]:
                    break

                share = self.space_cop_model.handover_defrost_share(
                    after_h, dt_hours[k]
                )
                after_h += dt_hours[k]

                if share and handover_defrost_j[k]:
                    on = (
                        both(
                            f"handed_over_{start}_on_{k}",
                            handed_over,
                            model.space_on[k],
                        )
                        if k > start
                        else handed_over
                    )
                    loss_w = handover_defrost_j[k] / (dt_hours[k] * 3600.0)
                    handover_defrost_w[k].append((share * loss_w, on))

        if ramp_seconds:
            # |Q| * (the zone starts the compressor), exact: the start is 0 or 1
            # wherever the binaries are, and the heat bounded by the compressor.
            model.space_ramp_kw = pyo.Var(model.K, bounds=(0.0, max_heat_kw))
            model.space_ramp_w = _watts(model.space_ramp_kw)

            for k in range(num_steps):
                zone_start = (
                    model.compressor_start[k]
                    - model.tank_start[k]
                    + model.tank_handover[k]
                )
                moved_w = sign * model.q_space_w[k]

                for bound in (
                    model.space_ramp_w[k] <= max_heat_w * zone_start,
                    model.space_ramp_w[k] <= moved_w,
                    model.space_ramp_w[k] >= moved_w - max_heat_w * (1 - zone_start),
                ):
                    model.zone_constraints.add(bound)

        discretized: dict[float, tuple[np.ndarray, np.ndarray]] = {}
        # The envelope step by step where it follows the day's outdoor
        # temperature (see MPCInput.zone_envelope_w_per_k), else the model's.
        schedule = (
            ScheduledSystem(
                lambda ua: zone_state_space(building, ua),
                np.asarray(data.zone_envelope_w_per_k, dtype=float),
            )
            if data.zone_envelope_w_per_k
            else None
        )

        def zone_step(k: int) -> tuple[np.ndarray, np.ndarray]:
            """The zone's discrete (A, B) over step k."""

            hours = dt_hours[k]

            if schedule is not None:
                return schedule.discrete(k, hours * 3600.0)

            if hours not in discretized:
                discretized[hours] = discretize_zoh(a, b, hours * 3600.0)

            return discretized[hours]

        # The three-way valve hands a heating run over either way: from the
        # tank to the zone - the loop is then hotter than the floor needs, and
        # that heat flows on into it - and from the zone to the tank, the loop
        # first brought up from the floor's supply to above the tank's (see
        # tank_handover). Either keeps the compressor running, where a stop in
        # between pays a start and the same loop to bring up after it. The
        # tank is heated once per run (see tank_in_run in _build_model).
        #
        # Cooling rules out both. The heat pump reverses its refrigerant cycle
        # between cooling and the tank, and does so with the compressor
        # stopped (real data: all six hand-overs from cooling to hot water
        # stood at 0 Hz for about three minutes), so neither shares a run with
        # the other. Planned a step apart, which the real three-minute stop
        # fits within.
        if cooling:
            model.zone_constraints.add(
                model.boiler_on[0] <= 1 - int(data.space_on_current)
            )
            model.zone_constraints.add(
                model.space_on[0] <= 1 - int(data.boiler_on_current)
            )

            for k in range(1, num_steps):
                model.zone_constraints.add(
                    model.boiler_on[k] <= 1 - model.space_on[k - 1]
                )
                model.zone_constraints.add(
                    model.space_on[k] <= 1 - model.boiler_on[k - 1]
                )

        # A day's cooling comes before its hot water: a hot water run warms
        # the attic the tank stands in, and cooling after it gives more chance
        # of condensation - so once the tank has been heated on a day, that
        # day is not cooled again (booster included: it warms the attic too).
        # A latch per day, reset at local midnight: no more than "the tank has
        # been heated today", which the cooling bound below keeps at its least.
        if cooling and data.zone_local_day:
            day = data.zone_local_day
            model.dhw_today = pyo.Var(model.K, bounds=(0.0, 1.0))

            for k in range(num_steps):
                model.zone_constraints.add(model.dhw_today[k] >= model.tank_heating[k])

                if k == 0:
                    earlier = int(data.dhw_earlier_today)
                elif day[k] == day[k - 1]:
                    earlier = model.dhw_today[k - 1]
                else:
                    continue

                model.zone_constraints.add(model.dhw_today[k] >= earlier)
                model.zone_constraints.add(model.space_on[k] <= 1 - earlier)

        # What a thermostat would read with the zone heated (or cooled) flat out
        # every step, and with it left alone. A target above the warmer of the
        # two cannot be met by any plan, and sun alone may carry the zone past
        # a ceiling below the cooler; those parts are the same whatever is
        # decided, so they are left out and the slacks measure only what
        # planning can still change - as for the tank's target. Priced at
        # weight_temperature_slack, an unavoidable shortfall of a few
        # hundredths of a degree had the solver proving plans to a millionth
        # of one: over a minute for a plan it had found in seconds.
        def inputs_at(k: int, heat_w: float, moved_w: float) -> np.ndarray:
            return np.array(
                [
                    zone_outdoor_c[k],
                    float(internal_gain_w[k]),
                    float(living_gain_w[k]),
                    float(rest_gain_w[k]),
                    heat_w,
                    moved_w * heat_w,
                    float(living_air_gain_w[k]),
                    float(living_sun_w[k]),
                    float(rest_sun_w[k]),
                    float(ground_c[k]),
                ]
            )

        def states_with(
            heat_w: Sequence[float], moved_per_w: list[float]
        ) -> list[np.ndarray]:
            state = initial
            states = [state]

            for k in range(num_steps - 1):
                a_d, b_d = zone_step(k)
                state = a_d @ state + b_d @ inputs_at(k, heat_w[k], moved_per_w[k])
                states.append(state)

            return states

        # Left alone, no floor heat lands anywhere, whichever loops are open.
        unheated = states_with([0.0] * num_steps, [0.0] * num_steps)

        # How the heat pump runs the floor by itself, once heating runs have
        # shown it (see features.floor); needs the outdoor forecast its curve
        # follows.
        operating = self.floor_circuit_model if outdoor_c else None

        def flow_at(open_share: float) -> float | None:
            """The pump's flow (L/min) through this share of open loops (see
            MPCInput.zone_loop_flows); None: the floor circuit's own."""

            if not data.zone_loop_flows:
                return None

            return float(
                np.interp(open_share, *zip(*data.zone_loop_flows, strict=True))
            )

        # Each rest room's own thermostat holds its loops open while the room
        # is below its setpoint: its reading now carried along the rest's
        # drift and - held to a plan's on/off steps (`zone_on`, see
        # _held_result) - along the rest's rise from that plan's own runs at
        # the room's own rate. Their heat rolled out as the heat pump moves it
        # by itself: its least at the step's flow, lifted where the supply
        # floor brings more into the floor's own state, less what the
        # defrosts take back (see defrost_w). Sun or a plan heating above its
        # least closes a room sooner than this. Taken left alone, a room open
        # at a run's start stayed open all run in the plan, where its
        # thermostat shut it within the run: 6 of 8 bedroom closings missed
        # (8 Nov-7 Dec 2026), and plans made an hour before a run heated
        # 0.22 kWh more than the day took and 0.52 the day after, against
        # -0.02 and 0.23 so (replays 1-8 Dec 2026).
        #
        # Not decided by the program itself: a set of loops per step chosen
        # with the run made it too hard to solve on a cold morning (16 Nov
        # 2026: 2.89 EUR after 11 minutes, 2.14 within reach); nor from the
        # previous plan's heat, which had every replan flip tomorrow's run
        # (real data, 15 Nov 2026). The search prices its plans through the
        # loops of the program's plan, each plan it keeps is held to its own
        # runs.
        #
        # The loops open with the zone left alone, which the heat the plan
        # leaves at its end is judged against (see zone_end_heat_kwh).
        alone_open = floor_open

        if data.zone_rest_rooms and not cooling:
            rest_row = zone_observations(building)[1]
            runs = zone_on if held and operating is not None else None
            state = initial
            rest_open, alone_open = [], []

            for k, (living, _) in enumerate(floor_open):
                drift_k = float(rest_row @ (unheated[k] - initial))
                risen_k = float(rest_row @ (state - unheated[k]))
                rest = sum(
                    share
                    for share, headroom_k, ratio in data.zone_rest_rooms
                    if drift_k + ratio * risen_k < headroom_k
                )
                rest_open.append((living, rest))
                alone_open.append(
                    (
                        living,
                        sum(
                            share
                            for share, headroom_k, _ in data.zone_rest_rooms
                            if drift_k < headroom_k
                        ),
                    )
                )

                if k + 1 >= num_steps:
                    break

                heat_w, moved_w = 0.0, 0.0

                # No loop open, no run (see shut below).
                if runs is not None and runs[k] and living + rest > 0.0:
                    flow = flow_at(living + rest)
                    fraction = float(floor_living_fraction(living, rest, area_share))
                    heat_w = min(
                        self.least_heat_w(zone_outdoor_c[k], flow_lpm=flow),
                        most_heat_w[k],
                    )

                    if operating.min_supply_c:
                        g = floor_circuit_conductance_w_per_k(
                            operating, living + rest, flow
                        )
                        sink_k = float(zone_floor(building, fraction) @ state)
                        heat_w = min(
                            max(heat_w, g * (operating.min_supply_c - sink_k)),
                            most_heat_w[k],
                        )

                    heat_w -= defrost_w[k]
                    moved_w = float(floor_heat_moved_w(1.0, fraction, area_share))

                a_d, b_d = zone_step(k)
                state = a_d @ state + b_d @ inputs_at(k, heat_w, moved_w)

            floor_open = rest_open

        # Where the floor's heat lands - the part of it moved under the living
        # room per W, Q_floor_moved - and how much of the circuit takes it.
        living_fraction = [
            float(floor_living_fraction(living, rest, area_share))
            for living, rest in floor_open
        ]
        moved_per_w = [
            float(floor_heat_moved_w(1.0, fraction, area_share))
            for fraction in living_fraction
        ]

        # Every state lies between these two for any plan: the zone's response
        # is monotone in the heat, which runs from 0 to flat out either way.
        flat_out = states_with([sign * w for w in most_heat_w], moved_per_w)
        warmest = [np.maximum(a, b) for a, b in zip(flat_out, unheated, strict=True)]
        coolest = [np.minimum(a, b) for a, b in zip(flat_out, unheated, strict=True)]
        reachable_c = [float(observation @ state) for state in warmest]
        unheated_c = [float(observation @ state) for state in coolest]
        model.zone_state = pyo.Expression(
            model.K,
            model.ZONE_STATES,
            rule=lambda m, k, i: float(unheated[k][i]) + m.zone_rise[k, i],
        )

        for k in range(num_steps):
            # Heat only flows to the zone while the valve points at it.
            model.zone_constraints.add(
                sign * model.q_space_w[k] <= most_heat_w[k] * model.space_on[k]
            )

            # One compressor, one demand at a time. Sequential within a run is
            # what the hardware does; simultaneous is not. The booster counts
            # too: it finishes the tank with the heat pump in its hot water
            # mode (see app.state), which serves nothing else meanwhile -
            # counted apart, a plan heated the floor beside it (0.9 kW on top
            # of the booster's 2.2).
            model.zone_constraints.add(model.tank_heating[k] + model.space_on[k] <= 1)

            if k + 1 >= num_steps:
                continue

            a_d, b_d = zone_step(k)

            # The rise advances by the zone's own discrete matrices with the
            # floor's heat its only input (Q_floor and Q_floor_moved of u, see
            # states_with): each state by its own row, so where that heat lands
            # is the model's to decide, not this block's.
            for i in model.ZONE_STATES:
                model.zone_constraints.add(
                    model.zone_rise[k + 1, i]
                    == sum(a_d[i, j] * model.zone_rise[k, j] for j in model.ZONE_STATES)
                    + (b_d[i, 4] + moved_per_w[k] * b_d[i, 5]) * floor_w(k)
                )

        # What a thermostat reads of the plan: its room's air (see
        # zone_observation). Comfort is judged on it because that is the
        # quantity the setpoint is set in, and because it is what the model
        # was identified against.
        def measured(k):
            return sum(
                float(observation[i]) * model.zone_state[k, i]
                for i in model.ZONE_STATES
            )

        model.zone_measured = measured

        # The heat a plan leaves in the zone at its end beyond what the zone
        # left alone would hold (kWh): it makes up heat the next plan would
        # otherwise have to make, so it is worth what making it then costs
        # (see _build_objective) - but only as much as the next plan would
        # have to deliver to hold the thermostat's room, left alone, at its
        # wanted temperature through the day after, through the loops open in
        # the house left alone (alone_open): a closed floor's shortfall is no
        # heat any plan makes (see zone_heat_shortfall_j). Through the loops
        # the plan's own runs leave open, its last day's run had warmed the
        # rest's rooms past their setpoints - the day after's run meets them
        # cooled - so the shortfall, and the heat's worth, came out lower:
        # the same plan for today 12-42 ct dearer (replays 1-8 Dec 2026; left
        # alone -2..+7 ct). Beyond that no plan needs
        # it, and none on a day the room stays warm enough. Left at nothing, a
        # plan let the floor run down towards its end whatever the day after
        # needs. Heating only.
        #
        # Judged at the end itself, a room ending above its night's target
        # made that heat worth nothing, though the house left alone cools on
        # until the sun is up: the plan made the evening before ran the floor
        # down and left its heat to the frost morning after, where the COP is
        # lowest - 40-60% of the heating the day turned out to need (real
        # data, 23-27 Nov 2026). So at dawn after the end: the house left
        # alone through the night, the day after taken as the plan's last
        # day at the same hours (no forecast reaches further), and the heat
        # the plan leaves counted as far as it is still there then.
        #
        # Capped at dawn's shortfall alone, heat still there at dawn beyond it
        # counted for nothing, though it holds the room up through the day and
        # saves the day's run: a plan with a run on its last day, leaving 26
        # kWh at dawn against a shortfall of 19.9, lost the credit for 6 of
        # them, a plan heating on today to 21.3 degC and none tomorrow - more
        # heat lost to the night - for 2.7. The long run came out 8 cent the
        # cheaper, held back only by the comfort ceiling, and that near tie
        # took the solve 55-72 s on the Mac where it took 13-20 s without
        # (real data, 2 Dec 2026; the Pi cut every morning's solve off).
        if not cooling:
            last = num_steps - 1
            capacities = zone_heat_capacities(building)
            per_day = round(24.0 / self.config.step_hours)
            import_eur_per_kwh = self.prices(data)[0]

            def heat_eur_per_kwh(k: int) -> float:
                least_w = (
                    self.least_heat_w(zone_outdoor_c[k])
                    if self.floor_circuit_model is not None
                    else 0.0
                ) or self._heat_w

                return import_eur_per_kwh[k] / (
                    model.space_cop[k] * (1.0 - defrost_w[k] / least_w)
                )

            # The day after the end, step by step from it: the plan's last
            # day's hours again (no forecast reaches further). A horizon
            # shorter than a day has no last day to borrow from, and one
            # without sun on its last day no dawn to tell: judged at the end.
            day_after = range(max(num_steps - per_day, 0), last + 1)
            dawn = next(
                (k for k in day_after[:-1] if living_sun_w[k] + rest_sun_w[k] > 0.0),
                None,
            )

            if num_steps <= per_day or dawn is None:
                made, carried = last, np.eye(len(capacities))
                need_j = zone_heat_shortfall_j(
                    building,
                    unheated[last],
                    float(target_c[last]),
                    float(floor_living_fraction(*alone_open[last], area_share)),
                )
            else:
                # Through it: the house left alone, which falls short most
                # from dawn through the day (need_j); how the heat at the end
                # carries; and a house ending its last day as the plans leave
                # it - each part raised alike to the day's warmest wanted
                # temperature, the evening's - which leaves its band where the
                # next plan must have made the heat by (due). The house left
                # alone from now, or ending at its night's wanted temperature,
                # left it before every dawn, mild or not; below the wanted
                # temperature the next plan trades comfort, as the plans let
                # the room sag half a degree to a run in the day (real data,
                # Dec 2026).
                a_d, b_d = zone_step(last)
                state = a_d @ unheated[last] + b_d @ inputs_at(last, 0.0, 0.0)
                carried = a_d
                warmest_c = max(float(target_c[k]) for k in day_after)
                ended = (warmest_c - float(observation @ unheated[last])) * (
                    carried @ np.ones(len(capacities))
                )
                need_j, due, carried_to = 0.0, None, {}

                for k in day_after:
                    carried_to[k] = carried

                    if k >= dawn:
                        need_j = max(
                            need_j,
                            zone_heat_shortfall_j(
                                building,
                                state,
                                float(target_c[k]),
                                float(
                                    floor_living_fraction(*alone_open[k], area_share)
                                ),
                            ),
                        )

                    if due is None and float(observation @ (state + ended)) < float(
                        (minimum_c or target_c)[k]
                    ):
                        due = k

                    a_d, b_d = zone_step(k)
                    state = a_d @ state + b_d @ inputs_at(k, 0.0, 0.0)
                    carried = a_d @ carried
                    ended = a_d @ ended

                # Worth what the next plan pays to make it: the electricity at
                # a step's price and COP, and for what the defrosts take back
                # meanwhile (see defrost_w) - at the cheapest step it can still
                # make it at, before the house leaves its band, as far as the
                # heat is still there then. A frost night leaves it before the
                # morning, at its lowest COP: at the end's COP alone, its
                # defrosts left out, a plan with a day more planned the last
                # day's run 1.0-1.75 h longer (27 Nov 2026, -4 degC at dawn);
                # judged from dawn on, the heat carried past the night's run
                # and the last day's run 0.5-2 h short at -4 to -8 degC. A
                # mild day holds until the evening, and the next plan heats in
                # the day: priced at dawn's 2.5 degC, the last day's run went
                # on to 18:00 for its heat, where a day more planned stopped at
                # 16:00 (real data, 11 Dec 2026).
                made = min(
                    day_after[
                        : max(1, len(day_after) if due is None else due - day_after[0])
                    ],
                    key=heat_eur_per_kwh,
                )
                carried = carried_to[made]

            model.zone_end_eur_per_kwh = heat_eur_per_kwh(made)

            model.zone_end_heat_kwh = pyo.Var(
                bounds=(
                    -ZONE_BOUND_MARGIN_K * float(np.sum(capacities)) / J_PER_KWH,
                    need_j / J_PER_KWH,
                )
            )
            model.zone_constraints.add(
                model.zone_end_heat_kwh
                <= sum(
                    float(capacities[i] * carried[i, j])
                    / J_PER_KWH
                    * model.zone_rise[last, j]
                    for i in model.ZONE_STATES
                    for j in model.ZONE_STATES
                )
            )

        # Comfort at both ends of a step, for the same reason the tank's target
        # is checked at both: T[k] is the value at a step's START.
        for k in range(num_steps):
            ends = (k, k + 1) if k + 1 < num_steps else (k,)
            span_k = 0.0

            # How far the zone is from its wanted temperature towards
            # discomfort, a target it cannot reach taken as far as it can.
            for j in ends:
                if cooling:
                    wanted_c = max(float(target_c[k]), unheated_c[j])
                    away = measured(j) - wanted_c
                    edge_c = float(maximum_c[k]) if maximum_c else reachable_c[j]
                    span_k = max(span_k, min(edge_c, reachable_c[j]) - wanted_c)
                else:
                    wanted_c = min(float(target_c[k]), reachable_c[j])
                    away = wanted_c - measured(j)
                    edge_c = float(minimum_c[k]) if minimum_c else unheated_c[j]
                    span_k = max(span_k, wanted_c - max(edge_c, unheated_c[j]))

                model.zone_constraints.add(model.zone_discomfort_k[k] >= away)

            # Its square, bounded from below by tangents as far as the band
            # reaches: beyond its edge the slacks below take over.
            for point_k in np.arange(
                COMFORT_TANGENT_SPACING_K,
                span_k + COMFORT_TANGENT_SPACING_K,
                COMFORT_TANGENT_SPACING_K,
            ):
                model.zone_constraints.add(
                    model.zone_discomfort_k2[k]
                    >= 2.0 * point_k * model.zone_discomfort_k[k] - point_k**2
                )

            # The band's edges, soft only so that a plan must still exist where
            # sun alone pushes the zone past the ceiling, or a cold night below
            # the floor: only what the plan can change is its to answer for,
            # priced as dearly as the tank's target - but for the heating
            # zone's ceiling, which only its own heat can pass: a room a little
            # warmer is discomfort, not a broken promise, so priced as comfort
            # is (see _build_objective), squared from the edge. At the hard
            # price, hot water on the noon sun could not hand over to a floor
            # run in a sunlit room 0.36 K above its 20 degC ceiling; it waited
            # for the room to cool, off the sun (real data, 20 Nov 2026: 11 ct
            # dearer over two days, for a room 0.2 K warmer an hour).
            excess_span_k = 0.0

            for j in ends:
                if minimum_c is not None:
                    model.zone_constraints.add(
                        measured(j) + model.zone_slack[k]
                        >= min(float(minimum_c[k]), reachable_c[j])
                    )

                if maximum_c is not None:
                    edge_c = max(float(maximum_c[k]), unheated_c[j])
                    model.zone_constraints.add(
                        measured(j) - model.zone_excess[k] <= edge_c
                    )
                    excess_span_k = max(excess_span_k, reachable_c[j] - edge_c)

            if not cooling:
                for point_k in np.arange(
                    COMFORT_TANGENT_SPACING_K,
                    excess_span_k + COMFORT_TANGENT_SPACING_K,
                    COMFORT_TANGENT_SPACING_K,
                ):
                    model.zone_constraints.add(
                        model.zone_excess_k2[k]
                        >= 2.0 * point_k * model.zone_excess[k] - point_k**2
                    )

        # A zone that leaves its comfort band by step k when left alone needs
        # the compressor before then: a start, unless it runs now - the zone's
        # counterpart of the tank's run_needed. Every real plan meets this
        # already; in the solver's relaxation a third of 'on' held for 14 hours
        # otherwise heated the zone below the compressor's least output, at a
        # third of one start against the two the plan makes.
        if not (data.boiler_on_current or data.space_on_current):
            for k in range(1, num_steps):
                left_c = float(observation @ unheated[k])

                if (maximum_c if cooling else minimum_c) is None:
                    break

                if cooling:
                    missed_c = left_c - max(float(maximum_c[k]), unheated_c[k])
                    slack = model.zone_excess[k]
                else:
                    missed_c = min(float(minimum_c[k]), reachable_c[k]) - left_c
                    slack = model.zone_slack[k]

                if missed_c > 0.0:
                    model.zone_constraints.add(
                        sum(model.compressor_start[j] for j in range(k))
                        + slack / missed_c
                        >= 1
                    )
                    break

        # Water condenses on a floor below the dew point of the air above it.
        # The floor's surface lies between a slab and its room, so while
        # cooling no slab may be cooled below the dew point (plus a margin, see
        # BuildingConfig.dew_point_margin). Hard, unlike comfort: a wet floor
        # is not traded against a warm room. Always feasible, since cooling
        # only lowers the mass - where the zone alone would sit below the
        # bound, that is the bound.
        if cooling and data.zone_mass_minimum_c:
            mass_minimum_c = data.zone_mass_minimum_c

            # The screeds too, where the floor has them: its surface - and
            # the pipes' halves, colder still while cooling.
            floor_states = zone_layers(building)
            layers = ZONE_SLAB_STATES + (ZONE_SCREED_STATES if floor_states > 4 else ())
            layers += ZONE_PIPE_STATES if floor_states > 6 else ()

            for k in range(num_steps):
                for i in layers:
                    model.zone_constraints.add(
                        model.zone_state[k, i]
                        >= min(
                            mass_minimum_c[k],
                            float(unheated[k][i]) - ZONE_BOUND_MARGIN_K,
                        )
                    )

        # The temperature the floor's water delivers against: the screeds it
        # heats first where the floor has them, else the slabs' mean, one
        # circuit running through both - each step's open loops (see
        # zone_floor).
        against = [zone_floor(building, fraction) for fraction in living_fraction]

        def sink_c(k: int, state: np.ndarray) -> float:
            return float(against[k] @ state)

        def sink(k: int):
            return sum(
                float(against[k][i]) * model.zone_state[k, i] for i in model.ZONE_STATES
            )

        # On its curve (`operating`) the heat pump picks its supply
        # temperature itself, so the heat a run delivers is not the plan's to
        # choose: Q = G * (supply - T_mass), with T_mass the node the floor's
        # heat lands in. The plan decides when; the physics decides how much -
        # and a quarter hour at full power into a floor at room temperature is
        # no longer on offer.
        if operating is None:
            return

        # The product T_sink * space_on, exact for a binary decision within the
        # sink's range, which the unheated and flat-out rollouts bound - the
        # slabs' mean being monotone in the heat like each slab.
        model.space_sink_on = pyo.Var(model.K)
        # The pump's flow through each step's open loops (see
        # MPCInput.zone_loop_flows).
        flow_lpm = [flow_at(living + rest) for living, rest in floor_open]
        model.zone_floor_flow_lpm = flow_lpm
        # The least heat each step (see least_heat_w), never past the most, so
        # a run stays possible.
        # Cooling's at the water the floor gives back, the floor left alone:
        # taken at the floor it comes back from, which it stays below by the
        # heat times 1/G less 1/(flow c_p) - ~0.5 K at the least, 2% of it.
        least_heat_w = [
            min(
                self.least_heat_w(
                    outdoor, cooling, flow, sink_c(k, unheated[k]) if cooling else None
                ),
                most_heat_w[k],
            )
            for k, (outdoor, flow) in enumerate(
                zip(zone_outdoor_c, flow_lpm, strict=True)
            )
        ]
        conductance = [
            float(floor_circuit_conductance_w_per_k(operating, living + rest, flow))
            for (living, rest), flow in zip(floor_open, flow_lpm, strict=True)
        ]
        # With every loop shut no water runs through the floor: no heat to
        # move, so no run - the heat pump stops on its flow. Real data, 22 Dec
        # 2026: the last run went through the rest's loops alone, and a plan
        # held to its runs warmed every rest room past its setpoint.
        shut = [g <= 0.0 for g in conductance]

        for k in range(num_steps):
            if shut[k]:
                model.space_on[k].fix(0)

        # The mode's own COP (EER) model, where runs have shown one. The heat
        # pump holds the supply it is given (its flow mode), so the plan
        # chooses it - heating only with that model: on a flat COP a warmer
        # supply would cost the plan nothing, while it costs the heat pump
        # lift. Without it heating keeps to the curve the heating runs showed,
        # and cooling is priced at the flat per-step COP above.
        efficiency = (
            self.space_cop_model
            if self.space_cop_model is not None
            and self.space_cop_model.cooling == cooling
            else None
        )
        # Whether the supply is the plan's to choose rather than the curve's.
        chosen = cooling or efficiency is not None

        if efficiency is not None:
            model.space_power_kw = pyo.Var(model.K, domain=pyo.NonNegativeReals)
            model.space_power_w = _watts(model.space_power_kw)

        # Into a floor colder than its supply floor is reached over, a run the
        # zone starts from off moves more than its least: the controller holds
        # the supply at that floor however low the bias asks
        # (FloorCircuitModel.min_supply_c), so the heat is what it brings into
        # the floor, G (supply - floor), until the floor has warmed. Its first
        # step ramps up, at the least; a run the tank handed over has none, its
        # loop warm. Real data, 18 cold starts Sep-Nov 2026 at the least ask:
        # ~1.2 kWh through every loop, ~0 through the living room's alone,
        # whose smaller G brings no more than the least - which an excess
        # fitted over them all (14 Hz falling over 3 hours) gave both (30 Nov
        # 2026: planned 5.2 kW, 3.1 run).
        #
        # Held, the excess is the plan's own floor's: G (S - sink(k)) - least,
        # no more than the most heat, exactly - a choice per step of which of
        # the least, that lift or the most it is (binaries). Worked out
        # beforehand from a floor left alone until each start, as the program
        # does, a start a day ahead met a floor that missed today's run: 1.4
        # kW above the least for 6 hours where the plan's own floor, warmer
        # than at today's start, asked for less (3 Dec 2026).
        # Per step k: the floor no_excess_c the supply floor brings just the
        # least into, the coolest floor and the most excess it may ask for.
        excess_line: list[tuple[float, float, float] | None] = [None] * num_steps
        # The program's excess (W) each step k has from the start at step j, j
        # -1 the run under way the zone started - excess[k][j]: from a floor
        # left alone until the start, never colder than the band holds its
        # room, while it still asks for one. Fixed per start, no choice: the
        # plan's own floor's lift as a choice per step (binaries) in the
        # program itself left its plans at the time limit up to 61 ct dearer
        # than these, priced exactly (20 real-data cases, 3 Dec 2026). The
        # plan's own floor is held only where its on/off steps are (`held`).
        excess: list[dict[int, float]] = [{} for _ in range(num_steps)]
        # The zone starting the compressor (see minimum_runtime).
        opened = [
            model.compressor_start[k] - model.tank_start[k] + model.tank_handover[k]
            for k in range(num_steps)
        ]
        # The floor's run begins there, and where the tank hands the run to
        # the zone (space_handover, the exact product of the two binaries):
        # the floor stood all the same, its supply floor lifting the heat as
        # after a start - over Aug-Dec 2026 the four quarter hours after a
        # hand-over 1010, 810, 740 and 430 W above the least. Without it the
        # plan put the tank first to run the zone on its cold floor at the
        # least (3 Dec 2026). Only in a program whose on/off steps are held
        # (`held`, see _search and _held_result), where the product is exact:
        # in the program itself it moved the relaxation and so the tank's
        # plans, and on two real inputs the plans at the time limit came out
        # 9 and 28 ct dearer, plans 1.4 EUR left out for 1.6.
        floor_opened = list(opened)

        if held and not cooling:
            model.space_handover = pyo.Var(model.K, bounds=(0.0, 1.0))

            for k in range(num_steps):
                tank_before = (
                    int(data.boiler_on_current) if k == 0 else model.boiler_on[k - 1]
                )
                handover = model.space_handover[k]
                model.zone_constraints.add(handover <= model.space_on[k])
                model.zone_constraints.add(handover <= tank_before)
                model.zone_constraints.add(
                    handover >= model.space_on[k] + tank_before - 1
                )
                floor_opened[k] = opened[k] + handover

        if not cooling and efficiency is not None and operating.min_supply_c:
            for k in range(num_steps):
                g = conductance[k]
                coolest_c = sink_c(k, coolest[k]) - ZONE_BOUND_MARGIN_K

                if g <= 0.0:
                    continue

                no_excess_c = operating.min_supply_c - least_heat_w[k] / g

                if coolest_c < no_excess_c:
                    most_w = (
                        min(g * (operating.min_supply_c - coolest_c), most_heat_w[k])
                        - least_heat_w[k]
                    )
                    excess_line[k] = (no_excess_c, coolest_c, most_w)

            starts = {}

            for j, state in enumerate(unheated):
                short_k = (
                    max(float(minimum_c[j]) - sink_c(j, state), 0.0)
                    if minimum_c is not None
                    else 0.0
                )
                starts[j] = state + short_k

            if data.space_on_current and data.space_elapsed_hours > 0.0:
                starts[-1] = initial

            for j, state in starts.items():
                for k in range(max(j, 0), num_steps):
                    excess_w = 0.0

                    if k > j:
                        excess_w = (
                            min(
                                conductance[k]
                                * (operating.min_supply_c - sink_c(k, state)),
                                most_heat_w[k],
                            )
                            - least_heat_w[k]
                        )

                        if excess_w <= 0.0:
                            break

                        excess[k][j] = excess_w

                    heat_w = least_heat_w[k] + excess_w
                    a_d, b_d = zone_step(k)
                    state = a_d @ state + b_d @ inputs_at(k, heat_w, moved_per_w[k])

        def started(k: int, j: int):
            """1 where step k is in the run the start j opened, 0 or less
            otherwise: on, from that start, and no start since."""

            since = sum(floor_opened[i] for i in range(j + 1, k + 1))

            if j < 0:
                return model.space_on[k] - since

            return floor_opened[j] + model.space_on[k] - 1 - since

        # Held (see _search, _held_result), per step 1 where it is in a run
        # past the run's first step: the plan's on/off fix every step's run
        # exactly, and the floor asks for its lift wherever it is in one. The
        # program's excess above is drawn from a floor that may not be the
        # plan's - a run's defrosts and a room under its band leave the plan's
        # colder: a frost run's supply came out 0.25 K under the floor's least
        # (3 Dec 2026) - so every plan kept is solved held.
        in_run = [
            model.space_on[k] - floor_opened[k]
            if held and excess_line[k] is not None
            else None
            for k in range(num_steps)
        ]

        # Per step a start's run may ask for an excess in, whether the floor
        # lifts the heat past the least or the sun's heat (lifted), and where
        # the coolest floor reaches below cap_c, whether the most heat caps
        # that lift (capped): no on/off the plan's runs fix (see _search).
        lifting = [k for k in range(num_steps) if in_run[k] is not None]
        model.space_lifted = pyo.Var(lifting, domain=pyo.Binary)
        model.space_capped = pyo.Var(
            [
                k
                for k in lifting
                if excess_line[k][1]
                < operating.min_supply_c - most_heat_w[k] / conductance[k]
            ],
            domain=pyo.Binary,
        )

        def least_w(k: int) -> float:
            """For the result: what the bias is to ask for as the least - the
            plan's own floor's excess on top in a run a start opened."""

            if not held:
                return least_heat_w[k] + max(
                    (
                        excess_w
                        for j, excess_w in excess[k].items()
                        if pyo.value(started(k, j)) > 0.5
                    ),
                    default=0.0,
                )

            if in_run[k] is None or pyo.value(in_run[k]) < 0.5:
                return least_heat_w[k]

            floor_w = conductance[k] * (operating.min_supply_c - pyo.value(sink(k)))

            return least_heat_w[k] + min(
                max(floor_w - least_heat_w[k], 0.0), excess_line[k][2]
            )

        model.space_least_heat_w = least_w

        def draw_w(k: int, moved_w: float, sink_c: float) -> float:
            """The electricity (W) to move this heat into (or, cooling, out of)
            a mass at sink_c in step k, at the supply that takes: sink_c +-
            Q / G."""

            supply_c = sink_c + sign * moved_w / conductance[k]

            return moved_w / float(
                efficiency.clamped_cop(zone_outdoor_c[k], supply_c, moved_w)
            )

        supply_minimum_c = data.zone_supply_minimum_c or None
        model.space_supply_c = []
        # A heating run moves the compressor's least, and a start's excess on
        # top: comfort met by starting in time and running long, not by more
        # power (user's rule, 12 and 26 Nov 2026) - with or without the
        # auto-adaptive bias. Steered by the bias also the heat the expected
        # solar surplus buys where that is more: what the bias asks for (see
        # domain.ecodan.setpoint_bias_k); without it nothing asks for that.
        at_least = not cooling and efficiency is not None
        steered = at_least and data.zone_auto_adaptive
        export_eur_per_kwh = self.prices(data)[1]

        for k in range(num_steps):
            # The product stays exact for a binary 'on' however wide the
            # range: it only bounds the sink while off.
            low = sink_c(k, coolest[k]) - ZONE_BOUND_MARGIN_K
            high = sink_c(k, warmest[k]) + ZONE_BOUND_MARGIN_K
            g = conductance[k]
            on = model.space_on[k]
            sink_on = model.space_sink_on[k]

            for bound in (
                sink_on <= high * on,
                sink_on >= low * on,
                sink_on <= sink(k) - low * (1 - on),
                sink_on >= sink(k) - high * (1 - on),
            ):
                model.zone_constraints.add(bound)

            if shut[k]:
                model.space_supply_c.append(sink(k))
                continue

            if chosen:
                # The supply is the plan's to choose - the setpoint is given to
                # the heat pump - so the heat is too, and the supply follows
                # from it: T_supply = T_sink + Q / G.
                model.space_supply_c.append(sink(k) + model.q_space_w[k] / g)

                # No less than the compressor at its lowest speed: asked for
                # less it overshoots the setpoint rather than turn down. The
                # bias asks for that much in the cold too, with the target just
                # below the room (see domain.ecodan).
                model.zone_constraints.add(
                    sign * model.q_space_w[k] >= least_heat_w[k] * on
                )

                # In the program, a start's run at least its excess.
                for j, excess_w in excess[k].items() if not held else ():
                    model.zone_constraints.add(
                        model.q_space_w[k]
                        >= (least_heat_w[k] + excess_w) * started(k, j)
                    )

                # Held, in a run at least the floor's lift - the most heat
                # where the floor is below cap_c (capped); exact for a binary
                # 'run', the lift no more than full_w at the coolest floor, so
                # nothing bounds a step not in a run.
                run = in_run[k]

                if run is not None:
                    no_excess_c, coolest_c, most_w = excess_line[k]
                    # The floor below which the most heat caps G (S - sink).
                    cap_c = operating.min_supply_c - most_heat_w[k] / g
                    lift_w = least_heat_w[k] + g * (no_excess_c - sink(k))
                    full_w = g * (operating.min_supply_c - coolest_c)

                    if k not in model.space_capped:
                        model.zone_constraints.add(
                            model.q_space_w[k] >= lift_w - full_w * (1 - run)
                        )
                    else:
                        capped = model.space_capped[k]
                        model.zone_constraints.add(
                            sink(k) <= cap_c + (high - cap_c) * (1 - capped)
                        )
                        model.zone_constraints.add(
                            model.q_space_w[k]
                            >= lift_w
                            - full_w * (1 - run)
                            - g * (cap_c - coolest_c) * capped
                        )
                        model.zone_constraints.add(
                            model.q_space_w[k] >= most_heat_w[k] * (run + capped - 1)
                        )

                # What that heat draws: the heat over the COP (EER) at the
                # supply it takes, T_sink +- Q / G, and at the approaches that
                # heat takes (HeatPumpCOPModel.approach_per_heat_k_per_w) - so
                # more heat moved means a
                # higher lift and a lower COP (real cooling data: an EER of 5.3
                # at the least cooling, 5.0 at 4.5 kW, from a 21 degC floor on
                # a 25 degC day). Convex in the heat for a given mass, heating
                # as cooling: Q / COP grows as Q times a lift term that grows
                # with Q, its curvature only turning at a lift of the absolute
                # condensing temperature. So the tangents at a few points bound
                # it from below and the plan, paying for it, sits on the curve.
                # The mass the heat goes into enters to first order around the
                # unheated one, on the exact product T_sink * on (so nothing
                # while off): across mass and heat together the draw is not
                # convex, and priced against the unheated mass alone it read
                # the cooling supply too warm by the run's own cooling of the
                # mass - some 3.5% per kelvin, 5.6% on a hot day's run - where
                # planning twice, the second time against the mass the first
                # planned, doubled the solve.
                if efficiency is not None:
                    reference_c = sink_c(k, unheated[k])
                    # A run the zone opens draws the start's measured power
                    # over its first step (HeatPumpCOPModel.start_step_power_w)
                    # in place of its running draw, as the tank's does: the
                    # compressor's start-up is the same in every mode. That
                    # draw taken at the least heat, where the plan's runs
                    # start. Priced at running power, a start on the zone came
                    # out cheaper than one on the tank, and the plan opened
                    # hot water runs with a quarter hour on the floor (real
                    # plan, 25 Oct 2026). A run the tank hands over is no start.
                    start_w = 0.0
                    start_power_w = efficiency.start_power_w(zone_outdoor_c[k])

                    if start_power_w:
                        start_w = (
                            start_power_w - draw_w(k, least_heat_w[k], reference_c)
                        ) * opened[k]

                    # Paid to draw, the plan would book any draw above the
                    # tangents: held to the line through the least and the most
                    # heat, exact at the least, where runs are planned.
                    paid = export_eur_per_kwh[k] < 0.0
                    span_w = max(most_heat_w[k] - least_heat_w[k], 1.0)

                    for point_w in (
                        (least_heat_w[k],)
                        if paid
                        else np.linspace(0.0, most_heat_w[k], 7)
                    ):
                        step_w = span_w if paid else 1.0
                        at_w = draw_w(k, point_w, reference_c)
                        per_w = (
                            draw_w(k, point_w + step_w, reference_c) - at_w
                        ) / step_w
                        per_k = (draw_w(k, point_w, reference_c + 0.1) - at_w) / 0.1
                        # Each tangent in its perspective, scaled by on: the
                        # same bound on or off, but a tighter relaxation for a
                        # step partly on (a heating day's solve 8.3 -> 6.1 s).
                        power_w = (
                            at_w * on
                            + per_w * (sign * model.q_space_w[k] - point_w * on)
                            + per_k * (sink_on - reference_c * on)
                            + start_w
                        )
                        model.zone_constraints.add(
                            model.space_power_w[k] == power_w
                            if paid
                            else model.space_power_w[k] >= power_w
                        )

                # A supply no colder than uninsulated pipes allow, so no more
                # than the floor takes from water at that temperature. Together
                # with the bound above, a humid day may leave no supply that
                # does both: the zone is then not cooled.
                if cooling and supply_minimum_c is not None:
                    model.zone_constraints.add(
                        -model.q_space_w[k] <= g * (sink_on - supply_minimum_c[k] * on)
                    )

                continue

            model.space_supply_c.append(operating.supply_c(zone_outdoor_c[k]))
            floor_w = g * (operating.supply_c(zone_outdoor_c[k]) * on - sink_on)
            model.zone_constraints.add(model.q_space_w[k] <= floor_w)

            # Held to exactly that wherever it is within the compressor's own
            # output. Where it may not be - a curve extrapolated to a colder day
            # than its runs covered - the heat pump gives what it can, and the
            # floor's uptake only caps it.
            supply = operating.supply_c(zone_outdoor_c[k])
            if g * (supply - low) <= most_heat_w[k]:
                model.zone_constraints.add(model.q_space_w[k] >= floor_w)

        # Within a cooling run the supply only falls, within a heating run it
        # only rises. Set past the water already in the loop - warmer while
        # cooling, colder while heating - the setpoint asks for less than the
        # compressor gives at its lowest speed: it stops, and starts again later
        # - a start the plan would not see (real cooling data; the Ecodan
        # firmware keeps a heating setpoint within 1 K under the supply for the
        # same reason). The other way is always possible, and a cooling run
        # whose dew point bound rises past it has to stop.
        #
        # Stated on supply * on = sink * on + Q / G, exact through the product
        # above and 0 while off: a step that stops is then free, and one after
        # a stop free. Stated on the supply itself, with a big-M on both steps,
        # the solver ran into its time limit on a single day's plan.
        #
        # With each step's supply while on between lo and hi (the sink's range
        # and the compressor's least and most heat), the bound for a pair of
        # steps is the convex hull of its four on/off cases, heating
        #   s[k+1] >= s[k] - (hi[k] - lo[k+1]) - lo[k+1] on[k] + hi[k] on[k+1],
        # tight in each case: s[k+1] >= s[k] when both run, nothing beyond lo
        # and hi otherwise - cooling its mirror. A single big-M from the warmest
        # supply bounded the same integer plans more loosely: a heating day's
        # solve 6.1 -> 5.2 s.
        #
        # Not where the bias steers a heating run (see
        # domain.ecodan): the controller asks for a rise over the return, at
        # least MIN_RISE_K, never a setpoint below the loop's water, and its
        # supply falls with the heat once the sun's heat ends (13 Nov 2026:
        # 1.4-2 K at 12:20 and 13:50, the compressor running on). Held to
        # rise, a run with the sun's heat could not go on at its least after
        # it: every such plan stopped it a quarter hour and paid a start for
        # it, and each replan took the stop back.
        if chosen:

            def supply_range(k: int) -> tuple[float, float]:
                """A cooling run's supply range in step k (degC)."""

                low_c, high_c = sink_c(k, coolest[k]), sink_c(k, warmest[k])

                return (
                    low_c - most_heat_w[k] / conductance[k],
                    high_c - least_heat_w[k] / conductance[k],
                )

            def supply_on(k: int):
                return model.space_sink_on[k] + model.q_space_w[k] / conductance[k]

            # Where the bias steers, a run heats at the controller's least -
            # the compressor's lowest speed, or its supply floor where that
            # takes more - or at the heat the expected solar surplus (solar
            # less the baseload as forecast) buys where that is more: what the
            # bias asks for (see Optimization._zone_bias), so comfort is met
            # by starting in time, not by more power (user's rule, 12 Nov
            # 2026), and the plan expects the sun's heat the bias will give.
            # The sun's heat at the floor left unheated, as the draw's
            # tangents are taken.
            #
            # The baseload over the hour around each step, not its quarter
            # hour: the bias follows the surplus only once it held 10-20
            # minutes, past a deadband of ~0.7 kW of heat (see
            # Optimization.ZONE_BIAS_DEADBAND_K), and the forecast's shape
            # within an hour is noise - 09-16 h over 20 days (Oct-Nov 2026)
            # it missed the half hour's load by 183 W per quarter hour, 179
            # W over the hour, 187 W as one flat day. Per quarter hour the
            # planned heat went up and down 0.5-1 kW with it. The step under
            # way keeps the load measured now (see
            # StateManager.baseload_forecast), which is real.
            baseload_w = np.asarray(
                data.baseload_forecast_w or np.zeros(len(data.solar_forecast_w)),
                dtype=float,
            )
            hourly_w = np.array(
                [
                    baseload_w[max(k - 1, 1) : k + 3].mean() if k else baseload_w[0]
                    for k in range(len(baseload_w))
                ]
            )
            # The surplus the bias holds, not the step's mean: it rises only
            # to what held all of its raise window (20 minutes, this step and
            # the one before) and falls within 10 minutes (see
            # Optimization.ZONE_BIAS_RAISE_WINDOW), so its level is the lower
            # of the two steps' - and of what the sun really does, which the
            # forecast knows to its spread: the expected least of two normal
            # surpluses (Clark, 1961), each the median with the spread of its
            # p10-p90 band. No term fitted: on 1-minute meter readings, the
            # bias's rule replayed over 54 days with sun (Sep-Nov 2026, 08-17
            # h, Solcast 1-3 h ahead) drew 0.53 kWh a day above the least,
            # this expects 0.53 (0.42-0.66 against 0.37-0.72 by period), the
            # median alone 0.84; on the 37 sunniest days per quarter hour it
            # missed by 61 W against 89.
            mean_w = np.asarray(data.solar_forecast_w, dtype=float) - hourly_w
            spread_w = np.full(len(mean_w), 1.0)

            if data.solar_p10_w and data.solar_p90_w:
                spread_w = np.maximum(
                    (
                        np.asarray(data.solar_p90_w, dtype=float)
                        - np.asarray(data.solar_p10_w, dtype=float)
                    )
                    / (2.0 * norm.ppf(0.9)),
                    1.0,
                )

            # The step under way against itself: its first quarter hour is
            # the window's too.
            before_w = np.r_[mean_w[:1], mean_w[:-1]]
            before_spread_w = np.r_[spread_w[:1], spread_w[:-1]]
            theta_w = np.hypot(spread_w, before_spread_w)
            apart = (before_w - mean_w) / theta_w
            surplus_w = np.maximum(
                mean_w * norm.cdf(apart)
                + before_w * norm.cdf(-apart)
                - theta_w * norm.pdf(apart),
                0.0,
            )
            sun_heat_w = np.zeros(num_steps)

            def bought_w(k: int) -> float:
                """The heat whose draw is the step's surplus, at most the most."""

                reference_c = sink_c(k, unheated[k])

                if draw_w(k, most_heat_w[k], reference_c) <= surplus_w[k]:
                    return most_heat_w[k]

                low_w, high_w = 0.0, most_heat_w[k]

                # The draw rises with the heat: halved to within a watt.
                while high_w - low_w > 1.0:
                    middle_w = 0.5 * (low_w + high_w)

                    if draw_w(k, middle_w, reference_c) <= surplus_w[k]:
                        low_w = middle_w
                    else:
                        high_w = middle_w

                return low_w

            # A run moves the compressor's least - steered, the larger of that
            # and the sun's heat - or a cold floor's lift where that is more:
            # no more, whatever its supply. The chord of max(least, sun, the
            # floor's lift) over the floor's range ran the plan a day ahead ~0.9
            # kW above the least (25 Nov 2026); the choice per step (lifted)
            # is exact, and only where a start may ask for a lift.
            if at_least:
                overshoot = (
                    self.space_cop_model.supply_overshoot
                    if self.space_cop_model is not None
                    else ecodan.NO_OVERSHOOT
                )

                for k in range(num_steps):
                    if shut[k]:
                        continue

                    # The bias asks for more than the least only past the
                    # controller's least rise with the room at or below its
                    # target, which widens in the cold (4.6 kW at 0 degC, 18
                    # L/min): less sun leaves it at the least, the target just
                    # below the room (see domain.ecodan.setpoint_bias_k).
                    if steered and surplus_w[k] > 0.0:
                        bought = bought_w(k)
                        flow = flow_lpm[k] or operating.flow_lpm

                        if bought > ecodan.rise_heat_w(
                            ecodan.min_rise_k(zone_outdoor_c[k]), flow, overshoot
                        ):
                            sun_heat_w[k] = bought

                    on = model.space_on[k]

                    if sun_heat_w[k] > 0.0:
                        model.zone_constraints.add(
                            model.q_space_w[k] >= sun_heat_w[k] * on
                        )

                    base_w = max(least_heat_w[k], sun_heat_w[k])

                    if in_run[k] is None:
                        model.zone_constraints.add(
                            model.q_space_w[k]
                            <= base_w * on
                            + sum(
                                excess_w * (1 if j < 0 else opened[j])
                                for j, excess_w in excess[k].items()
                                if not held
                            )
                        )
                        continue

                    # Lifted: no more than the floor's lift, G (S - sink), and
                    # only where the floor asks for more than the least, in a
                    # start's run - else the least or the sun's heat. Past the
                    # sun's heat the lift is the bias's floor, below it the
                    # sun's heat is: no sum of both.
                    no_excess_c, _, most_w = excess_line[k]
                    g = conductance[k]
                    warm_c = sink_c(k, warmest[k]) + ZONE_BOUND_MARGIN_K
                    lift_w = least_heat_w[k] + g * (no_excess_c - sink(k))
                    lifted = model.space_lifted[k]
                    model.zone_constraints.add(
                        model.q_space_w[k] <= base_w * on + most_w * lifted
                    )
                    model.zone_constraints.add(
                        model.q_space_w[k]
                        <= lift_w
                        + (base_w + most_w + g * (warm_c - no_excess_c)) * (1 - lifted)
                    )
                    model.zone_constraints.add(lifted <= on)
                    model.zone_constraints.add(lifted <= in_run[k])

                    if warm_c > no_excess_c:
                        model.zone_constraints.add(
                            sink(k)
                            <= no_excess_c + (warm_c - no_excess_c) * (1 - lifted)
                        )

            for k in range(num_steps - 1):
                on_k, on_next = model.space_on[k], model.space_on[k + 1]

                # Nor does a run's heat rise: held at its setpoint the floor
                # takes less as its screed warms, and a setpoint raised within
                # the run holds the heat, not more of it (real data, 11 Oct
                # 2026: 4.6 kW falling to 3.0 kW at 24.8-25.5 degC). Per step
                # the plan sat at the compressor's least heat and ended a run
                # 50% higher - within a tenth of a cent of a steady run, the
                # solver's own tolerance; on eight days this held runs steady
                # for at most 0.23 cent, every solve as quick. Exact in the
                # binaries' four cases: no bound beyond the most heat unless
                # both steps run. The bias raises it (5 Nov 2026: supply
                # within 0.1-0.5 K of its setpoint) into the sun's heat above,
                # and only there. Any other rise is a near tie the solver
                # turned either way between replans (7 Nov 2026: a 1.4 K step
                # at noon on 0.1-0.3 kW of surplus, 3 cent from a steady run) -
                # a steady run preferred (user's rule). Nor by more than the
                # sun's heat or the least (colder air) rises: the heat the bias
                # holds is the larger of the two, which the step before
                # already had. Free to rise in full there, the plan banked
                # 0.4-0.6 kW of sun in single quarter hours its sun's heat
                # stayed level in, the supply up and down by a degree (14 Nov
                # 2026).
                rise_w = max(
                    max(least_heat_w[k + 1], sun_heat_w[k + 1])
                    - max(least_heat_w[k], sun_heat_w[k]),
                    0.0,
                )

                # A start's excess as it rises past its first step - held, its
                # lift, held to the floor's above, and as loops open.
                if held:
                    excess_rise = (
                        excess_line[k + 1][2] * in_run[k + 1]
                        if in_run[k + 1] is not None
                        else 0.0
                    )
                else:
                    excess_rise = sum(
                        max(excess_w - excess[k].get(j, 0.0), 0.0)
                        * (1 if j < 0 else opened[j])
                        for j, excess_w in excess[k + 1].items()
                    )

                model.zone_constraints.add(
                    sign * model.q_space_w[k + 1]
                    <= sign * model.q_space_w[k]
                    + rise_w
                    + excess_rise
                    + max_heat_w * (2 - on_k - on_next)
                )

                # Heating holds no supply of its own: its heat is the least's.
                if not cooling or shut[k] or shut[k + 1]:
                    continue

                lo_k = supply_range(k)[0]
                hi_next = supply_range(k + 1)[1]

                # Where the ranges do not overlap the order holds by itself.
                if hi_next >= lo_k:
                    model.zone_constraints.add(
                        supply_on(k + 1)
                        <= supply_on(k)
                        + (hi_next - lo_k)
                        - hi_next * on_k
                        + lo_k * on_next
                    )

    def _build_objective(
        self,
        model: pyo.ConcreteModel,
        dt_hours: list[float],
        scenario_weights: list[float],
        import_price_eur_per_kwh: Sequence[float],
        export_price_eur_per_kwh: Sequence[float],
    ):
        objective = 0.0

        for k in model.K:
            expected_grid_power_w = sum(
                weight * model.active_power_w[k, s]
                for s, weight in enumerate(scenario_weights)
            )
            grid_energy_kwh = expected_grid_power_w * dt_hours[k] / 1000.0
            energy_kwh = model.draw_w[k] * dt_hours[k] / 1000.0

            # What the house pays for the heat pump against not running it at
            # all: the grid energy at the price, and the own solar it uses at
            # the export that solar would otherwise have earned.
            export = export_price_eur_per_kwh[k]
            objective += (
                import_price_eur_per_kwh[k] - export
            ) * grid_energy_kwh + export * energy_kwh

            objective += self.config.weight_switching * model.compressor_start[k]

            objective += self.config.weight_tank_target_eur_per_k2h * dt_hours[
                k
            ] * model.slack_k2[k] + self.config.weight_temperature_slack * (
                model.slack[k] - model.slack_in[k]
            )

            # The zone's band is a promise the plan made, not worth trading
            # for a few cents of electricity. Within it, comfort is traded, as
            # for the tank's target - and so is the heating zone's ceiling
            # (see _add_space_heating).
            if hasattr(model, "zone_slack"):
                heating = model.space_sign > 0
                objective += self.config.weight_temperature_slack * (
                    model.zone_slack[k] + (0.0 if heating else model.zone_excess[k])
                )
                objective += (
                    self.config.weight_comfort_eur_per_k2h
                    * dt_hours[k]
                    * (
                        model.zone_discomfort_k2[k]
                        + (model.zone_excess_k2[k] if heating else 0.0)
                    )
                )

        # The heat left in the zone at the plan's end, at what the next plan
        # would pay to make it (see zone_end_eur_per_kwh).
        if hasattr(model, "zone_end_heat_kwh"):
            objective -= model.zone_end_eur_per_kwh * model.zone_end_heat_kwh

        return objective

    def _extract_result(
        self,
        model: pyo.ConcreteModel,
        data: MPCInput,
        termination_condition: TerminationCondition,
    ) -> MPCResult:
        num_steps = len(data.solar_forecast_w)
        dt_hours: list[float] = model.dt_hours

        def values(variable) -> list[float]:
            return [float(pyo.value(variable[k])) for k in range(num_steps)]

        objective_value = float(pyo.value(model.objective))
        # "On" whenever the boiler is heated, by either source.
        schedule = tuple(round(on) for on in values(model.tank_heating))
        temperatures = tuple(values(model.T))
        heat_pump_w = values(model.q_heat_pump_w)
        booster_w = values(model.q_booster_w)
        tank_start = [round(start) for start in values(model.tank_start)]
        handover = [round(on) for on in values(model.tank_handover)]

        # The formula the objective is built from (draw_w), at each step's
        # planned tank: the reported curve is what the optimizer costed with.
        electrical_power_w = [
            float(
                draw_w(
                    model.tank,
                    k,
                    temperatures[k],
                    heat_pump_w[k],
                    booster_w[k],
                    int(bool(tank_start[k] and not handover[k] and heat_pump_w[k])),
                )
            )
            for k in range(num_steps)
        ]

        # Empty when no space heating was planned, so a caller can tell "the
        # zone was left alone" from "the zone was planned to coast".
        space_schedule: tuple[int, ...] = ()
        space_heat_w: tuple[float, ...] = ()
        zone_temperatures: tuple[float, ...] = ()
        zone_mass_temperatures: tuple[float, ...] = ()
        zone_floor_flow_lpm: tuple[float | None, ...] = ()
        space_supply_c: tuple[float, ...] = ()
        space_least_heat_w: tuple[float, ...] = ()
        space_most_heat_w = tuple(getattr(model, "space_most_heat_w", ()))
        space_electrical_w: tuple[float, ...] = ()

        if hasattr(model, "q_space_w"):
            space_schedule = tuple(round(on) for on in values(model.space_on))
            space_heat_w = tuple(values(model.q_space_w))
            # What the thermostats would read, which is what comfort was
            # judged on (see zone_observation).
            zone_temperatures = tuple(
                float(pyo.value(model.zone_measured(k))) for k in range(num_steps)
            )
            zone_mass_temperatures = tuple(
                float(pyo.value(model.zone_state[k, ZONE_SLAB_STATES[0]]))
                for k in range(num_steps)
            )
            zone_floor_flow_lpm = tuple(getattr(model, "zone_floor_flow_lpm", ()))
            # The electricity that heat costs, as the objective prices it:
            # the heat moved, either way, over the step's COP.
            space_electrical_w = tuple(
                values(model.space_power_w)
                if hasattr(model, "space_power_w")
                else (
                    model.space_sign * heat_w / cop
                    for heat_w, cop in zip(space_heat_w, model.space_cop, strict=True)
                )
            )

            if getattr(model, "space_supply_c", None):
                space_supply_c = tuple(
                    float(pyo.value(model.space_supply_c[k])) if on else math.nan
                    for k, on in enumerate(space_schedule)
                )

            if hasattr(model, "space_least_heat_w"):
                space_least_heat_w = tuple(
                    model.space_least_heat_w(k) for k in range(num_steps)
                )

        # The objective's own energy terms (see _build_objective), so what is
        # reported of a plan's cost is what the plan was chosen on.
        electricity_step_kwh = tuple(
            draw_w * hours / 1000.0
            for draw_w, hours in zip(values(model.draw_w), dt_hours, strict=True)
        )
        grid_kwh = sum(
            sum(
                weight * pyo.value(model.active_power_w[k, s])
                for s, weight in enumerate(model.mpc_scenario_weights)
            )
            * dt_hours[k]
            / 1000.0
            for k in range(num_steps)
        )

        return MPCResult(
            schedule=schedule,
            temperatures=temperatures,
            electrical_power_w=tuple(electrical_power_w),
            heat_w=tuple(
                hp + bo for hp, bo in zip(heat_pump_w, booster_w, strict=True)
            ),
            objective_value=objective_value,
            termination_condition=str(termination_condition),
            space_schedule=space_schedule,
            space_heat_w=space_heat_w,
            zone_temperatures=zone_temperatures,
            zone_mass_temperatures=zone_mass_temperatures,
            zone_floor_flow_lpm=zone_floor_flow_lpm,
            space_supply_c=space_supply_c,
            space_least_heat_w=space_least_heat_w,
            space_most_heat_w=space_most_heat_w,
            space_electrical_w=space_electrical_w,
            electricity_kwh=sum(electricity_step_kwh),
            grid_kwh=grid_kwh,
            electricity_step_kwh=electricity_step_kwh,
            zone_below_band_k=max(
                (float(pyo.value(model.zone_slack[k])) for k in model.K),
                default=0.0,
            )
            if hasattr(model, "zone_slack")
            else 0.0,
            tank_below_band_k=max(
                float(pyo.value(model.slack[k] - model.slack_in[k])) for k in model.K
            ),
        )
