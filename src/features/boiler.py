import logging
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from domain.config import Config, HeatPumpStates
from domain.dataset import DatasetDefinition
from domain.dynamics import discretize_zoh
from domain.models import (
    TANK_SENSOR_RESOLUTION_K,
    BoilerThermalModel,
    HeatPumpCOPModel,
)
from domain.mpc import MPCConfig
from domain.physics import (
    lumped_tank_state_space,
    mains_water_temperature_c,
    tank_sensor_temperatures,
    tank_stratification_k,
    water_j_per_k,
    water_w_per_k,
)
from features.dataset import DatasetBuilder
from features.identifier import SystemIdentifier

logger = logging.getLogger(__name__)

# Home Assistant's binary_sensor convention; InfluxDB stores the same state as 1.
BOOSTER_ACTIVE_STATE = "on"


def booster_active(df: pd.DataFrame, active_state: str) -> pd.Series:
    """Rows where the resistive booster heater, not the compressor, heats.

    The booster sensor is authoritative where configured. Without it - including
    all history from before it was added - the booster shows by its physics: the
    heat pump stays in `active_state` with water circulating while the
    compressor is fully stopped (0 Hz), so the heat cannot come from the
    refrigerant cycle. Two moments of a normal run look the same and are ruled
    out (both confirmed on real data): its start, where the pump circulates
    before the compressor ramps up - so the compressor must already have run in
    this run, as the booster takes over from it - and its last row, where the
    pump overruns after the compressor stops - so the run must continue, unless
    the row before was already the booster.

    Nor a defrost, where one is reported: it stops the compressor mid-run too,
    and the sensor may report the booster meanwhile, but the compressor comes
    up again after it. Read as the booster, a run split there and its second
    part started from sensors the run had already stirred (real data, 23 and
    31 Oct 2026: 24.5/21.5 degC thirteen minutes in), which moved the cold
    layer's fit (see BoilerThermalIdentifier._identify_cold_layer).
    """

    active = pd.Series(False, index=df.index)

    if "booster" in df.columns:
        active |= (df["booster"] == BOOSTER_ACTIVE_STATE) | (
            pd.to_numeric(df["booster"], errors="coerce") == 1
        )

    if {"state", "compressor_frequency", "flow_lpm"} <= set(df.columns):
        in_state = df["state"] == active_state
        frequency = pd.to_numeric(df["compressor_frequency"], errors="coerce")
        run_id = (in_state != in_state.shift()).cumsum()
        compressor_ran = (
            (in_state & (frequency > 0)).groupby(run_id).cummax().astype(bool)
        )
        candidate = (
            in_state
            & compressor_ran
            & (frequency <= 0)
            & (pd.to_numeric(df["flow_lpm"], errors="coerce") > 0)
        )
        active |= candidate & (
            in_state.shift(-1, fill_value=False) | candidate.shift(fill_value=False)
        )

    return active & ~defrost_active(df)


def defrost_active(df: pd.DataFrame) -> pd.Series:
    """Where the heat pump reports a defrost: nowhere without the sensor."""

    if "defrost" not in df.columns:
        return pd.Series(False, index=df.index)

    return pd.to_numeric(df["defrost"], errors="coerce").fillna(0.0) > 0.0


def elapsed_seconds(df: pd.DataFrame) -> np.ndarray:
    """Each row's time since the first (s)."""

    return (df["time"] - df["time"].iloc[0]).dt.total_seconds().to_numpy()


class BoilerThermalIdentifier(SystemIdentifier[BoilerThermalModel]):
    # A flow reading must be strictly positive to mean anything physically (a real
    # minimum, not a fitted threshold).
    MIN_FLOW_LPM = 0.0

    TRAIN_RATIO = 0.80

    # A row after a data gap this many sampling intervals long is left out: the
    # step across it says nothing of the heat that went in or out meanwhile.
    MAX_DT_SECONDS_MULTIPLE = 6.0

    # Observed directly in this installation's own data: T_top/T_bottom kept rising
    # for ~15 minutes after `state` flipped to "Uit" (residual heat in the plate
    # exchanger and its loops after the compressor stops): a run's tank counts
    # as settled this long after it (see _run_balance_spans).
    POST_HEATING_TAIL_SECONDS = 15.0 * 60.0
    # The data is read per minute: the tank sensors report every 0.5 K change,
    # every one to three minutes while a run heats them, and a run's start and
    # stop then land within a minute instead of a 5-minute bucket that read a
    # still-heating tail as idle. Calibrated on 30 days and scored on the next
    # 30 (real data, October 2026), the run-end error fell from 1.08 to 0.81 K.
    SAMPLE_INTERVAL = "1m"

    # A run must reach this far past a start before its calorimetric heat counts
    # as the compressor's steady output: on real data the ramp is over within
    # ~13 minutes (see _identify_heat_input_ramp), so this leaves a margin
    # without demanding runs longer than this installation makes (median 35 min).
    RAMP_STEADY_AFTER_SECONDS = 25.0 * 60.0
    # How far into a run the energy delivered is compared with that steady
    # output. Past the ramp, so the shortfall it measures has stopped growing -
    # that is what makes it the ramp's whole missing energy rather than a
    # snapshot of it.
    RAMP_DEFICIT_AT_SECONDS = 30.0 * 60.0
    # A compressor reaches its output within minutes to tens of minutes; a
    # "ramp" longer than this is a sign of something else (a tap draw during
    # the run, a mis-detected start) and is not used.
    MAX_RAMP_SECONDS = 45.0 * 60.0
    # Fewer runs than this give no ramp, and planning keeps its single
    # constant - the compressor at full output from its first second. Two
    # runs are a rough median, but better than that for a mode that starts
    # rarely: heating's two cold starts by Oct 2026 read 572 s, where without
    # them it planned none at all.
    MIN_RAMP_RUNS = 2

    def __init__(self, models_path: Path | None = None) -> None:
        super().__init__()
        # Where the DHW COP model is found, whose heat line and start-up the
        # plan runs on (see _planner_run_errors).
        self.models_path = models_path
        # Matches BoilerConfig's own default; overwritten by dataset() with the
        # configured volume once available.
        self.volume_l: float = 200.0
        # The configured state labels (see HeatPumpStates); overwritten by
        # dataset() like the volume above.
        self.states = HeatPumpStates()

    @property
    def name(self) -> str:
        return "boiler"

    @property
    def label(self) -> str:
        return "Boiler temperatures"

    @staticmethod
    def _stop_interval(df: pd.DataFrame) -> pd.Series:
        """The rows a DHW run stops in: the state is the last reading of each
        interval, so the interval a run stops in reads as idle while it began
        heating - the previous row's state is this one's at its start. On real
        data read per 5 minutes the compressor ran on at full output for up to
        a whole interval, some 0.3 kWh a run on average, which the run's heat
        balance missed."""

        if "boiler_on" not in df.columns:
            return pd.Series(False, index=df.index)

        return df["boiler_on"].shift(fill_value=False) & ~df["boiler_on"]

    def _bridge_flow_reporting_gaps(self, df: pd.DataFrame) -> pd.DataFrame:
        """flow_lpm is stored only on change (see dataset()), so the
        compressor's own, separately and reliably reported state settles what
        a reading carried forward means: it holds while state confirms the
        pump still runs (confirmed on real data - T_supply/T_return kept
        rising smoothly through a 15-minute flow_lpm gap during a DHW
        ramp-up, a real reporting hiccup, not zero flow), but is reset to 0
        the moment state reports idle regardless of how long ago the last
        reading was (a stale nonzero reading persisted for minutes past a
        real, confirmed shutoff).
        """

        df = df.copy()
        df["flow_lpm"] = pd.to_numeric(df["flow_lpm"], errors="coerce")
        # Except the interval a run stops in (see _stop_interval): it reads as
        # idle, but the compressor still ran for part of it.
        is_off = (df["state"] == self.states.off) & ~self._stop_interval(df)

        df["flow_lpm"] = df["flow_lpm"].ffill()
        df["flow_lpm"] = df["flow_lpm"].where(~is_off, 0.0)
        # No prior reading at all (e.g. the very start of the fetched window)
        # - assume 0 rather than leaving it unresolved.
        df["flow_lpm"] = df["flow_lpm"].fillna(0.0)

        return df

    def prepare(self, df: pd.DataFrame, flow_gain: float | None = None) -> pd.DataFrame:
        """The readings as the model takes them, the flow as the water really
        has it: the sensor's reading times flow_gain, the model's
        (BoilerThermalModel.flow_gain) unless given."""

        df = df.copy()

        required_columns = ["time", "T_ambient", "T_top", "T_bottom", "state"]

        missing_columns = [
            column for column in required_columns if column not in df.columns
        ]

        if missing_columns:
            raise ValueError(f"Missing required columns: {missing_columns}")

        numeric_columns = ["T_ambient", "T_top", "T_bottom"]

        for column in numeric_columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")

        df = df.dropna(subset=numeric_columns).copy()

        df = df.sort_values("time").reset_index(drop=True)

        df["dt_seconds"] = df["time"].diff().dt.total_seconds()

        df = df.dropna(subset=["dt_seconds"]).copy()

        df = df[df["dt_seconds"] > 0].copy()

        df["boiler_on"] = df["state"] == self.states.dhw

        if "flow_lpm" in df.columns:
            df = self._bridge_flow_reporting_gaps(df)

            if flow_gain is None:
                flow_gain = (self.model.flow_gain if self.model else None) or 1.0

            df["flow_lpm"] *= flow_gain

        # Booster heat still reaches the tank through the plate exchanger (it heats
        # the primary water), so the calorimetric override below covers it - this
        # only tells the two heat sources apart (see _identify_booster).
        df["booster_on"] = booster_active(df, self.states.dhw)

        # Calorimetric heat input: Q = (rho*cp/60) * flow_lpm * max(T_supply -
        # T_return, 0) wherever real, valid flow data exists during SWW.
        # Confirmed for this installation: no simultaneous space heating +
        # SWW, so a positive flow during SWW is unambiguously the tank's plate
        # exchanger. Strictly gated
        # on boiler_on (never on flow being merely nonzero): this
        # installation's flow sensor does not report while idle, so
        # InfluxDB's fill leaves stale readings behind after shutoff
        # (observed directly: ~14 L/min minutes after state flipped to
        # "Uit") - trusting flow_lpm's value on its own during "Uit" would
        # inject phantom heat into idle data.
        #
        # T_supply <= T_return is clipped to Q=0 rather than treated as
        # invalid: confirmed on real data (see calibrate()'s diagnostic) -
        # every such case occurred exactly at a heating run's first sample,
        # the compressor having just started with the refrigerant not yet
        # hot enough to exceed the tank's own return temperature. That is a
        # real, valid measurement of "no net heat yet", not a sensor
        # problem.
        #
        # Except in a defrost: the reversed cycle takes its heat from the
        # water, which the plate exchanger takes from the tank, so the heat is
        # negative (real data, 31 Oct 2026: supply 13.5 degC over a 18.5
        # return at 14 L/min mid-run; clipped, the run's heat balance came out
        # 0.6 K warm).
        #
        # NaN wherever flow itself is absent/non-positive, or these columns
        # are not configured at all: not measured, not "no heat".
        calorimetric_columns = ["T_supply", "T_return", "flow_lpm"]

        if all(column in df.columns for column in calorimetric_columns):
            T_supply = pd.to_numeric(df["T_supply"], errors="coerce")
            T_return = pd.to_numeric(df["T_return"], errors="coerce")
            flow_lpm = pd.to_numeric(df["flow_lpm"], errors="coerce")
            delta_t_water = T_supply - T_return
            delta_t_water = delta_t_water.where(
                defrost_active(df), delta_t_water.clip(lower=0.0)
            )

            # The interval a run stops in counts too (see _stop_interval): its
            # heat is real. Only the heat balance of a run uses it (see
            # _identify_cold_layer).
            stop = self._stop_interval(df)
            valid = (df["boiler_on"] | stop) & (flow_lpm > self.MIN_FLOW_LPM)

            q_calorimetric_w = water_w_per_k(flow_lpm) * delta_t_water
            # A run's first minute reads the loop's standing water (~18 l at
            # ~18 l/min) coming back, not the tank: after space heating that is
            # floor water. A run handed over to space heating stops in a minute
            # whose supply already feeds the floor (up to ~21 kW read against
            # its cold return), so that minute counts at most the run's last.
            # Runs between two heating spells closed their heat balance 0.88 K
            # warm without either, 0.13 K with both; all runs' tank before the
            # run 0.76 -> 0.67 K, the later 30% fitted on the rest 0.95 ->
            # 0.70 K (real data, 152 runs, Jun-Nov 2026). A frame that opens
            # mid-run does not open on its first minute.
            first = df["boiler_on"] & ~df["boiler_on"].shift(fill_value=True)
            q_calorimetric_w = q_calorimetric_w.mask(first, 0.0).mask(
                stop, np.fmin(q_calorimetric_w, q_calorimetric_w.shift())
            )

            df["q_in_override_w"] = q_calorimetric_w.where(valid)
        else:
            df["q_in_override_w"] = np.nan

        df = df.reset_index(drop=True)

        logger.info("Boiler thermal preparation: %d valid points", len(df))

        if df.empty:
            raise ValueError("No valid boiler measurements remain after preparation.")

        return df

    def calibrate(self, df: pd.DataFrame) -> BoilerThermalModel:
        """Twice when the flow sensor's gain shows (see _identify_flow_gain):
        on its own reading first, which the gain is read from - with that
        fit's standing loss - and then on the flow the gain corrects, so
        every heat the model is fitted to is the water's."""

        flow_gain = self._identify_flow_gain(self._calibrate(df, flow_gain=1.0))

        if flow_gain is not None:
            logger.info(
                "Boiler thermal calibration: the flow sensor reads %.3f of the "
                "water's flow; fitted again on the corrected flow.",
                1.0 / flow_gain,
            )
            self._calibrate(df, flow_gain)

        self.model.flow_gain = flow_gain

        return self.model

    def _within_gaps(self, df: pd.DataFrame) -> pd.DataFrame:
        """The rows no longer than MAX_DT_SECONDS_MULTIPLE sampling intervals
        after the one before."""

        return df[
            df["dt_seconds"] <= self.MAX_DT_SECONDS_MULTIPLE * df["dt_seconds"].median()
        ].reset_index(drop=True)

    def _calibrate(self, df: pd.DataFrame, flow_gain: float) -> pd.DataFrame:
        """Fits self.model to the readings with the flow times flow_gain, and
        returns them as fitted.

        The tank as the plan has it: one node at its mixed temperature (see
        physics.lumped_tank_state_space), its standing loss read from the rest
        after its runs, the layer its sensors do not show from the runs' heat
        balance, the heat going in measured. A node per sensor, fitted on
        them before, coupled its halves by 0 W/K at rest and heating alike,
        had its loss replaced by this standing loss, and read the same draws
        (real data, 120 days to Dec 2026: their quarter hours within 2 W, the
        plan's tank on runs not fitted on the same)."""

        df = self._within_gaps(self.prepare(df, flow_gain))
        # The later share is validate()'s.
        train_df = df.iloc[: int(len(df) * self.TRAIN_RATIO)].reset_index(drop=True)
        heating = df["boiler_on"] & df["q_in_override_w"].notna()

        if not heating.any():
            raise ValueError("No tank run with a measured heat input to calibrate on.")

        standing_loss = self._identify_standing_loss(train_df)

        if standing_loss is None:
            raise ValueError("No rest after a tank run to read its standing loss from.")

        self.model = BoilerThermalModel(
            volume_l=self.volume_l,
            ua_w_per_k=standing_loss[0],
            q_in_nominal_w=float(df.loc[heating, "q_in_override_w"].mean()),
        )
        logger.info(
            "Boiler thermal calibration: standing loss %.2f±%.2f W/K from the "
            "rest after runs; %.0f W going in over whole runs.",
            *standing_loss,
            self.model.q_in_nominal_w,
        )
        steady_w, ramp_seconds = self._identify_heat_input_ramp(df)
        self.model.q_in_steady_w = steady_w
        self.model.q_in_ramp_seconds = ramp_seconds
        (
            self.model.cold_layer_fraction,
            self.model.cold_layer_above_ambient_k,
            self.model.cold_layer_spread_k,
            self.model.cold_layer_above_top_k,
        ) = self._identify_cold_layer(df)
        # Against the mixed tank, so after the cold layer.
        self.model.supply_margin_k = self._identify_supply_margin(df)
        (
            self.model.top_sensor_volume_l,
            self.model.bottom_sensor_volume_l,
            self.model.thermocline_width_l,
        ) = self._identify_thermocline(df)

        if self.model.thermocline_width_l is not None:
            logger.info(
                "Boiler thermal calibration: top sensor above %.0f l, bottom "
                "sensor above %.0f l, the front of the water drawn in %.0f l "
                "thick.",
                self.model.top_sensor_volume_l,
                self.model.bottom_sensor_volume_l,
                self.model.thermocline_width_l,
            )

        if self.model.cold_layer_fraction is not None:
            logger.info(
                "Boiler thermal calibration: %.0f%% of the tank is a layer at an "
                "effective %+.1f K from its surroundings (at most %.1f K above the "
                "top sensor) the sensors do not show, once %.1f K stratified.",
                100 * self.model.cold_layer_fraction,
                self.model.cold_layer_above_ambient_k,
                self.model.cold_layer_above_top_k,
                self.model.cold_layer_spread_k,
            )

        logger.info(
            "Identified heat input: steady %s, ramp %s, supply %s above the tank",
            f"{steady_w:.0f} W" if steady_w else "not shown by this data",
            f"{ramp_seconds / 60:.1f} min" if ramp_seconds else "none",
            "unknown"
            if self.model.supply_margin_k is None
            else f"{self.model.supply_margin_k:.1f} K",
        )

        heat_pump_max_c, max_tank_c, booster_heat_w, booster_electrical_w = (
            self._identify_booster(df)
        )
        self.model.heat_pump_max_tank_temperature_c = heat_pump_max_c
        self.model.max_tank_temperature_c = max_tank_c
        self.model.booster_heat_w = booster_heat_w
        self.model.booster_electrical_w = booster_electrical_w
        self.model.setpoint_overshoot_k = self._identify_setpoint_overshoot(df)

        if self.model.setpoint_overshoot_k is not None:
            logger.info(
                "Boiler thermal calibration: a heat pump run ends with the settled "
                "tank a median %.2f K above its setpoint.",
                self.model.setpoint_overshoot_k,
            )

        if heat_pump_max_c is None:
            logger.info(
                "Boiler thermal calibration: no booster heater run found - the "
                "heat pump's tank limit, the tank's maximum and the booster's heat "
                "stay unidentified, so the optimizer does not plan with them."
            )
        else:
            logger.info(
                "Boiler thermal calibration: booster took over at a median tank "
                "temperature of %.1f degC (the heat pump's own limit), heated the "
                "tank to a median %.1f degC (its maximum), delivering %s W for %s W "
                "drawn.",
                heat_pump_max_c,
                max_tank_c,
                "unknown" if booster_heat_w is None else f"{booster_heat_w:.0f}",
                "unknown"
                if booster_electrical_w is None
                else f"{booster_electrical_w:.0f}",
            )

        return df

    def _identify_supply_margin(self, df: pd.DataFrame) -> float | None:
        """How much hotter the supply runs than the tank it charges once past a
        run's first step (K): the median, over those rows the compressor heats
        the tank, of the supply temperature minus the tank's
        energy temperature - the mixed tank at the run's onset (see
        BoilerThermalModel.mixed_temperature) plus the calorimetric heat put in
        since, over the tank's heat capacity, at the middle of the row. That is
        the temperature the plan's lumped tank stands for, so the heat pump's
        power, which follows its supply temperature, is costed against it (see
        MPCOptimizer._power_line_coefficients). The sensors themselves lag it by
        up to 7 K a quarter hour into a run: measured against them, the margin
        held part of that lag, and the plan's supply came out 5-7 K low. Losses
        over a run (~60 W against ~6.6 kW of heat) are left out.

        Past the first step, because a run starts from a loop that has cooled
        to the tank's own temperature or below (real data: 2.8 K below the tank
        over the first quarter hour, 9.3 K above it from then on); the plan
        costs that step by its measured power instead (see
        HeatPumpCOPModel.start_step_power_w). The first step is
        MPCConfig.step_hours, the step the plan starts a run in. None without a
        supply temperature to measure it by.
        """

        if "T_supply" not in df.columns:
            return None

        compressor = (
            df["boiler_on"]
            & ~df["booster_on"]
            & (pd.to_numeric(df["flow_lpm"], errors="coerce") > 0)
        ).to_numpy(dtype=bool)
        onset = compressor & ~np.r_[False, compressor[:-1]]
        seconds = elapsed_seconds(df)
        step_s = np.r_[np.diff(seconds), 0.0]
        since_start_s = seconds - pd.Series(np.where(onset, seconds, np.nan)).ffill()
        heat_j = (
            pd.to_numeric(df["q_in_override_w"], errors="coerce").to_numpy() * step_s
        ) * compressor
        heat_so_far_j = (
            pd.Series(heat_j).groupby(np.cumsum(onset)).cumsum() - heat_j / 2
        )
        onset_temperature_c = pd.Series(
            np.where(
                onset,
                self.model.mixed_temperature(
                    df["T_top"].to_numpy(dtype=float),
                    df["T_bottom"].to_numpy(dtype=float),
                    df["T_ambient"].to_numpy(dtype=float),
                ),
                np.nan,
            )
        ).ffill()
        energy_temperature_c = onset_temperature_c + heat_so_far_j / (
            water_j_per_k(self.model.volume_l)
        )
        margin = (
            pd.to_numeric(df["T_supply"], errors="coerce").reset_index(drop=True)
            - energy_temperature_c
        )
        first_step = since_start_s.to_numpy() < MPCConfig().step_hours * 3600.0

        values = margin[compressor & ~first_step].dropna()

        return float(values.median()) if len(values) else None

    def _identify_setpoint_overshoot(self, df: pd.DataFrame) -> float | None:
        """How far the tank average ends above the SWW setpoint,
        PLANNER_CHECK_SETTLE_S after a heat pump run that stopped by itself on
        it: the median over those runs; None without such a run.

        The heat pump stops when its own sensor reaches the setpoint, while the
        tank sensors still read below it (real data: a median 1.5 K); the heat
        left in the plate exchanger and the loops then mixes through, and the settled
        tank ends above the setpoint (real data: a median 1.75 K, quartiles
        1.5-1.77 K over 50 runs). Runs with the booster are left out - it has
        its own thermostat - and so are runs that settled below the setpoint:
        those stopped on the heat pump's own limit instead. The median, because
        planning counts this heat as what a run really puts in (see
        MPCOptimizer), rather than subtracting it from the setpoint.
        """

        if "setpoint" not in df.columns:
            return None

        setpoint = pd.to_numeric(df["setpoint"], errors="coerce")
        heating = df["boiler_on"]
        run = (heating & ~heating.shift(fill_value=False)).cumsum()
        with_booster = df["booster_on"].groupby(run).transform("any")
        last = heating & ~heating.shift(-1, fill_value=False) & ~with_booster
        T_average = (df["T_top"] + df["T_bottom"]) / 2.0
        settle = timedelta(seconds=self.PLANNER_CHECK_SETTLE_S)
        overshoots = []

        for stop in df.index[last]:
            following = df.loc[stop:].iloc[1:]
            settled_at = following.index[
                following["time"] >= df.at[stop, "time"] + settle
            ]

            if len(settled_at) == 0:
                continue

            settled = settled_at[0]

            if following.loc[:settled, "boiler_on"].any():
                continue

            overshoot = T_average[settled] - setpoint[stop]

            if overshoot > 0:
                overshoots.append(float(overshoot))

        if not overshoots:
            return None

        return float(np.median(overshoots))

    # The tank counts as mixed where its sensors read within this of each other:
    # two steps of their 0.5 K resolution.
    MIXED_SPREAD_K = 1.0
    # Fewer runs than this cannot tell the layer's size from its temperature:
    # the two trade off against each other.
    MIN_COLD_LAYER_RUNS = 10
    # Runs hotter than the previous one left the tank are mostly legionella
    # runs, a few a month: fewer than this and one tap during a run could set
    # the flow sensor's gain.
    MIN_GAIN_RUNS = 3

    # The mark of cold water drawn in: the bottom sensor this much below its
    # highest of the past quarter hour. Over 90 days of real data no idle
    # quarter hour between midnight and 6 h showed it, against 19-36% of them
    # at 21-22 h, and 1% even with nobody home (timed appliances, trackers).
    DRAW_BOTTOM_DROP_K = 1.0
    DRAW_WINDOW = pd.Timedelta(minutes=15)
    # Where the standing loss's fit starts (W/K): an insulated 200 l
    # cylinder's order, which the fit moves off - one parameter, smooth in it.
    INITIAL_UA_W_PER_K = 2.0
    # A run's rest cools the tank a few sensor steps (TANK_SENSOR_RESOLUTION_K),
    # so where the sensors sit in it shows only over many rests: fewer leave
    # the thermocline unidentified. On real data the two halves of 113 runs
    # put even the standing loss at 3.3 and 2.9 W/K.
    MIN_THERMOCLINE_RESTS = 30

    def _identify_standing_loss(self, df: pd.DataFrame) -> tuple[float, float] | None:
        """(the tank's heat loss coefficient to its surroundings W/K, its
        standard error) from the tank at rest after its runs; None without
        such a rest. Fewer rests leave it noisier, not biased: its standard
        error says how well they pin it down.

        Read as the single tank the plan heats (see
        physics.lumped_tank_state_space), at its sensors' average: a run
        leaves the tank mixed and no draw has come since. Through the sensors
        as nodes of their own, the cold layer warming against the tank, the
        loss came out 1.8-2.1 W/K, and a tank carried on from its last tap at
        that loss went into the next run 2.7 K warmer than the run's own heat
        balance put it (78 runs, Jul-Oct 2026). With the cold layer counted
        (see BoilerThermalModel.mixed_temperature) it came out 2.42 W/K
        instead of 2.22, and the later 20% of rests, not fitted on, 4 h on
        -0.13 K off (MAE 0.20) instead of -0.05 (0.17) (22 rests, Oct-Dec
        2026).

        Over the rest that follows a run - from the tank settled until the next
        draw (DRAW_BOTTOM_DROP_K) or run - which is what a run has to carry the
        tank to its target over. The loss is not one constant there: the loop
        to the plate exchanger leaves a run as hot as the tank and cools over
        the next hours, after which it draws heat from it (113 runs: 0.05 K in
        the first hour, 0.36 K in the fifth; a loop node fitted on rest after
        runs and at night alike, some 40-50 l of water). One node read from
        the rest after runs puts the tank at an 18:00 target 0.26 K too cold
        on average, against 0.70 K for the 5.1 W/K the tap-free nights show
        (107 runs ending before it) - what decides how hot a run must end; the
        loop node itself gained little more there (0.08 K), only by night,
        where every replan reads the tank anew. And steadier over the season
        than the nights: 2.4-3.8 W/K month by month against 6.2 in June to 4.1
        in October.
        """

        boiler_on = df["boiler_on"].to_numpy(dtype=bool)
        bottom = df["T_bottom"].to_numpy(dtype=float)
        heat_c = (df["T_top"].to_numpy(dtype=float) + bottom) / 2.0
        ambient = df["T_ambient"].to_numpy(dtype=float)
        dt = df["dt_seconds"].to_numpy(dtype=float)
        bottom_c = pd.Series(bottom, index=df["time"])
        drawn = (
            bottom_c.rolling(self.DRAW_WINDOW).max() - bottom_c
            >= self.DRAW_BOTTOM_DROP_K
        ).to_numpy()
        rests = []

        for _, _, settled in self._run_balance_spans(df):
            end = settled

            while end + 1 < len(df) and not (boiler_on[end + 1] or drawn[end + 1]):
                end += 1

            if end > settled:
                rests.append(np.arange(settled, end + 1))

        if not rests:
            return None

        def residuals(p: np.ndarray) -> np.ndarray:
            (rate,) = lumped_tank_state_space(self.volume_l, p[0])[0][0]
            errors = []

            for rest in rests:
                state = heat_c[rest[0]]
                predicted = [state]

                for k in rest[1:]:
                    decay = np.exp(rate * dt[k])
                    state = decay * state + (1.0 - decay) * ambient[k - 1]
                    predicted.append(state)

                errors.append(np.asarray(predicted) - heat_c[rest])

            return np.concatenate(errors)

        fit = least_squares(
            residuals, [self.INITIAL_UA_W_PER_K], bounds=([0.0], [np.inf])
        )

        return float(fit.x[0]), float(self._parameter_std_errors(fit)[0])

    def _identify_thermocline(
        self, df: pd.DataFrame
    ) -> tuple[float | None, float | None, float | None]:
        """(the volume below the top sensor l, below the bottom sensor l, the
        thickness of the front between the hot water and the mains water
        drawn in l; see physics.tank_sensor_temperatures), fitted on the
        sensors over the rests between runs, every quarter hour. The hot
        water is the tank as its run left it, settled and mixed, cooling on
        the standing loss the plan coasts with; the tank's heat is its mixed
        temperature, the draws' share of it the cold water's. Nones with
        fewer than MIN_THERMOCLINE_RESTS rests or no cold layer identified.

        The front, not the cold layer's share, sets what the sensors read: a
        draw takes hot water from the top and lets mains water in at the
        bottom, so a sensor holds until the front reaches it. Fitted on Jun -
        Oct 2026: the bottom sensor above 103 l, the top above 136 l, the
        front 33 l - the top below the outlet, which a run's circulation
        leaves warmer water above (see _identify_flow_gain)."""

        model = self.model

        if model is None or model.cold_layer_fraction is None:
            return None, None, None

        boiler_on = df["boiler_on"].to_numpy(dtype=bool)
        top = df["T_top"].to_numpy(dtype=float)
        bottom = df["T_bottom"].to_numpy(dtype=float)
        ambient = df["T_ambient"].to_numpy(dtype=float)
        seconds = elapsed_seconds(df)
        mixed_c = model.mixed_temperature(
            top, bottom, ambient, tank_stratification_k(top, bottom, boiler_on, seconds)
        )
        (rate,) = lumped_tank_state_space(model.volume_l, model.ua_w_per_k)[0][0]
        step_s = MPCConfig().step_hours * 3600.0
        rows, hot_c, mains_c = [], [], []

        for _, _, settled in self._run_balance_spans(df):
            end = settled

            while end + 1 < len(df) and not boiler_on[end + 1]:
                end += 1

            rest = np.unique(
                np.searchsorted(
                    seconds, np.arange(seconds[settled], seconds[end], step_s)
                )
            )

            if len(rest) < 2:
                continue

            decay = np.exp(rate * (seconds[rest] - seconds[settled]))
            rows.append(rest)
            hot_c.append(
                np.maximum(
                    ambient[rest] + (mixed_c[settled] - ambient[rest]) * decay,
                    mixed_c[rest],
                )
            )
            mains_c.append(
                np.full(
                    len(rest),
                    mains_water_temperature_c(df["time"].iloc[settled].dayofyear),
                )
            )

        if len(rows) < self.MIN_THERMOCLINE_RESTS:
            return None, None, None

        rest = np.concatenate(rows)
        hot = np.concatenate(hot_c)
        mains = np.concatenate(mains_c)
        volume_l = model.volume_l

        def residuals(p: np.ndarray) -> np.ndarray:
            fitted = replace(
                model,
                top_sensor_volume_l=p[0],
                bottom_sensor_volume_l=p[1],
                thermocline_width_l=p[2],
            )
            top_c, bottom_c = tank_sensor_temperatures(
                fitted, hot, mixed_c[rest], mains
            )

            return np.concatenate([top_c - top[rest], bottom_c - bottom[rest]])

        # Both sensors somewhere in the tank; the front thinner than the tank
        # and thicker than a litre, below which it is a step the quarter
        # hours cannot tell from one.
        fit = least_squares(
            residuals,
            [0.75 * volume_l, 0.5 * volume_l, 0.1 * volume_l],
            bounds=([0.0, 0.0, 1.0], [volume_l, volume_l, volume_l]),
        )

        return float(fit.x[0]), float(fit.x[1]), float(fit.x[2])

    def _run_balance_spans(self, df: pd.DataFrame) -> list[tuple[int, int, int]]:
        """(onset, stop, settled) rows of each heat pump run a heat balance can
        close over: the tank settled POST_HEATING_TAIL_SECONDS after the run -
        the heat left in the loop has reached it - with no heating meanwhile and
        its sensors reading it mixed (MIXED_SPREAD_K)."""

        heating = (df["boiler_on"] & ~df["booster_on"]).to_numpy(dtype=bool)
        boiler_on = df["boiler_on"].to_numpy(dtype=bool)
        seconds = elapsed_seconds(df)
        spread = (df["T_top"] - df["T_bottom"]).abs().to_numpy(dtype=float)
        spans = []

        for i in np.flatnonzero(heating & ~np.r_[False, heating[:-1]]):
            if i == 0:
                continue

            j = i

            while j < len(df) and heating[j]:
                j += 1

            k = int(
                np.searchsorted(
                    seconds,
                    seconds[min(j, len(df) - 1)] + self.POST_HEATING_TAIL_SECONDS,
                )
            )

            if (
                k >= len(df)
                or boiler_on[j : k + 1].any()
                or seconds[k] - seconds[j] > 2.0 * self.POST_HEATING_TAIL_SECONDS
                or spread[k] > self.MIXED_SPREAD_K
            ):
                continue

            spans.append((int(i), j, k))

        return spans

    def _identify_flow_gain(self, df: pd.DataFrame) -> float | None:
        """The water's flow per unit of the flow sensor's reading (-; see
        BoilerThermalModel.flow_gain): the tank's rise plus the standing loss
        over the heat the reading gives going in, summed over the stretches of
        runs where the tank was mixed and hotter than the previous run had left
        it. None without MIN_GAIN_RUNS of them.

        A run's circulation does not reach the top of the tank: above where it
        draws, warmer water from earlier stands still until the circulated
        water passes its temperature, and only then mixes in - so earlier in a
        run the sensors show only part of the tank's heat. Hotter than the
        previous run left it, no warmer water can stand above the draw, so the
        whole tank heats: legionella runs past 48 degC, by the heat pump and by
        the booster alike (real data, 11 runs Jun-Oct 2026: 1.12 at the
        compressor's 2.9 K rise, 1.13 at the booster's 1.4 K - a proportional
        error, so the flow's). A stretch counts once it has had at least two
        sensor steps of heat, so the sensors' resolution does not dominate it.
        """

        on = df["boiler_on"].to_numpy(dtype=bool)
        seconds = elapsed_seconds(df)
        step_s = np.r_[np.diff(seconds), 0.0]
        top = df["T_top"].to_numpy(dtype=float)
        bottom = df["T_bottom"].to_numpy(dtype=float)
        average = (top + bottom) / 2.0
        T_ambient = df["T_ambient"].to_numpy(dtype=float)
        heat_j = (
            pd.to_numeric(df["q_in_override_w"], errors="coerce").fillna(0.0).to_numpy()
            * step_s
        )
        loss_j = self.model.ua_w_per_k * (average - T_ambient) * step_s
        heat_capacity_j_per_k = water_j_per_k(self.model.volume_l)
        settled = {i: k for i, _, k in self._run_balance_spans(df)}
        onsets = np.flatnonzero(on & ~np.r_[False, on[:-1]])
        rise_c = heat_c = 0.0
        runs = 0

        for previous, i in zip(onsets[:-1], onsets[1:], strict=True):
            if previous not in settled:
                continue

            end = i

            while end + 1 < len(on) and on[end + 1]:
                end += 1

            hotter = np.flatnonzero(
                (np.abs(top[i:end] - bottom[i:end]) <= self.MIXED_SPREAD_K)
                & (
                    average[i:end]
                    > average[settled[previous]] + TANK_SENSOR_RESOLUTION_K
                )
            )

            if not hotter.size:
                continue

            start = i + int(hotter[0])
            heat = heat_j[start:end].sum() / heat_capacity_j_per_k

            if heat < 2.0 * TANK_SENSOR_RESOLUTION_K:
                continue

            rise_c += (
                average[end]
                - average[start]
                + loss_j[start:end].sum() / heat_capacity_j_per_k
            )
            heat_c += heat
            runs += 1

        if runs < self.MIN_GAIN_RUNS:
            return None

        return rise_c / heat_c

    def _identify_cold_layer(
        self, df: pd.DataFrame
    ) -> tuple[float | None, float | None, float | None, float | None]:
        """(the layer's share of the volume, its temperature above the tank's
        surroundings K, stratification K at which it is full, how much warmer
        than the top sensor it can be K) from the closed
        heat balance of
        each heat pump run; None for each without enough runs, or for a fit with
        no physical meaning.

        Two sensors are two points in a stratified tank, so their average is not
        the tank's mean temperature: tapping lets cold water in at the bottom,
        and how much of the tank lies at what temperature between the sensors
        neither of them shows. A run ends in a mixed tank, whose sensors do read
        its mean, so the mean before the run is the settled tank after it - once
        the heat left in the loop has reached the tank (POST_HEATING_TAIL_SECONDS)
        - less the calorimetric heat put in and plus the standing loss meanwhile.
        That mean is modelled as the sensors' average with a share of the tank at
        the layer's temperature, in proportion to the stratification they show,
        full at the stratification typical of a run start: a tank mixed by a run
        has none until it is tapped again.

        The heat put in is the water's (see BoilerThermalModel.flow_gain). The
        layer is the water neither sensor shows, at an effective temperature:
        cold water below the bottom one, and above where a run's circulation
        draws, warmer water left by the previous run - so a cold tank holds
        more heat than its sensors' average and a warm one less (real data:
        44% at 24 degC, the tank before a run within 0.5-1.1 K of its closed
        balance on 30 days not fitted on). Read where a run first mixed the
        sensors instead, it misses that warmer water: the circulation only
        reaches it once it passes its temperature (real data, 15 October 2026:
        the sensors met at 20.0 degC with 1.8 K of heat in, the whole tank was at
        22 degC before the run).
        Its temperature follows the surroundings, as a constant it did not: the
        layer the runs' balance asked for fell from 24-25 degC in Jul-Sep to
        22-23 in October, with the surroundings from 25 to 21 degC. Over the
        later 30% of 105 runs (Jun-Oct 2026), fitted on the rest, the tank
        before a run came out within 0.81 K (bias -0.01) instead of 1.12
        (+0.97); the mains water's seasonal course (see
        physics.mains_water_temperature_c) gave 0.86 (+0.50). Water standing in
        the loop to the plate exchanger cools to the surroundings between runs,
        and the circulation stirs it in as a run starts.
        The stratification is held since the tank was last mixed (see
        physics.tank_stratification_k), as the plan reads it. Read from the
        sensors' difference instead, the layer came and went with each sensor
        step at rest: over 90 days the mixed tank rose more than 0.5 K at rest
        219 times, against 54 held - nearly all within half an hour of a run,
        the loop's heat reaching the tank. The tank before a run came out alike
        on runs left out of the fit (0.99 against 1.02 K mean error).
        """

        seconds = elapsed_seconds(df)
        step_s = np.r_[np.diff(seconds), 0.0]
        heat_w = pd.to_numeric(df["q_in_override_w"], errors="coerce").fillna(0.0)
        top = df["T_top"].to_numpy(dtype=float)
        bottom = df["T_bottom"].to_numpy(dtype=float)
        ambient = df["T_ambient"].to_numpy(dtype=float)
        stratification = tank_stratification_k(
            top, bottom, df["boiler_on"].to_numpy(dtype=bool), seconds
        )
        loss_w = self.model.ua_w_per_k * ((top + bottom) / 2.0 - ambient)
        net_j = (heat_w.to_numpy() - loss_w) * step_s
        heat_capacity_j_per_k = water_j_per_k(self.model.volume_l)
        starts = []

        for i, _, k in self._run_balance_spans(df):
            settled_c = (top[k] + bottom[k]) / 2.0
            mean_c = settled_c - float(net_j[i:k].sum()) / heat_capacity_j_per_k
            starts.append(
                (
                    top[i - 1],
                    bottom[i - 1],
                    ambient[i - 1],
                    stratification[i - 1],
                    mean_c,
                )
            )

        if len(starts) < self.MIN_COLD_LAYER_RUNS:
            return None, None, None, None

        top_c, bottom_c, ambient_c, held_k, mean_c = map(
            np.asarray, zip(*starts, strict=True)
        )
        average_c = (top_c + bottom_c) / 2.0
        above_ambient_c = average_c - ambient_c
        # Held since the tank was last mixed and beyond one sensor step, as
        # BoilerThermalModel.mixed_temperature reads it.
        stratification_k = held_k - TANK_SENSOR_RESOLUTION_K
        spread_k = float(np.median(stratification_k))

        if spread_k <= self.MIXED_SPREAD_K:
            return None, None, None, None

        share = np.clip(stratification_k / spread_k, 0.0, 1.0)
        # mean - average = -fraction * share * (average - ambient - layer),
        # layer above the ambient: linear in (fraction, fraction * layer).
        (fraction, fraction_layer), *_ = np.linalg.lstsq(
            np.column_stack([-share * above_ambient_c, share]),
            mean_c - average_c,
            rcond=None,
        )

        if not 0.0 < fraction < 1.0:
            return None, None, None, None

        layer_k = float(fraction_layer / fraction)
        # Somewhere between freezing and the hottest the tank read.
        lowest_k = -float(ambient_c.min())
        highest_k = float(top_c.max() - ambient_c.max())

        if not lowest_k < layer_k < highest_k:
            return None, None, None, None

        # The stratification at which the layer is full is learned with the
        # rest, from that start: the median stratification only set a scale,
        # and the layer fills well before it (real data: 2.65 K against 7.5 K;
        # the tank's mean before a run within 0.86 K instead of 1.2 K on runs
        # left out of the fit).
        # At most above_top warmer than the top sensor, as mixed_temperature
        # reads it: never warmer than the hottest the top read, nor below it.
        def residuals(p: np.ndarray) -> np.ndarray:
            f, layer, spread, above_top = p
            share = np.clip(stratification_k / spread, 0.0, 1.0)
            layer_c = np.minimum(ambient_c + layer, top_c + above_top)
            return average_c - f * share * (average_c - layer_c) - mean_c

        max_spread_k = float(stratification_k.max())
        fit = least_squares(
            residuals,
            [fraction, layer_k, min(spread_k, max_spread_k), 0.0],
            bounds=(
                [0.0, lowest_k, self.MIXED_SPREAD_K, 0.0],
                [
                    1.0,
                    highest_k,
                    max(max_spread_k, spread_k),
                    float(top_c.max() - top_c.min()),
                ],
            ),
        )
        fraction, layer_k, spread_k, above_top_k = map(float, fit.x)

        return fraction, layer_k, spread_k, above_top_k

    def _identify_heat_input_ramp(
        self, df: pd.DataFrame
    ) -> tuple[float | None, float | None]:
        """(steady heat into the tank W, ramp duration s) from the calorimetry
        of real runs; (None, None) when too few runs show both.

        A compressor does not deliver its output the moment it starts: it
        modulates up, and the loop between it and the tank has to warm through
        first. On this installation the measured heat rises from about 1 kW in
        the first five minutes to some 6.6 kW after twenty (80 runs), while
        planning used one constant 4.8 kW from the first second - which is why
        the planning model ran the tank up 7.6 K too warm over the first step
        it executes (see validate()'s planner metrics).

        The steady output is the median calorimetric heat at least
        RAMP_STEADY_AFTER_SECONDS into a run. The ramp is then read off the
        energy it costs rather than fitted to the curve's shape: a rise that
        reaches full output at T delivers q_steady * T / 2 less than a constant
        q_steady would have, and past T that shortfall stops growing. Measuring
        it at RAMP_DEFICIT_AT_SECONDS therefore gives T = 2 * shortfall /
        q_steady. Stating it that way is what keeps a whole run's energy right,
        which is what the tank's end temperature - and so the setpoint a run is
        given - depends on. Booster rows are left out: that is a resistive
        element with its own constant rating, identified separately.
        """

        steady_values, runs, _ = self._ramp_runs(df)

        if len(runs) < self.MIN_RAMP_RUNS:
            return None, None

        steady = float(np.median(steady_values))
        ramp = 2.0 * float(np.median([deficit for _, _, deficit in runs])) / steady

        if not 0.0 < ramp <= self.MAX_RAMP_SECONDS:
            return None, None

        return steady, ramp

    def _ramp_runs(
        self, df: pd.DataFrame
    ) -> tuple[
        list[float], list[tuple[int, float, float]], list[tuple[int, float, float]]
    ]:
        """The steady heat (W) of every run that shows one, (first row, steady
        heat W, start-up shortfall J) of each that also shows its whole
        start-up (see _identify_heat_input_ramp), and the same of each that
        shows its whole rise again after its last defrost, measured from where
        the defrost ended."""

        q = df["q_in_override_w"].to_numpy(dtype=float)
        on = df["boiler_on"].to_numpy(dtype=bool)
        booster = df["booster_on"].to_numpy(dtype=bool)
        # Nor a defrost: the compressor stops, the heat is the tank's own and
        # the output rises again after it. A start-up with one in it read as
        # some 1 kWh short (real data, Oct 2026: 5 runs, 4.5 K behind the
        # plan by 30 minutes); counted, they put the start-up line 25 Wh
        # higher at 15 degC.
        defrost = defrost_active(df).to_numpy()
        seconds = elapsed_seconds(df)

        steady_values: list[float] = []
        runs: list[tuple[int, float, float]] = []
        restarts: list[tuple[int, float, float]] = []

        for start in np.flatnonzero(on & ~np.r_[True, on[:-1]]):
            end = start

            while end + 1 < len(on) and on[end + 1]:
                end += 1

            since = seconds[start : end + 1] - seconds[start]
            heat = q[start : end + 1]
            usable = (
                ~np.isnan(heat) & ~booster[start : end + 1] & ~defrost[start : end + 1]
            )
            settled = usable & (since >= self.RAMP_STEADY_AFTER_SECONDS)

            if settled.sum() < 2:
                continue

            steady = float(np.median(heat[settled]))
            steady_values.append(steady)

            # Each reading is the mean over its own interval up to the next
            # one, so the heat delivered is their sum times those intervals.
            # The trapezoid rule read them as instants and halved the slow
            # first reading and the full last one, which put the shortfall
            # about 0.2 kWh low on real data. A run with a reading missing
            # inside the window is left out: the gap would count as shortfall.
            # From the run's start, and from where its last defrost ended.
            defrosts = np.flatnonzero(defrost[start : end + 1])
            origins = [(start, runs)] + (
                [(start + int(defrosts[-1]) + 1, restarts)]
                if defrosts.size and start + defrosts[-1] < end
                else []
            )

            for first, found in origins:
                elapsed = seconds[first : end + 1] - seconds[first]
                window = elapsed < self.RAMP_DEFICIT_AT_SECONDS

                if (
                    elapsed.max() < self.RAMP_DEFICIT_AT_SECONDS
                    or not usable[first - start :][window].all()
                ):
                    continue

                interval_s = np.diff(seconds[first : end + 1])[window[:-1]]
                delivered = float((heat[first - start :][window] * interval_s).sum())
                shortfall_j = steady * float(interval_s.sum()) - delivered
                found.append((int(start), steady, shortfall_j))

        return steady_values, runs, restarts

    def _identify_booster(
        self, df: pd.DataFrame
    ) -> tuple[float | None, float | None, float | None, float | None]:
        """(heat pump max tank temperature degC, max tank temperature degC,
        booster heat W, electrical W drawn meanwhile) from the heating runs where
        the booster took over; None for what the data cannot show.

        The booster engages because the compressor cannot lift the tank any
        further (its supply temperature limit minus the plate exchanger's approach), so
        the tank temperature at booster onset is the heat pump's own limit
        (real data: 55.0-55.5 degC in every session). It then heats until the
        tank's thermostat cuts it out, and the tank keeps warming a little after
        that from the heat still in the loop and from mixing (real data: 0.5-1.3 K
        within PLANNER_CHECK_SETTLE_S). So a run's peak is taken over its booster
        rows plus that settling time (cut short if heating starts again), and the
        tank's maximum is the highest peak over runs (real data: 61.1 degC, runs
        reaching 57.0-61.1): the thermostat cuts out at the highest setpoint a
        run was made with, while lower peaks only show runs stopped early or made
        at a lower setpoint. Each peak is a 5-minute mean of both sensors, which
        already damps a one-off reading. It is still the most the tank has been
        shown to reach, not necessarily the most the boiler could take. The
        booster is a resistive element with a fixed rating, so its heat is the
        median calorimetric heat over its rows - robust to the partial first and
        last rows - and its draw the median measured power over them.
        """

        booster = df["booster_on"] & df["boiler_on"]

        if not booster.any():
            return None, None, None, None

        onset = booster & ~booster.shift(fill_value=False)
        last = booster & ~booster.shift(-1, fill_value=False)
        T_average = (df["T_top"] + df["T_bottom"]) / 2.0
        settle = timedelta(seconds=self.PLANNER_CHECK_SETTLE_S)
        peaks = []

        for start, stop in zip(df.index[onset], df.index[last], strict=True):
            following = df.loc[stop:].iloc[1:]
            settling = following[following["time"] <= df.at[stop, "time"] + settle]
            heating_again = settling["boiler_on"].to_numpy(dtype=bool)

            if heating_again.any():
                settling = settling.iloc[: int(heating_again.argmax())]

            end = settling.index[-1] if len(settling) else stop
            peaks.append(float(T_average.loc[start:end].max()))

        # From the corrected flow (see BoilerThermalModel.flow_gain) the
        # resistive element's heat is its draw.
        booster_heat_w = df.loc[booster, "q_in_override_w"].median()
        booster_electrical_w = (
            df.loc[booster, "power"].median() if "power" in df.columns else np.nan
        )

        return (
            float(T_average[onset].median()),
            float(np.max(peaks)),
            None if np.isnan(booster_heat_w) else float(booster_heat_w),
            None if np.isnan(booster_electrical_w) else float(booster_electrical_w),
        )

    # validate() compares the planning model with the tank this long after a run
    # ends: the sanitary pump circulates the tank through the plate exchanger
    # while it heats (UA_mix_active sits at its sampling-resolution ceiling),
    # so by then the two-sensor average is a fair stand-in for its mean
    # temperature - unlike mid-run, when the sensors read the circulation: the
    # heat enters at the bottom (the bottom sensor catches the top up), and the
    # top sensor drops as a run starts (median 5 K over 50 runs).
    PLANNER_CHECK_SETTLE_S = 900.0

    def _planner_run_errors(
        self, df: pd.DataFrame, cop: HeatPumpCOPModel | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Replays MPCOptimizer's single-node planning model (lumped_tank_state_space
        with the heat it plans: BoilerThermalModel.heat_at the outdoor
        temperature less the defrosts expected past the start-up, on its ramp
        from a start - a start's own defrost in it - but not where the zone
        hands the running compressor over) over every real heating run in
        `df` it can follow without a data gap or a following run interfering,
        from the tank as the plan reads it at the run's start - mixed, the cold
        layer below the sensors included (see BoilerThermalModel
        .mixed_temperature) - with the run's real on/off timing. Returns planned
        minus real tank (K) after one MPC step (MPCConfig.step_hours - the step
        the optimizer actually executes) and PLANNER_CHECK_SETTLE_S after the run
        ends - the checks that matter for planning.

        Both against the tank's heat, not the sensors: a run stirs the cold
        layer up past them, and their average fell 4 K below the plan in the
        first step while heat went in (real data, 77 runs). After the run the
        tank is mixed and read as the plan reads it; after the first step it is
        that tank less the heat measured going in since (the calorimetry, see
        prepare()) plus the standing loss meanwhile - the heat balance that
        _identify_cold_layer reads the layer from. Where that heat is not
        measured, no first-step error is given.
        """

        model = self.model
        a, b = lumped_tank_state_space(model.volume_l, model.ua_w_per_k)
        seconds = elapsed_seconds(df)
        top = df["T_top"].to_numpy(dtype=float)
        bottom = df["T_bottom"].to_numpy(dtype=float)
        T_ambient = df["T_ambient"].to_numpy(dtype=float)
        on = df["boiler_on"].to_numpy(dtype=bool)
        T_tank = model.mixed_temperature(
            top, bottom, T_ambient, tank_stratification_k(top, bottom, on, seconds)
        )
        heat_w = pd.to_numeric(df["q_in_override_w"], errors="coerce").to_numpy()
        loss_w = model.ua_w_per_k * ((top + bottom) / 2.0 - T_ambient)
        net_j = (np.where(on, heat_w, 0.0) - loss_w) * np.r_[np.diff(seconds), 0.0]
        heat_capacity_j_per_k = water_j_per_k(model.volume_l)
        booster = (
            df["booster_on"].to_numpy(dtype=bool)
            if "booster_on" in df.columns
            else np.zeros(len(df), dtype=bool)
        )
        heat_pump_max_c = model.heat_pump_max_tank_temperature_c
        outdoor_c = (
            pd.to_numeric(df["T_outdoor"], errors="coerce").to_numpy()
            if "T_outdoor" in df.columns
            else np.full(len(df), np.nan)
        )
        state = df["state"].to_numpy()
        max_gap_seconds = self.MAX_DT_SECONDS_MULTIPLE * float(
            np.median(np.diff(seconds))
        )
        discretized: dict[float, tuple[np.ndarray, np.ndarray]] = {}
        first_step_seconds = MPCConfig().step_hours * 3600.0
        first_step_errors: list[float] = []
        run_end_errors: list[float] = []

        for start in np.flatnonzero(on & ~np.r_[True, on[:-1]]):
            end = start
            while end + 1 < len(on) and on[end + 1]:
                end += 1

            if end + 1 >= len(on):
                continue

            first_check = int(
                np.searchsorted(seconds, seconds[start] + first_step_seconds)
            )
            settled = int(
                np.searchsorted(seconds, seconds[end + 1] + self.PLANNER_CHECK_SETTLE_S)
            )

            if (
                settled >= len(seconds)
                or on[end + 1 : settled + 1].any()
                or np.any(np.diff(seconds[start : settled + 1]) > max_gap_seconds)
            ):
                continue

            T = T_tank[start]
            # As the plan has it: a run the zone hands over is at speed, one
            # the compressor starts for rises to its heat at the outdoor
            # temperature it starts at (see MPCOptimizer._ramp_fraction).
            ramp = (
                None
                if start > 0 and state[start - 1] == self.states.heating
                else model.ramp_seconds_at(
                    cop, None if np.isnan(outdoor_c[start]) else float(outdoor_c[start])
                )
            )

            for i in range(start, settled):
                dt = float(seconds[i + 1] - seconds[i])
                if dt not in discretized:
                    discretized[dt] = discretize_zoh(a, b, dt)
                a_d, b_d = discretized[dt]

                # Same heat sources MPCOptimizer plans with: the booster at its
                # identified heat, the heat pump at its heat line less the
                # defrosts expected past the start-up, never lifting the tank
                # past its own limit (it modulates down there).
                booster_step = bool(on[i] and booster[i])
                booster_heat_w = model.booster_heat_w

                if booster_step and booster_heat_w is not None:
                    q_in = booster_heat_w
                elif on[i]:
                    at_c = None if np.isnan(outdoor_c[i]) else float(outdoor_c[i])
                    q_in = model.heat_at(cop, at_c) - (
                        cop.defrost_heat_w(at_c) if cop is not None else 0.0
                    )

                    # Coming up to speed: the step's mean share of a linear
                    # rise. Its share at the step's start instead left out half
                    # a step of the ramp - 0.28 kWh a run, and every run 1.2 K
                    # colder than the plan really makes it.
                    if ramp:
                        t0 = seconds[i] - seconds[start]
                        t1 = t0 + dt
                        rising_s = np.clip([t0, t1], 0.0, ramp)
                        risen = (rising_s[1] ** 2 - rising_s[0] ** 2) / (2.0 * ramp)
                        q_in *= (risen + max(t1 - ramp, 0.0) - max(t0 - ramp, 0.0)) / dt
                else:
                    q_in = 0.0

                T_next = a_d[0, 0] * T + b_d[0, 0] * T_ambient[i] + b_d[0, 1] * q_in

                if on[i] and not booster_step and heat_pump_max_c is not None:
                    T_next = min(T_next, max(heat_pump_max_c, T))

                T = T_next

                if i + 1 == first_check and not np.isnan(net_j[i + 1 : settled]).any():
                    heat_since_c = net_j[i + 1 : settled].sum() / heat_capacity_j_per_k
                    first_step_errors.append(T - (T_tank[settled] - heat_since_c))

            run_end_errors.append(T - T_tank[settled])

        return np.array(first_step_errors), np.array(run_end_errors)

    def validate(self, df: pd.DataFrame) -> dict[str, float]:
        """The plan's tank on the runs of the later share of `df` the
        calibration left out (see _planner_run_errors): planned minus real (K),
        median and mean absolute, after the first plan step and after the run."""

        if self.model is None:
            raise RuntimeError("Model must be calibrated before validation.")

        df = self._within_gaps(self.prepare(df))
        test_df = df.iloc[int(len(df) * self.TRAIN_RATIO) :].reset_index(drop=True)

        # Imported here: features.cop imports this module.
        from features.cop import HeatPumpCOPIdentifier

        cop = HeatPumpCOPIdentifier(key="dhw")

        if self.models_path is not None:
            cop.load(self.models_path)

        first_step_errors, run_end_errors = self._planner_run_errors(test_df, cop.model)

        def _median_and_mae(errors: np.ndarray) -> tuple[float, float]:
            if errors.size == 0:
                return float("nan"), float("nan")
            return float(np.median(errors)), float(np.mean(np.abs(errors)))

        first_step_bias_k, first_step_mae_k = _median_and_mae(first_step_errors)
        run_end_bias_k, run_end_mae_k = _median_and_mae(run_end_errors)

        logger.info(
            "Boiler thermal validation, planning model (single node, %s) over %d "
            "heating runs: after the first %.0f min median "
            "error=%+.2f K, MAE=%.2f K | %.0f min after the run median "
            "error=%+.2f K, MAE=%.2f K (planned minus measured).",
            "COP heat line" if cop.model is not None else "tank's own heat",
            run_end_errors.size,
            MPCConfig().step_hours * 60.0,
            first_step_bias_k,
            first_step_mae_k,
            self.PLANNER_CHECK_SETTLE_S / 60.0,
            run_end_bias_k,
            run_end_mae_k,
        )

        return {
            "planner_first_step_bias_k": first_step_bias_k,
            "planner_first_step_mae_k": first_step_mae_k,
            "planner_run_end_bias_k": run_end_bias_k,
            "planner_run_end_mae_k": run_end_mae_k,
        }

    def excess_loss_w(self, df: pd.DataFrame) -> pd.DataFrame:
        """The heat the tank lost at rest beyond its standing loss (W), per row
        of a prepared `df` after the first ("time", "excess_loss_w"): what tap
        draws take, mains water let in for hot water drawn off. The tank is the
        one node the plan heats (see physics.lumped_tank_state_space), its heat
        its mixed temperature, the cold layer below the sensors included (see
        BoilerThermalModel.mixed_temperature): tapping fills that layer from
        the bottom, and the sensors' own average saw a median 68% of the heat
        taps took between runs on real data. Positive is a tank that lost more
        than its standing loss.

        Signed, not clipped at 0: sensor noise then averages out instead of
        only its positive half counting as heat lost (on real data clipping
        raised the mean from 99 to 147 W). NaN while the tank heats, where a
        draw cannot be told from the heat going in."""

        if self.model is None:
            raise RuntimeError(
                "Model must be calibrated before estimating excess loss."
            )

        top = df["T_top"].to_numpy(dtype=float)
        bottom = df["T_bottom"].to_numpy(dtype=float)
        ambient = df["T_ambient"].to_numpy(dtype=float)
        boiler_on = df["boiler_on"].to_numpy(dtype=bool)
        dt_seconds = df["dt_seconds"].to_numpy(dtype=float)[1:]
        stratification = tank_stratification_k(
            top, bottom, boiler_on, elapsed_seconds(df)
        )
        # Both at the surroundings the row ends at: the layer's effective
        # temperature follows them (see BoilerThermalModel.mixed_temperature),
        # and the room around the tank cooling at night is no draw.
        before_c, after_c = (
            self.model.mixed_temperature(
                top[rows], bottom[rows], ambient[1:], stratification[rows]
            )
            for rows in (slice(None, -1), slice(1, None))
        )
        (rate,) = lumped_tank_state_space(self.model.volume_l, self.model.ua_w_per_k)[
            0
        ][0]
        decay = np.exp(rate * dt_seconds)
        predicted_c = decay * before_c + (1.0 - decay) * ambient[:-1]
        excess_w = (
            (predicted_c - after_c) * water_j_per_k(self.model.volume_l) / dt_seconds
        )

        return pd.DataFrame(
            {
                "time": df["time"].to_numpy()[1:],
                "excess_loss_w": np.where(boiler_on[:-1], np.nan, excess_w),
            }
        )

    def dataset(self, config: Config) -> DatasetDefinition:
        self.volume_l = float(config.heat_pump.boiler.volume)
        self.states = config.heat_pump.states

        builder = (
            DatasetBuilder()
            .timeseries(
                "T_ambient",
                config.heat_pump.boiler.ambient_temperature,
                interval=self.SAMPLE_INTERVAL,
                aggregation="mean",
                fill="previous",
            )
            .timeseries(
                "T_top",
                config.heat_pump.boiler.top_temperature,
                interval=self.SAMPLE_INTERVAL,
                aggregation="mean",
                fill="previous",
            )
            .timeseries(
                "T_bottom",
                config.heat_pump.boiler.bottom_temperature,
                interval=self.SAMPLE_INTERVAL,
                aggregation="mean",
                fill="previous",
            )
            .timeseries(
                "T_supply",
                config.heat_pump.supply_temperature,
                interval=self.SAMPLE_INTERVAL,
                aggregation="mean",
                fill="previous",
            )
            .timeseries(
                "T_return",
                config.heat_pump.return_temperature,
                interval=self.SAMPLE_INTERVAL,
                aggregation="mean",
                fill="previous",
            )
            .timeseries(
                "flow_lpm",
                config.heat_pump.flow,
                interval=self.SAMPLE_INTERVAL,
                aggregation="mean",
                # Stored only on change, so the reading in force holds - also
                # the one from before the window: a run handed over from
                # heating keeps the pump's flow and reports none for up to 16
                # minutes (real data, 14 Nov 2026: 17.5 l/min last at 11:16, the
                # run at 11:47, the next reading 12:02). A run's minutes loaded
                # from just before it (see Optimization._run_minutes) read those
                # minutes as no flow, and its heat balance came out 1.4 kWh -
                # 5.8 K - short. A stale reading after the pump stopped
                # (observed: ~14 l/min minutes after "Uit") is set to 0 by
                # prepare() from the compressor's state.
                fill="previous",
            )
            .timeseries(
                "state",
                config.heat_pump.state,
                interval=self.SAMPLE_INTERVAL,
                aggregation="last",
                fill="previous",
            )
            # The SWW setpoint a run stops on (see _identify_setpoint_overshoot),
            # a state that only changes when it is set.
            .timeseries(
                "setpoint",
                config.heat_pump.boiler.setpoint,
                interval=self.SAMPLE_INTERVAL,
                aggregation="last",
                fill="previous",
            )
            # Tells booster heat from heat pump heat (see booster_active). Only
            # reported on change - also the change to 0 Hz when the compressor
            # stops - so the previous reading is the current one: fill="none"
            # hid booster rows sitting at a constant 0 Hz, and fill=0 turned a
            # compressor running at a constant frequency into false booster rows
            # (both confirmed on real data).
            .timeseries(
                "compressor_frequency",
                config.heat_pump.compressor_frequency,
                interval=self.SAMPLE_INTERVAL,
                aggregation="mean",
                fill="previous",
            )
        )

        # What the booster draws (see _identify_booster), only read on its rows.
        # Like the COP fit's P_el: the meter stops reporting while idle, so no
        # fill.
        builder = builder.timeseries(
            "power",
            config.heat_pump.power,
            interval=self.SAMPLE_INTERVAL,
            aggregation="mean",
            fill="none",
        )

        # The outdoor temperature the plan's heat line and start-up are read at
        # (see _planner_run_errors).
        if config.heat_pump.outdoor_temperature is not None:
            builder = builder.timeseries(
                "T_outdoor",
                config.heat_pump.outdoor_temperature,
                interval=self.SAMPLE_INTERVAL,
                aggregation="mean",
                fill="previous",
            )

        # Optional defrost sensor: its heat is taken from the tank (see
        # prepare). The share of each minute it lasted, any of it counted: the
        # minute's largest reading missed one it ended in, held on from before
        # (real data, 31 Oct 2026: off at 12:59:53, read as the booster).
        if config.heat_pump.defrost is not None:
            builder = builder.timeseries(
                "defrost",
                config.heat_pump.defrost,
                interval=self.SAMPLE_INTERVAL,
                aggregation="time_mean",
                fill="previous",
            )

        # Optional booster sensor, an event-driven on/off state like "state".
        if config.heat_pump.booster is not None:
            builder = builder.timeseries(
                "booster",
                config.heat_pump.booster,
                interval=self.SAMPLE_INTERVAL,
                aggregation="last",
                fill="previous",
            )

        return builder.build()


def saved_flow_gain(path: Path) -> float:
    """The flow sensor's gain (see BoilerThermalModel.flow_gain) as the
    boiler's calibration saved at path last identified it - the boiler is
    calibrated first (see app.bootstrap) - or 1.0 without one: what every other
    model reads the flow by."""

    boiler = BoilerThermalIdentifier()
    boiler.load(path)

    return (boiler.model.flow_gain if boiler.model else None) or 1.0
