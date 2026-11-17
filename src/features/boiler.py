import logging
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from domain.config import Config, HeatPumpStates
from domain.dataset import DatasetDefinition
from domain.dynamics import discrete_steps, discretize_zoh
from domain.models import (
    TANK_SENSOR_RESOLUTION_K,
    BoilerThermalModel,
    HeatPumpCOPModel,
)
from domain.mpc import MPCConfig
from domain.physics import (
    CP_WATER_J_PER_KG_K,
    RHO_WATER_KG_PER_L,
    lumped_tank_state_space,
    mains_water_temperature_c,
    tank_sensor_temperatures,
    tank_state_space,
    tank_stratification_k,
)
from features.dataset import DatasetBuilder
from features.identifier import SystemIdentifier
from features.metrics import mean_absolute_error, r2_score, root_mean_squared_error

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


def _model_from_parameters(
    parameters: np.ndarray,
    volume_l: float,
) -> BoilerThermalModel:
    ua_top, ua_bottom, ua_mix_idle, ua_mix_active, q_in_nominal = parameters

    return BoilerThermalModel(
        volume_l=volume_l,
        ua_top_w_per_k=float(ua_top),
        ua_bottom_w_per_k=float(ua_bottom),
        ua_mix_idle_w_per_k=float(ua_mix_idle),
        ua_mix_active_w_per_k=float(ua_mix_active),
        q_in_nominal_w=float(q_in_nominal),
    )


def _steps(
    model: BoilerThermalModel,
    T_ambient: np.ndarray,
    boiler_on: np.ndarray,
    dt_seconds: np.ndarray,
    q_in_override: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """(A_d, B_d u) of the step into each sample after the first, stacked.

    Zero-order hold: the boiler_on/T_ambient value at the START of each interval
    governs that interval, matching the standard ZOH convention used for the
    discretization itself. While heating, a calorimetric override (real
    flow*deltaT power, NaN where unavailable/invalid - see
    BoilerThermalIdentifier.prepare) takes precedence over the fitted
    q_in_nominal_w wherever it exists, since it reflects genuine time-varying
    delivered power instead of one average value.
    """

    on = np.asarray(boiler_on[:-1], dtype=bool)
    idle, active = (
        discrete_steps(
            *tank_state_space(
                model.volume_l, model.ua_top_w_per_k, model.ua_bottom_w_per_k, ua_mix
            ),
            dt_seconds,
        )
        for ua_mix in (model.ua_mix_idle_w_per_k, model.ua_mix_active_w_per_k)
    )
    a_d = np.where(on[:, None, None], active[0], idle[0])
    b_d = np.where(on[:, None, None], active[1], idle[1])

    q_in = np.where(on, model.q_in_nominal_w, 0.0)

    if q_in_override is not None:
        override = np.asarray(q_in_override[:-1], dtype=float)
        q_in = np.where(on & ~np.isnan(override), override, q_in)

    u = np.column_stack([np.asarray(T_ambient[:-1], dtype=float), q_in])

    return a_d, np.einsum("kij,kj->ki", b_d, u)


def _simulate(
    a_steps: np.ndarray, drives: np.ndarray, initial: np.ndarray
) -> np.ndarray:
    """x[i] = A_d x[i-1] + B_d u from `initial` - or many windows at once,
    each along a leading axis."""

    n = a_steps.shape[-3] + 1
    simulated = np.empty((*initial.shape[:-1], n, 2))
    simulated[..., 0, :] = initial

    for i in range(1, n):
        simulated[..., i, :] = (
            a_steps[..., i - 1, :, :] @ simulated[..., i - 1, :, None]
        )[..., 0] + drives[..., i - 1, :]

    return simulated


def _predict_next_states(
    model: BoilerThermalModel,
    T_top: np.ndarray,
    T_bottom: np.ndarray,
    T_ambient: np.ndarray,
    boiler_on: np.ndarray,
    dt_seconds: np.ndarray,
    q_in_override: np.ndarray | None = None,
) -> np.ndarray:
    """One-step-ahead prediction: state[i-1] + input[i-1] held over dt_seconds[i]."""

    a_d, drives = _steps(model, T_ambient, boiler_on, dt_seconds, q_in_override)
    states = np.column_stack([T_top[:-1], T_bottom[:-1]])

    return np.einsum("kij,kj->ki", a_d, states) + drives


def _rollout(
    model: BoilerThermalModel,
    T_top_0: float,
    T_bottom_0: float,
    T_ambient: np.ndarray,
    boiler_on: np.ndarray,
    dt_seconds: np.ndarray,
    q_in_override: np.ndarray | None = None,
) -> np.ndarray:
    """Forward-simulate a window from a single initial measured state.

    Only the initial state plus the measured boiler_on/T_ambient trajectory are used -
    no mid-window real measurements - so this tests genuine forward-simulation
    accuracy over the window, not one-step curve-fitting. The window must be short
    enough that unmeasured disturbances (chiefly tap draws) are unlikely to have
    occurred - see BoilerThermalIdentifier.validate.
    """

    a_d, drives = _steps(model, T_ambient, boiler_on, dt_seconds, q_in_override)

    return _simulate(a_d, drives, np.array([T_top_0, T_bottom_0], dtype=float))


class BoilerThermalIdentifier(SystemIdentifier[BoilerThermalModel]):
    # A flow reading must be strictly positive to mean anything physically (a real
    # minimum, not a fitted threshold).
    MIN_FLOW_LPM = 0.0

    TRAIN_RATIO = 0.80

    # Once a mixing conductance is large enough that the top/bottom gap decays to
    # this fraction of its initial value within a single sampling interval, further
    # increasing it is completely unobservable at this data's time resolution: the
    # discretized prediction stops changing, so the optimizer has nothing left to
    # constrain it and can run away to an arbitrarily large, meaningless value on a
    # locally flat objective (observed on real data: an unbounded fit drove
    # UA_mix_active past 2.9 million W/K with a std error larger than itself). This
    # is a numerical/identifiability ceiling tied to the sampling rate, not an
    # assumed physical maximum - see calibrate(), where it is combined with the
    # actual C_node/dt to bound UA_mix_idle and UA_mix_active.
    NEGLIGIBLE_MIXING_RESIDUAL_FRACTION = 1e-6

    # Excludes one-step transitions spanning a data gap much larger than the nominal
    # sampling interval - such a transition mostly tests steady-state convergence, not
    # the dynamics, and would otherwise dominate the fit disproportionately.
    MAX_DT_SECONDS_MULTIPLE = 6.0

    # Observed directly in this installation's own data: T_top/T_bottom kept rising
    # for ~15 minutes after `state` flipped to "Uit" (residual heat in the plate
    # exchanger and its loops after the compressor stops). Idle-labeled samples
    # within this window after a heating stop are excluded from calibration -
    # see calibrate().
    POST_HEATING_TAIL_SECONDS = 15.0 * 60.0
    # The data is read per minute: the tank sensors report every 0.5 K change,
    # every one to three minutes while a run heats them, and a run's start and
    # stop then land within a minute instead of a 5-minute bucket that read a
    # still-heating tail as idle. Calibrated on 30 days and scored on the next
    # 30 (real data, October 2026), the run-end error fell from 1.08 to 0.81 K.
    SAMPLE_INTERVAL = "1m"

    # A slow passive decay's true one-step (single sampling interval) signal can be
    # far smaller than sensor noise/resolution: confirmed directly on real data,
    # where a model fit from one-step residuals alone predicted ~5x too little
    # cooling over several days compared to a directly observed decay during a
    # confirmed-nobody-home window. UA_top/UA_bottom/UA_mix_idle are therefore
    # additionally identified from same-anchor rollout residuals over clean idle
    # windows this long (see calibrate()'s decay_residuals) - long enough for the
    # true decay to clear the noise floor, short enough to keep the chance of an
    # undetected tap draw occurring within the window low. Reuses the same
    # physical trade-off, and the same default value, as validate()'s own
    # receding-horizon evaluation.
    PASSIVE_DECAY_HORIZON_HOURS = 2.0

    # Standard MAD-to-std conversion constant for a normal distribution, used to turn
    # the empirical residual spread into a robust-loss scale (not a physical constant).
    MAD_TO_STD = 1.4826
    MIN_F_SCALE = 1e-6

    # Reporting-only sensitivity for flagging candidate excess-heat-loss timesteps in
    # calibrate()'s training diagnostics; does not change the fit itself (the robust
    # loss already handles that) and is not a claim of validated tap-water usage.
    EXCESS_LOSS_FLAG_SCALE_MULTIPLE = 3.0

    # Sensitivity sweep (diagnostic only, does not change the fit): reports the
    # excess-loss flag rate as if POST_HEATING_TAIL_SECONDS had been each of these
    # durations instead, so a too-short assumed tail shows up as "flag rate keeps
    # dropping well past 15 min" rather than being guessed at.
    TAIL_SWEEP_MINUTES = (0, 5, 15, 30, 45, 60)

    # Home Assistant device_tracker convention: only an explicit "not_home" state or
    # (as InfluxDB actually exports these specific trackers) a numeric 0.0 is
    # trusted as confirmed away - whitelist, not blacklist, the same principle as
    # HeatPumpStates. A custom zone name could reflect a GPS-accuracy artifact
    # while someone is still actually home, and anything else (including
    # "unknown"/"unavailable" or a missing/NaN reading) means the tracker itself is
    # unreliable right now - none of those may be read as "away", since this
    # diagnostic's entire value depends on the away-bucket being trustworthy.
    AWAY_PRESENCE_STATE = "not_home"
    AWAY_PRESENCE_VALUE = 0.0

    # Settling margin against tracker latency/GPS inaccuracy right at a home<->away
    # transition - a detection-sensitivity choice, not a physical constant. Only
    # samples this far into a continuous away run are trusted as "confirmed no one
    # could have drawn water", used purely as an identification diagnostic below.
    MIN_CONFIRMED_AWAY_SECONDS = 60.0 * 60.0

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

    # Below this many directly-measured heating timesteps, a calorimetric sample
    # mean is not yet reliable enough to anchor q_in_nominal_w's bounds (see
    # calibrate()) - same "enough samples to trust a sub-group mean" threshold
    # already used for the presence diagnostic below.
    MIN_CALORIMETRIC_Q_IN_SAMPLES = 20

    # Width of the confidence interval (in standard errors of the calorimetric
    # sample mean) used to bound q_in_nominal_w around a direct measurement -
    # the standard 3-sigma convention (~99.7% for a Gaussian), not a fitted or
    # asserted value.
    CALORIMETRIC_Q_IN_CONFIDENCE_SIGMAS = 3.0

    # least_squares starting points, each derived from the observed order of magnitude
    # in the available sample data (not asserted as true values - refined by the fit):
    # UA_top/UA_bottom ~ a modestly insulated 200L cylinder's standby loss; UA_mix_idle
    # small (weak passive coupling); UA_mix_active from the ~15-20 min observed
    # equalization time constant during a heating start; Q_in_nominal from the ~4.5 kW
    # average implied by the observed temperature rise and elapsed time during heating.
    INITIAL_UA_TOP_W_PER_K = 1.5
    INITIAL_UA_BOTTOM_W_PER_K = 1.5
    INITIAL_UA_MIX_IDLE_W_PER_K = 0.5
    INITIAL_UA_MIX_ACTIVE_W_PER_K = 700.0
    INITIAL_Q_IN_NOMINAL_W = 4500.0

    def __init__(self, models_path: Path | None = None) -> None:
        super().__init__()
        # Where the DHW COP model is found, whose heat line and start-up the
        # plan runs on (see _planner_run_errors).
        self.models_path = models_path
        # Matches BoilerConfig's own default; overwritten by dataset() with the
        # configured volume once available.
        self.volume_l: float = 200.0
        self.parameter_std_errors: dict[str, float] | None = None
        # Names of the presence-tracker columns dataset() requested, if any -
        # overwritten by dataset() once available. Empty means no trackers
        # configured, or prepare()/calibrate() called directly without dataset().
        self.presence_columns: list[str] = []
        # The configured state labels (see HeatPumpStates); overwritten by
        # dataset() like the volume above.
        self.states = HeatPumpStates()
        # Set by calibrate() whenever a calorimetric mean anchors
        # q_in_nominal_w's bounds (see MIN_CALORIMETRIC_Q_IN_SAMPLES); checked
        # by validate() to report whether the fit is pinned at that boundary.
        # None (the __init__ default) if this attribute doesn't survive between
        # a calibrate() and a later validate() call (e.g. a process restart) -
        # validate() then simply skips this check, same as parameter_std_errors.
        self.q_in_calorimetric_bounds: tuple[float, float] | None = None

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

    def prepare(self, df: pd.DataFrame) -> pd.DataFrame:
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

        # Booster heat still reaches the tank through the plate exchanger (it heats
        # the primary water), so the calorimetric override below covers it - this
        # only tells the two heat sources apart (see _identify_booster).
        df["booster_on"] = booster_active(df, self.states.dhw)

        # Calorimetric heat input: Q = (rho*cp/60) * flow_lpm * max(T_supply -
        # T_return, 0) replaces the fitted constant Q_in_nominal_w wherever
        # real, valid flow data exists during SWW - real time-varying
        # delivered power instead of one average value. Confirmed for this
        # installation: no simultaneous space heating + SWW, so a positive
        # flow during SWW is unambiguously the tank's plate exchanger. Strictly gated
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
        # problem - falling back to Q_in_nominal_w there would incorrectly
        # apply the *rest* of the cycle's steady, well-measured average to
        # this brief, physically distinct startup instant.
        #
        # Except in a defrost: the reversed cycle takes its heat from the
        # water, which the plate exchanger takes from the tank, so the heat is
        # negative (real data, 31 Oct 2026: supply 13.5 degC over a 18.5
        # return at 14 L/min mid-run; clipped, the run's heat balance came out
        # 0.6 K warm).
        #
        # Falls back to the fitted Q_in_nominal_w (see calibrate()) only
        # wherever flow itself is absent/non-positive, or these columns are
        # not configured at all - NaN here means "no override", not "no
        # heat".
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
            # _identify_cold_layer); the ODE heats only while boiler_on.
            stop = self._stop_interval(df)
            valid = (df["boiler_on"] | stop) & (flow_lpm > self.MIN_FLOW_LPM)

            q_calorimetric_w = (
                ((RHO_WATER_KG_PER_L / 60.0) * CP_WATER_J_PER_KG_K)
                * flow_lpm
                * delta_t_water
            )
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

        # Presence trackers are an independent, exogenous signal, not derived from
        # boiler temperature: nobody home rules out a tap draw (barring a timed
        # appliance). "confirmed_away_settled" is only True once every configured
        # tracker has reported an explicit away reading (whitelist, not a blacklist
        # of "everything but home" - a custom zone or GPS glitch must not count) for
        # at least MIN_CONFIRMED_AWAY_SECONDS continuously - used purely as an
        # identification diagnostic in calibrate(), never as a model input. Defaults
        # to all-False if no trackers are configured.
        present_columns = [c for c in self.presence_columns if c in df.columns]

        if present_columns:
            tracker_away = pd.concat(
                [
                    (df[column] == self.AWAY_PRESENCE_STATE)
                    | (
                        pd.to_numeric(df[column], errors="coerce")
                        == self.AWAY_PRESENCE_VALUE
                    )
                    for column in present_columns
                ],
                axis=1,
            )
            confirmed_away = tracker_away.all(axis=1)

            away_run_id = (confirmed_away != confirmed_away.shift()).cumsum()
            away_run_start = df.groupby(away_run_id)["time"].transform("first")
            seconds_into_away_run = (df["time"] - away_run_start).dt.total_seconds()

            df["confirmed_away_settled"] = confirmed_away & (
                seconds_into_away_run >= self.MIN_CONFIRMED_AWAY_SECONDS
            )
        else:
            df["confirmed_away_settled"] = False

        df = df.reset_index(drop=True)

        logger.info("Boiler thermal preparation: %d valid points", len(df))

        if df.empty:
            raise ValueError("No valid boiler measurements remain after preparation.")

        return df

    def _clean_idle_decay_windows(
        self,
        boiler_on: np.ndarray,
        in_post_heating_tail: np.ndarray,
        median_dt: float,
    ) -> list[tuple[int, int]]:
        """Maximal, non-overlapping windows of PASSIVE_DECAY_HORIZON_HOURS spent
        entirely idle - no heating and clear of the post-heating tail throughout,
        not just at the start - used by calibrate() to identify the passive-loss
        parameters from a horizon long enough for the true decay signal to clear
        sensor noise. Returns (start, end) row-index pairs into the training
        arrays (end - start equals the target window length in samples); a
        trailing remainder shorter than the target is dropped, since it would
        not clear the same noise floor.
        """

        samples_per_window = max(
            round(self.PASSIVE_DECAY_HORIZON_HOURS * 3600.0 / median_dt), 2
        )

        clean_idle = (~boiler_on) & (~in_post_heating_tail)

        windows: list[tuple[int, int]] = []
        run_start: int | None = None

        def close_run(run_end: int) -> None:
            start = run_start
            while start is not None and start + samples_per_window <= run_end:
                windows.append((start, start + samples_per_window))
                start += samples_per_window

        for i, is_clean in enumerate(clean_idle):
            if is_clean and run_start is None:
                run_start = i
            elif not is_clean and run_start is not None:
                close_run(i - 1)
                run_start = None

        if run_start is not None:
            close_run(len(clean_idle) - 1)

        return windows

    def calibrate(self, df: pd.DataFrame) -> BoilerThermalModel:
        df = self.prepare(df)

        if len(df) < 10:
            raise ValueError("Not enough data points for calibration.")

        median_dt = df["dt_seconds"].median()

        df = df[df["dt_seconds"] <= self.MAX_DT_SECONDS_MULTIPLE * median_dt].copy()

        df = df.reset_index(drop=True)

        split_index = int(len(df) * self.TRAIN_RATIO)

        if split_index <= 1 or split_index >= len(df):
            raise ValueError("Invalid train/test split.")

        train_df = df.iloc[:split_index].reset_index(drop=True)

        logger.info(
            "Boiler thermal calibration: %d training points, %d validation points",
            len(train_df),
            len(df) - len(train_df),
        )

        T_top = train_df["T_top"].to_numpy(dtype=float)
        T_bottom = train_df["T_bottom"].to_numpy(dtype=float)
        T_ambient = train_df["T_ambient"].to_numpy(dtype=float)
        boiler_on = train_df["boiler_on"].to_numpy(dtype=bool)
        dt_seconds = train_df["dt_seconds"].to_numpy(dtype=float)
        q_in_override = train_df["q_in_override_w"].to_numpy(dtype=float)
        confirmed_away_settled = train_df["confirmed_away_settled"].to_numpy(dtype=bool)

        # q_in_nominal_w is only ever USED (see _steps) on heating
        # timesteps lacking a valid calorimetric override - wherever the
        # installation's own T_supply/T_return/flow sensors are configured and
        # valid, they determine Q_in directly and q_in_nominal_w's fitted value
        # has no effect on the fit at all. Logged so a surprising fitted value
        # (e.g. far from the ~4.5 kW heat-pump-condenser order of magnitude the
        # initial guess uses) can be judged against how much evidence it
        # actually had, rather than assumed to reflect the real installation.
        heating_count = int(np.sum(boiler_on))
        override_valid = boiler_on & ~np.isnan(q_in_override)
        override_valid_count = int(np.sum(override_valid))

        # A calorimetric mean, wherever reliable, is a direct measurement of the
        # real average delivered power - a better anchor for q_in_nominal_w than
        # letting least_squares fit it freely, since that fit is only ever
        # informed by the (typically very few) heating timesteps lacking a
        # valid override (see _steps and prepare()'s Q=0 handling for
        # T_supply<=T_return): a small, arbitrary, sensor-limited remainder
        # (real flow reading missing entirely), not representative evidence
        # for the installation's real heating power. Below
        # MIN_CALORIMETRIC_Q_IN_SAMPLES, the sample mean itself is not yet
        # reliable enough to anchor anything, so the fit stays fully free.
        calorimetric_q_in_bounds: tuple[float, float] | None = None

        if override_valid_count >= self.MIN_CALORIMETRIC_Q_IN_SAMPLES:
            calorimetric_values = q_in_override[override_valid]
            calorimetric_mean = float(np.mean(calorimetric_values))
            calorimetric_sem = float(
                np.std(calorimetric_values, ddof=1) / np.sqrt(override_valid_count)
            )
            # A near-zero calorimetric spread (e.g. a very stable flow/deltaT
            # reading) would otherwise collapse the margin to ~0, and
            # least_squares requires a strictly positive bound width.
            margin = max(
                self.CALORIMETRIC_Q_IN_CONFIDENCE_SIGMAS * calorimetric_sem,
                self.MIN_F_SCALE,
            )
            calorimetric_q_in_bounds = (
                max(0.0, calorimetric_mean - margin),
                calorimetric_mean + margin,
            )

        self.q_in_calorimetric_bounds = calorimetric_q_in_bounds

        if heating_count > 0:
            logger.info(
                "Boiler thermal calibration: calorimetric Q_in override valid "
                "for %d/%d heating training timesteps - %s",
                override_valid_count,
                heating_count,
                (
                    f"mean {float(np.mean(q_in_override[override_valid])):.1f} W "
                    f"where valid; q_in_nominal_w is bounded to "
                    f"[{calorimetric_q_in_bounds[0]:.1f}, "
                    f"{calorimetric_q_in_bounds[1]:.1f}] W around this direct "
                    f"measurement, not fit freely."
                )
                if calorimetric_q_in_bounds is not None
                else (
                    f"only {override_valid_count} valid sample(s), too few to "
                    f"anchor q_in_nominal_w (need "
                    f"{self.MIN_CALORIMETRIC_Q_IN_SAMPLES}) - fit freely from "
                    f"the {heating_count - override_valid_count} timestep(s) "
                    f"lacking a valid override."
                ),
            )

        # DIAGNOSTIC: heating timesteps still lacking a calorimetric override
        # (see prepare()'s `valid` mask - now only flow_lpm <= MIN_FLOW_LPM;
        # T_supply <= T_return is a valid Q=0 measurement, not a missing
        # one - confirmed on real data to occur exactly at a heating run's
        # first sample, a genuine startup transient, not scattered mid-cycle
        # noise). Only this smaller, genuinely sensor-limited remainder
        # still relies on q_in_nominal_w's fallback.
        missing_override = boiler_on & ~override_valid
        missing_override_count = int(np.sum(missing_override))

        if missing_override_count > 0:
            logger.info(
                "Boiler thermal calibration: %d/%d heating timesteps still "
                "lack a calorimetric override (flow_lpm<=%.1f) and rely on "
                "q_in_nominal_w.",
                missing_override_count,
                heating_count,
                self.MIN_FLOW_LPM,
            )

        # A real after-heat tail was directly observed in this installation's own
        # data: T_top/T_bottom kept rising for ~15 minutes after `state` flipped to
        # "Uit" (residual heat in the plate exchanger and its loops after the
        # compressor stops) - a real physical effect the binary boiler_on switch cannot
        # represent. Samples labeled idle within this window after a heating stop
        # are not reliable evidence for the passive ambient-loss/mixing parameters:
        # including them biases UA_top/UA_bottom/UA_mix_idle toward whatever
        # reconciles a still-rising temperature with an assumed-zero heat input.
        # Excluded from calibration and its diagnostics only - validate() still
        # judges the model against this real behavior.
        last_heating_time = train_df["time"].where(train_df["boiler_on"]).ffill()
        seconds_since_heating_stop = (
            (train_df["time"] - last_heating_time).dt.total_seconds().to_numpy()
        )

        def tail_mask(tail_seconds: float) -> np.ndarray:
            return (~boiler_on) & (seconds_since_heating_stop <= tail_seconds)

        in_post_heating_tail = tail_mask(self.POST_HEATING_TAIL_SECONDS)
        clean_transition = ~in_post_heating_tail[1:]

        decay_windows = self._clean_idle_decay_windows(
            boiler_on, in_post_heating_tail, median_dt
        )

        logger.info(
            "Boiler thermal calibration: %d clean idle decay window(s) of "
            "%.1fh found - used to identify UA_top/UA_bottom/UA_mix_idle from a "
            "horizon long enough to clear one-step sensor noise (see "
            "PASSIVE_DECAY_HORIZON_HOURS). Too few here means those parameters "
            "remain identified from one-step residuals alone, as before.",
            len(decay_windows),
            self.PASSIVE_DECAY_HORIZON_HOURS,
        )

        measured = np.column_stack([T_top, T_bottom])
        decay_starts = np.array([start for start, _ in decay_windows], dtype=int)
        # See _clean_idle_decay_windows: each spans the same number of steps.
        decay_length = decay_windows[0][1] - decay_windows[0][0] if decay_windows else 0

        def decay_residuals(parameters: np.ndarray) -> np.ndarray:
            if not decay_windows:
                return np.empty(0)

            model = _model_from_parameters(parameters, self.volume_l)
            a_d, drives = _steps(model, T_ambient, boiler_on, dt_seconds)

            # Every window the same length and independent of the others, so
            # all simulated at once.
            steps = decay_starts[:, None] + np.arange(decay_length)
            simulated = _simulate(a_d[steps], drives[steps], measured[decay_starts])
            actual = measured[decay_starts[:, None] + np.arange(decay_length + 1)]

            return (simulated - actual)[:, 1:].ravel()

        def row_residuals(parameters: np.ndarray) -> np.ndarray:
            model = _model_from_parameters(parameters, self.volume_l)

            predictions = _predict_next_states(
                model,
                T_top,
                T_bottom,
                T_ambient,
                boiler_on,
                dt_seconds,
                q_in_override,
            )

            actual = np.column_stack([T_top[1:], T_bottom[1:]])

            return predictions - actual

        def one_step_residuals(parameters: np.ndarray) -> np.ndarray:
            return row_residuals(parameters)[clean_transition].ravel()

        def combined_residuals(
            parameters: np.ndarray, decay_weight: float = 1.0
        ) -> np.ndarray:
            return np.concatenate(
                [
                    one_step_residuals(parameters),
                    decay_residuals(parameters) * decay_weight,
                ]
            )

        if calorimetric_q_in_bounds is not None:
            q_in_seed = sum(calorimetric_q_in_bounds) / 2.0
        else:
            q_in_seed = self.INITIAL_Q_IN_NOMINAL_W

        x0 = np.array(
            [
                self.INITIAL_UA_TOP_W_PER_K,
                self.INITIAL_UA_BOTTOM_W_PER_K,
                self.INITIAL_UA_MIX_IDLE_W_PER_K,
                self.INITIAL_UA_MIX_ACTIVE_W_PER_K,
                q_in_seed,
            ]
        )

        lower_bounds = np.zeros(5)

        c_node = RHO_WATER_KG_PER_L * (self.volume_l / 2.0) * CP_WATER_J_PER_KG_K
        ua_mix_ceiling = (c_node / (2.0 * median_dt)) * np.log(
            1.0 / self.NEGLIGIBLE_MIXING_RESIDUAL_FRACTION
        )
        if calorimetric_q_in_bounds is not None:
            q_in_upper = calorimetric_q_in_bounds[1]
        else:
            q_in_upper = np.inf
        upper_bounds = np.array(
            [np.inf, np.inf, ua_mix_ceiling, ua_mix_ceiling, q_in_upper]
        )
        if calorimetric_q_in_bounds is not None:
            lower_bounds[4] = calorimetric_q_in_bounds[0]
        # A seed outside the bounds would make least_squares raise outright; the
        # ceiling is data-dependent (volume/sampling rate) while the seeds are
        # fixed constants, so this can happen for an unusual installation/interval.
        x0 = np.clip(x0, lower_bounds, upper_bounds)

        def fit(ua_w_per_k: float | None = None):
            """(the ordinary fit's parameters, the robust fit, its parameters,
            f_scale); with ua_w_per_k, UA_top and UA_bottom held at half of it
            each (see _identify_standing_loss) and only the rest fitted."""

            free = slice(0, 5) if ua_w_per_k is None else slice(2, 5)

            def full(p: np.ndarray) -> np.ndarray:
                if ua_w_per_k is None:
                    return p

                return np.r_[ua_w_per_k / 2.0, ua_w_per_k / 2.0, p]

            ordinary_fit = least_squares(
                lambda p: combined_residuals(full(p)),
                x0=x0[free],
                bounds=(lower_bounds[free], upper_bounds[free]),
            )
            ordinary_x = full(ordinary_fit.x)

            if not ordinary_fit.success:
                logger.warning(
                    "Boiler thermal ordinary fit did not fully converge: %s",
                    ordinary_fit.message,
                )

            # Robust refit: downweight timesteps with unusually large one-step
            # error via a standard robust loss instead of a hand-picked hard
            # exclusion threshold. f_scale comes from the ordinary fit's own
            # residual spread (MAD), not an assumed constant. This is
            # parameter-identification machinery only - it does not claim to
            # detect tap draws, it just limits their influence on the fit. Kept to
            # one-step residuals only, same meaning as before decay_residuals
            # existed.
            ordinary_residuals = one_step_residuals(ordinary_x)

            f_scale = self.MAD_TO_STD * float(
                np.median(np.abs(ordinary_residuals - np.median(ordinary_residuals)))
            )

            f_scale = max(f_scale, self.MIN_F_SCALE)

            # decay_residuals live on a different, much larger natural scale than
            # one_step_residuals (that is the whole point - see
            # PASSIVE_DECAY_HORIZON_HOURS). Applying the single f_scale above to both
            # in the same soft_l1 robust loss would treat every decay residual as an
            # extreme outlier and suppress exactly the signal just added. Estimating
            # decay residuals' own MAD-based scale and rescaling them to
            # one-step-equivalent units before the robust refit (below) keeps the
            # same soft_l1(f_scale) threshold meaningful for both groups, without
            # changing where either group's minimum actually is.
            ordinary_decay_residuals = decay_residuals(ordinary_x)

            if len(ordinary_decay_residuals) > 0:
                f_scale_decay = self.MAD_TO_STD * float(
                    np.median(
                        np.abs(
                            ordinary_decay_residuals
                            - np.median(ordinary_decay_residuals)
                        )
                    )
                )
            else:
                f_scale_decay = self.MIN_F_SCALE

            f_scale_decay = max(f_scale_decay, self.MIN_F_SCALE)
            decay_weight = f_scale / f_scale_decay

            # Rows are deliberately not excluded where the tap forecaster predicts a
            # draw: that forecaster is trained on this model's own residual, and on
            # 90 days of real data excluding them raised UA_top+UA_bottom from 2.07
            # to 2.56 W/K, turning the post-heating 6 h cooling bias from +0.05 K
            # into +0.33 K while validation stayed equal. The robust loss below
            # already limits the influence of draws.

            robust_fit = least_squares(
                lambda p: combined_residuals(full(p), decay_weight),
                x0=ordinary_fit.x,
                bounds=(lower_bounds[free], upper_bounds[free]),
                loss="soft_l1",
                f_scale=f_scale,
            )

            if not robust_fit.success:
                logger.warning(
                    "Boiler thermal robust fit did not fully converge: %s",
                    robust_fit.message,
                )

            return ordinary_x, robust_fit, full(robust_fit.x), f_scale

        ordinary_x, robust_fit, parameters, f_scale = fit()
        self.model = _model_from_parameters(parameters, self.volume_l)

        # The standing loss from the rest after runs needs the cold layer, read
        # from the runs' heat balance with this first fit's loss; a run's hour
        # of it is small, and the layer is read again below with the final one.
        (
            self.model.cold_layer_fraction,
            self.model.cold_layer_above_ambient_k,
            _,
            self.model.cold_layer_above_top_k,
        ) = self._identify_cold_layer(df)
        standing_loss = self._identify_standing_loss(train_df)

        if standing_loss is not None:
            logger.info(
                "Boiler thermal calibration: standing loss %.2f±%.2f W/K from "
                "the rest after runs (the first fit gave %.2f W/K); UA_top and "
                "UA_bottom held at half of it each.",
                standing_loss[0],
                standing_loss[1],
                self.model.ua_top_w_per_k + self.model.ua_bottom_w_per_k,
            )
            ordinary_x, robust_fit, parameters, f_scale = fit(standing_loss[0])

        # Purely informational: how much idle-period training data deviates from the
        # ambient-loss/mixing model by more than the robust fit already discounts.
        # This is NOT proven tap-water usage - a temperature residual alone cannot
        # distinguish a real draw from e.g. an unmodeled disturbance or the ambient
        # sensor not representing the true local boundary temperature (see the
        # bottom-node anomaly noted during model design). Reported as candidate
        # excess heat loss so the robust fit's behavior is inspectable, not asserted
        # as a validated finding.
        # Same post-heating-tail exclusion as the fit itself: those rows are already
        # known to be unreliable idle evidence, so they must not also inflate this
        # diagnostic's flag count.
        full_row_residuals = row_residuals(ordinary_x)
        idle_mask_train = (~boiler_on[:-1]) & clean_transition
        idle_indices = np.nonzero(idle_mask_train)[0]
        idle_row_residuals = full_row_residuals[idle_mask_train]

        if len(idle_row_residuals) > 0:
            flagged = np.any(
                np.abs(idle_row_residuals)
                > self.EXCESS_LOSS_FLAG_SCALE_MULTIPLE * f_scale,
                axis=1,
            )
            excess_loss_candidates = int(np.sum(flagged))

            # Clustering diagnostic (does NOT affect the fit): a real multi-sample
            # disturbance (e.g. a shower lasting several sampling intervals, plus its
            # equilibration tail) should leave RUNS of consecutive flagged idle
            # timesteps, not isolated single-sample spikes. Compared against the
            # baseline a purely random scatter at the same flag rate would produce
            # (~2p of flagged points adjacent to another flagged point, for small p),
            # this helps distinguish "many short real disturbances" from "isolated
            # sensor noise/outliers" - it still cannot prove either is tap water.
            flagged_indices = idle_indices[flagged]
            clustered_fraction = float("nan")
            expected_by_chance = float("nan")

            if len(flagged_indices) > 1:
                adjacent = np.diff(flagged_indices) == 1
                in_run = np.zeros(len(flagged_indices), dtype=bool)
                in_run[:-1] |= adjacent
                in_run[1:] |= adjacent
                clustered_fraction = float(np.mean(in_run))
                flag_rate = excess_loss_candidates / len(idle_row_residuals)
                expected_by_chance = float(1.0 - (1.0 - flag_rate) ** 2)

            # Asymmetry diagnostic (does NOT affect the fit): a real tap draw injects
            # cold mains water at the BOTTOM of the tank, so it should predominantly
            # disturb T_bottom, not T_top. A systematic model misspecification (e.g.
            # the UA_top/UA_bottom split being only weakly identified when the two
            # nodes track closely) instead tends to mispredict both nodes by a
            # comparable amount. This ratio still cannot prove tap water, but a large
            # bottom/top ratio is the more direct, mechanism-specific signature.
            bottom_top_ratio = float("nan")

            if excess_loss_candidates > 0:
                mean_abs_top = float(np.mean(np.abs(idle_row_residuals[flagged, 0])))
                mean_abs_bottom = float(np.mean(np.abs(idle_row_residuals[flagged, 1])))
                if mean_abs_top > 0:
                    bottom_top_ratio = mean_abs_bottom / mean_abs_top

            logger.info(
                "Boiler thermal calibration: %d/%d idle training timesteps show "
                "excess heat loss unexplained by the ambient-loss/mixing model "
                "(candidate data contamination, e.g. undetected tap draws - NOT a "
                "validated count of tap events; the robust fit below already limits "
                "their influence). %.0f%% of flagged timesteps are adjacent to "
                "another flagged timestep, vs. %.0f%% expected by pure chance at "
                "this flag rate - well above chance suggests multi-sample real "
                "disturbances rather than isolated sensor noise (still not proof). "
                "Mean |residual| bottom/top ratio among flagged timesteps: %.2f - "
                "well above 1 points to cold water entering at the bottom (real "
                "draws); close to 1 points to a model/fit issue affecting both "
                "nodes similarly instead.",
                excess_loss_candidates,
                len(idle_row_residuals),
                clustered_fraction * 100,
                expected_by_chance * 100,
                bottom_top_ratio,
            )

            # Tail-duration sensitivity sweep (diagnostic only, does not change the
            # fit): if the flag rate keeps dropping well past the currently
            # configured POST_HEATING_TAIL_SECONDS, that duration is too short for
            # this installation's actual after-heat behavior.
            def flag_rate(row_res: np.ndarray) -> float:
                if len(row_res) == 0:
                    return float("nan")
                return float(
                    np.mean(
                        np.any(
                            np.abs(row_res)
                            > self.EXCESS_LOSS_FLAG_SCALE_MULTIPLE * f_scale,
                            axis=1,
                        )
                    )
                )

            sweep_parts = []

            for minutes in self.TAIL_SWEEP_MINUTES:
                candidate_mask = (~boiler_on[:-1]) & (~tail_mask(minutes * 60.0)[1:])
                candidate_rate = flag_rate(full_row_residuals[candidate_mask])
                sweep_parts.append(f"{minutes}min={candidate_rate * 100:.1f}%")

            logger.info(
                "Boiler thermal calibration: excess-loss flag rate if the "
                "post-heating tail exclusion had instead been each of these "
                "durations: %s (diagnostic only, does not change the fit - if the "
                "rate keeps dropping well past the currently configured %.0f min, "
                "that tail is likely still too short for this installation).",
                ", ".join(sweep_parts),
                self.POST_HEATING_TAIL_SECONDS / 60.0,
            )

            # Presence diagnostic (does NOT affect the fit): confirmed absence rules
            # out a real tap draw (barring a timed appliance), so comparing the
            # excess-loss flag rate between confirmed-away and otherwise idle
            # periods is a much more direct test than any residual-shape heuristic
            # above. Requires both endpoints of the one-step interval to be settled
            # away, and is skipped (not guessed at) if too little such data exists.
            both_away = confirmed_away_settled[:-1] & confirmed_away_settled[1:]
            away_residuals = full_row_residuals[idle_mask_train & both_away]
            present_residuals = full_row_residuals[idle_mask_train & ~both_away]

            if len(away_residuals) >= 20:
                logger.info(
                    "Boiler thermal calibration: excess-loss flag rate with "
                    "nobody confirmed home (n=%d) vs. otherwise (n=%d): %.1f%% vs "
                    "%.1f%% - if these are close, the excess loss is likely NOT "
                    "tap draws (nobody could have used water); if confirmed-away "
                    "is much lower, that supports real draws as (part of) the "
                    "cause.",
                    len(away_residuals),
                    len(present_residuals),
                    flag_rate(away_residuals) * 100,
                    flag_rate(present_residuals) * 100,
                )
            else:
                logger.info(
                    "Boiler thermal calibration: not enough confirmed-away idle "
                    "data (%d timesteps, need >=20) to compare excess-loss flag "
                    "rates by presence - configure device trackers in "
                    "Config.presence for this diagnostic, or wait for more data.",
                    len(away_residuals),
                )

            # Gradient diagnostic (does NOT affect the fit): a real tap draw is
            # not the only way a large top/bottom gradient could produce an
            # apparent excess-loss residual. UA_mix_idle is a constant (linear)
            # conductance - it cannot represent a gradient-dependent process
            # such as a stronger convective mixing burst once stratification
            # becomes more pronounced, which would masquerade as unexplained
            # heat loss without any water actually leaving the tank. Comparing
            # the flag rate at a large vs. small starting gradient (split at
            # this run's own median, not an assumed threshold) tests this
            # alternative directly.
            starting_gradient = np.abs(T_top[:-1] - T_bottom[:-1])
            idle_gradient = starting_gradient[idle_mask_train]
            median_gradient = float(np.median(idle_gradient))

            large_gradient_residuals = full_row_residuals[
                idle_mask_train & (starting_gradient > median_gradient)
            ]
            small_gradient_residuals = full_row_residuals[
                idle_mask_train & (starting_gradient <= median_gradient)
            ]

            logger.info(
                "Boiler thermal calibration: excess-loss flag rate at a large "
                "(>%.2f K, n=%d) vs small (<=%.2f K, n=%d) starting top/bottom "
                "gradient: %.1f%% vs %.1f%% - if the large-gradient rate is "
                "much higher, a gradient-dependent mixing process (not "
                "captured by the current constant UA_mix_idle) is a plausible "
                "alternative to tap draws for at least part of this signal; "
                "if they are close, the gradient itself is likely not the "
                "driver.",
                median_gradient,
                len(large_gradient_residuals),
                median_gradient,
                len(small_gradient_residuals),
                flag_rate(large_gradient_residuals) * 100,
                flag_rate(small_gradient_residuals) * 100,
            )

            # Absolute-temperature diagnostic (does NOT affect the fit): a small
            # gradient often coincides with a recently-heated, hotter tank (both
            # nodes near their post-heating peak) rather than the gradient
            # itself driving anything. UA_top/UA_bottom are constants (Newton's
            # law of cooling - loss proportional to T-T_ambient), but real
            # natural-convection heat transfer to ambient air can scale
            # super-linearly with T-T_ambient - a temperature-dependent effect
            # this model cannot represent. Comparing the flag rate at a large
            # vs. small starting T-T_ambient (split at this run's own median)
            # isolates that from the gradient effect above.
            starting_excess_temperature = (T_top[:-1] + T_bottom[:-1]) / 2.0 - (
                T_ambient[:-1]
            )
            idle_excess_temperature = starting_excess_temperature[idle_mask_train]
            median_excess_temperature = float(np.median(idle_excess_temperature))

            hot_residuals = full_row_residuals[
                idle_mask_train
                & (starting_excess_temperature > median_excess_temperature)
            ]
            cool_residuals = full_row_residuals[
                idle_mask_train
                & (starting_excess_temperature <= median_excess_temperature)
            ]

            logger.info(
                "Boiler thermal calibration: excess-loss flag rate at a large "
                "(>%.1f K, n=%d) vs small (<=%.1f K, n=%d) starting "
                "T-T_ambient: %.1f%% vs %.1f%% - if the hotter-tank rate is "
                "much higher, a temperature-dependent (not just gradient- or "
                "draw-driven) heat-transfer effect - e.g. super-linear natural "
                "convection at higher T-T_ambient, which the current constant "
                "UA cannot represent - is a plausible alternative explanation.",
                median_excess_temperature,
                len(hot_residuals),
                median_excess_temperature,
                len(cool_residuals),
                flag_rate(hot_residuals) * 100,
                flag_rate(cool_residuals) * 100,
            )

        std_errors = self._parameter_std_errors(robust_fit)

        if standing_loss is not None:
            std_errors = np.r_[
                standing_loss[1] / 2.0, standing_loss[1] / 2.0, std_errors
            ]

        parameter_names = [
            "ua_top_w_per_k",
            "ua_bottom_w_per_k",
            "ua_mix_idle_w_per_k",
            "ua_mix_active_w_per_k",
            "q_in_nominal_w",
        ]

        self.parameter_std_errors = dict(
            zip(parameter_names, std_errors.tolist(), strict=True)
        )

        logger.info(
            "Boiler thermal parameters calibrated: "
            "UA_top=%.3f±%.3f W/K, UA_bottom=%.3f±%.3f W/K, "
            "UA_mix_idle=%.3f±%.3f W/K, UA_mix_active=%.1f±%.1f W/K, "
            "Q_in=%.1f±%.1f W",
            parameters[0],
            std_errors[0],
            parameters[1],
            std_errors[1],
            parameters[2],
            std_errors[2],
            parameters[3],
            std_errors[3],
            parameters[4],
            std_errors[4],
        )

        self.model = _model_from_parameters(parameters, self.volume_l)

        steady_w, ramp_seconds = self._identify_heat_input_ramp(df)
        self.model.q_in_steady_w = steady_w
        self.model.q_in_ramp_seconds = ramp_seconds
        # Before the cold layer, which is read from the heat balance it sets.
        self.model.calorimetric_gain = self._identify_calorimetric_gain(df)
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
            "Identified heat input: steady %s, ramp %s, tank heat per measured "
            "heat %s, supply %s above the tank",
            f"{steady_w:.0f} W" if steady_w else "not shown by this data",
            f"{ramp_seconds / 60:.1f} min" if ramp_seconds else "none",
            "unknown"
            if self.model.calorimetric_gain is None
            else f"{self.model.calorimetric_gain:.2f}",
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

        return self.model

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
            pd.to_numeric(df["q_in_override_w"], errors="coerce").to_numpy()
            * (self.model.calorimetric_gain or 1.0)
            * step_s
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
            RHO_WATER_KG_PER_L * self.model.volume_l * CP_WATER_J_PER_KG_K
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
    # the calorimetric gain.
    MIN_GAIN_RUNS = 3

    # The mark of cold water drawn in: the bottom sensor this much below its
    # highest of the past quarter hour. Over 90 days of real data no idle
    # quarter hour between midnight and 6 h showed it, against 19-36% of them
    # at 21-22 h, and 1% even with nobody home (timed appliances, trackers).
    DRAW_BOTTOM_DROP_K = 1.0
    DRAW_WINDOW = pd.Timedelta(minutes=15)
    # A run's rest cools the tank a few sensor steps (TANK_SENSOR_RESOLUTION_K),
    # so the loss is only seen over many: on real data the two halves of 113
    # runs put it at 3.3 and 2.9 W/K. With fewer, the fit is left as it was.
    MIN_STANDING_LOSS_RUNS = 30

    def _identify_standing_loss(self, df: pd.DataFrame) -> tuple[float, float] | None:
        """(the tank's heat loss coefficient to its surroundings W/K, its
        standard error) from the tank at rest after its runs; None with too few
        such runs or no cold layer identified.

        Read from the heat the tank holds - its mixed temperature, the cold
        layer included (see BoilerThermalModel.mixed_temperature) - as the
        single tank the plan heats (see physics.lumped_tank_state_space), not
        from its two sensors: the heat is what the runs' balance closes on.
        Through the sensors, the layer a node of its own warming against the
        tank, the loss came out 1.8-2.1 W/K, and a tank carried on from its
        last tap at that loss went into the next run 2.7 K warmer than the
        run's own heat balance put it (78 runs, Jul-Oct 2026).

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

        model = self.model

        if model is None or model.cold_layer_fraction is None:
            return None

        boiler_on = df["boiler_on"].to_numpy(dtype=bool)
        top = df["T_top"].to_numpy(dtype=float)
        bottom = df["T_bottom"].to_numpy(dtype=float)
        ambient = df["T_ambient"].to_numpy(dtype=float)
        dt = df["dt_seconds"].to_numpy(dtype=float)
        bottom_c = pd.Series(bottom, index=df["time"])
        drawn = (
            bottom_c.rolling(self.DRAW_WINDOW).max() - bottom_c
            >= self.DRAW_BOTTOM_DROP_K
        ).to_numpy()
        heat_c = model.mixed_temperature(
            top,
            bottom,
            ambient,
            tank_stratification_k(top, bottom, boiler_on, elapsed_seconds(df)),
        )
        rests = []

        for _, _, settled in self._run_balance_spans(df):
            end = settled

            while end + 1 < len(df) and not (boiler_on[end + 1] or drawn[end + 1]):
                end += 1

            if end > settled:
                rests.append(np.arange(settled, end + 1))

        if len(rests) < self.MIN_STANDING_LOSS_RUNS:
            return None

        def residuals(p: np.ndarray) -> np.ndarray:
            (rate,) = lumped_tank_state_space(model.volume_l, p[0])[0][0]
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
            residuals,
            [model.ua_top_w_per_k + model.ua_bottom_w_per_k],
            bounds=([0.0], [np.inf]),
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
        fewer rests than the standing loss needs or no cold layer
        identified.

        The front, not the cold layer's share, sets what the sensors read: a
        draw takes hot water from the top and lets mains water in at the
        bottom, so a sensor holds until the front reaches it. Fitted on Jun -
        Oct 2026: the bottom sensor above 103 l, the top above 136 l, the
        front 33 l - the top below the outlet, which a run's circulation
        leaves warmer water above (see _identify_calorimetric_gain)."""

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
        (rate,) = lumped_tank_state_space(
            model.volume_l, model.ua_top_w_per_k + model.ua_bottom_w_per_k
        )[0][0]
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

        if len(rows) < self.MIN_STANDING_LOSS_RUNS:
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

    def _identify_calorimetric_gain(self, df: pd.DataFrame) -> float | None:
        """The heat a run puts into the tank per unit of calorimetric heat (-):
        the tank's rise plus the standing loss over the heat measured going in,
        summed over the stretches of runs where the tank was mixed and hotter
        than the previous run had left it. None without MIN_GAIN_RUNS of them.

        A run's circulation does not reach the top of the tank: above where it
        draws, warmer water from earlier stands still until the circulated
        water passes its temperature, and only then mixes in. Below that, the
        sensors rose a median 1.49 times the measured heat, past it 1.13 (real
        data, 150 days: what 150 of the 200 l rising alone gives against the
        whole tank), and from where a run first mixed its sensors to the
        settled end a median 1.42 per run - neither of which is the
        calorimetry.
        Hotter than the previous run left it, no warmer water can stand above
        the draw, so the whole tank heats: legionella runs past 48 degC, by the
        heat pump 1.14 and by the booster 1.15 (real data, 10 runs over 150
        days; the booster's electrical draw is 1.13 times its calorimetric
        heat, pumps and controls included). The calorimetry under-reads: why
        is not known. A stretch counts once it has had at least two sensor
        steps of heat, so the sensors' resolution does not dominate it.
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
        loss_j = (
            self.model.ua_top_w_per_k * (top - T_ambient)
            + self.model.ua_bottom_w_per_k * (bottom - T_ambient)
        ) * step_s
        heat_capacity_j_per_k = (
            RHO_WATER_KG_PER_L * self.model.volume_l * CP_WATER_J_PER_KG_K
        )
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

        The heat put in is the tank's (see _identify_calorimetric_gain). The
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
        loss_w = self.model.ua_top_w_per_k * (
            top - ambient
        ) + self.model.ua_bottom_w_per_k * (bottom - ambient)
        net_j = (
            heat_w.to_numpy() * (self.model.calorimetric_gain or 1.0) - loss_w
        ) * step_s
        heat_capacity_j_per_k = (
            RHO_WATER_KG_PER_L * self.model.volume_l * CP_WATER_J_PER_KG_K
        )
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

        # As the tank takes it up (see _identify_calorimetric_gain): then the
        # resistive element's heat is its draw (real data: 2.19 kW drawn, 1.94
        # kW measured, 2.21 kW taken up).
        booster_heat_w = df.loc[booster, "q_in_override_w"].median() * (
            self.model.calorimetric_gain or 1.0
        )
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
        temperature, on its ramp from a start but not where the zone hands the
        running compressor over) over every real heating run in
        `df` it can follow without a data gap or a following run interfering,
        from the tank as the plan reads it at the run's start - mixed, the cold
        layer below the sensors included (see BoilerThermalModel
        .mixed_temperature) - with the run's real on/off timing. Returns planned
        minus real tank (K) after one MPC step (MPCConfig.step_hours - the step
        the optimizer actually executes) and PLANNER_CHECK_SETTLE_S after the run
        ends - the checks that matter for planning, which the two-node rollout
        in validate() does not make.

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
        a, b = lumped_tank_state_space(
            model.volume_l, model.ua_top_w_per_k + model.ua_bottom_w_per_k
        )
        seconds = elapsed_seconds(df)
        top = df["T_top"].to_numpy(dtype=float)
        bottom = df["T_bottom"].to_numpy(dtype=float)
        T_ambient = df["T_ambient"].to_numpy(dtype=float)
        on = df["boiler_on"].to_numpy(dtype=bool)
        T_tank = model.mixed_temperature(
            top, bottom, T_ambient, tank_stratification_k(top, bottom, on, seconds)
        )
        heat_w = pd.to_numeric(df["q_in_override_w"], errors="coerce").to_numpy()
        loss_w = model.ua_top_w_per_k * (top - T_ambient) + model.ua_bottom_w_per_k * (
            bottom - T_ambient
        )
        net_j = (
            np.where(on, heat_w * (model.calorimetric_gain or 1.0), 0.0) - loss_w
        ) * np.r_[np.diff(seconds), 0.0]
        heat_capacity_j_per_k = (
            RHO_WATER_KG_PER_L * model.volume_l * CP_WATER_J_PER_KG_K
        )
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
                # identified heat, the heat pump at its heat line but never
                # lifting the tank past its own limit (it modulates down there).
                booster_step = bool(on[i] and booster[i])
                booster_heat_w = model.booster_heat_w

                if booster_step and booster_heat_w is not None:
                    q_in = booster_heat_w
                elif on[i]:
                    q_in = model.heat_at(
                        cop, None if np.isnan(outdoor_c[i]) else float(outdoor_c[i])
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

    def validate(
        self, df: pd.DataFrame, horizon_hours: float = 2.0
    ) -> dict[str, float]:
        df = self.prepare(df)

        if self.model is None:
            raise RuntimeError("Model must be calibrated before validation.")

        if len(df) < 2:
            raise ValueError("Not enough data points for validation.")

        if horizon_hours <= 0:
            raise ValueError("horizon_hours must be greater than zero.")

        median_dt = df["dt_seconds"].median()

        df = df[df["dt_seconds"] <= self.MAX_DT_SECONDS_MULTIPLE * median_dt].copy()

        df = df.reset_index(drop=True)

        split_index = int(len(df) * self.TRAIN_RATIO)

        test_df = df.iloc[split_index:].reset_index(drop=True)

        if len(test_df) < 2:
            raise ValueError("No validation data available.")

        T_top_measured = test_df["T_top"].to_numpy(dtype=float)
        T_bottom_measured = test_df["T_bottom"].to_numpy(dtype=float)
        T_ambient = test_df["T_ambient"].to_numpy(dtype=float)
        boiler_on = test_df["boiler_on"].to_numpy(dtype=bool)
        dt_seconds = test_df["dt_seconds"].to_numpy(dtype=float)
        q_in_override = test_df["q_in_override_w"].to_numpy(dtype=float)

        # Receding-horizon rollout: re-anchor to the real measured state every
        # horizon_hours and only simulate forward that far, instead of one long
        # open-loop rollout over the whole validation set. This matches how the model
        # is actually meant to be used (an MPC re-solves from real sensor readings at
        # every control step); it is also a physical necessity, not a convenience -
        # this model has no way to represent tap draws (the dominant real heat-removal
        # mechanism between heating cycles), so an open-loop rollout spanning many
        # cycles inevitably accumulates that unmodeled energy and diverges regardless
        # of how correct the passive-loss/mixing dynamics are.
        samples_per_window = max(round(horizon_hours * 3600.0 / median_dt), 2)

        simulated_windows = []
        measured_windows = []
        boiler_on_windows = []

        for start in range(0, len(test_df) - 1, samples_per_window):
            end = min(start + samples_per_window, len(test_df))

            if end - start < 2:
                continue

            window_simulated = _rollout(
                self.model,
                T_top_measured[start],
                T_bottom_measured[start],
                T_ambient[start:end],
                boiler_on[start:end],
                dt_seconds[start:end],
                q_in_override[start:end],
            )

            simulated_windows.append(window_simulated)
            measured_windows.append(
                np.column_stack(
                    [T_top_measured[start:end], T_bottom_measured[start:end]]
                )
            )
            boiler_on_windows.append(boiler_on[start:end])

        simulated = np.concatenate(simulated_windows)
        window_measured = np.concatenate(measured_windows)
        window_boiler_on = np.concatenate(boiler_on_windows)

        measured = np.concatenate([window_measured[:, 0], window_measured[:, 1]])
        predicted = np.concatenate([simulated[:, 0], simulated[:, 1]])

        r2 = r2_score(measured, predicted)
        mae = mean_absolute_error(measured, predicted)
        rmse = root_mean_squared_error(measured, predicted)

        logger.info(
            "Boiler thermal validation (%.1fh receding-horizon rollout, %d windows): "
            "R2=%.4f, MAE=%.4f, RMSE=%.4f",
            horizon_hours,
            len(simulated_windows),
            r2,
            mae,
            rmse,
        )

        # Prediction error split by segment, not a claim about detected tap events:
        # this reports how well the model tracks reality while actively heating vs.
        # idle, given the real (draw-driven) boiler_on trajectory - it does not label
        # any individual residual as a validated draw.
        def _segment_metrics(mask: np.ndarray) -> dict[str, float]:
            if not np.any(mask) or np.sum(mask) < 2:
                return {"r2": float("nan"), "mae": float("nan"), "rmse": float("nan")}

            seg_measured = np.concatenate(
                [window_measured[mask, 0], window_measured[mask, 1]]
            )
            seg_predicted = np.concatenate([simulated[mask, 0], simulated[mask, 1]])

            return {
                "r2": r2_score(seg_measured, seg_predicted),
                "mae": mean_absolute_error(seg_measured, seg_predicted),
                "rmse": root_mean_squared_error(seg_measured, seg_predicted),
            }

        idle_metrics = _segment_metrics(~window_boiler_on)
        sww_metrics = _segment_metrics(window_boiler_on)

        logger.info(
            "Boiler thermal validation by segment: idle R2=%.4f MAE=%.4f RMSE=%.4f "
            "(n=%d) | SWW R2=%.4f MAE=%.4f RMSE=%.4f (n=%d)",
            idle_metrics["r2"],
            idle_metrics["mae"],
            idle_metrics["rmse"],
            int(np.sum(~window_boiler_on)),
            sww_metrics["r2"],
            sww_metrics["mae"],
            sww_metrics["rmse"],
            int(np.sum(window_boiler_on)),
        )

        # Physical plausibility: a bare, uninsulated 200L cylinder has a surface area
        # on the order of ~2 m^2 per node and a combined convective+radiative surface
        # coefficient on the order of 5-10 W/(m^2 K), giving a loose upper bound of
        # roughly 20 W/K for a completely uninsulated tank. Any calibrated UA well
        # above that is not "a better fit" - it signals a misspecified model or data
        # issue (CLAUDE.md: a better fit is not evidence of a better physical model).
        uninsulated_ua_ceiling_w_per_k = 20.0

        implausible_ua = (
            self.model.ua_top_w_per_k > uninsulated_ua_ceiling_w_per_k
            or self.model.ua_bottom_w_per_k > uninsulated_ua_ceiling_w_per_k
        )

        if implausible_ua:
            logger.warning(
                "Boiler thermal validation: UA_top=%.2f or UA_bottom=%.2f W/K exceeds "
                "the loose uninsulated-tank ceiling (%.1f W/K) - check the model "
                "structure and ambient sensor placement before trusting this fit.",
                self.model.ua_top_w_per_k,
                self.model.ua_bottom_w_per_k,
                uninsulated_ua_ceiling_w_per_k,
            )

        # calibrate() already hard-bounds UA_mix_idle/UA_mix_active at the same
        # sampling-resolution ceiling (see NEGLIGIBLE_MIXING_RESIDUAL_FRACTION), so
        # landing near it means the fit wanted to go further - a sign the mixing
        # dynamics are not reliably captured by this data, not a genuine finding.
        c_node = RHO_WATER_KG_PER_L * (self.model.volume_l / 2.0) * CP_WATER_J_PER_KG_K
        ua_mix_ceiling = (c_node / (2.0 * median_dt)) * np.log(
            1.0 / self.NEGLIGIBLE_MIXING_RESIDUAL_FRACTION
        )

        implausible_mixing = (
            self.model.ua_mix_idle_w_per_k >= 0.9 * ua_mix_ceiling
            or self.model.ua_mix_active_w_per_k >= 0.9 * ua_mix_ceiling
        )

        if implausible_mixing:
            logger.warning(
                "Boiler thermal validation: UA_mix_idle=%.2f or UA_mix_active=%.2f "
                "W/K is pinned near the sampling-resolution ceiling (%.1f W/K) - "
                "the mixing dynamics are effectively unconstrained by this data, "
                "not a confirmed physical finding.",
                self.model.ua_mix_idle_w_per_k,
                self.model.ua_mix_active_w_per_k,
                ua_mix_ceiling,
            )

        # calibrate() anchors q_in_nominal_w to a calorimetric confidence interval
        # whenever enough direct measurements exist (see
        # MIN_CALORIMETRIC_Q_IN_SAMPLES); landing at its edge means the heating
        # timesteps lacking a valid override disagree with that direct
        # measurement, so the bound itself - not a free fit - determined this
        # value. Not necessarily wrong (the interval is centered on a real
        # measurement), but worth surfacing rather than reporting a std_error
        # that assumes an unconstrained optimum.
        implausible_q_in = False

        if self.q_in_calorimetric_bounds is not None:
            lower, upper = self.q_in_calorimetric_bounds
            width = upper - lower
            implausible_q_in = width > 0 and (
                self.model.q_in_nominal_w - lower <= 0.05 * width
                or upper - self.model.q_in_nominal_w <= 0.05 * width
            )

            if implausible_q_in:
                logger.warning(
                    "Boiler thermal validation: q_in_nominal_w=%.1f W is pinned "
                    "at the edge of its calorimetric confidence interval "
                    "[%.1f, %.1f] W - the heating timesteps lacking a valid "
                    "calorimetric override disagree with the directly measured "
                    "average, so this edge value (not a free fit) determines "
                    "it; investigate those timesteps if this matters for "
                    "planning.",
                    self.model.q_in_nominal_w,
                    lower,
                    upper,
                )

        # A parameter whose standard error exceeds its own point estimate is not
        # meaningfully pinned down by the data - report it explicitly rather than
        # letting a precise-looking number hide that (see calibrate()'s docstring
        # note on UA_mix_idle's identifiability from short idle windows).
        weakly_identified = 0

        if self.parameter_std_errors is not None:
            parameter_values = {
                "ua_top_w_per_k": self.model.ua_top_w_per_k,
                "ua_bottom_w_per_k": self.model.ua_bottom_w_per_k,
                "ua_mix_idle_w_per_k": self.model.ua_mix_idle_w_per_k,
                "ua_mix_active_w_per_k": self.model.ua_mix_active_w_per_k,
                "q_in_nominal_w": self.model.q_in_nominal_w,
            }

            for name, std_error in self.parameter_std_errors.items():
                if not np.isfinite(std_error) or std_error > abs(
                    parameter_values[name]
                ):
                    weakly_identified += 1
                    logger.warning(
                        "Boiler thermal validation: %s is weakly identified "
                        "(std error %.4g vs. estimate %.4g) - treat as order of "
                        "magnitude, not a precise value.",
                        name,
                        std_error,
                        parameter_values[name],
                    )

        # The two-node rollout above uses measured heat input where available;
        # MPCOptimizer plans with the single-node model and the DHW COP
        # model's heat line instead, so that model is scored separately, per
        # real heating run. Imported here: features.cop imports this module.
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

        result = {
            "r2": r2,
            "mae": mae,
            "rmse": rmse,
            "planner_first_step_bias_k": first_step_bias_k,
            "planner_first_step_mae_k": first_step_mae_k,
            "planner_run_end_bias_k": run_end_bias_k,
            "planner_run_end_mae_k": run_end_mae_k,
            "r2_idle": idle_metrics["r2"],
            "mae_idle": idle_metrics["mae"],
            "rmse_idle": idle_metrics["rmse"],
            "r2_sww": sww_metrics["r2"],
            "mae_sww": sww_metrics["mae"],
            "rmse_sww": sww_metrics["rmse"],
            "implausible_ua": float(implausible_ua),
            "implausible_mixing": float(implausible_mixing),
            "implausible_q_in": float(implausible_q_in),
            "weakly_identified_parameters": float(weakly_identified),
        }

        if self.parameter_std_errors is not None:
            result.update(
                {
                    f"std_error_{name}": value
                    for name, value in self.parameter_std_errors.items()
                }
            )

        return result

    def excess_loss_w(self, df: pd.DataFrame) -> pd.DataFrame:
        """Per-timestep one-step-ahead unexplained heat-loss power (W) during idle
        periods, using the currently calibrated model - the same physical quantity
        already computed internally during calibrate()'s diagnostics, exposed here
        for reuse (e.g. as a training signal for a separate tap-draw forecaster).

        `df` must already be prepared (see prepare()). Returns a DataFrame with
        "time" and "excess_loss_w" columns, one row shorter than `df` (there is no
        prediction for the first row). Values are signed and not clipped at 0:
        sensor noise then averages out instead of only its positive half counting
        as heat loss (on real data clipping raised the mean from 99 to 147 W). They
        are NaN while boiler_on - a real
        draw during active heating is confounded with Q_in and out of scope, same
        as the calibration diagnostics. This does NOT prove tap-water usage any
        more than the calibration diagnostics do - it is the same unproven,
        candidate signal, just exposed per-timestep instead of only summarized.

        A real, additional confound (found via calibrate()'s own diagnostics on
        real data, not yet corrected for): UA_top/UA_bottom are constants
        (Newton's law of cooling, loss linear in T-T_ambient), but real
        natural-convection heat transfer to ambient air can scale
        super-linearly with T-T_ambient (the convective coefficient itself
        rises with temperature). On real data, the flag rate at a large vs.
        small starting T-T_ambient was 51.8% vs. 19.2% - a far larger gap than
        the presence-based (39.0% vs. 34.7%) or gradient-based (20.7% vs.
        50.3%, itself likely confounded by temperature - a small gradient
        often just means "recently heated, still hot") comparisons. This means
        a meaningful share of excess_loss_w is plausibly this modeling gap, not
        tap draws - not yet corrected, since representing it properly would
        make the ODE nonlinear in T, breaking the exact linear ZOH
        discretization this module (and the MPC optimizer) relies on
        throughout. Treat this quantity - and anything trained on it, e.g.
        TapForecaster - as a mix of both effects, not a pure tap-draw signal.
        """

        if self.model is None:
            raise RuntimeError(
                "Model must be calibrated before estimating excess loss."
            )

        T_top = df["T_top"].to_numpy(dtype=float)
        T_bottom = df["T_bottom"].to_numpy(dtype=float)
        T_ambient = df["T_ambient"].to_numpy(dtype=float)
        boiler_on = df["boiler_on"].to_numpy(dtype=bool)
        dt_seconds = df["dt_seconds"].to_numpy(dtype=float)
        q_in_override = (
            df["q_in_override_w"].to_numpy(dtype=float)
            if "q_in_override_w" in df.columns
            else None
        )

        predictions = _predict_next_states(
            self.model, T_top, T_bottom, T_ambient, boiler_on, dt_seconds, q_in_override
        )
        # The heat the tank holds is its mixed temperature, cold layer below the
        # sensors included (see BoilerThermalModel.mixed_temperature): tapping
        # fills that layer from the bottom, and the sensors' own average saw a
        # median 68% of the heat taps took between runs on real data. Without
        # a calibrated layer this is that same average. Positive = the tank lost
        # more than the model predicts.
        # The prediction taps nothing, so it keeps the layer the tank had; both
        # at the same surroundings, which a draw does not change.
        stratification = tank_stratification_k(
            T_top, T_bottom, boiler_on, elapsed_seconds(df)
        )
        residual_k = self.model.mixed_temperature(
            predictions[:, 0], predictions[:, 1], T_ambient[1:], stratification[:-1]
        ) - self.model.mixed_temperature(
            T_top[1:], T_bottom[1:], T_ambient[1:], stratification[1:]
        )

        heat_capacity_j_per_k = (
            RHO_WATER_KG_PER_L * self.model.volume_l * CP_WATER_J_PER_KG_K
        )
        excess_power_w = residual_k * heat_capacity_j_per_k / dt_seconds[1:]

        idle_mask = ~boiler_on[:-1]
        excess_power_w = np.where(idle_mask, excess_power_w, np.nan)

        return pd.DataFrame(
            {
                "time": df["time"].to_numpy()[1:],
                "excess_loss_w": excess_power_w,
            }
        )

    def dataset(self, config: Config) -> DatasetDefinition:
        self.volume_l = float(config.heat_pump.boiler.volume)
        self.states = config.heat_pump.states
        self.presence_columns = [f"presence_{i}" for i in range(len(config.presence))]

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

        # Device trackers are an independent, exogenous signal (not derived from
        # boiler temperature at all): nobody home rules out a tap draw (barring a
        # timed appliance), so this can confirm genuinely draw-free idle windows in a
        # way no residual-based inference can. Optional - config.presence may be
        # empty if the user hasn't set trackers up.
        for name, sensor in zip(self.presence_columns, config.presence, strict=True):
            builder = builder.timeseries(
                name,
                sensor,
                interval=self.SAMPLE_INTERVAL,
                aggregation="last",
                fill="previous",
            )

        return builder.build()
