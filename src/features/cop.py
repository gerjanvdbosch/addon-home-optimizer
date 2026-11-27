import dataclasses
import logging
import math
from pathlib import Path
from typing import Literal, NamedTuple

import numpy as np
import pandas as pd
from scipy.optimize import isotonic_regression, least_squares, minimize, minimize_scalar

from domain import ecodan
from domain.config import Config, HeatPumpStates
from domain.dataset import DatasetDefinition
from domain.models import HeatPumpCOPModel
from domain.mpc import MPCConfig
from domain.physics import CP_WATER_J_PER_KG_K, RHO_WATER_KG_PER_L
from features.boiler import (
    BoilerThermalIdentifier,
    booster_active,
    defrost_active,
    elapsed_seconds,
    saved_flow_gain,
)
from features.dataset import DatasetBuilder
from features.identifier import SystemIdentifier
from features.metrics import mean_absolute_error, r2_score, root_mean_squared_error

logger = logging.getLogger(__name__)


class DefrostFit(NamedTuple):
    """What HeatPumpCOPIdentifier._defrost reads from the runs: the fields of
    HeatPumpCOPModel they set (see defrost_max_rate_per_h, frost_coil_c and
    frost_shares), and each defrost's span from its start until its heat is
    back (thaws)."""

    max_rate_per_h: float = 0.0
    half_outdoor_c: float = 0.0
    width_k: float = 1.0
    frost_coil_c: float | None = None
    share_outdoor_c: tuple[float, ...] = ()
    shares: tuple[float, ...] = ()
    heat_j: float = 0.0
    thaws: tuple[tuple[pd.Timestamp, pd.Timestamp], ...] = ()


class HeatPumpCOPIdentifier(SystemIdentifier[HeatPumpCOPModel]):
    """Identifies a per-mode (SWW/Verwarmen/Koelen - see `mode`) heat pump COP
    model: COP = eta_carnot * T_cond_K / (T_cond_K - T_evap_K), the Carnot COP
    scaled by a second-law efficiency factor. T_cond/T_evap are offset from the
    measured water supply temperature and outdoor air temperature by a fitted
    heat-exchanger approach temperature, since the refrigerant itself is never
    measured directly.

    A single combined fit across all modes would average over genuinely
    different compressor operating points (e.g. SWW targets a much higher
    supply temperature than Verwarmen), hiding real per-mode efficiency
    differences relevant to the optimizer's costing - hence one instance per
    mode rather than one shared model.

    Cooling (HeatPumpStates.cooling) reverses the roles: the chilled water is
    the evaporator and outdoor air the condenser, so its efficiency is
    EER = eta * T_evap_K / (T_cond_K - T_evap_K), with the useful output the
    heat taken from the water - T_return above T_supply rather than below (see
    HeatPumpCOPModel.cooling).
    """

    TRAIN_RATIO = 0.80

    MIN_FLOW_LPM = 0.0
    # Watts, not kW - matches the rest of this codebase's convention (e.g.
    # boiler.py's q_in_nominal_w, MPCConfig.boiler_electrical_power_w) and the
    # Home Assistant sensor's own native unit, avoiding an unnecessary
    # kW<->W conversion.
    MIN_ELECTRICAL_POWER_W = 100.0

    # eta_carnot is the fraction of the theoretical (Carnot) COP a real
    # compressor achieves - a standard "second-law efficiency". Real
    # residential heat pumps typically land around 0.4-0.6; the bounds are a
    # loose sanity range (below ~5% would be a barely-functioning machine,
    # above 90% would exceed practical compressor limits), not the expected
    # value itself.
    MIN_ETA = 0.05
    MAX_ETA = 0.90
    INITIAL_ETA = 0.45

    # The refrigerant's condensing/evaporating temperature is never measured
    # directly - only the water supply and outdoor air temperatures are. These
    # represent the heat-exchanger "approach" (pinch) temperature: how much
    # hotter/colder the refrigerant must be than the water/air it exchanges
    # heat with.
    #
    # delta_t_cond and delta_t_evap are NOT both fit: the temperature lift
    # that dominates the COP formula's denominator is
    # T_supply - T_outdoor + delta_t_cond + delta_t_evap - the two approach
    # temperatures enter only as their sum there, and the numerator's much
    # weaker separate dependence on delta_t_cond alone is not enough to
    # resolve them individually on real data (confirmed: std errors an order
    # of magnitude larger than the estimates themselves for both, with
    # delta_t_cond pinned at its own upper sanity bound - a structural
    # non-identifiability, not a data quantity problem). delta_t_cond is
    # therefore fixed at a typical residential plate/coil heat-exchanger
    # approach (single digit Kelvin) rather than fitted, leaving delta_t_evap
    # to absorb the (well-identified) remaining total approach - eta_carnot
    # and delta_t_evap are simultaneously well separable, since one is a
    # multiplicative scale and the other a nonlinear (lift) effect.
    FIXED_DELTA_T_COND = 5.0

    # 0.5 K rules out a physically-impossible zero-approach (infinite
    # exchanger area); 20 K rules out an implausibly poor one. NOTE: raising
    # this bound to "let the fit converge inside it" was tried and rejected -
    # on real data, delta_t_evap pinned exactly at 20 K, then, after raising
    # the bound to 30 K, pinned exactly at 30 K instead (with eta_carnot
    # shifting by ~27% between the two fits). A parameter that keeps chasing
    # whatever ceiling is set is not converging to an interior optimum, so
    # there is no honest value to raise the bound to - the fit is not
    # evidence for a larger true approach temperature (see CLAUDE.md: "a
    # better fit is not evidence of a better physical model"). This bound is
    # a physical sanity check only; validate()'s pinned-at-bound warning is
    # the correct, permanent way to surface that delta_t_evap (and by
    # extension eta_carnot) is not reliably identified from this data, not
    # something to be tuned away. The chase itself came from the data, not
    # the model: start-up readings (see STARTUP) and a back-filled outdoor
    # temperature (see prepare()). Without them the same 90 days settle at
    # 16 +/- 1.5 K, well inside the bound.
    MIN_DELTA_T_EVAP = 0.5
    MAX_DELTA_T_EVAP = 20.0
    INITIAL_DELTA_T_EVAP = 5.0

    # Q_th (real, calorimetric thermal output - see prepare()'s diagnostic) at
    # HeatPumpCOPModel.POWER_FIT_T_LOW_C/HIGH_C comes from a line fitted to
    # real data rather than assumed constant (see _fit_q_th_line()): real data
    # confirmed Q_th is NOT constant across a cycle - using a single fixed
    # q_in_nominal_w (the boiler's own separately calibrated nominal thermal
    # output, validated for the tank's temperature *trajectory*, a different
    # purpose) understated real electrical draw by up to ~40% through the
    # middle of a cycle.
    # That Q_th fit uses only readings where the compressor runs at its usual
    # speed: below it, it is still ramping up or already modulating down near
    # its limit (real data: 56-60 Hz running, 44-50 Hz in both), regimes the
    # plan covers with its start ramp and by stopping at the limit (see
    # MPCOptimizer), not through this line. Fitted with them, one straight line
    # came out too flat - 6-7% below real power at the 40-50 degC tanks a DHW
    # run ends in - and local medians at the reference points instead planned
    # DHW power ~20% below real in every one of 20 runs. Usual means no more
    # than this many robust standard deviations (the median absolute deviation
    # times 1.4826, its ratio to the standard deviation of a normal
    # distribution) below the median frequency: the ramp and the modulating
    # tail lie that far below it, the running speed's own spread does not.
    # Filtered on speed rather than on fixed supply temperatures (35-55 degC
    # before), it does not depend on the setpoint the runs used; on 12 runs it
    # was not fitted on, it planned them as closely as those bounds did.
    USUAL_SPEED_ROBUST_STD = 3.0
    MAD_TO_STD = 1.4826
    # validate() treats readings further apart than this as separate compressor
    # runs: prepare() keeps only active readings at the dataset's 5-minute
    # interval, so more than two missing readings in a row means the
    # compressor stopped in between.
    RUN_GAP = pd.Timedelta(minutes=15)
    # The COP formula describes a compressor in steady operation. For the first
    # quarter hour after entering a mode it is not: the compressor ramps up
    # and the water circuit warms, so Q_th is still climbing (real DHW data,
    # median per 5 minutes since entering SWW: 2.1, 4.5 and 5.8 kW, then a
    # steady 6.6-7.0 kW - the boiler's own identified ramp is ~13 minutes).
    # Left in, those readings pulled delta_t_evap onto its upper bound; left
    # out from 15 minutes on, it settles at 12-14 K whether the cut is at 15,
    # 20 or 25 minutes.
    STARTUP = pd.Timedelta(minutes=15)
    # See calibrate(): the most efficient readings a cooling fit is held to.
    MAX_COP_QUANTILE = 0.95

    def __init__(
        self,
        key: Literal["dhw", "heating", "cooling"],
        models_path: Path | None = None,
    ) -> None:
        super().__init__()
        # Which HeatPumpStates mode this instance fits, and its stable name
        # (see name()): independent of the raw state label, so a model keeps
        # its name when that label is configured differently.
        self.key = key
        # Where the DHW model is found, whose evaporator approach a heating fit
        # falls back on (see _shared_delta_t_evap).
        self.models_path = models_path
        # The configured state labels; overwritten by dataset().
        self.states = HeatPumpStates()
        self.parameter_std_errors: dict[str, float] | None = None
        # The water's flow per L/min its sensor reads (see
        # BoilerThermalModel.flow_gain); set by load().
        self.flow_gain = 1.0

    def load(self, path: Path) -> None:
        super().load(path)
        self.flow_gain = saved_flow_gain(path)

    @property
    def mode(self) -> str:
        """The heat_pump.state value this instance's data is filtered to."""

        return getattr(self.states, self.key)

    @property
    def cooling(self) -> bool:
        return self.key == "cooling"

    @property
    def name(self) -> str:
        return f"cop_{self.key}"

    @property
    def label(self) -> str:
        return f"COP ({self.key.upper()})"

    def _bridge_reporting_gaps(self, df: pd.DataFrame) -> pd.DataFrame:
        """P_el and flow_lpm are rate-like: dataset() fetches them with no
        InfluxDB fill at all, so a real reporting gap shows up here as NaN
        rather than a guessed value. The compressor's own, separately and
        reliably reported state settles what a gap actually means: bridging
        forward while state confirms it is still running (confirmed on real
        data - T_supply/T_return kept rising smoothly through a 15-minute
        flow_lpm gap during a DHW ramp-up: a real reporting hiccup, not zero
        flow), but resetting to 0 the moment state reports idle regardless of
        how long ago the last reading was - the exact bug already found and
        fixed for flow_lpm in boiler.py (a stale nonzero reading persisting
        for minutes past a real, confirmed shutoff) applies equally to P_el
        here (confirmed on real data: a frozen, bit-identical P_el reading
        persisting for 20+ minutes into an idle period).
        """

        df = df.copy()
        is_off = df["state"] == self.states.off

        for column in ["P_el", "flow_lpm"]:
            df[column] = df[column].ffill()
            df[column] = df[column].where(~is_off, 0.0)
            # No prior reading at all (e.g. the very start of the fetched
            # window) - assume 0 rather than leaving it unresolved.
            df[column] = df[column].fillna(0.0)

        return df

    def prepare(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        df = df.copy()

        # dataset() anchors the join on the 5-minute heat-pump readings (not
        # the other way around, unlike SolarBiasIdentifier - that identifier needs
        # the full forecast-snapshot history to learn how forecasts evolve
        # with lead time; COP only needs the best-known outdoor temperature at
        # each reading). The outdoor-temperature attribute reports 15-minute
        # target times, so it matches at most 1 in 3 of these 5-minute rows
        # exactly - forward-filling holds that value for the following
        # readings, which changes nothing measurable: interpolating between the
        # values instead fitted the Q_th line identically (real data). Only
        # forward: readings from before
        # the first outdoor temperature have none and are dropped below.
        # Back-filling gave them the first value ever recorded - on real data
        # half of all DHW readings, 45 days of them, at one and the same
        # 22.6 degC. A duplicate 5-minute reading can
        # still occur if the outdoor-temperature source reported more than one
        # overlapping forecast for the same hour (a real possibility - see
        # AttributeTimeSeriesLoader, which returns the full snapshot history,
        # not just the latest); reduce back to one row per reading first.
        if "temperature" in df.columns:
            df = df.sort_values("time").drop_duplicates(subset="time", keep="last")
            df["temperature"] = df["temperature"].ffill()

        df = df.rename(columns={"temperature": "T_outdoor"})

        required_columns = [
            "T_outdoor",
            "T_supply",
            "T_return",
            "flow_lpm",
            "P_el",
            "state",
        ]

        missing_columns = [
            column for column in required_columns if column not in df.columns
        ]

        if missing_columns:
            raise ValueError(f"Missing required columns: {missing_columns}")

        numeric_columns = [
            "T_outdoor",
            "T_supply",
            "T_return",
            "flow_lpm",
            "P_el",
        ]

        for column in numeric_columns:
            df[column] = pd.to_numeric(
                df[column],
                errors="coerce",
            )

        df = self._bridge_reporting_gaps(df)
        df["flow_lpm"] *= self.flow_gain

        # Before any reading is dropped, so a run's start is its real start.
        running = df["state"] == self.mode
        entered = df["time"].where(running & ~running.shift(fill_value=False))
        start_up = running & (df["time"] - entered.ffill() < self.STARTUP)

        df = df.dropna(subset=numeric_columns).copy()

        # Positive in the direction this mode moves heat: into the water while
        # heating, out of it while cooling.
        df["delta_t_water"] = df["T_supply"] - df["T_return"]

        if self.cooling:
            df["delta_t_water"] = -df["delta_t_water"]

        # Calorimetric thermal output in Watts - identical formula to
        # boiler.py's own calorimetric Q_in override (reuses the same water
        # constants), kept in the same unit as P_el (config.heat_pump.power,
        # Watts - the Home Assistant convention for power sensors) so
        # COP_measured needs no unit conversion. Confirmed on real data: P_el
        # readings up to ~2600 during a DHW cycle are a normal electrical draw
        # in W, not kW - comparing them against a Q_th computed in kW had
        # made COP_measured come out ~1000x too small, never clearing MIN_COP
        # and discarding every real measurement.
        df["Q_th"] = (
            (RHO_WATER_KG_PER_L / 60.0)
            * CP_WATER_J_PER_KG_K
            * df["flow_lpm"]
            * df["delta_t_water"]
        )

        df["COP_measured"] = df["Q_th"] / df["P_el"]

        # A single combined fit across modes would average over genuinely
        # different compressor operating points (see class docstring) - only
        # this instance's own mode may contribute evidence to its fit.
        # A resistive booster heater follows entirely different physics (no
        # compressor, COP ~1 - real data: 1.37 kWh heat for 1.38 kWh
        # electrical) and must not be mixed into the heat pump's own COP fit.
        # Recognised with or without its own sensor (see booster_active) - it
        # engages above ~55 degC tank temperature, exactly the top of the
        # T_supply range this fit would otherwise treat as heat-pump behavior.
        booster = booster_active(df, self.mode)
        in_mode = df["state"] == self.mode

        valid = (
            in_mode
            & ~booster
            & ~start_up
            & (df["flow_lpm"] > self.MIN_FLOW_LPM)
            & (df["P_el"] > self.MIN_ELECTRICAL_POWER_W)
            & (df["delta_t_water"] > 0.0)
            & (df["Q_th"] > 0.0)
            & (df["COP_measured"] < HeatPumpCOPModel.MAX_COP)
        )

        invalid_count = int((~valid).sum())
        booster_count = int((in_mode & booster).sum())
        start_up_count = int((start_up & ~booster).sum())

        df = df.loc[valid].copy()

        logger.info(
            "Heat pump COP preparation (%s): %d valid points, %d points removed "
            "(%d of them booster heater, %d compressor start-up)",
            self.mode,
            len(df),
            invalid_count,
            booster_count,
            start_up_count,
        )

        if df.empty:
            raise ValueError(
                f"No valid heat-pump COP measurements remain for mode "
                f"'{self.mode}' after filtering."
            )

        # DIAGNOSTIC: confirms Q_th (real, calorimetric thermal output) is
        # not constant across a compressor run - it rises from a low start,
        # peaks mid-cycle, then falls as the compressor modulates down
        # approaching setpoint (confirmed on real data: using
        # BoilerThermalModel's fixed q_in_nominal_w - calibrated for the
        # tank's temperature *trajectory*, a different purpose - as a stand-
        # in for Q_th at MPCOptimizer's electrical-planning reference points
        # understated real electrical draw by up to ~40% through the middle
        # of a cycle). calibrate() below uses this same real Q_th, not
        # q_in_nominal_w, at its own two reference points. Kept permanently
        # (not a one-off diagnostic) so future calibrations keep surfacing
        # whether this still holds.
        # Median, not mean, for the same reason reference_supply_temperature_c
        # uses a percentile rather than the max: several bins show a std
        # comparable to a third of their own mean (real transients, and -
        # until HeatPumpConfig.booster has enough history - residual
        # booster-heater contamination), so a mean is more outlier-sensitive
        # than this diagnostic needs it to be.
        # 5 K bins from cooling's supply (15-25 degC) up to the tank's limit.
        supply_bin_edges = [0.0, *np.arange(15.0, 65.0, 5.0), np.inf]
        supply_bin = pd.cut(df["T_supply"], bins=supply_bin_edges, right=False)
        q_th_summary = df.groupby(supply_bin, observed=True).agg(
            count=("Q_th", "count"),
            q_th_median=("Q_th", "median"),
            q_th_std=("Q_th", "std"),
            p_el_median=("P_el", "median"),
        )
        logger.info(
            "Heat pump COP diagnostic (%s): Q_th/P_el by T_supply bin:\n%s",
            self.mode,
            q_th_summary,
        )

        return df

    @staticmethod
    def _predict_cop(
        parameters: np.ndarray,
        T_outdoor: np.ndarray,
        T_supply: np.ndarray,
        delta_t_cond: float,
        cooling: bool = False,
    ) -> np.ndarray:
        eta_carnot, delta_t_evap = parameters

        # Delegates to the same formula the calibrated model exposes (see
        # HeatPumpCOPModel.cop()) - a trial parameter vector during fitting
        # is just a not-yet-final model, so this avoids duplicating the
        # physics in two places. HeatPumpCOPModel.cop()'s plain arithmetic
        # works unchanged on the numpy arrays passed in here.
        # reference_supply_temperature_c is planning-only metadata that
        # cop() never reads - irrelevant to a trial fit, so left at its
        # default here.
        trial_model = HeatPumpCOPModel(
            eta_carnot=eta_carnot,
            delta_t_cond=delta_t_cond,
            delta_t_evap=delta_t_evap,
            cooling=cooling,
        )

        return trial_model.cop(T_outdoor, T_supply)

    def calibrate(
        self,
        df: pd.DataFrame,
    ) -> HeatPumpCOPModel:
        # From the raw readings: prepare() leaves the start-up out. DHW
        # planning uses both, a floor run its ramp (see
        # MPCOptimizer._add_space_heating).
        (
            start_ramp_seconds,
            (shortfall_at_zero_j, shortfall_per_k_j),
            start_step_power_w,
            handover_heat_j,
            defrost_restart_share,
        ) = self._start_up(df)
        power_ramp_s, power_offset_s = (
            self._power_ramp(df) if self.key == "dhw" else (0.0, None)
        )
        excess_hz, excess_s = (
            self._start_excess(df) if self.key == "heating" else (0.0, 0.0)
        )
        defrosts = self._defrost(df)
        df = self.prepare(df)

        if len(df) < 10:
            raise ValueError("Not enough data points for calibration.")

        # The frost-free coil's thermodynamics from the readings whose coil
        # is clear, where its temperature tells: fitted on all of them, the
        # frosted cold readings tilted the line - its COP 4-9% under the
        # measured at 3-8 degC, and the frost left to the frost approach only
        # half (real data, Aug-Nov 2026). The frosted readings set the frost approach
        # (see _fit_frost_approach).
        frosted = self._frosted(df, defrosts.frost_coil_c)
        clear_df = df[~frosted]

        if len(clear_df) < 10:
            raise ValueError("Not enough clear-coil data points for calibration.")

        # On all of it, the newest runs too: a floor run is planned at the
        # coming days' outdoor temperature, and the newest runs are the
        # nearest to it. Fitted on the oldest 80%, the heating model read the
        # floor's power (Q_th / COP) 8.8% high on the 14 days after it, 6.0%
        # on all (real data, 18 Oct-1 Nov 2026); the DHW plan's power line and
        # cooling about as before (14-day windows Jun-Oct: +4.1 / +3.9% and
        # +3.6 / +3.9%). Fitted against the power drawn instead of the COP, no
        # better: heating +6.5%, the same errors elsewhere.
        logger.info("Heat pump COP calibration (%s): %d points", self.mode, len(df))

        T_outdoor = clear_df["T_outdoor"].to_numpy(dtype=float)
        T_supply = clear_df["T_supply"].to_numpy(dtype=float)
        COP_measured = clear_df["COP_measured"].to_numpy(dtype=float)

        def residuals(
            parameters: np.ndarray,
        ) -> np.ndarray:
            COP_predicted = self._predict_cop(
                parameters,
                T_outdoor,
                T_supply,
                self.FIXED_DELTA_T_COND,
                self.cooling,
            )

            return COP_predicted - COP_measured

        x0 = np.array(
            [
                self.INITIAL_ETA,
                self.INITIAL_DELTA_T_EVAP,
            ]
        )

        lower_bounds = np.array(
            [
                self.MIN_ETA,
                self.MIN_DELTA_T_EVAP,
            ]
        )

        upper_bounds = np.array(
            [
                self.MAX_ETA,
                self.MAX_DELTA_T_EVAP,
            ]
        )

        result = least_squares(
            residuals,
            x0=x0,
            bounds=(
                lower_bounds,
                upper_bounds,
            ),
        )

        if not result.success:
            logger.warning(
                "Heat pump COP calibration (%s) did not fully converge: %s",
                self.mode,
                result.message,
            )

        eta_carnot = float(result.x[0])
        delta_t_evap = float(result.x[1])

        std_errors = self._parameter_std_errors(result)
        parameter_names = ["eta_carnot", "delta_t_evap"]
        self.parameter_std_errors = dict(
            zip(parameter_names, std_errors.tolist(), strict=True)
        )

        shared = self._shared_delta_t_evap(
            delta_t_evap, float(std_errors[1]), bool(result.active_mask[1])
        )

        # The heat the approaches hold at: this fit's own readings', or the
        # DHW fit's with its approach.
        approach_heat_w = float(clear_df["Q_th"].mean())

        if shared is not None:
            # With the approach fixed the COP is eta_carnot times the Carnot
            # COP, so eta_carnot is a least-squares solve through the origin.
            delta_t_evap = float(shared.delta_t_evap)
            approach_heat_w = shared.approach_heat_w
            carnot = HeatPumpCOPModel(
                eta_carnot=1.0,
                delta_t_cond=self.FIXED_DELTA_T_COND,
                delta_t_evap=delta_t_evap,
                cooling=self.cooling,
            ).cop(T_outdoor, T_supply)
            eta_carnot = float(np.dot(carnot, COP_measured) / np.dot(carnot, carnot))
            residual = COP_measured - eta_carnot * carnot
            eta_std_error = float(
                np.sqrt(
                    np.dot(residual, residual)
                    / max(len(residual) - 1, 1)
                    / np.dot(carnot, carnot)
                )
            )
            std_errors = np.array([eta_std_error, 0.0])
            self.parameter_std_errors = {"eta_carnot": eta_std_error}

        approach_per_heat_k_per_w = 0.0
        speed_heat_w, frost_heat_loss = (
            self._fit_speed_heat(df, frosted, defrosts.thaws)
            if self.key == "heating"
            else ((), 0.0)
        )
        held_outdoor_c, held_hz = (
            self._held_speed_line(df) if speed_heat_w else ((), ())
        )
        overshoot_k, overshoot_gone_rise_k = (
            self._supply_overshoot(df) if self.key == "heating" else (0.0, 0.0)
        )

        # The approach's growth with the heat about the heat it was fitted at:
        # the DHW fit's, or the floor runs' own mean where their spread in
        # lift pins their approach down. Only fitted at the DHW approach, the
        # first frost days (23-24 Nov 2026) gave the floor runs their own and
        # the growth went with it: the plan's power 6% high at 26-30 Hz and
        # 14% low from 48 Hz, against 1% and 8% with it (3.4 K/kW; 3.2-3.3
        # on the readings above 3 or 6 degC alone, so not the cold's).
        if speed_heat_w and approach_heat_w:
            part_load = self._fit_part_load(
                clear_df, delta_t_evap, approach_heat_w, speed_heat_w
            )

            if part_load is not None:
                eta_carnot, approach_per_heat_k_per_w = part_load

        logger.info(
            "Heat pump COP parameters calibrated (%s): "
            "eta_carnot=%.4f±%.4f, "
            "delta_t_cond=%.3f K (fixed), "
            "delta_t_evap=%.3f±%.3f K at %.0f W, %+.2f K per kW beyond it",
            self.mode,
            eta_carnot,
            std_errors[0],
            self.FIXED_DELTA_T_COND,
            delta_t_evap,
            std_errors[1],
            approach_heat_w,
            approach_per_heat_k_per_w * 1000.0,
        )

        if held_hz:
            logger.info(
                "Heat pump COP calibration (%s): heat %.0f %+.1f*f %+.1f*T "
                "%+.2f*f*T W at f Hz, T degC outdoor with the coil clear, %.0f%% "
                "less frosting; runs hold %s Hz at %s "
                "degC outdoor; from off %.1f Hz faster as the first step ends, "
                "falling over %.0f min",
                self.mode,
                *speed_heat_w,
                frost_heat_loss * 100.0,
                np.round(held_hz, 1).tolist(),
                np.round(held_outdoor_c, 1).tolist(),
                excess_hz,
                excess_s / 60.0,
            )

        # Planning (MPCOptimizer) needs a stand-in for the heat pump's actual
        # supply temperature - a quantity it has no forecast for - to
        # evaluate this model's COP. The boiler's own configured target
        # temperature is not that stand-in: T_supply must run hotter than
        # the tank it is charging for heat to keep flowing in, confirmed on
        # real data reaching a mean of ~50 degC late in a cycle against a
        # configured 45 degC target. The 95th percentile (not the max, to
        # limit sensitivity to a single noisy outlier reading) of this
        # mode's own observed T_supply is the direct, measured answer to
        # "how hot does this specific installation's heat pump actually run
        # a full SWW cycle", without inventing an unmeasured tank-to-supply
        # approach parameter.
        self.model = HeatPumpCOPModel(
            eta_carnot=eta_carnot,
            delta_t_cond=self.FIXED_DELTA_T_COND,
            delta_t_evap=delta_t_evap,
            cooling=self.cooling,
            approach_heat_w=approach_heat_w,
            approach_per_heat_k_per_w=approach_per_heat_k_per_w,
            speed_heat_w=speed_heat_w,
            frost_heat_loss=frost_heat_loss,
            held_speed_outdoor_c=held_outdoor_c,
            held_speed_hz=held_hz,
            start_step_power_w=start_step_power_w,
            start_ramp_seconds=start_ramp_seconds,
            start_shortfall_at_zero_outdoor_j=shortfall_at_zero_j,
            start_shortfall_per_outdoor_j_per_k=shortfall_per_k_j,
            handover_heat_j=handover_heat_j,
            defrost_restart_share=defrost_restart_share,
            start_power_ramp_seconds=power_ramp_s,
            start_excess_hz=excess_hz if speed_heat_w else 0.0,
            start_excess_seconds=excess_s if speed_heat_w else 0.0,
            defrost_power_offset_seconds=power_offset_s,
            defrost_max_rate_per_h=defrosts.max_rate_per_h,
            defrost_half_outdoor_c=defrosts.half_outdoor_c,
            defrost_width_k=defrosts.width_k,
            frost_coil_c=defrosts.frost_coil_c,
            frost_share_outdoor_c=defrosts.share_outdoor_c,
            frost_shares=defrosts.shares,
            defrost_heat_j=defrosts.heat_j,
            supply_overshoot_k=overshoot_k,
            supply_overshoot_gone_rise_k=overshoot_gone_rise_k,
        )
        self.model.frost_approach_k = self._fit_frost_approach(
            df, self.model, defrosts.thaws, frosted
        )

        # Cooling is planned down to a lift of a kelvin or two - water just
        # below a warm floor on a mild evening - far below what its runs cover
        # (real data: 5-30 K), and the Carnot form rises steeply there. Held
        # to the best the runs showed; a quantile, so one noisy reading does
        # not set it. A fixed auxiliary draw would describe the flattening,
        # but three days of runs could not separate it from eta_carnot
        # (fitted per held-out day: 350-660 W, and an eta above 1).
        if self.cooling:
            self.model.max_cop = float(np.quantile(COP_measured, self.MAX_COP_QUANTILE))

        # The reference supply and the Q_th line are what DHW planning costs a
        # tank charge with, at 30-60 degC supply. Space heating is costed at
        # its heating curve's own supply with cop() alone (see
        # MPCOptimizer._space_cop), so a heating fit has no use for them - and
        # a line fitted at ~25-30 degC floor supply extrapolated to 60 degC
        # would mean nothing.
        logger.info(
            "Heat pump COP calibration (%s): a %.0f s ramp (start-up short "
            "%.2f kWh at 0 degC outdoor, %+.4f kWh per K) and %.0f W "
            "electrical over a run's first step, %.2f kWh from the loop "
            "handed over by hot water, %s of the start-up short again after a "
            "defrost; power rising over %.0f s, resumed %s s into it after one",
            self.mode,
            self.model.start_ramp_seconds,
            self.model.start_shortfall_at_zero_outdoor_j / 3.6e6,
            self.model.start_shortfall_per_outdoor_j_per_k / 3.6e6,
            self.model.start_step_power_w,
            self.model.handover_heat_j / 3.6e6,
            "unknown"
            if self.model.defrost_restart_share is None
            else f"{self.model.defrost_restart_share:.2f}",
            self.model.start_power_ramp_seconds,
            "unknown"
            if self.model.defrost_power_offset_seconds is None
            else f"{self.model.defrost_power_offset_seconds:.0f}",
        )

        logger.info(
            "Heat pump COP calibration (%s): %.2f defrosts per frosted running "
            "hour, %s; %.2f kWh of heat each; the coil's approach %.1f K wider "
            "where it frosts",
            self.mode,
            self.model.defrost_max_rate_per_h,
            f"the coil frosting (at or below {defrosts.frost_coil_c:.0f} degC) "
            f"{np.round(defrosts.shares, 2).tolist()} of the time at "
            f"{np.round(defrosts.share_outdoor_c, 1).tolist()} degC outdoor"
            if defrosts.shares
            else f"half that at {self.model.defrost_half_outdoor_c:.1f} degC "
            f"outdoor (spread {self.model.defrost_width_k:.1f} K)",
            self.model.defrost_heat_j / 3.6e6,
            self.model.frost_approach_k,
        )

        if self.key != "dhw":
            return self.model

        self.model.reference_supply_temperature_c = float(df["T_supply"].quantile(0.95))
        speed = self._run_speed(df)

        if speed is not None:
            self.model.speed_outdoor_c, self.model.speed_hz = self._speed_steps(
                df, speed
            )
            self.model.reference_speed_hz = float(speed.median())
            logger.info(
                "Heat pump COP calibration (%s): runs hold %s Hz at %s degC "
                "outdoor, the lines given at %.0f Hz",
                self.mode,
                np.round(self.model.speed_hz, 1).tolist(),
                np.round(self.model.speed_outdoor_c, 1).tolist(),
                self.model.reference_speed_hz,
            )

        # See the class docstring on POWER_FIT_T_LOW_C/HIGH_C and
        # USUAL_SPEED_ROBUST_STD. On all of it, like the COP parameters.
        (
            self.model.q_th_at_power_fit_low_w,
            self.model.q_th_at_power_fit_high_w,
            self.model.q_th_per_outdoor_w_per_k,
        ) = self._fit_q_th_line(df, self.model, speed)
        # On all of it, not a training split: the line is planned with at
        # the coming days' outdoor temperature, which the season moves past
        # what older runs saw, and the newest runs are the nearest to it.
        # Fitted on the oldest 80% of 90 days, it read October's runs 8% too
        # much heat, so planned them minutes too short (real data, 14 runs
        # 11-24 Oct 2026, each refitted on the days before it: run energy off
        # by 3.0% against 4.9%, bias +0.5% against -2.2%). validate() does not
        # score it.
        (
            self.model.q_in_at_zero_outdoor_w,
            self.model.q_in_per_outdoor_w_per_k,
        ) = self._fit_heat_input(
            df, 1.0 if speed is None else speed / self.model.reference_speed_hz
        )

        logger.info(
            "Heat pump COP calibration (%s): reference_supply_temperature_c="
            "%.2f degC, Q_th at %.0f/%.0f degC supply and 0 degC outdoor = "
            "%.1f/%.1f W, %+.1f W per K outdoor",
            self.mode,
            self.model.reference_supply_temperature_c,
            HeatPumpCOPModel.POWER_FIT_T_LOW_C,
            HeatPumpCOPModel.POWER_FIT_T_HIGH_C,
            self.model.q_th_at_power_fit_low_w,
            self.model.q_th_at_power_fit_high_w,
            self.model.q_th_per_outdoor_w_per_k,
        )
        logger.info(
            "Heat pump COP calibration (%s): heat into the tank after the "
            "start-up %.1f W at 0 degC outdoor, %+.1f W per K outdoor",
            self.mode,
            self.model.q_in_at_zero_outdoor_w,
            self.model.q_in_per_outdoor_w_per_k,
        )

        return self.model

    def _shared_delta_t_evap(
        self, delta_t_evap: float, std_error: float, at_bound: bool
    ) -> HeatPumpCOPModel | None:
        """The DHW model, for its outdoor coil approach (and the heat that was
        fitted at), for a heating or cooling fit that cannot pin down its own.

        Every mode exchanges heat with outdoor air through the same coil, so
        its approach is one physical quantity; what differs between them is the
        supply temperature, which eta_carnot and the water side carry.
        Separating the approach from eta_carnot takes a spread in lift, which
        a few heating runs at one floor supply do not have - there the DHW
        fit, over a far wider lift range, is the better estimate. None when
        the heating fit's own approach is identified, or when there is no DHW
        model to take it from.

        Cooling always takes it. There the coil condenses rather than
        evaporates, but rejects about the heat it absorbs while heating (real
        data: ~5 kW either way), so its approach is taken to be the same. On
        three days of real cooling runs, a free approach ran to 35 K with
        eta_carnot at 0.79 for an RMSE of 0.52 against 0.57 at the DHW
        approach: chasing a bound, not converging.

        An approach on its bound is not identified either, however small its
        standard error: that error describes the curvature at the bound, not an
        optimum. Real heating runs (Sep-Oct 2026, one warm day the only low
        lift) put it at 20.0 +/- 1.8 K and eta_carnot at 0.70; without the
        bound they ran on to 42 K and an eta_carnot of 1.17, above what any
        machine can reach.
        """

        if self.key == "dhw" or self.models_path is None:
            return None

        if (
            not self.cooling
            and not at_bound
            and np.isfinite(std_error)
            and std_error <= abs(delta_t_evap)
        ):
            return None

        dhw = HeatPumpCOPIdentifier(key="dhw")
        dhw.load(self.models_path)

        if dhw.model is None:
            return None

        logger.info(
            "Heat pump COP calibration (%s): delta_t_evap=%.2f+/-%.2f K is not "
            "identified here - using the DHW fit's %.2f K (same outdoor coil) "
            "and fitting eta_carnot alone.",
            self.mode,
            delta_t_evap,
            std_error,
            dhw.model.delta_t_evap,
        )

        return dhw.model

    # The least compressor readings, and the least spread in their speed (Hz,
    # standard deviation), the heat per speed is fitted on: one speed says
    # nothing of another.
    MIN_SPEED_HEAT_READINGS = 100
    MIN_SPEED_HEAT_STD_HZ = 2.0
    # From when a run's speed is read as the one it holds: 45 minutes after
    # its mode was entered, past a start's own (real data, 14 cold starts
    # Sep-Nov 2026: 42-46 Hz over their second and third quarter hour, 35-38
    # Hz after). prepare() already leaves out the first STARTUP of it.
    HELD_SPEED_SETTLE = pd.Timedelta(minutes=45)
    # How long a speed is held to count as one a run holds, not a pass on
    # the way down: a quarter hour, the plan's step.
    HELD_SPEED_WINDOW = pd.Timedelta(minutes=15)

    @classmethod
    def _lowest_held_hz(cls, speed: pd.Series) -> float:
        """The lowest speed (Hz) a run held for HELD_SPEED_WINDOW, its median
        over each such window: speed is its readings from HELD_SPEED_SETTLE
        on, by time. NaN where that part of the run is shorter."""

        held = speed.rolling(cls.HELD_SPEED_WINDOW).median()
        held = held[held.index >= held.index[0] + cls.HELD_SPEED_WINDOW]

        return float(held.min()) if len(held) else np.nan

    @staticmethod
    def _running(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
        """The readings with the compressor running, and their speed (Hz)."""

        speed = pd.to_numeric(
            df.get("compressor_frequency", pd.Series(np.nan, index=df.index)),
            errors="coerce",
        )
        running = speed > 0.0

        return df.loc[running], speed.loc[running]

    def _fit_speed_heat(
        self,
        df: pd.DataFrame,
        frosted: np.ndarray,
        thaws: tuple[tuple[pd.Timestamp, pd.Timestamp], ...] = (),
    ) -> tuple[tuple[float, ...], float]:
        """The heat a heating run moves per compressor speed with its coil
        clear, and the share of it a frosting coil loses (see
        HeatPumpCOPModel.speed_heat_w and frost_heat_loss): the line by least
        squares on the readings with the compressor running and the coil
        clear (frosted, per reading, see _frosted), the share by least squares
        of the frosted ones' heat on the line's. Outside each defrost and its
        recovery (thaws, see _defrost), whose heat the defrost's own takes:
        in them the coil reads warm and the heat falls short, which fitted as
        a clear coil's put the frost's loss at 12% for 17%. ((), 0.0) where
        the readings do not show the line, 0.0 for the share where too few
        frost."""

        times = pd.to_datetime(df["time"])
        outside = np.ones(len(df), dtype=bool)

        for start, end in thaws:
            outside &= ~((times >= start) & (times <= end)).to_numpy()

        df = df.assign(frosted=frosted)[outside]
        df, speed = self._running(df)
        frosted = df["frosted"].to_numpy(dtype=bool)
        T_outdoor = df["T_outdoor"].to_numpy(dtype=float)
        speed = speed.to_numpy(dtype=float)
        heat_w = df["Q_th"].to_numpy(dtype=float)

        if (~frosted).sum() < self.MIN_SPEED_HEAT_READINGS or speed[
            ~frosted
        ].std() < self.MIN_SPEED_HEAT_STD_HZ:
            return (), 0.0

        design = np.column_stack(
            [np.ones(len(df)), speed, T_outdoor, speed * T_outdoor]
        )
        line = np.linalg.lstsq(design[~frosted], heat_w[~frosted], rcond=None)[0]

        if frosted.sum() < self.MIN_SPEED_HEAT_READINGS:
            return tuple(float(c) for c in line), 0.0

        clear_w = design[frosted] @ line
        kept = float(np.dot(clear_w, heat_w[frosted]) / np.dot(clear_w, clear_w))

        return tuple(float(c) for c in line), min(max(1.0 - kept, 0.0), 1.0)

    def _held_speed_line(
        self, df: pd.DataFrame
    ) -> tuple[tuple[float, ...], tuple[float, ...]]:
        """(outdoor temperatures degC, the speed Hz runs hold), see
        HeatPumpCOPModel.held_speed_hz: each run's lowest speed held from
        HELD_SPEED_SETTLE on (see _lowest_held_hz), as a line falling with the
        outdoor temperature down to a floor speed it holds in milder air - the
        unit turns down less in colder air, never more, and no further than
        its least speed. Knee (at one of the runs' temperatures), floor and
        slope by least squares on the runs.

        The lowest, not the median: the speed follows what the controller
        asks over the return - at 7.5-9 degC 28 Hz at its least ask (the flow
        setpoint 2 K over the return), 30 at 2.5 K, 35 at 3 K, 38 beyond -
        and a run's median holds whatever the plan asked of it, more than the
        least the plan bounds its runs by. Each day on the runs before it, in
        the quarter hours the controller asked for its least, the power read
        +10.9% (96 W per quarter hour) on the median from 45 minutes, -0.6%
        (68 W) on the lowest held a quarter hour (real data, Aug-Nov 2026, 160
        quarter hours; 16 Nov a run held 26-28 Hz at 8 degC for 2.5 hours
        where the median line said 33.7).

        A line, not steps never rising (as _speed_steps): the runs' speeds
        scatter at one outdoor temperature (what the bias asked, the floor's
        warmth), and steps through them jumped up to 90 Hz/K, so a forecast
        0.2 K colder raised a plan's power 10%."""

        df, speed = self._running(df)
        run = (df["time"].diff() > self.RUN_GAP).cumsum()
        since = df["time"] - df["time"].groupby(run).transform("first")
        settled = since + self.STARTUP >= self.HELD_SPEED_SETTLE
        held = pd.Series(speed[settled].to_numpy(), index=df["time"][settled])
        runs = pd.DataFrame(
            {
                "outdoor_c": df["T_outdoor"].groupby(run).mean(),
                "speed": held.groupby(run[settled].to_numpy()).apply(
                    self._lowest_held_hz
                ),
            }
        ).dropna()

        if runs.empty:
            return (), ()

        outdoor_c = runs["outdoor_c"].to_numpy()
        held_hz = runs["speed"].to_numpy()
        best = None

        # The coldest knee is a flat line (slope 0), so one always fits.
        for knee_c in np.unique(outdoor_c):
            design = np.column_stack(
                [np.ones(len(runs)), np.maximum(knee_c - outdoor_c, 0.0)]
            )
            floor_hz, slope_hz_per_k = np.linalg.lstsq(design, held_hz, rcond=None)[0]

            if slope_hz_per_k < 0.0:
                continue

            error = float(np.sum((design @ (floor_hz, slope_hz_per_k) - held_hz) ** 2))

            if best is None or error < best[0]:
                best = (error, knee_c, floor_hz, slope_hz_per_k)

        _, knee_c, floor_hz, slope_hz_per_k = best
        points_c = np.unique([outdoor_c.min(), knee_c, outdoor_c.max()])
        points_hz = floor_hz + slope_hz_per_k * np.maximum(knee_c - points_c, 0.0)

        return tuple(points_c.tolist()), tuple(points_hz.tolist())

    # The least readings the supply's overshoot is fitted on.
    MIN_OVERSHOOT_READINGS = 100

    def _supply_overshoot(self, df: pd.DataFrame) -> tuple[float, float]:
        """(K, K) of HeatPumpCOPModel.supply_overshoot_k and
        supply_overshoot_gone_rise_k: by least squares, the supply's rise over
        the flow setpoint against the rise the setpoint asks over the return
        (see domain.ecodan.supply_overshoot_k), on the readings from
        HELD_SPEED_SETTLE on that ask more than the base rise - at it the
        compressor's least speed sets the heat, not the setpoint (see
        held_speed_hz). (0.0, 0.0) without the setpoint, or where the readings
        show no overshoot falling with the rise asked."""

        if "flow_setpoint" not in df:
            return 0.0, 0.0

        df, _ = self._running(df)
        run = (df["time"].diff() > self.RUN_GAP).cumsum()
        since = df["time"] - df["time"].groupby(run).transform("first")
        flow_setpoint_c = pd.to_numeric(df["flow_setpoint"], errors="coerce")
        asked_k = flow_setpoint_c - df["T_return"]
        rows = (since + self.STARTUP >= self.HELD_SPEED_SETTLE) & (
            asked_k > ecodan.MIN_RISE_K
        )

        if rows.sum() < self.MIN_OVERSHOOT_READINGS:
            return 0.0, 0.0

        asked_k = asked_k[rows].to_numpy(dtype=float)
        over_k = (df["T_supply"] - flow_setpoint_c)[rows].to_numpy(dtype=float)
        slope, intercept = np.polyfit(asked_k, over_k, 1)

        if slope >= 0.0 or intercept + slope * ecodan.MIN_RISE_K <= 0.0:
            logger.info(
                "Heat pump COP calibration (%s): no supply overshoot falling "
                "with the rise asked (%.2f K %+.2f K/K)",
                self.mode,
                intercept,
                slope,
            )
            return 0.0, 0.0

        # The overshoot's own form, none past where it is gone, from the
        # straight line through all of it.
        def residuals(parameters: np.ndarray) -> np.ndarray:
            return (
                ecodan.supply_overshoot_k(asked_k, (parameters[0], parameters[1]))
                - over_k
            )

        fit = least_squares(
            residuals,
            x0=[intercept + slope * ecodan.MIN_RISE_K, -intercept / slope],
            # Gone past the base rise, which it falls from.
            bounds=(
                [0.0, np.nextafter(ecodan.MIN_RISE_K, np.inf)],
                [np.inf, ecodan.MAX_RISE_K],
            ),
        )
        at_base_k, gone_k = (float(value) for value in fit.x)
        logger.info(
            "Heat pump COP calibration (%s): supply %.2f K over the flow "
            "setpoint at the base rise, none from a rise of %.2f K asked "
            "(%d readings)",
            self.mode,
            at_base_k,
            gone_k,
            rows.sum(),
        )

        return at_base_k, gone_k

    def _fit_part_load(
        self,
        df: pd.DataFrame,
        delta_t_evap: float,
        approach_heat_w: float,
        speed_heat_w: tuple[float, ...],
    ) -> tuple[float, float] | None:
        """eta_carnot and how much the approaches grow per W of heat moved
        (HeatPumpCOPModel.approach_per_heat_k_per_w), at the approaches given
        for approach_heat_w. None where the readings do not show it.

        Against the heat the compressor's speed gives, not the heat measured:
        that one is the water's rise, read in 0.5 K steps on a rise of 3 K, and
        its error stands in the measured COP too - a reading too high in heat
        is too high in COP, which hid the effect and turned its sign (real
        data, 185 quarter hours: +3.4% COP per kW against the heat measured,
        -0.6% per Hz against the speed). The speed is read apart from both: the
        heat as a line in it, steeper in warmer air, whose denser vapour the
        compressor moves more of per turn (see HeatPumpCOPModel.speed_heat_w).

        By least squares on the power drawn for the heat measured, which the
        plan costs: its rise's error enters it in proportion, not divided
        through as in the COP, and the readings weigh by the power they draw
        rather than by their COP, which put the warm runs' first. On the COP
        the plan's power came out 5-8% high at 2-6 degC and 3.3% high over a
        mild week fitted on the days before it, against 3-6% and 1.5% (real
        data, 15-22 Nov 2026), the frost days as close.

        No more than leaves an approach at no heat: an exchanger passing none
        has none."""

        df, speed = self._running(df)
        T_outdoor = df["T_outdoor"].to_numpy(dtype=float)
        T_supply = df["T_supply"].to_numpy(dtype=float)
        Q_th_kw = df["Q_th"].to_numpy(dtype=float) / 1000.0
        P_el_kw = Q_th_kw / df["COP_measured"].to_numpy(dtype=float)
        heat_w = HeatPumpCOPModel.heat_at_speed_w(
            speed_heat_w, speed.to_numpy(dtype=float), T_outdoor
        )

        def residuals(parameters: np.ndarray) -> np.ndarray:
            return (
                Q_th_kw
                / HeatPumpCOPModel(
                    eta_carnot=parameters[0],
                    delta_t_cond=self.FIXED_DELTA_T_COND,
                    delta_t_evap=delta_t_evap,
                    approach_heat_w=approach_heat_w,
                    approach_per_heat_k_per_w=parameters[1],
                ).cop(T_outdoor, T_supply, heat_w)
                - P_el_kw
            )

        most = (self.FIXED_DELTA_T_COND + delta_t_evap) / approach_heat_w
        result = least_squares(
            residuals,
            x0=np.array([self.INITIAL_ETA, 0.5 * most]),
            bounds=(np.array([self.MIN_ETA, 0.0]), np.array([self.MAX_ETA, most])),
        )
        std_error = float(self._parameter_std_errors(result)[1])
        per_heat = float(result.x[1])

        if result.active_mask[1] or not np.isfinite(std_error) or std_error > per_heat:
            logger.info(
                "Heat pump COP calibration (%s): no growth of the approaches "
                "with the heat identified (%.2f+/-%.2f K per kW)",
                self.mode,
                per_heat * 1000.0,
                std_error * 1000.0,
            )
            return None

        return float(result.x[0]), per_heat

    def _run_speed(self, df: pd.DataFrame) -> pd.Series | None:
        """The compressor speed (Hz) each reading's run rose to and held: the
        highest of the run, as a run rises to the speed the outdoor unit caps
        it at and only slows from there (see HeatPumpCOPModel.speed_hz). None
        without a compressor frequency."""

        frequency = pd.to_numeric(
            df.get("compressor_frequency", pd.Series(np.nan, index=df.index)),
            errors="coerce",
        )

        if frequency.notna().sum() < 2:
            return None

        run = (df["time"].diff() > self.RUN_GAP).cumsum()

        return frequency.groupby(run).transform("max")

    def _speed_steps(
        self, df: pd.DataFrame, speed: pd.Series
    ) -> tuple[tuple[float, ...], tuple[float, ...]]:
        """(outdoor temperatures degC, the speed runs hold at each Hz), see
        HeatPumpCOPModel.speed_hz: the steps that fit the runs' speeds best by
        least squares while never rising with the outdoor temperature - the
        unit allows more speed in colder air, never less. Each step's coldest
        and warmest run, so the speed is held across a step and interpolated
        between two.

        Against the forecast outdoor temperature the plan has, not the unit's
        own reading the cap follows: where the two disagree a run sits in the
        wrong step and the fit averages it with its neighbours - the speed to
        expect at that forecast."""

        run = (df["time"].diff() > self.RUN_GAP).cumsum()
        runs = (
            pd.DataFrame({"outdoor_c": df["T_outdoor"], "speed": speed})
            .groupby(run)
            .mean()
            .dropna()
            .sort_values("outdoor_c")
        )
        return self._falling_steps(runs["outdoor_c"], runs["speed"])

    @staticmethod
    def _falling_steps(
        outdoor_c: pd.Series, values: pd.Series, weights: pd.Series | None = None
    ) -> tuple[tuple[float, ...], tuple[float, ...]]:
        """(outdoor temperatures degC, values): the steps that fit the values,
        in rising outdoor temperature, best by (weighted) least squares while
        never rising with it - each step's coldest and warmest point, so a
        value is held across a step and interpolated between two."""

        held = isotonic_regression(
            values.to_numpy(dtype=float),
            weights=None if weights is None else weights.to_numpy(dtype=float),
            increasing=False,
        ).x
        ends = np.r_[True, np.diff(held) != 0.0]
        ends |= np.r_[ends[1:], True]

        return (
            tuple(outdoor_c.to_numpy(dtype=float)[ends].tolist()),
            tuple(held[ends].tolist()),
        )

    def _frosted(self, df: pd.DataFrame, frost_coil_c: float | None) -> np.ndarray:
        """Per reading, whether the coil read at or below frost_coil_c (see
        HeatPumpCOPModel.frost_coil_c): False without a reading or a
        threshold, and for cooling, where the coil is the condenser."""

        if self.cooling or frost_coil_c is None or "T_coil" not in df:
            return np.zeros(len(df), dtype=bool)

        coil_c = pd.to_numeric(df["T_coil"], errors="coerce").to_numpy(dtype=float)

        return coil_c <= frost_coil_c

    def _fit_q_th_line(
        self,
        df: pd.DataFrame,
        cop_model: HeatPumpCOPModel,
        speed: pd.Series | None = None,
    ) -> tuple[float, float, float]:
        """Q_th at POWER_FIT_T_LOW_C/HIGH_C and 0 degC outdoor, and its rise
        per K outdoor (see HeatPumpCOPModel.q_th_per_outdoor_w_per_k), from a
        plane Q_th = q_0 + q_slope * T_supply + q_outdoor * T_outdoor chosen so
        that Q_th / COP reproduces measured P_el as closely as possible -
        electrical power is what planning costs, so that is the error to
        minimize, not the Q_th error itself. Linear in its coefficients, so an
        ordinary least-squares solve. Uses only rows with the compressor at its
        usual speed (see USUAL_SPEED_ROBUST_STD): its run's own (speed, see
        _run_speed) where given, with the power read at the model's reference
        speed, to which it is proportional. A temperature that barely
        varies leaves its slope unidentifiable: the outdoor one is dropped
        first, then the supply one, down to a flat Q_th. All rows, with a
        warning, without a compressor frequency to tell them by.
        """

        frequency = pd.to_numeric(
            df.get("compressor_frequency", pd.Series(np.nan, index=df.index)),
            errors="coerce",
        )

        if frequency.notna().sum() >= 2:
            below = frequency if speed is None else frequency - speed
            median = below.median()
            spread = self.MAD_TO_STD * (below - median).abs().median()
            rows = df[below >= median - self.USUAL_SPEED_ROBUST_STD * spread]
        else:
            logger.warning(
                "Heat pump COP calibration (%s): no compressor frequency - "
                "fitting Q_th on all readings, the ramp and the modulating "
                "tail included.",
                self.mode,
            )
            rows = df

        T_supply = rows["T_supply"].to_numpy(dtype=float)
        P_el = rows["P_el"].to_numpy(dtype=float)

        if speed is not None:
            P_el = P_el * cop_model.reference_speed_hz / speed[rows.index].to_numpy()

        inverse_cop = 1.0 / cop_model.clamped_cop(
            rows["T_outdoor"].to_numpy(dtype=float), T_supply
        )

        design = np.column_stack(
            [
                inverse_cop,
                T_supply * inverse_cop,
                rows["T_outdoor"].to_numpy(dtype=float) * inverse_cop,
            ]
        )

        for terms in (3, 2, 1):
            coefficients, _, rank, _ = np.linalg.lstsq(
                design[:, :terms], P_el, rcond=None
            )
            if rank == terms:
                break

        q_0, q_slope, q_outdoor = np.r_[coefficients, np.zeros(3 - terms)]

        return (
            float(q_0 + q_slope * HeatPumpCOPModel.POWER_FIT_T_LOW_C),
            float(q_0 + q_slope * HeatPumpCOPModel.POWER_FIT_T_HIGH_C),
            float(q_outdoor),
        )

    def _start_up(
        self, df: pd.DataFrame
    ) -> tuple[float, tuple[float, float], float, float, float | None]:
        """(ramp s, start-up shortfall line (J at 0 degC outdoor, J per K),
        electrical power over the first planning step W, loop heat handed over
        J, share of the shortfall a defrost's restart repeats) of how runs in
        this mode begin, from the readings as loaded - minute
        readings, so a run starts within a minute of when it really did, and
        prepare() has not yet left the start-up out.

        Of the runs the compressor starts for: the ramp as the boiler reads it
        (see BoilerThermalIdentifier._identify_heat_input_ramp), from the
        calorimetric heat in the direction this mode moves it, and for DHW its
        shortfall as a line in the outdoor temperature; the power the
        median, over runs that lasted past their first step
        (MPCConfig.step_hours) without the booster, of their mean power over
        it. Of the heating runs hot water hands over: the median of the heat
        their first step brings beyond the second's median rate (see
        HeatPumpCOPModel.handover_heat_j). 0.0 for each without such runs."""

        df = self._minute_readings(df)
        running = (df["state"] == self.mode).to_numpy(dtype=bool)
        starts = running & ~np.r_[False, running[:-1]]
        run_id = np.cumsum(starts)
        cold = self._cold_starts(df)
        previous = np.r_[None, df["state"].to_numpy()[:-1]]
        handed_over = starts & (previous == self.states.dhw)
        in_mode = running.copy()
        running = running & np.isin(run_id, run_id[cold])
        booster = booster_active(df, self.mode).to_numpy(dtype=bool)
        heat_w = (
            (RHO_WATER_KG_PER_L / 60.0)
            * CP_WATER_J_PER_KG_K
            * df["flow_lpm"]
            * (
                (-1.0 if self.cooling else 1.0)
                * (
                    pd.to_numeric(df["T_supply"], errors="coerce")
                    - pd.to_numeric(df["T_return"], errors="coerce")
                )
            ).clip(lower=0.0)
        )
        boiler = BoilerThermalIdentifier()
        ramp_frame = pd.DataFrame(
            {
                "time": df["time"],
                "boiler_on": running,
                "booster_on": booster,
                "q_in_override_w": heat_w.where(running),
                "defrost": defrost_active(df),
            }
        )
        _, ramp_seconds = boiler._identify_heat_input_ramp(ramp_frame)

        # The tank's start-up shortfall per run against the outdoor
        # temperature it started at (see
        # HeatPumpCOPModel.start_shortfall_at_zero_outdoor_j). A run whose own
        # ramp lies outside (0, MAX_RAMP_SECONDS] is a tap draw or a
        # mis-detected start, as for the median.
        shortfall_line = (0.0, 0.0)
        restart_share = None

        if self.key == "dhw" and ramp_seconds and "temperature" in df:
            outdoor_c = pd.to_numeric(df["temperature"], errors="coerce").ffill()
            _, started, restarted = boiler._ramp_runs(ramp_frame)
            runs = [
                (outdoor_c.iloc[start], shortfall_j)
                for start, steady_w, shortfall_j in started
                if not np.isnan(outdoor_c.iloc[start])
                and 0.0 < 2.0 * shortfall_j / steady_w <= boiler.MAX_RAMP_SECONDS
            ]

            if len(runs) >= boiler.MIN_RAMP_RUNS:
                at_c, shortfall_j = np.array(runs).T
                shortfall_line = self._outdoor_line(at_c, shortfall_j)

            # After a defrost, the share of the start-up's shortfall at that
            # outdoor temperature (see HeatPumpCOPModel.defrost_restart_share).
            shares = [
                shortfall_j
                / (shortfall_line[0] + shortfall_line[1] * outdoor_c.iloc[start])
                for start, _, shortfall_j in restarted
                if not np.isnan(outdoor_c.iloc[start])
            ]

            if len(shares) >= boiler.MIN_RAMP_RUNS and shortfall_line[0]:
                restart_share = float(np.median(shares))

        power_w = df["P_el"].to_numpy(dtype=float)
        seconds = elapsed_seconds(df)
        step_s = MPCConfig().step_hours * 3600.0
        powers = []

        for start in np.flatnonzero(running & ~np.r_[False, running[:-1]]):
            end = start

            while end + 1 < len(df) and running[end + 1]:
                end += 1

            since = seconds[start : end + 1] - seconds[start]
            first = np.arange(start, end + 1)[since < step_s]

            if since[-1] < step_s or booster[start : end + 1].any():
                continue

            powers.append(float(power_w[first].mean()))

        # The loop's heat: what the first step brings beyond the rate the run
        # settles at in the second, at the same compressor speed (real data).
        heat = heat_w.to_numpy(dtype=float)
        excess_j = []

        for start in np.flatnonzero(handed_over) if self.key == "heating" else ():
            end = start

            while end + 1 < len(df) and in_mode[end + 1]:
                end += 1

            since = seconds[start : end + 1] - seconds[start]
            run_heat = heat[start : end + 1]
            first = since[:-1] < step_s
            second = (since >= step_s) & (since < 2.0 * step_s)

            if (
                since[-1] < 2.0 * step_s
                or np.isnan(run_heat[since < 2.0 * step_s]).any()
            ):
                continue

            interval_s = np.diff(since)[first]
            excess_j.append(
                float(
                    (run_heat[:-1][first] * interval_s).sum()
                    - np.median(run_heat[second]) * interval_s.sum()
                )
            )

        return (
            ramp_seconds or 0.0,
            shortfall_line,
            float(np.median(powers)) if powers else 0.0,
            float(np.median(excess_j))
            if len(excess_j) >= BoilerThermalIdentifier.MIN_RAMP_RUNS
            else 0.0,
            restart_share,
        )

    def _minute_readings(self, df: pd.DataFrame) -> pd.DataFrame:
        """The readings as loaded, in time order, one per time: the rates
        bridged over reporting gaps (see _bridge_reporting_gaps), the
        compressor's frequency held between its readings, 0 before the first
        and without any."""

        df = self._bridge_reporting_gaps(
            df.sort_values("time")
            .drop_duplicates(subset="time", keep="last")
            .reset_index(drop=True)
            .assign(
                P_el=lambda d: pd.to_numeric(d["P_el"], errors="coerce"),
                flow_lpm=lambda d: (
                    pd.to_numeric(d["flow_lpm"], errors="coerce") * self.flow_gain
                ),
            )
        )
        df["compressor_frequency"] = (
            pd.to_numeric(df["compressor_frequency"], errors="coerce")
            .ffill()
            .fillna(0.0)
            if "compressor_frequency" in df
            else 0.0
        )

        return df

    def _cold_starts(self, readings: pd.DataFrame) -> np.ndarray:
        """Where a run in this mode starts the compressor from off, in
        _minute_readings. A run handed over by another mode starts with the
        compressor at speed and the loop warm: eight heating runs handed over
        from hot water gave 5.0 kW in their first quarter, against 2.7-3.9 kW
        from cold, and counted as starts they read the heating ramp below
        zero (real data, Jul-Oct 2026). The state alone is not enough, as it
        can trail the compressor (25 Sep: 36 Hz while still off)."""

        running = (readings["state"] == self.mode).to_numpy(dtype=bool)
        off = (
            (readings["state"] == self.states.off)
            & (readings["compressor_frequency"] <= 0.0)
        ).to_numpy()

        return running & ~np.r_[False, running[:-1]] & np.r_[False, off[:-1]]

    def _defrost(self, df: pd.DataFrame) -> DefrostFit:
        """The defrosts read from every minute the compressor heats water, for
        the floor and the tank alike: frost forms on the outdoor coil whatever
        the water is for (see DefrostFit).

        With the coil's temperature: the coil frosts at or below the warmest
        it read the minute before any defrost (a defrosting coil reads warm),
        so no defrost comes from a clear one. The share this mode's running
        minutes past the start-up and outside the defrosts' spans frost,
        never rising as the forecast outdoor temperature warms - the time the
        frost approach holds, a defrost's own span taking its heat. And one
        rate for both modes by maximum likelihood of a Poisson count at each
        mode's own share over its running minutes past the start-up: the
        defrosts it gives there are the defrosts counted (real data, Aug-Nov
        2026: none in 52 such hours of hot water, 2 below 4 degC). Without it,
        the line's three likewise.

        The heat the median of what each defrost leaves short of the steady
        heat in the step before it, until the heat is back; and each defrost's
        span from its start until then, a start-up's too. None of it without
        enough defrosts, and for cooling."""

        none = DefrostFit()

        if self.cooling or "defrost" not in df or "temperature" not in df:
            return none

        df = self._minute_readings(df)
        defrost = defrost_active(df).to_numpy()
        heating = df["state"].isin((self.states.heating, self.states.dhw)).to_numpy()
        running = heating & ((df["compressor_frequency"].to_numpy() > 0.0) | defrost)
        outdoor_c = pd.to_numeric(df["temperature"], errors="coerce").ffill().to_numpy()
        seconds = elapsed_seconds(df)
        began = running & ~np.r_[False, running[:-1]]
        started_s = np.maximum.accumulate(np.where(began, seconds, -np.inf))
        counted = (
            running
            & (seconds - started_s >= self.STARTUP.total_seconds())
            & ~np.isnan(outdoor_c)
        )
        thawing = defrost & ~np.r_[False, defrost[:-1]] & running
        events = np.flatnonzero(thawing & counted)

        if len(events) < BoilerThermalIdentifier.MIN_RAMP_RUNS:
            return none

        heat_w = (
            (RHO_WATER_KG_PER_L / 60.0)
            * CP_WATER_J_PER_KG_K
            * df["flow_lpm"].to_numpy(dtype=float)
            * (
                pd.to_numeric(df["T_supply"], errors="coerce")
                - pd.to_numeric(df["T_return"], errors="coerce")
            ).to_numpy()
        )
        step_s = MPCConfig().step_hours * 3600.0
        lost_j = []
        spans = []
        in_span = np.zeros(len(df), dtype=bool)
        times = df["time"].to_numpy()

        for event in np.flatnonzero(thawing):
            before = np.flatnonzero(
                running[:event]
                & ~defrost[:event]
                & (seconds[:event] >= seconds[event] - step_s)
            )
            steady_w = np.nanmedian(heat_w[before]) if len(before) else np.nan
            end = event

            while (
                end + 1 < len(df)
                and running[end + 1]
                and (defrost[end] or heat_w[end] < steady_w)
            ):
                end += 1

            spans.append((pd.Timestamp(times[event]), pd.Timestamp(times[end])))
            in_span[event : end + 1] = True

            if (
                not counted[event]
                or not steady_w > 0.0
                or np.isnan(heat_w[event : end + 1]).any()
            ):
                continue

            lost_j.append(float(np.sum(steady_w - heat_w[event : end + 1]) * 60.0))

        if len(lost_j) < BoilerThermalIdentifier.MIN_RAMP_RUNS:
            return none

        heat_j = float(np.median(lost_j))
        coil_c = (
            pd.to_numeric(df["T_coil"], errors="coerce").to_numpy(dtype=float)
            if "T_coil" in df
            else np.full(len(df), np.nan)
        )
        read = counted & ~np.isnan(coil_c)
        before_c = np.r_[np.nan, coil_c[:-1]][thawing & counted]
        state = df["state"].to_numpy()

        if np.any(read & ~in_span & (state == self.mode)) and not np.all(
            np.isnan(before_c)
        ):
            frost_coil_c = float(np.nanmax(before_c))
            shares_by_mode = {}

            # Each mode's own share - the tank's runs lift the coil colder -
            # and one rate over both: the controller's interval.
            for mode in (self.states.heating, self.states.dhw):
                clear = read & ~in_span & (state == mode)

                if not clear.any():
                    continue

                by_outdoor = (
                    pd.DataFrame(
                        {
                            "outdoor_c": outdoor_c[clear],
                            "frosted": coil_c[clear] <= frost_coil_c,
                        }
                    )
                    .groupby("outdoor_c")["frosted"]
                    .agg(["mean", "size"])
                )
                shares_by_mode[mode] = self._falling_steps(
                    by_outdoor.index.to_series(),
                    by_outdoor["mean"],
                    by_outdoor["size"],
                )

            frosted_hours = 0.0
            defrosts = 0

            for mode, (share_c, shares) in shares_by_mode.items():
                minutes = read & (state == mode)
                frosted_hours += (
                    np.interp(outdoor_c[minutes], share_c, shares).sum() / 60.0
                )
                defrosts += int((thawing & minutes).sum())

            share_c, shares = shares_by_mode[self.mode]

            return DefrostFit(
                max_rate_per_h=defrosts / frosted_hours if frosted_hours else 0.0,
                frost_coil_c=frost_coil_c,
                share_outdoor_c=share_c,
                shares=shares,
                heat_j=heat_j,
                thaws=tuple(spans),
            )

        # rate = max / (1 + exp((T - half) / width)), its Poisson likelihood
        # maximised over (log max, half, log width). An exponential in T, as
        # before, ran on into the frost (2.8 per hour at -3 degC against 1.4
        # measured) and fell short at 0-3 degC (0.5-0.8 against 1.0-1.7).
        t = outdoor_c[counted]
        y = np.isin(np.flatnonzero(counted), events).astype(float)
        hours = 1.0 / 60.0

        def negative_log_likelihood(parameters: np.ndarray) -> float:
            log_max, half_c, log_width = parameters
            log_rate = log_max - np.logaddexp(0.0, (t - half_c) / np.exp(log_width))

            return float(np.sum(hours * np.exp(log_rate) - y * log_rate))

        result = minimize(
            negative_log_likelihood,
            x0=np.array([math.log(1.0), float(np.median(t[y > 0])), 0.0]),
            method="Nelder-Mead",
            options={"xatol": 1e-6, "fatol": 1e-9, "maxiter": 4000},
        )
        log_max, half_c, log_width = result.x

        return DefrostFit(
            max_rate_per_h=math.exp(log_max),
            half_outdoor_c=float(half_c),
            width_k=math.exp(log_width),
            heat_j=heat_j,
            thaws=tuple(spans),
        )

    def _fit_frost_approach(
        self,
        df: pd.DataFrame,
        model: HeatPumpCOPModel,
        thaws: tuple[tuple[pd.Timestamp, pd.Timestamp], ...],
        frosted: np.ndarray,
    ) -> float:
        """How much wider the outdoor coil's approach runs where it frosts all
        the time it runs (K, see HeatPumpCOPModel.frost_approach_k), the
        model's other parameters held: least squares on the COP of the
        readings outside each defrost and its recovery (thaws, see _defrost),
        whose heat the defrost's own takes. Where the coil's temperature tells
        (frosted, per reading, see _frosted), on the frosted readings alone,
        whose coil frosts throughout; else on all, at the frost share the
        model gives. At the heat the speed gives where the model has it, as
        the part-load fit is. 0.0 without a defrost fit, and for cooling."""

        if self.cooling or not model.defrost_max_rate_per_h:
            return 0.0

        times = pd.to_datetime(df["time"])
        clear = np.ones(len(df), dtype=bool)

        for start, end in thaws:
            clear &= ~((times >= start) & (times <= end)).to_numpy()

        if frosted.any():
            clear &= frosted
            model = dataclasses.replace(
                model, frost_share_outdoor_c=(0.0,), frost_shares=(1.0,)
            )

        df = df[clear]

        if df.empty:
            return 0.0

        heat_w = None

        if model.speed_heat_w:
            df, speed = self._running(df)
            heat_w = model.speed_heat_w_at(
                speed.to_numpy(dtype=float), df["T_outdoor"].to_numpy(dtype=float)
            )

        T_outdoor = df["T_outdoor"].to_numpy(dtype=float)
        T_supply = df["T_supply"].to_numpy(dtype=float)
        COP_measured = df["COP_measured"].to_numpy(dtype=float)

        def squares(frost_k: float) -> float:
            model.frost_approach_k = frost_k
            residual = model.cop(T_outdoor, T_supply, heat_w) - COP_measured

            return float(np.dot(residual, residual))

        result = minimize_scalar(
            squares, bounds=(0.0, self.MAX_DELTA_T_EVAP), method="bounded"
        )
        model.frost_approach_k = 0.0

        return float(result.x)

    def _power_ramp(self, df: pd.DataFrame) -> tuple[float, float | None]:
        """(s the electrical power of a run the compressor starts for takes
        to rise linearly to its power line, s into that rise a run resumes it
        after a defrost - None without such restarts) by least squares over
        the minutes of the first two planning steps, see HeatPumpCOPModel.
        start_power_ramp_seconds. The power line of each: its power once the
        compressor's speed has reached its highest, a straight line in time
        as the tank warms, carried back to where it starts. 0.0 and None
        without enough of either."""

        if "compressor_frequency" not in df:
            return 0.0, None

        df = self._minute_readings(df)
        frequency = df["compressor_frequency"].to_numpy()
        power_w = df["P_el"].to_numpy(dtype=float)
        running = (df["state"] == self.mode).to_numpy(dtype=bool)
        defrost = defrost_active(df).to_numpy()
        # Where the compressor runs on: no defrost, no booster.
        steady = ~booster_active(df, self.mode).to_numpy(dtype=bool) & ~defrost

        seconds = elapsed_seconds(df)
        step_s = MPCConfig().step_hours * 3600.0
        # Each stretch's (seconds since it began at the middle of each minute,
        # power W, power line W) over its first two steps; from a start, and
        # from where a defrost ended in a run.
        starts, restarts = [], []
        began = self._cold_starts(df)
        resumed = running & steady & np.r_[False, running[:-1] & defrost[:-1]]

        for first in np.flatnonzero(began | resumed):
            end = first

            while end + 1 < len(df) and running[end + 1] and steady[end + 1]:
                end += 1

            rows = np.arange(first, end + 1)
            since = seconds[rows] - seconds[first] + 30.0
            at_speed = rows >= rows[np.argmax(frequency[rows] >= frequency[rows].max())]

            # Half a step of the line at least, to carry back.
            if since[at_speed][-1] - since[at_speed][0] < step_s / 2.0:
                continue

            line = np.polyfit(since[at_speed], power_w[rows][at_speed], 1)
            early = since < 2.0 * step_s
            stretch = (
                since[early],
                power_w[rows][early],
                np.polyval(line, since[early]),
            )
            (starts if began[first] else restarts).append(stretch)

        def squared_w2(ramp_s: float, offset_s: float, stretches) -> float:
            return sum(
                float(
                    np.sum((p - line * np.clip((t + offset_s) / ramp_s, 0.0, 1.0)) ** 2)
                )
                for t, p, line in stretches
            )

        if len(starts) < BoilerThermalIdentifier.MIN_RAMP_RUNS:
            return 0.0, None

        max_s = BoilerThermalIdentifier.MAX_RAMP_SECONDS
        ramp_s = float(
            minimize_scalar(
                lambda r: squared_w2(r, 0.0, starts),
                bounds=(60.0, max_s),
                method="bounded",
            ).x
        )
        offsets = [
            minimize_scalar(
                lambda o, stretch=stretch: squared_w2(ramp_s, o, [stretch]),
                bounds=(0.0, ramp_s),
                method="bounded",
            ).x
            for stretch in restarts
        ]

        if len(offsets) < BoilerThermalIdentifier.MIN_RAMP_RUNS:
            return ramp_s, None

        return ramp_s, float(np.median(offsets))

    # The longest a start's excess speed may take to fall away: past any seen
    # (9 cold starts, Oct-Nov 2026: 68 minutes fitted).
    MAX_START_EXCESS_SECONDS = 3 * 3600.0

    def _start_excess(self, df: pd.DataFrame) -> tuple[float, float]:
        """(Hz, s) of HeatPumpCOPModel.start_excess_hz/_seconds: by least
        squares over the minutes after the first planning step of each run
        the compressor starts from off, of its speed above the lowest it
        holds from HELD_SPEED_SETTLE on (see _held_speed_line), against
        a line falling from its value as that step ends to none. Out of a
        defrost the compressor runs its own restart. (0.0, 0.0) without
        enough such runs, or none faster."""

        df = self._minute_readings(df)
        frequency = df["compressor_frequency"].to_numpy()
        running = (df["state"] == self.mode).to_numpy(dtype=bool)
        steady = ~defrost_active(df).to_numpy() & (frequency > 0.0)
        seconds = elapsed_seconds(df)
        step_s = MPCConfig().step_hours * 3600.0
        settle_s = self.HELD_SPEED_SETTLE.total_seconds()
        stretches = []

        for first in np.flatnonzero(self._cold_starts(df)):
            end = first

            while end + 1 < len(df) and running[end + 1]:
                end += 1

            rows = np.arange(first, end + 1)
            rows = rows[steady[rows]]
            # From the middle of each minute.
            since = seconds[rows] - seconds[first] + 30.0
            held = since >= settle_s

            if not held.any():
                continue

            held_hz = self._lowest_held_hz(
                pd.Series(
                    frequency[rows][held], index=df["time"].to_numpy()[rows][held]
                )
            )

            if np.isnan(held_hz):
                continue

            after = since >= step_s
            stretches.append((since[after] - step_s, frequency[rows][after] - held_hz))

        if len(stretches) < BoilerThermalIdentifier.MIN_RAMP_RUNS:
            return 0.0, 0.0

        def fit(duration_s: float) -> tuple[float, float]:
            # (squared Hz^2, Hz): the excess at the step's end is linear.
            shares = [np.clip(1.0 - t / duration_s, 0.0, None) for t, _ in stretches]
            excess_hz = sum(
                float(g @ x) for g, (_, x) in zip(shares, stretches, strict=True)
            ) / max(sum(float(g @ g) for g in shares), 1e-9)
            squared = sum(
                float(np.sum((x - excess_hz * g) ** 2))
                for g, (_, x) in zip(shares, stretches, strict=True)
            )

            return squared, excess_hz

        duration_s = float(
            minimize_scalar(
                lambda d: fit(d)[0],
                bounds=(60.0, self.MAX_START_EXCESS_SECONDS),
                method="bounded",
            ).x
        )
        excess_hz = fit(duration_s)[1]

        if excess_hz <= 0.0:
            return 0.0, 0.0

        return excess_hz, duration_s

    @staticmethod
    def _fit_heat_input(df: pd.DataFrame, speed_ratio=1.0) -> tuple[float, float]:
        """(heat at 0 degC outdoor W, its rise per K outdoor) from a line fitted
        by least squares to the calorimetric heat of every reading after the
        start-up (see STARTUP), so a run's full steps as the plan meets them,
        modulation included - read at the reference speed, each reading's heat
        over speed_ratio, the speed its run held over that one (see
        HeatPumpCOPModel.speed_hz). Flat, at the mean, where the outdoor
        temperature barely varies: the slope is then not identifiable."""

        return HeatPumpCOPIdentifier._outdoor_line(
            df["T_outdoor"].to_numpy(dtype=float),
            (df["Q_th"] / speed_ratio).to_numpy(dtype=float),
        )

    @staticmethod
    def _outdoor_line(outdoor_c: np.ndarray, values: np.ndarray) -> tuple[float, float]:
        """(value at 0 degC outdoor, its rise per K) by least squares; flat, at
        the mean, where the outdoor temperature barely varies."""

        design = np.column_stack([np.ones_like(outdoor_c), outdoor_c])
        (at_zero, per_k), _, rank, _ = np.linalg.lstsq(design, values, rcond=None)

        if rank < 2:
            return float(np.mean(values)), 0.0

        return float(at_zero), float(per_k)

    @staticmethod
    def _planned_power_w(model: HeatPumpCOPModel, df: pd.DataFrame) -> np.ndarray:
        """The electrical power MPCOptimizer plans with at each row's real
        supply and outdoor temperature. Its line is expressed in tank
        temperature there, but shifting by the constant reference margin
        leaves it this same straight line in supply-temperature terms."""

        power_low, power_high = model.planned_power_at_reference_points(
            df["T_outdoor"].to_numpy(dtype=float)
        )
        fraction = (
            df["T_supply"].to_numpy(dtype=float) - HeatPumpCOPModel.POWER_FIT_T_LOW_C
        ) / (HeatPumpCOPModel.POWER_FIT_T_HIGH_C - HeatPumpCOPModel.POWER_FIT_T_LOW_C)

        return power_low + (power_high - power_low) * fraction

    def validate(self, df: pd.DataFrame) -> dict[str, float]:
        raw = df
        df = self.prepare(raw)

        if self.model is None:
            raise RuntimeError("Model must be calibrated before validation.")

        if len(df) < 2:
            raise ValueError("Not enough data points for validation.")

        split_index = int(len(df) * self.TRAIN_RATIO)

        test_df = df.iloc[split_index:].copy()

        if test_df.empty:
            raise ValueError("No validation data available.")

        # Scored on the newest share by the model calibrated on what came
        # before it, as one calibrated then would have been: calibrate() fits
        # on all of the data, so the model itself has seen that share. The
        # scores (r2, mae, rmse, power) are that model's; the parameter checks
        # below (delta_t_evap at its bound, std errors) are the saved model's,
        # the one planning uses.
        held_out = HeatPumpCOPIdentifier(key=self.key, models_path=self.models_path)
        held_out.states = self.states
        held_out.flow_gain = self.flow_gain
        model = held_out.calibrate(raw[raw["time"] < test_df["time"].iloc[0]])

        T_outdoor = test_df["T_outdoor"].to_numpy(dtype=float)

        T_supply = test_df["T_supply"].to_numpy(dtype=float)

        COP_measured = test_df["COP_measured"].to_numpy(dtype=float)

        # At the heat each reading moved (see approach_per_heat_k_per_w).
        COP_predicted = model.cop(
            T_outdoor, T_supply, test_df["Q_th"].to_numpy(dtype=float)
        )

        r2 = r2_score(COP_measured, COP_predicted)
        mae = mean_absolute_error(COP_measured, COP_predicted)
        rmse = root_mean_squared_error(COP_measured, COP_predicted)

        logger.info(
            "Heat pump COP validation (%s): R2=%.4f, MAE=%.4f, RMSE=%.4f",
            self.mode,
            r2,
            mae,
            rmse,
        )

        logger.info(
            "Heat pump COP validation (%s): measured mean=%.3f, predicted mean=%.3f",
            self.mode,
            float(np.mean(COP_measured)),
            float(np.mean(COP_predicted)),
        )

        # delta_t_evap is only ever loosely sanity-bounded (see its class
        # docstring), not asserted as the true approach temperature - landing
        # at or near either bound means the fit wanted to go further, a sign
        # it is not reliably separable from eta_carnot on this data, not a
        # confirmed physical finding. delta_t_cond is fixed, not fitted, so
        # it can no longer be "pinned" - only delta_t_evap is checked here.
        # Same style as BoilerThermalIdentifier.validate()'s UA_mix ceiling
        # check.
        near_bound_fraction = 0.1

        def near_bound(value: float, lower: float, upper: float) -> bool:
            return value >= upper - near_bound_fraction * (
                upper - lower
            ) or value <= lower + near_bound_fraction * (upper - lower)

        implausible_delta_t = near_bound(
            self.model.delta_t_evap, self.MIN_DELTA_T_EVAP, self.MAX_DELTA_T_EVAP
        )

        if implausible_delta_t:
            logger.warning(
                "Heat pump COP validation (%s): delta_t_evap=%.2f K is "
                "pinned at or near its sanity bound ([%.1f, %.1f] K) - this "
                "approach temperature is not reliably separable from "
                "eta_carnot on this data, not a confirmed physical finding.",
                self.mode,
                self.model.delta_t_evap,
                self.MIN_DELTA_T_EVAP,
                self.MAX_DELTA_T_EVAP,
            )

        # A parameter whose standard error exceeds its own point estimate is
        # not meaningfully pinned down by the data - same convention as
        # BoilerThermalIdentifier.validate().
        weakly_identified = 0

        if self.parameter_std_errors is not None:
            parameter_values = {
                "eta_carnot": self.model.eta_carnot,
                "delta_t_evap": self.model.delta_t_evap,
            }

            for name, std_error in self.parameter_std_errors.items():
                if not np.isfinite(std_error) or std_error > abs(
                    parameter_values[name]
                ):
                    weakly_identified += 1
                    logger.warning(
                        "Heat pump COP validation (%s): %s is weakly "
                        "identified (std error %.4g vs. estimate %.4g) - "
                        "treat as order of magnitude, not a precise value.",
                        self.mode,
                        name,
                        std_error,
                        parameter_values[name],
                    )

        # An accurate COP fit does not guarantee accurate planning: the
        # optimizer costs with a straight power line through two Q_th
        # reference values (see _fit_q_th_line()), so that line is scored here
        # against measured power over whole runs (less their start-up, see
        # STARTUP), as planning evaluates it. Only DHW planning has such a line
        # (see calibrate()).
        if self.key == "dhw":
            planned_power_w = self._planned_power_w(model, test_df)
            measured_power_w = test_df["P_el"].to_numpy(dtype=float)
            error_w = planned_power_w - measured_power_w
            power_bias_w = float(np.mean(error_w))
            power_mae_w = float(np.mean(np.abs(error_w)))

            runs = (test_df["time"].diff() > self.RUN_GAP).cumsum().to_numpy()
            power = pd.DataFrame(
                {
                    "run": runs,
                    "T_supply": T_supply,
                    "planned": planned_power_w,
                    "measured": measured_power_w,
                }
            )
            peaks = power.groupby("run")[["planned", "measured"]].max()
            run_peak_ratio = float((peaks["planned"] / peaks["measured"]).median())

            supply_bins = np.arange(
                HeatPumpCOPModel.POWER_FIT_T_LOW_C,
                HeatPumpCOPModel.POWER_FIT_T_HIGH_C + 5.0,
                5.0,
            )
            by_supply = power.groupby(
                pd.cut(power["T_supply"], bins=supply_bins, right=False),
                observed=True,
            )[["planned", "measured"]].median()

            logger.info(
                "Heat pump COP validation (%s): planned vs measured power: "
                "bias=%+.0f W, MAE=%.0f W, median run peak planned/measured="
                "%.3f (%d runs); median per supply bin:\n%s",
                self.mode,
                power_bias_w,
                power_mae_w,
                run_peak_ratio,
                len(peaks),
                by_supply.round(0).to_string(),
            )
        else:
            power_bias_w = power_mae_w = run_peak_ratio = float("nan")

        result = {
            "r2": r2,
            "mae": mae,
            "rmse": rmse,
            "power_bias_w": power_bias_w,
            "power_mae_w": power_mae_w,
            "run_peak_ratio": run_peak_ratio,
            "implausible_delta_t": float(implausible_delta_t),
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

    def dataset(
        self,
        config: Config,
    ) -> DatasetDefinition:
        self.states = config.heat_pump.states

        # Outdoor air temperature, not the boiler's own room-ambient sensor
        # (features/boiler.py's T_ambient, a different physical quantity): for
        # an air-water heat pump, the evaporator draws heat from outdoor air.
        # attribute_series() (a single latest-snapshot lookup, ignores the
        # requested time range) cannot supply this historically -
        # attribute_timeseries() fetches the full history of forecast
        # snapshots instead (same mechanism SolarBiasIdentifier already relies on
        # for this exact sensor).
        #
        # Anchored on T_supply (a water temperature sensor - see below for why
        # that specific one, not P_el/flow_lpm), not on the outdoor-temperature
        # attribute - a real bug found on real data: anchoring on the
        # attribute's own hourly target times keeps only 1 in 12 of the
        # 5-minute readings (whichever happens to fall exactly on the hour),
        # and a real DHW cycle rarely lines up with the hour mark, so real DHW
        # rows were silently discarded. Unlike SolarBiasIdentifier (which
        # genuinely needs the full forecast-snapshot history to learn how
        # forecasts evolve with lead time), COP only needs the best-known
        # outdoor temperature at each reading - see prepare(), which
        # forward-fills between the hourly updates this join leaves mostly
        # unmatched.
        builder = (
            DatasetBuilder()
            # Water temperature sensors keep reporting regardless of
            # compressor state (they measure real, slowly-changing pipe
            # temperature, not a rate that vanishes at zero flow) - anchors
            # the join below.
            .timeseries(
                "T_supply",
                config.heat_pump.supply_temperature,
                interval="1m",
                aggregation="mean",
                fill="previous",
            )
            .timeseries(
                "T_return",
                config.heat_pump.return_temperature,
                interval="1m",
                aggregation="mean",
                fill="previous",
            )
            # P_el physically drops to ~0 the moment the compressor stops, and
            # (confirmed on real data: a frozen, bit-identical reading
            # persisting for 20+ minutes into an idle "Uit" period) this
            # installation's electrical-power sensor stops actively reporting
            # while idle - the same fill="previous"-on-a-rate-sensor bug
            # already found and fixed for flow_lpm in boiler.py. fill="none"
            # (no InfluxDB fill at all) leaves a genuine reporting gap as a
            # real gap instead of guessing at either extreme here - prepare()
            # resolves it using the compressor's own separately-reported
            # state: bridge a brief gap while state confirms it is still
            # running (also observed on real data: T_supply/T_return kept
            # rising smoothly through a 15-minute flow_lpm gap during a DHW
            # ramp-up - a real reporting hiccup, not zero flow), but trust 0
            # the moment state reports idle, regardless of how long ago the
            # last reading was.
            .timeseries(
                "P_el",
                config.heat_pump.power,
                interval="1m",
                aggregation="mean",
                fill="none",
            )
            # Same reporting-stops-when-idle behavior as P_el, resolved the
            # same way in prepare() - see the P_el comment above. boiler.py's
            # own dataset() hits the identical bug for this exact sensor
            # (~14 L/min still showing minutes after a real shutoff).
            .timeseries(
                "flow_lpm",
                config.heat_pump.flow,
                interval="1m",
                aggregation="mean",
                fill="none",
            )
            # An event-driven state string only changes on a real transition -
            # carrying the last known state forward through a reporting gap is
            # the physically correct assumption, same as boiler.py's own
            # state fetch.
            .timeseries(
                "state",
                config.heat_pump.state,
                interval="1m",
                aggregation="last",
                fill="previous",
            )
            .attribute_timeseries(
                "open_meteo",
                config.forecast.open_meteo,
                attributes=["temperature"],
                interval="30m",
                aggregation="last",
            )
            .join(
                left="T_supply",
                right="T_return",
                on=("time",),
                how="left",
            )
            .join(
                left="T_supply",
                right="P_el",
                on=("time",),
                how="left",
            )
            .join(
                left="T_supply",
                right="flow_lpm",
                on=("time",),
                how="left",
            )
            .join(
                left="T_supply",
                right="state",
                on=("time",),
                how="left",
            )
            .join(
                left="T_supply",
                right="open_meteo",
                left_on=("time",),
                right_on=("target_time",),
                how="left",
            )
        )

        # Recognises the booster heater without its own sensor (see
        # booster_active). Only reported on change - also the change to 0 Hz
        # when the compressor stops - so the previous reading is the current
        # one: fill="none" hid booster rows sitting at a constant 0 Hz, and
        # fill=0 turned a compressor running at a constant frequency into false
        # booster rows (both confirmed on real data).
        builder = builder.timeseries(
            "compressor_frequency",
            config.heat_pump.compressor_frequency,
            interval="1m",
            aggregation="mean",
            fill="previous",
        ).join(
            left="T_supply",
            right="compressor_frequency",
            on=("time",),
            how="left",
        )

        # Optional: a defrost stops the compressor and takes heat from the
        # water, so a start-up with one in it is no start-up (see
        # BoilerThermalIdentifier._ramp_runs). Any defrost in the minute (see
        # BoilerThermalIdentifier.dataset).
        if config.heat_pump.defrost is not None:
            builder = builder.timeseries(
                "defrost",
                config.heat_pump.defrost,
                interval="1m",
                aggregation="time_mean",
                fill="previous",
            ).join(
                left="T_supply",
                right="defrost",
                on=("time",),
                how="left",
            )

        # Optional: the supply's overshoot over it (see _supply_overshoot).
        # A setpoint, reported on change, so the previous reading is the
        # current one.
        if config.heat_pump.flow_setpoint is not None:
            builder = builder.timeseries(
                "flow_setpoint",
                config.heat_pump.flow_setpoint,
                interval="1m",
                aggregation="last",
                fill="previous",
            ).join(
                left="T_supply",
                right="flow_setpoint",
                on=("time",),
                how="left",
            )

        # Optional: when the coil frosts (see _frosted). Reported on change in
        # whole degrees, so the previous reading is the current one.
        if config.heat_pump.coil_temperature is not None:
            builder = builder.timeseries(
                "T_coil",
                config.heat_pump.coil_temperature,
                interval="1m",
                aggregation="mean",
                fill="previous",
            ).join(
                left="T_supply",
                right="T_coil",
                on=("time",),
                how="left",
            )

        # Optional: only some installations report this separately (see
        # HeatPumpConfig.booster). An event-driven on/off state, same
        # fill="previous" reasoning as "state" above.
        if config.heat_pump.booster is not None:
            builder = builder.timeseries(
                "booster",
                config.heat_pump.booster,
                interval="1m",
                aggregation="last",
                fill="previous",
            ).join(
                left="T_supply",
                right="booster",
                on=("time",),
                how="left",
            )

        return builder.build()
