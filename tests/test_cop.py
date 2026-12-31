import dataclasses
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from domain import ecodan
from domain.config import HeatPumpStates
from domain.models import HeatPumpCOPModel
from domain.physics import CP_WATER_J_PER_KG_K, RHO_WATER_KG_PER_L
from features.cop import DefrostFit, HeatPumpCOPIdentifier

TRUE_ETA_CARNOT = 0.45
TRUE_DELTA_T_COND = 5.0
TRUE_DELTA_T_EVAP = 4.0

SWW_STATE = "SWW"
HEATING_STATE = "Verwarmen"

N = 400
FLOW_LPM = 12.0


def _simulate(rng: np.random.Generator, state: str, t_supply: float) -> pd.DataFrame:
    """Synthetic data generated from the exact COP formula being fit, with a
    realistic outdoor-temperature range and a small amount of measurement
    noise on the electrical power (the only noisy input - flow/temperatures
    are treated as exact for this test).
    """

    T_outdoor = rng.uniform(-5.0, 15.0, size=N)
    T_return = t_supply - rng.uniform(3.0, 8.0, size=N)

    parameters = np.array([TRUE_ETA_CARNOT, TRUE_DELTA_T_EVAP])
    T_supply = np.full(N, t_supply)
    cop = HeatPumpCOPIdentifier._predict_cop(
        parameters, T_outdoor, T_supply, TRUE_DELTA_T_COND
    )

    delta_t_water = T_supply - T_return
    q_th_w = (1.0 / 60.0) * 4186.0 * FLOW_LPM * delta_t_water
    p_el = q_th_w / cop

    noise = rng.normal(0.0, 10.0, size=N)
    p_el_measured = p_el + noise

    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    time = pd.to_datetime(
        [start + timedelta(minutes=5 * i) for i in range(N)], utc=True
    )

    return pd.DataFrame(
        {
            "time": time,
            "T_outdoor": T_outdoor,
            "T_supply": T_supply,
            "T_return": T_return,
            "flow_lpm": FLOW_LPM,
            "P_el": p_el_measured,
            "state": state,
        }
    )


def test_calibrate_recovers_known_parameters_and_ignores_other_modes():
    rng = np.random.default_rng(3)

    sww_df = _simulate(rng, SWW_STATE, t_supply=50.0)

    # Heating operates at a much lower supply temperature and, deliberately,
    # a different (wrong-for-SWW) COP relationship - if mode filtering were
    # broken, mixing this in would bias the fit.
    heating_df = _simulate(rng, HEATING_STATE, t_supply=35.0)
    heating_df["P_el"] = heating_df["P_el"] * 3.0  # obviously inconsistent

    df = pd.concat([sww_df, heating_df], ignore_index=True)

    identifier = HeatPumpCOPIdentifier(key="dhw")
    model = identifier.calibrate(df)

    assert model.eta_carnot == pytest.approx(TRUE_ETA_CARNOT, rel=0.1)
    assert model.delta_t_cond == identifier.FIXED_DELTA_T_COND
    assert model.delta_t_evap == pytest.approx(TRUE_DELTA_T_EVAP, rel=0.3)
    # Constant T_supply=50.0 leaves the Q_th slope unidentifiable - both
    # reference values must fall back to one flat, positive Q_th, not the
    # (broken, always-0.0) default.
    assert model.q_th_at_power_fit_low_w == pytest.approx(
        model.q_th_at_power_fit_high_w
    )
    assert model.q_th_at_power_fit_low_w > 0.0


TRUE_COP_MODEL = HeatPumpCOPModel(
    eta_carnot=TRUE_ETA_CARNOT,
    delta_t_cond=TRUE_DELTA_T_COND,
    delta_t_evap=TRUE_DELTA_T_EVAP,
)


def _power_rows(
    T_supply, q_th_w, T_outdoor: float = 10.0, frequency_hz: float = 58.0
) -> pd.DataFrame:
    """Readings whose electrical power is exactly q_th_w / COP at each supply
    temperature - the relationship _fit_q_th_line() inverts - with the
    compressor at frequency_hz."""

    T_supply = np.asarray(T_supply, dtype=float)
    q_th_w = np.broadcast_to(np.asarray(q_th_w, dtype=float), T_supply.shape)
    cop = TRUE_COP_MODEL.clamped_cop(T_outdoor, T_supply)

    return pd.DataFrame(
        {
            "T_supply": T_supply,
            "T_outdoor": T_outdoor,
            "P_el": q_th_w / cop,
            # A running compressor's own spread around its usual speed.
            "compressor_frequency": frequency_hz
            + np.resize([-1.0, 0.0, 1.0], len(T_supply)),
        }
    )


def test_clamped_cop_takes_a_lift_at_or_below_zero_as_the_most_efficient():
    """Cooling into air colder than the water less the approaches moves heat
    downhill: no work, MAX_COP - not the negative Carnot ratio clipped to
    MIN_COP."""

    cooling = dataclasses.replace(TRUE_COP_MODEL, cooling=True)
    lift_k = TRUE_DELTA_T_COND + TRUE_DELTA_T_EVAP
    supply_c = 18.0

    for outdoor_c in (supply_c - lift_k - 5.0, supply_c - lift_k):
        assert cooling.clamped_cop(outdoor_c, supply_c) == HeatPumpCOPModel.MAX_COP


def test_q_th_line_fit_recovers_a_known_linear_thermal_output():
    T_supply = np.linspace(35.0, 60.0, 50)
    df = _power_rows(T_supply, 7000.0 - 20.0 * (T_supply - 35.0))

    identifier = HeatPumpCOPIdentifier(key="dhw")
    low, high, per_outdoor = identifier._fit_q_th_line(df, TRUE_COP_MODEL)

    assert low == pytest.approx(7100.0)
    assert high == pytest.approx(6500.0)


def test_q_th_fit_recovers_the_rise_with_outdoor_temperature():
    """At a fixed speed a compressor gives more heat the warmer the outdoor
    air it evaporates from: 140 W per K here, on top of the supply line."""

    T_supply = np.linspace(35.0, 60.0, 20)
    df = pd.concat(
        [
            _power_rows(
                T_supply,
                5000.0 - 20.0 * (T_supply - 35.0) + 140.0 * outdoor,
                T_outdoor=outdoor,
            )
            for outdoor in (10.0, 16.0, 22.0)
        ],
        ignore_index=True,
    )

    low, high, per_outdoor = HeatPumpCOPIdentifier(key="dhw")._fit_q_th_line(
        df, TRUE_COP_MODEL
    )

    assert low == pytest.approx(5100.0)
    assert high == pytest.approx(4500.0)
    assert per_outdoor == pytest.approx(140.0)


def _held_speed_fit(df: pd.DataFrame) -> tuple[float, float, float]:
    """_fit_q_th_line on the readings each at the speed it held, given at 58
    Hz - as calibrate() fits it."""

    return HeatPumpCOPIdentifier(key="dhw")._fit_q_th_line(
        df,
        dataclasses.replace(TRUE_COP_MODEL, reference_speed_hz=58.0),
        df["compressor_frequency"],
    )


def _proportional_rows(T_supply, frequency_hz: float) -> pd.DataFrame:
    """_power_rows moving 6500 W at 58 Hz, in proportion to the speed each
    reading holds."""

    rows = _power_rows(T_supply, 0.0, frequency_hz=frequency_hz)
    heat_w = 6500.0 * rows["compressor_frequency"] / 58.0
    rows["P_el"] = heat_w / TRUE_COP_MODEL.clamped_cop(10.0, rows["T_supply"])

    return rows


def test_q_th_line_fit_reads_compressor_start_up_readings_at_their_speed():
    """Regression test for a real finding: low start-up readings (compressor
    still ramping up) dragged the planned Q_th down and planned DHW power ~20%
    below real. Its power follows the speed at once: read at the speed each
    reading held, they are the line's."""

    start_up = _proportional_rows(np.linspace(20.0, 34.0, 30), 45.0)
    running = _proportional_rows(np.linspace(35.0, 60.0, 50), 58.0)
    low, high, per_outdoor = _held_speed_fit(
        pd.concat([start_up, running], ignore_index=True)
    )

    assert low == pytest.approx(6500.0)
    assert high == pytest.approx(6500.0)


def test_q_th_line_fit_reads_the_compressor_modulating_down_at_its_own_speed():
    """Near its limit the compressor slows down and gives less heat, in
    proportion to its speed: read at the speed each reading held, those
    readings do not flatten the line the plan uses below, whatever supply
    temperature the limit lies at."""

    running = _proportional_rows(np.linspace(35.0, 51.0, 40), 58.0)
    modulating = _proportional_rows(np.linspace(52.0, 57.0, 20), 47.0)
    low, high, per_outdoor = _held_speed_fit(
        pd.concat([running, modulating], ignore_index=True)
    )

    assert low == pytest.approx(6500.0)
    assert high == pytest.approx(6500.0)


def test_q_th_line_fit_uses_all_readings_without_a_compressor_frequency():
    df = _power_rows(np.linspace(35.0, 60.0, 50), 6500.0).drop(
        columns="compressor_frequency"
    )

    identifier = HeatPumpCOPIdentifier(key="dhw")
    low, high, per_outdoor = identifier._fit_q_th_line(df, TRUE_COP_MODEL)

    assert low == pytest.approx(6500.0)
    assert high == pytest.approx(6500.0)


def test_q_th_line_fit_is_flat_when_supply_temperature_does_not_vary():
    df = _power_rows(np.full(20, 50.0), 6000.0)

    identifier = HeatPumpCOPIdentifier(key="dhw")
    low, high, per_outdoor = identifier._fit_q_th_line(df, TRUE_COP_MODEL)

    assert low == pytest.approx(6000.0)
    assert high == pytest.approx(6000.0)


def _after_start_up(df: pd.DataFrame) -> pd.DataFrame:
    """df with the same mode entered STARTUP before its first row."""

    entry = df.iloc[[0]].assign(time=df["time"].iloc[0] - HeatPumpCOPIdentifier.STARTUP)

    return pd.concat([entry, df], ignore_index=True)


def test_prepare_excludes_rows_where_the_booster_heater_is_active():
    """A resistive backup/booster heater's electrical draw follows entirely
    different physics from the compressor (no refrigerant cycle, COP
    trivially ~1), so any row where it is confirmed active must not be
    treated as heat-pump-only data - regardless of how normal the row
    otherwise looks.
    """

    # Past the compressor's start-up (see STARTUP), which prepare() drops.
    times = pd.date_range("2026-01-01T10:15:00Z", periods=2, freq="5min")
    df = _after_start_up(
        pd.DataFrame(
            {
                "time": times,
                "T_outdoor": [10.0, 10.0],
                "T_supply": [45.0, 45.0],
                "T_return": [40.0, 40.0],
                "flow_lpm": [12.0, 12.0],
                "P_el": [1500.0, 1500.0],
                "state": [SWW_STATE, SWW_STATE],
                "booster": ["off", "on"],
            }
        )
    )

    identifier = HeatPumpCOPIdentifier(key="dhw")
    prepared = identifier.prepare(df)

    assert len(prepared) == 1
    assert prepared.iloc[0]["time"] == times[0]


def test_prepare_does_not_filter_on_booster_when_not_configured():
    """Installations without a separate booster sensor (no "booster" column
    in the fetched dataset - see HeatPumpConfig.booster) must not have any
    rows filtered on this basis.
    """

    times = pd.date_range("2026-01-01T10:15:00Z", periods=2, freq="5min")
    df = _after_start_up(
        pd.DataFrame(
            {
                "time": times,
                "T_outdoor": [10.0, 10.0],
                "T_supply": [45.0, 45.0],
                "T_return": [40.0, 40.0],
                "flow_lpm": [12.0, 12.0],
                "P_el": [1500.0, 1500.0],
                "state": [SWW_STATE, SWW_STATE],
            }
        )
    )

    identifier = HeatPumpCOPIdentifier(key="dhw")
    prepared = identifier.prepare(df)

    assert len(prepared) == 2


def test_prepare_drops_the_compressor_start_up_and_unknown_outdoor_readings():
    """The COP formula describes steady operation, so the first STARTUP after
    entering the mode is left out - again after every new entry. So is a
    reading with no outdoor temperature yet: back-filling one invented it
    (real data: 45 days at the first value ever recorded)."""

    times = pd.date_range("2026-01-01T10:00:00Z", periods=10, freq="5min")
    df = pd.DataFrame(
        {
            "time": times,
            "temperature": [np.nan] + [10.0] * 9,
            "T_supply": [45.0] * 10,
            "T_return": [40.0] * 10,
            "flow_lpm": [12.0] * 10,
            "P_el": [1500.0] * 10,
            "state": [SWW_STATE] * 5 + ["Uit"] + [SWW_STATE] * 4,
        }
    )

    prepared = HeatPumpCOPIdentifier(key="dhw").prepare(df)

    assert prepared["time"].tolist() == [times[3], times[4], times[9]]


def test_prepare_filters_to_the_configured_mode_only():
    rng = np.random.default_rng(5)

    sww_df = _simulate(rng, SWW_STATE, t_supply=50.0)
    heating_df = _simulate(rng, HEATING_STATE, t_supply=35.0)
    df = pd.concat([sww_df, heating_df], ignore_index=True)

    identifier = HeatPumpCOPIdentifier(key="dhw")
    prepared = identifier.prepare(df)

    assert (prepared["state"] == SWW_STATE).all()
    assert len(prepared) <= len(sww_df)


def test_prepare_uses_the_configured_state_labels():
    """Another installation reports its modes in its own words."""

    rng = np.random.default_rng(5)
    df = pd.concat(
        [_simulate(rng, "DHW", t_supply=50.0), _simulate(rng, "Heat", t_supply=35.0)],
        ignore_index=True,
    )

    identifier = HeatPumpCOPIdentifier(key="heating")
    identifier.states = HeatPumpStates(dhw="DHW", heating="Heat")
    prepared = identifier.prepare(df)

    assert not prepared.empty
    assert (prepared["state"] == "Heat").all()


def test_prepare_bridges_a_brief_reporting_gap_while_active_but_zeroes_when_idle():
    """Regression test for two real findings on this exact installation: (1) a
    genuine InfluxDB reporting gap in P_el/flow_lpm (see dataset(): fetched
    with no fill at all) must not be assumed to mean "still running at its
    last known rate" once the compressor is confirmed idle - the bug already
    found and fixed for flow_lpm in boiler.py, which applies equally to P_el
    (a frozen, bit-identical P_el reading persisted for 20+ minutes into a
    real idle period); but (2) a brief gap while state still confirms the
    compressor is running must be bridged forward, not force-zeroed - real
    data showed T_supply/T_return rising smoothly through exactly such a gap
    in flow_lpm during a DHW ramp-up.
    """

    times = pd.date_range("2026-01-01T10:00:00Z", periods=4, freq="5min")
    df = pd.DataFrame(
        {
            "time": times,
            "T_outdoor": [10.0] * 4,
            "T_supply": [30.0, 35.0, 40.0, 20.0],
            "T_return": [25.0, 28.0, 32.0, 20.0],
            # A reporting gap (NaN) at index 1 while still SWW - must bridge
            # to the prior reading. A gap at index 3, once state has gone
            # idle - must resolve to 0 despite the earlier nonzero reading.
            "flow_lpm": [12.0, np.nan, 12.0, np.nan],
            "P_el": [500.0, np.nan, 700.0, np.nan],
            "state": ["SWW", "SWW", "SWW", "Uit"],
        }
    )

    # Tested directly against _bridge_reporting_gaps rather than through the
    # full prepare(): the idle row's resolved value is exactly 0, which
    # prepare()'s own validity filter (flow_lpm/P_el must be > 0) would
    # otherwise strip before it could be inspected.
    identifier = HeatPumpCOPIdentifier(key="dhw")
    bridged = identifier._bridge_reporting_gaps(df)

    active_gap = bridged[bridged["time"] == times[1]].iloc[0]
    assert active_gap["flow_lpm"] == pytest.approx(12.0)
    assert active_gap["P_el"] == pytest.approx(500.0)

    idle_gap = bridged[bridged["time"] == times[3]].iloc[0]
    assert idle_gap["flow_lpm"] == 0.0
    assert idle_gap["P_el"] == 0.0


def test_validate_reports_low_error_on_matching_synthetic_data():
    rng = np.random.default_rng(7)

    df = _simulate(rng, SWW_STATE, t_supply=50.0)

    identifier = HeatPumpCOPIdentifier(key="dhw")
    identifier.calibrate(df)
    metrics = identifier.validate(df)

    assert metrics["r2"] > 0.9
    assert metrics["mae"] < 0.3


def test_validate_scores_the_newest_data_with_a_model_that_has_not_seen_it():
    """calibrate() fits on all of the data; validate() scores its newest share
    by a model calibrated on what came before it. A heat pump drawing 25% more
    there is then off by all of it, not by what a fit through it absorbed."""

    df = _simulate(np.random.default_rng(7), SWW_STATE, t_supply=50.0)
    identifier = HeatPumpCOPIdentifier(key="dhw")
    tail = df.index >= int(len(df) * identifier.TRAIN_RATIO)
    df.loc[tail, "P_el"] *= 1.25
    identifier.calibrate(df)

    newest = identifier.prepare(df)
    newest = newest.iloc[int(len(newest) * identifier.TRAIN_RATIO) :]
    true_cop = TRUE_COP_MODEL.cop(newest["T_outdoor"], newest["T_supply"])

    assert identifier.validate(df)["mae"] == pytest.approx(
        float(np.mean(true_cop - newest["COP_measured"])), rel=0.05
    )


def test_validate_scores_the_planning_power_line_against_measured_power():
    """validate() must report how far the power line the optimizer plans with
    is from measured electrical power - the mismatch a COP-only validation
    could not show. Data here follows the model exactly (constant thermal
    output), so planned power must land within a few percent of measured,
    per reading and at each run's peak."""

    rng = np.random.default_rng(13)
    readings_per_run = 20
    runs = N // readings_per_run
    q_th_w = 6500.0

    T_supply = np.tile(np.linspace(35.0, 58.0, readings_per_run), runs)
    T_outdoor = np.repeat(rng.uniform(5.0, 15.0, size=runs), readings_per_run)
    water_w_per_k = (RHO_WATER_KG_PER_L / 60.0) * CP_WATER_J_PER_KG_K * FLOW_LPM
    delta_t_water = q_th_w / water_w_per_k
    cop = HeatPumpCOPIdentifier._predict_cop(
        np.array([TRUE_ETA_CARNOT, TRUE_DELTA_T_EVAP]),
        T_outdoor,
        T_supply,
        TRUE_DELTA_T_COND,
    )

    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    time = pd.to_datetime(
        [
            start + timedelta(hours=2 * run, minutes=5 * reading)
            for run in range(runs)
            for reading in range(readings_per_run)
        ],
        utc=True,
    )

    df = pd.DataFrame(
        {
            "time": time,
            "T_outdoor": T_outdoor,
            "T_supply": T_supply,
            "T_return": T_supply - delta_t_water,
            "flow_lpm": FLOW_LPM,
            "P_el": q_th_w / cop + rng.normal(0.0, 10.0, size=N),
            "state": SWW_STATE,
        }
    )

    identifier = HeatPumpCOPIdentifier(key="dhw")
    identifier.calibrate(df)
    result = identifier.validate(df)

    mean_power_w = float((q_th_w / cop).mean())
    assert abs(result["power_bias_w"]) < 0.05 * mean_power_w
    assert result["power_mae_w"] < 0.05 * mean_power_w
    assert result["run_peak_ratio"] == pytest.approx(1.0, abs=0.05)


def test_validate_flags_delta_t_pinned_at_bound(caplog):
    """Regression test for a real finding: eta_carnot and delta_t_evap can be
    poorly separable on real data (delta_t_cond is fixed, not fitted, so it
    can no longer be pinned) - a real calibration landed delta_t_evap close
    to MAX_DELTA_T_EVAP. validate() must surface this rather than reporting a
    precise-looking approach temperature.
    """

    rng = np.random.default_rng(11)
    df = _simulate(rng, SWW_STATE, t_supply=50.0)

    identifier = HeatPumpCOPIdentifier(key="dhw")
    identifier.calibrate(df)

    # Force the exact pinned-at-bound condition directly, rather than
    # constructing a data scenario that reproduces the real identifiability
    # issue end-to-end.
    identifier.model = HeatPumpCOPModel(
        eta_carnot=identifier.model.eta_carnot,
        delta_t_cond=identifier.model.delta_t_cond,
        delta_t_evap=identifier.MAX_DELTA_T_EVAP,
    )

    with caplog.at_level("WARNING", logger="features.cop"):
        result = identifier.validate(df)

    assert result["implausible_delta_t"] == 1.0
    assert any(
        "pinned at or near its sanity bound" in record.message
        for record in caplog.records
    )


def test_validate_does_not_flag_delta_t_away_from_bounds():
    rng = np.random.default_rng(11)
    df = _simulate(rng, SWW_STATE, t_supply=50.0)

    identifier = HeatPumpCOPIdentifier(key="dhw")
    identifier.calibrate(df)
    result = identifier.validate(df)

    # The synthetic data is generated with TRUE_DELTA_T_COND/EVAP comfortably
    # inside the bounds, so a correct fit should not flag them.
    assert result["implausible_delta_t"] == 0.0


def test_name_and_label_are_key_specific():
    sww = HeatPumpCOPIdentifier(key="dhw")
    heating = HeatPumpCOPIdentifier(key="heating")

    assert sww.name != heating.name
    assert sww.label != heating.label
    assert sww.name == "cop_dhw"


def test_heating_fit_takes_the_evaporator_approach_from_dhw(tmp_path):
    """Heating runs at one floor supply and one outdoor temperature cannot
    separate the approach from eta_carnot; the DHW fit's approach (same
    evaporator) is used instead. And no Q_th line: that is DHW planning's."""

    dhw = HeatPumpCOPIdentifier(key="dhw")
    dhw.model = TRUE_COP_MODEL
    dhw.save(tmp_path)

    df = _simulate(np.random.default_rng(7), HEATING_STATE, t_supply=28.0)
    # The same heat, now drawn at one outdoor temperature.
    df["P_el"] *= TRUE_COP_MODEL.cop(df["T_outdoor"], 28.0) / TRUE_COP_MODEL.cop(
        15.0, 28.0
    )
    df["T_outdoor"] = 15.0

    model = HeatPumpCOPIdentifier(key="heating", models_path=tmp_path).calibrate(df)

    assert model.delta_t_evap == TRUE_DELTA_T_EVAP
    assert model.eta_carnot == pytest.approx(TRUE_ETA_CARNOT, rel=0.05)
    assert model.q_th_at_power_fit_high_w == 0.0


def test_heating_fit_on_its_approach_bound_takes_the_approach_from_dhw(tmp_path):
    """Heating readings flatter in the lift than the Carnot form at any
    approach within its bound push it onto that bound, with a standard error
    small enough to pass for identified: there too the DHW fit's approach is
    used."""

    dhw = HeatPumpCOPIdentifier(key="dhw")
    dhw.model = TRUE_COP_MODEL
    dhw.save(tmp_path)

    df = _simulate(np.random.default_rng(7), HEATING_STATE, t_supply=28.0)
    flat = HeatPumpCOPModel(
        eta_carnot=0.8,
        delta_t_cond=TRUE_DELTA_T_COND,
        delta_t_evap=2.0 * HeatPumpCOPIdentifier.MAX_DELTA_T_EVAP,
    )
    df["P_el"] *= TRUE_COP_MODEL.cop(df["T_outdoor"], 28.0) / flat.cop(
        df["T_outdoor"], 28.0
    )

    model = HeatPumpCOPIdentifier(key="heating", models_path=tmp_path).calibrate(df)

    assert model.delta_t_evap == TRUE_DELTA_T_EVAP


def test_cooling_fit_reads_the_heat_taken_from_the_water(tmp_path, monkeypatch):
    """While cooling the water returns warmer than it left and the outdoor
    coil condenses: the fit keeps those rows, takes the coil's approach from
    DHW even where it could fit its own, and scores the cooling EER. Its
    start-up goes into the model too: a floor run is planned with its ramp."""

    dhw = HeatPumpCOPIdentifier(key="dhw")
    dhw.model = TRUE_COP_MODEL
    dhw.save(tmp_path)

    rng = np.random.default_rng(11)
    df = _simulate(rng, HeatPumpStates().cooling, t_supply=14.0)
    df["T_outdoor"] = rng.uniform(20.0, 34.0, size=N)
    df["T_return"] = 2.0 * df["T_supply"] - df["T_return"]
    heat_w = (
        (RHO_WATER_KG_PER_L / 60.0)
        * CP_WATER_J_PER_KG_K
        * FLOW_LPM
        * (df["T_return"] - df["T_supply"])
    )
    cooling = dataclasses.replace(TRUE_COP_MODEL, cooling=True)
    df["P_el"] = heat_w / cooling.cop(df["T_outdoor"], df["T_supply"])

    identifier = HeatPumpCOPIdentifier(key="cooling", models_path=tmp_path)
    monkeypatch.setattr(
        identifier, "_start_up", lambda _: (530.0, (0.0, 0.0), 700.0, 0.0, None)
    )
    model = identifier.calibrate(df)

    assert model.cooling
    assert (model.start_ramp_seconds, model.start_step_power_w) == (530.0, 700.0)
    assert model.delta_t_evap == TRUE_DELTA_T_EVAP
    assert model.eta_carnot == pytest.approx(TRUE_ETA_CARNOT, rel=1e-6)
    # EER falls as the lift from chilled water to outdoor air grows.
    assert model.cop(20.0, 14.0) > model.cop(34.0, 14.0)
    assert identifier.validate(df)["rmse"] == pytest.approx(0.0, abs=1e-6)


def test_cooling_fit_learns_its_held_speed_and_heat_off_the_water(
    tmp_path, monkeypatch
):
    """Cooling draws its heat from the floor's water: the heat per speed is a
    line in speed and the water's return, and the speed it holds asked its
    least steps up in warmer air - 26 Hz below 26 degC, 36 above - faster
    while asked a larger drop. Its least is that speed's heat off the water,
    with no least drop the controller holds it to."""

    dhw = HeatPumpCOPIdentifier(key="dhw")
    dhw.model = TRUE_COP_MODEL
    dhw.save(tmp_path)

    rng = np.random.default_rng(23)
    line = (300.0, 50.0, 70.0, 2.8)
    runs, minutes = 40, 95
    T_outdoor = np.repeat(rng.uniform(20.0, 32.0, size=runs), minutes)
    T_return = np.repeat(rng.uniform(16.0, 21.0, size=runs), minutes)
    minute = np.tile(np.arange(minutes), runs)
    asked_k = np.where(minute < 60, 3.5, ecodan.MIN_RISE_K)
    speed_hz = np.where(T_outdoor < 26.0, 26.0, 36.0) + np.where(minute < 60, 8.0, 0.0)
    heat_w = HeatPumpCOPModel.heat_at_speed_w(line, speed_hz, T_return)
    water_w_per_k = (RHO_WATER_KG_PER_L / 60.0) * CP_WATER_J_PER_KG_K * FLOW_LPM
    T_supply = T_return - heat_w / water_w_per_k
    cooling = dataclasses.replace(TRUE_COP_MODEL, cooling=True)
    start = datetime(2026, 7, 1, tzinfo=timezone.utc)
    df = pd.DataFrame(
        {
            "time": pd.to_datetime(
                [
                    start + timedelta(hours=3 * run, minutes=minute)
                    for run in range(runs)
                    for minute in range(minutes)
                ],
                utc=True,
            ),
            "T_outdoor": T_outdoor,
            "T_supply": T_supply,
            "T_return": T_return,
            "flow_lpm": FLOW_LPM,
            "P_el": heat_w / cooling.cop(T_outdoor, T_supply),
            "state": HeatPumpStates().cooling,
            "compressor_frequency": speed_hz,
            "flow_setpoint": T_return - asked_k,
        }
    )

    identifier = HeatPumpCOPIdentifier(key="cooling", models_path=tmp_path)
    monkeypatch.setattr(
        identifier, "_start_up", lambda _: (530.0, (0.0, 0.0), 700.0, 0.0, None)
    )
    model = identifier.calibrate(df)

    assert model.speed_heat_w == pytest.approx(line, rel=1e-6)
    assert np.interp(22.0, model.held_speed_outdoor_c, model.held_speed_hz) == 26.0
    assert np.interp(30.0, model.held_speed_outdoor_c, model.held_speed_hz) == 36.0
    # At any flow: no least drop.
    assert ecodan.least_heat_w(model, 30.0, 20.0, 19.0) == pytest.approx(
        HeatPumpCOPModel.heat_at_speed_w(line, 36.0, 19.0)
    )


def test_heating_and_hot_water_share_one_compressor_map(tmp_path):
    """One compressor: the floor's runs (26-50 Hz into a 25-35 degC supply)
    and hot water's (60-70 Hz into 40-55 degC) moved by one map, which
    either mode's fit reads back off both - and hot water's heat at the speed
    it holds and the supply it heats at on average."""

    rng = np.random.default_rng(23)
    line = (800.0, 80.0, 20.0, 2.0, -10.0, -0.8)
    readings_per_run, runs = 20, 40
    rows = []
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)

    for run in range(runs):
        dhw = run % 2 == 1
        T_outdoor = rng.uniform(-4.0, 12.0)
        speed_hz = (70.0 if T_outdoor < 4.0 else 60.0) if dhw else rng.uniform(26, 50)
        T_supply = (
            np.linspace(40.0, 55.0, readings_per_run)
            if dhw
            else rng.uniform(25.0, 35.0, readings_per_run)
        )
        heat_w = HeatPumpCOPModel.heat_at_speed_w(line, speed_hz, T_outdoor, T_supply)
        water_w_per_k = (RHO_WATER_KG_PER_L / 60.0) * CP_WATER_J_PER_KG_K * FLOW_LPM
        rows.append(
            pd.DataFrame(
                {
                    "time": [
                        start + timedelta(hours=2 * run, minutes=5 * reading)
                        for reading in range(readings_per_run)
                    ],
                    "T_outdoor": T_outdoor,
                    "T_supply": T_supply,
                    "T_return": T_supply - heat_w / water_w_per_k,
                    "flow_lpm": FLOW_LPM,
                    "P_el": heat_w / TRUE_COP_MODEL.cop(T_outdoor, T_supply),
                    "state": SWW_STATE if dhw else HEATING_STATE,
                    "compressor_frequency": speed_hz,
                }
            )
        )

    df = pd.concat(rows, ignore_index=True)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    heating = HeatPumpCOPIdentifier(key="heating", models_path=tmp_path).calibrate(df)
    hot_water = HeatPumpCOPIdentifier(key="dhw").calibrate(df)

    for model in (heating, hot_water):
        assert model.speed_heat_w == pytest.approx(line, rel=1e-6)

    prepared = HeatPumpCOPIdentifier(key="dhw").prepare(df)

    assert hot_water.heat_supply_c == pytest.approx(prepared["T_supply"].mean())
    assert heating.heat_supply_c < 35.0
    assert hot_water.heat_input_w(0.0) == pytest.approx(
        HeatPumpCOPModel.heat_at_speed_w(line, 70.0, 0.0, hot_water.heat_supply_c)
    )


def _start_up_rows(
    state,
    sign,
    before="Uit",
    frequency_before=0.0,
    at_speed=False,
    ramps_s=(800.0,) * 12,
):
    """Twelve 40-minute runs in this state at minute readings, 30 minutes of
    `before` between them: their heat rising linearly to 6 kW over 800 s (or
    each run's of ramps_s) and their power to 2 kW over the same time, or
    at_speed from the first minute."""

    rows = []
    time = pd.Timestamp("2026-09-20 10:00", tz="UTC")
    water_w_per_k = (RHO_WATER_KG_PER_L / 60.0) * CP_WATER_J_PER_KG_K * FLOW_LPM

    for ramp_s in ramps_s:
        for minute in range(70):
            on = minute < 40
            # The minute's mean of a linear rise.
            rise = float(
                np.minimum(1.0, (minute * 60.0 + np.arange(60)) / ramp_s).mean()
            )
            rise = 1.0 if at_speed else rise
            rows.append(
                dict(
                    time=time,
                    state=state if on else before,
                    P_el=2000.0 * rise if on else 0.0,
                    flow_lpm=FLOW_LPM if on else 0.0,
                    T_supply=45.0
                    + sign * (6000.0 * rise / water_w_per_k if on else 0.0),
                    T_return=45.0,
                    compressor_frequency=60.0 if on else frequency_before,
                )
            )
            time += pd.Timedelta(minutes=1)

    return pd.DataFrame(rows)


@pytest.mark.parametrize(
    ("key", "state", "sign"),
    [("dhw", SWW_STATE, 1.0), ("cooling", HeatPumpStates().cooling, -1.0)],
)
def test_the_start_up_is_read_from_the_readings_as_loaded(key, state, sign):
    """The ramp of _start_up_rows is recovered, and the first 15 minutes draw
    (2 kW over 800 s at half, then full) 2000 * (1 - 400 / 900) = 1111 W.
    Cooling the same, with the heat taken from the water."""

    ramp_s, _, power_w, _, _ = HeatPumpCOPIdentifier(key=key)._start_up(
        _start_up_rows(state, sign)
    )

    assert ramp_s == pytest.approx(800.0, rel=0.02)
    assert power_w == pytest.approx(2000.0 * (1.0 - 400.0 / 900.0), rel=0.01)


def test_the_power_rise_and_its_resumption_after_a_defrost_are_recovered():
    """Runs whose power rises linearly to its line over 800 s with the
    compressor's speed, a defrost after 25 minutes, and a restart that
    resumes that rise 300 s into it: both read back."""

    ramp_s, offset_s, line_w = 800.0, 300.0, 2000.0
    rows = []
    time = pd.Timestamp("2026-10-20 10:00", tz="UTC")

    def rise(seconds: float) -> float:
        """The minute's mean of the linear rise from `seconds` on."""

        return float(np.minimum(1.0, (seconds + np.arange(60)) / ramp_s).mean())

    for _ in range(6):
        for minute in range(80):
            on = minute < 50
            thawing = 25 <= minute < 28
            share = (
                rise(60.0 * minute)
                if minute < 25
                else rise(60.0 * (minute - 28) + offset_s)
            )
            rows.append(
                dict(
                    time=time,
                    state=SWW_STATE if on else "Uit",
                    # The tank warming: the line rising 5 W a minute.
                    P_el=(line_w + 5.0 * minute) * share if on and not thawing else 0.0,
                    compressor_frequency=60.0 * share if on and not thawing else 0.0,
                    defrost=1.0 if thawing else 0.0,
                    flow_lpm=FLOW_LPM if on else 0.0,
                )
            )
            time += pd.Timedelta(minutes=1)

    found_ramp_s, found_offset_s = HeatPumpCOPIdentifier(key="dhw")._power_ramp(
        pd.DataFrame(rows)
    )

    assert found_ramp_s == pytest.approx(ramp_s, rel=0.03)
    assert found_offset_s == pytest.approx(offset_s, abs=20.0)


def test_the_tanks_start_up_shortfall_is_a_line_in_the_outdoor_temperature():
    """Runs whose start-up leaves 1.1 kWh short at 0 degC and 17 Wh less per
    K warmer (6 kW steady, so a ramp of 2 * shortfall / 6 kW): that line, from
    the outdoor temperature each run started at. DHW only."""

    outdoor_c = np.linspace(8.0, 30.0, 12)
    shortfall_j = (1100.0 - 17.0 * outdoor_c) * 3600.0
    df = _start_up_rows(SWW_STATE, 1.0, ramps_s=tuple(2.0 * shortfall_j / 6000.0))
    df["temperature"] = np.repeat(outdoor_c, 70)

    at_zero_j, per_k_j = HeatPumpCOPIdentifier(key="dhw")._start_up(df)[1]

    assert at_zero_j / 3600.0 == pytest.approx(1100.0, rel=0.02)
    assert per_k_j / 3600.0 == pytest.approx(-17.0, rel=0.05)
    assert HeatPumpCOPIdentifier(key="heating")._start_up(
        df.assign(state=df["state"].replace(SWW_STATE, HeatPumpStates().heating))
    )[1] == (0.0, 0.0)


def test_the_loops_heat_is_read_from_heating_runs_hot_water_hands_over():
    """Runs at speed from the start, handed over by hot water, whose first
    quarter hour brings 0.25 kWh beyond the rate they run at after it: that
    much, from the heating runs only."""

    handover_j = 0.25 * 3.6e6
    water_w_per_k = (RHO_WATER_KG_PER_L / 60.0) * CP_WATER_J_PER_KG_K * FLOW_LPM
    df = _start_up_rows(HeatPumpStates().heating, 1.0, before=SWW_STATE, at_speed=True)
    first = (df.index % 70 < 15) & (df["state"] == HeatPumpStates().heating)
    df.loc[first, "T_supply"] += handover_j / 900.0 / water_w_per_k

    assert HeatPumpCOPIdentifier(key="heating")._start_up(df)[3] == pytest.approx(
        handover_j, rel=0.01
    )
    assert HeatPumpCOPIdentifier(key="dhw")._start_up(df)[3] == 0.0


def test_the_start_up_is_read_only_from_runs_the_compressor_starts_for():
    """Heating runs handed over at speed from hot water, or after an off
    state that trails a running compressor, leave the cold starts' ramp and
    power as they are."""

    heating = HeatPumpStates().heating
    cold = _start_up_rows(heating, 1.0)
    later = pd.Timedelta(minutes=len(cold))
    handed_over = _start_up_rows(heating, 1.0, before=SWW_STATE, at_speed=True)
    trailing = _start_up_rows(heating, 1.0, frequency_before=36.0, at_speed=True)
    df = pd.concat(
        [
            cold,
            handed_over.assign(time=handed_over["time"] + later),
            trailing.assign(time=trailing["time"] + 2 * later),
        ],
        ignore_index=True,
    )

    ramp_s, _, power_w, _, _ = HeatPumpCOPIdentifier(key="heating")._start_up(df)

    assert ramp_s == pytest.approx(800.0, rel=0.02)
    assert power_w == pytest.approx(2000.0 * (1.0 - 400.0 / 900.0), rel=0.01)


def test_the_start_power_of_cold_and_mild_starts_is_read_apart():
    """Heating starts draw 2000 W over their first quarter hour below 5 degC
    and 1500 W above 10: falling steps in the outdoor temperature."""

    df = _start_up_rows(HeatPumpStates().heating, 1.0, at_speed=True)
    outdoor_c = np.repeat(np.r_[np.full(6, 2.0), np.full(6, 12.0)], 70)
    df["temperature"] = outdoor_c
    df.loc[outdoor_c > 5.0, "P_el"] *= 0.75

    at_c, power_w = HeatPumpCOPIdentifier(key="heating")._start_power(df)

    assert np.interp([0.0, 2.0, 12.0, 15.0], at_c, power_w) == pytest.approx(
        [2000.0, 2000.0, 1500.0, 1500.0]
    )


def test_heating_fit_reads_the_approach_growing_with_the_heat_off_the_speed(tmp_path):
    """A floor run's approaches shrink with its heat below the tank run's the
    DHW approach was fitted at. Read off the compressor's speed: the measured
    heat carries the water temperatures' error into the measured COP too."""

    dhw = HeatPumpCOPIdentifier(key="dhw")
    dhw.model = dataclasses.replace(TRUE_COP_MODEL, approach_heat_w=6000.0)
    dhw.save(tmp_path)
    true = dataclasses.replace(dhw.model, approach_per_heat_k_per_w=1.5e-3)

    rng = np.random.default_rng(3)
    df = _simulate(rng, HEATING_STATE, t_supply=28.0)
    # One outdoor temperature, so the approach is the DHW fit's.
    df["T_outdoor"] = 5.0
    df["compressor_frequency"] = rng.uniform(26.0, 50.0, size=N)
    heat_w = 110.0 * df["compressor_frequency"]
    df["P_el"] = heat_w / true.cop(5.0, 28.0, heat_w)
    # The rise as the sensors give it, in steps of half a kelvin.
    rise_k = heat_w / (FLOW_LPM / 60.0 * 4186.0)
    df["T_return"] = 28.0 - (rise_k + rng.uniform(-0.25, 0.25, size=N))

    model = HeatPumpCOPIdentifier(key="heating", models_path=tmp_path).calibrate(df)

    assert model.approach_heat_w == 6000.0
    assert model.approach_per_heat_k_per_w == pytest.approx(1.5e-3, rel=0.15)
    assert model.cop(5.0, 28.0, 3000.0) == pytest.approx(
        true.cop(5.0, 28.0, 3000.0), rel=0.02
    )
    # Less heat, a better COP at the same supply; none given, the fitted one.
    assert model.cop(5.0, 28.0, 3000.0) > model.cop(5.0, 28.0, 4500.0)
    assert model.cop(5.0, 28.0) == model.cop(5.0, 28.0, 6000.0)


def test_heating_fit_reads_the_approach_growing_with_the_heat_at_its_own_approach():
    """Floor runs whose spread in lift pins their own approach down - no DHW
    fit to take it from - still read its growth with the heat off the speed,
    about the heat they were fitted at (24 Nov 2026: left out there, the first
    frost days took the growth out of the model)."""

    rng = np.random.default_rng(4)
    df = _simulate(rng, HEATING_STATE, t_supply=28.0)
    df["compressor_frequency"] = rng.uniform(26.0, 50.0, size=N)
    heat_w = 110.0 * df["compressor_frequency"]
    # An approach as large as the real one (19.6 K), so it stays one at no
    # heat (see HeatPumpCOPIdentifier._fit_part_load).
    true = dataclasses.replace(
        TRUE_COP_MODEL,
        delta_t_evap=15.0,
        approach_heat_w=float(heat_w.mean()),
        approach_per_heat_k_per_w=3.0e-3,
    )
    df["P_el"] = heat_w / true.cop(df["T_outdoor"], 28.0, heat_w)
    rise_k = heat_w / (FLOW_LPM / 60.0 * 4186.0)
    df["T_return"] = 28.0 - (rise_k + rng.uniform(-0.25, 0.25, size=N))

    model = HeatPumpCOPIdentifier(key="heating").calibrate(df)

    assert model.approach_per_heat_k_per_w == pytest.approx(3.0e-3, rel=0.25)
    assert model.cop(5.0, 28.0, 3000.0) > model.cop(5.0, 28.0, 5000.0)


@pytest.mark.parametrize("turned_back_hz", [70.0, 62.0])
def test_heat_and_power_follow_the_speed_a_run_holds_at_its_outdoor_temperature(
    turned_back_hz,
):
    """The outdoor unit lets the compressor run faster in cold air: 70 Hz
    below 5 degC here, 60 Hz above. Heat and power follow the speed, so one
    line per unit of speed describes both sets of runs - at the speed a run
    holds on average, also where it turns back from its top (62 Hz in the
    second half of the cold runs)."""

    rng = np.random.default_rng(17)
    readings_per_run = 20
    runs = N // readings_per_run
    outdoor_per_run = rng.uniform(0.0, 15.0, size=runs)
    T_outdoor = np.repeat(outdoor_per_run, readings_per_run)
    turned_back = np.tile(np.arange(readings_per_run) >= 10, runs)
    speed_hz = np.where(
        T_outdoor < 5.0, np.where(turned_back, turned_back_hz, 70.0), 60.0
    )
    q_th_w = speed_hz / 60.0 * (5000.0 + 100.0 * T_outdoor)
    T_supply = np.tile(np.linspace(35.0, 58.0, readings_per_run), runs)
    water_w_per_k = (RHO_WATER_KG_PER_L / 60.0) * CP_WATER_J_PER_KG_K * FLOW_LPM
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)

    df = pd.DataFrame(
        {
            "time": pd.to_datetime(
                [
                    start + timedelta(hours=2 * run, minutes=5 * reading)
                    for run in range(runs)
                    for reading in range(readings_per_run)
                ],
                utc=True,
            ),
            "T_outdoor": T_outdoor,
            "T_supply": T_supply,
            "T_return": T_supply - q_th_w / water_w_per_k,
            "flow_lpm": FLOW_LPM,
            "P_el": q_th_w / TRUE_COP_MODEL.cop(T_outdoor, T_supply),
            "state": SWW_STATE,
            "compressor_frequency": speed_hz,
        }
    )

    identifier = HeatPumpCOPIdentifier(key="dhw")
    model = identifier.calibrate(df)

    prepared = identifier.prepare(df)
    cold = prepared["T_outdoor"] < 5.0
    held_hz = prepared["compressor_frequency"][cold].mean()

    assert model.reference_speed_hz == 60.0
    assert model.speed_ratio(outdoor_per_run.min()) == pytest.approx(held_hz / 60.0)
    assert model.speed_ratio(outdoor_per_run.max()) == pytest.approx(1.0)
    assert model.heat_input_w(2.0) == pytest.approx(held_hz / 60.0 * 5200.0, rel=0.01)
    assert model.heat_input_w(12.0) == pytest.approx(6200.0, rel=0.01)

    if turned_back_hz == 70.0:
        assert identifier._planned_power_w(model, prepared) == pytest.approx(
            prepared["P_el"], rel=0.03
        )
    # Without the steps: the lines as they are.
    assert dataclasses.replace(model, speed_hz=()).speed_ratio(2.0) == 1.0


def test_heating_fit_learns_the_speed_runs_hold_past_their_start_by_outdoor(tmp_path):
    """The outdoor unit's least speed steps up in colder air: runs come down
    from a start's speed and, asked for the least, hold 26 Hz from 5 degC, 32
    down to -2 and 46 below. Most of a run asks for more, and the speed
    follows: the least is what the run holds when asked for the least, not
    what it holds asked for more, and a step in it no line through it. The
    heat per speed is one line in speed and outdoor temperature, so the least
    heat is higher in the cold than the floor's runs' least alone tells."""

    dhw = HeatPumpCOPIdentifier(key="dhw")
    dhw.model = dataclasses.replace(TRUE_COP_MODEL, approach_heat_w=6000.0)
    dhw.save(tmp_path)

    rng = np.random.default_rng(5)
    line = (600.0, 75.0, -5.0, 2.0)
    # Enough runs that each degree shows its held speed on more than one.
    runs, minutes = 96, 95
    outdoor_per_run = rng.uniform(-6.0, 14.0, size=runs)
    T_outdoor = np.repeat(outdoor_per_run, minutes)
    least_hz = np.select([T_outdoor < -2.5, T_outdoor < 4.5], [46.0, 32.0], 26.0)
    # Runs at one outdoor temperature asked for scattered heat above the least.
    asked_hz = least_hz + np.repeat(rng.uniform(0.0, 10.0, size=runs), minutes)
    # 20 minutes coming down from the start's speed, 55 at what was asked,
    # the last 20 at the least.
    minute = np.tile(np.arange(minutes), runs)
    speed_hz = np.where(minute < 20, 58.0, np.where(minute < 75, asked_hz, least_hz))
    q_th_w = HeatPumpCOPModel.heat_at_speed_w(line, speed_hz, T_outdoor)
    T_supply = 26.0
    T_return = T_supply - q_th_w / (
        (RHO_WATER_KG_PER_L / 60.0) * CP_WATER_J_PER_KG_K * FLOW_LPM
    )
    # The rise asked over the return: the base rise in the last 20 minutes.
    asked_k = np.where(minute < 75, 4.0, ecodan.MIN_RISE_K)
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    df = pd.DataFrame(
        {
            "time": pd.to_datetime(
                [
                    start + timedelta(hours=3 * run, minutes=minute)
                    for run in range(runs)
                    for minute in range(minutes)
                ],
                utc=True,
            ),
            "T_outdoor": T_outdoor,
            "T_supply": T_supply,
            "T_return": T_return,
            "flow_lpm": FLOW_LPM,
            "P_el": q_th_w / TRUE_COP_MODEL.cop(T_outdoor, T_supply),
            "state": HEATING_STATE,
            "compressor_frequency": speed_hz,
            "flow_setpoint": T_return + asked_k,
        }
    )

    model = HeatPumpCOPIdentifier(key="heating", models_path=tmp_path).calibrate(df)

    # The supply barely varies apart from the speed here: its terms held at 0.
    assert model.speed_heat_w == pytest.approx((*line, 0.0, 0.0), rel=1e-6, abs=1e-6)

    def held(outdoor_c: float) -> float:
        return float(
            np.interp(outdoor_c, model.held_speed_outdoor_c, model.held_speed_hz)
        )

    for outdoor_c, hz in ((-5.0, 46.0), (0.0, 32.0), (3.0, 32.0), (6.0, 26.0)):
        assert held(outdoor_c) == pytest.approx(hz, abs=0.5)

    assert ecodan.least_heat_w(model, 2.0, 0.0) == pytest.approx(
        HeatPumpCOPModel.heat_at_speed_w(line, held(2.0), 2.0)
    )
    assert ecodan.least_heat_w(model, 2.0, 0.0) > ecodan.least_heat_w(model, 10.0, 0.0)
    # The other modes, and a model before it, leave the floor's own least.
    assert ecodan.least_heat_w(HeatPumpCOPModel(1.0, 5.0, 10.0), 2.0, 0.0) == 0.0


def test_heating_fit_reads_the_supplys_overshoot_over_the_flow_setpoint():
    """The supply sits above the flow setpoint, most at a small rise asked:
    0.6 K at the base rise, none from 4 K. Read off the settled readings that
    ask more than the base rise; without the setpoint, none."""

    rng = np.random.default_rng(3)
    runs, minutes = 12, 120
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    asked_k = np.repeat(rng.uniform(2.0, 5.0, size=runs), minutes)
    T_return = 22.0
    flow_setpoint_c = T_return + asked_k
    overshoot_k = 0.6 * np.clip((4.0 - asked_k) / 2.0, 0.0, None)
    df = pd.DataFrame(
        {
            "time": pd.to_datetime(
                [
                    start + timedelta(hours=3 * run, minutes=minute)
                    for run in range(runs)
                    for minute in range(minutes)
                ],
                utc=True,
            ),
            "T_return": T_return,
            "T_supply": flow_setpoint_c + overshoot_k,
            "flow_setpoint": flow_setpoint_c,
            "compressor_frequency": 30.0,
        }
    )
    identifier = HeatPumpCOPIdentifier(key="heating")

    at_base_k, gone_k = identifier._supply_overshoot(df)

    assert at_base_k == pytest.approx(0.6, abs=0.02)
    assert gone_k == pytest.approx(4.0, abs=0.05)
    assert identifier._supply_overshoot(df.drop(columns="flow_setpoint")) == (0.0, 0.0)


def test_the_defrost_rate_and_heat_are_read_from_running_minutes():
    """Heating runs at -4 degC with a defrost every 40 running minutes past
    the start-up, at 2 degC every 80, at 8 degC none: at most 1.5 an hour,
    half that at 2 degC, next to none at 8. Each defrost reverses 6 kW for
    four minutes against the steady 4 kW: 1.44 MJ."""

    water_w_per_k = (RHO_WATER_KG_PER_L / 60.0) * CP_WATER_J_PER_KG_K * FLOW_LPM
    rows = []
    time = pd.Timestamp("2026-11-20 06:00", tz="UTC")
    runs = (
        ((-4.0, (45, 85, 125, 165, 205, 245)),) * 2
        + ((2.0, (45, 125, 205)),) * 2
        + ((8.0, ()),) * 2
    )

    for outdoor_c, thaws in runs:
        for minute in range(285):
            on = minute < 255
            thawing = on and any(start <= minute < start + 4 for start in thaws)
            heat_w = -2000.0 if thawing else 4000.0
            rows.append(
                dict(
                    time=time,
                    state=HEATING_STATE if on else "Uit",
                    P_el=1200.0 if on else 0.0,
                    flow_lpm=FLOW_LPM if on else 0.0,
                    T_supply=30.0 + (heat_w / water_w_per_k if on else 0.0),
                    T_return=30.0,
                    temperature=outdoor_c,
                    compressor_frequency=0.0 if thawing or not on else 50.0,
                    defrost=1.0 if thawing else 0.0,
                )
            )
            time += pd.Timedelta(minutes=1)

    fit = HeatPumpCOPIdentifier(key="heating")._defrost(pd.DataFrame(rows))
    model = HeatPumpCOPModel(
        0.45,
        5.0,
        4.0,
        defrost_max_rate_per_h=fit.max_rate_per_h,
        defrost_half_outdoor_c=fit.half_outdoor_c,
        defrost_width_k=fit.width_k,
        defrost_heat_j=fit.heat_j,
    )

    assert model.defrost_rate_per_h(-4.0) == pytest.approx(1.5, rel=0.02)
    assert model.defrost_rate_per_h(2.0) == pytest.approx(0.75, rel=0.05)
    assert model.defrost_rate_per_h(8.0) < 0.05
    assert fit.heat_j == pytest.approx(4 * 60.0 * 6000.0)
    # Without the coil's temperature, no measured frost share.
    assert fit.frost_coil_c is None
    assert fit.share_outdoor_c == fit.shares == ()
    # Each defrost from its start until its heat is back: its four minutes.
    assert len(fit.thaws) == 2 * 6 + 2 * 3
    assert all(end - start == pd.Timedelta(minutes=4) for start, end in fit.thaws)


def test_the_coils_frost_approach_is_read_outside_the_defrosts():
    """Readings whose COP falls short of a frost-free coil in proportion to
    the share of time it frosts, by a 6 K wider approach where it frosts
    throughout: read back from them, the defrosts' own spans left out."""

    frosting = dataclasses.replace(
        TRUE_COP_MODEL,
        defrost_max_rate_per_h=1.5,
        defrost_half_outdoor_c=1.0,
        defrost_width_k=2.0,
        frost_approach_k=6.0,
    )
    rng = np.random.default_rng(5)
    df = _simulate(rng, HEATING_STATE, t_supply=28.0)
    df["COP_measured"] = frosting.cop(df["T_outdoor"], df["T_supply"])
    # A defrost's span, whose readings are the defrost's, not the coil's.
    start = df["time"].iloc[10]
    df.loc[10:14, "COP_measured"] = 0.5

    frost_k = HeatPumpCOPIdentifier(key="heating")._fit_frost_approach(
        df,
        dataclasses.replace(frosting, frost_approach_k=0.0),
        [(start, start + pd.Timedelta(minutes=20))],
        np.zeros(len(df), dtype=bool),
    )

    assert frost_k == pytest.approx(6.0, rel=0.01)


def test_the_frost_approach_is_read_from_the_readings_whose_coil_frosts():
    """Where the coil's temperature tells, the readings it marks frosted run
    a 6 K wider approach throughout and the rest none, whatever share the
    model's line would give them: read back from the frosted ones alone."""

    rng = np.random.default_rng(6)
    df = _simulate(rng, HEATING_STATE, t_supply=28.0)
    frosted = (df["T_outdoor"] < 2.0).to_numpy()
    frosting = dataclasses.replace(
        TRUE_COP_MODEL, frost_share_outdoor_c=(0.0,), frost_shares=(1.0,)
    )
    df["COP_measured"] = np.where(
        frosted,
        dataclasses.replace(frosting, frost_approach_k=6.0).cop(
            df["T_outdoor"], df["T_supply"]
        ),
        TRUE_COP_MODEL.cop(df["T_outdoor"], df["T_supply"]),
    )
    # A line that puts the frost half way at 5 degC: wrong for these readings.
    model = dataclasses.replace(
        TRUE_COP_MODEL,
        defrost_max_rate_per_h=1.5,
        defrost_half_outdoor_c=5.0,
        defrost_width_k=3.0,
    )

    frost_k = HeatPumpCOPIdentifier(key="heating")._fit_frost_approach(
        df, model, [], frosted
    )

    assert frost_k == pytest.approx(6.0, rel=0.01)


def test_the_frost_share_and_defrost_rate_are_read_from_the_coil():
    """With the coil's temperature: heating runs at -4 degC frosting
    throughout with a defrost every 40 minutes, at 2 degC frosting the first
    two hours with three defrosts, at 8 degC clear. The coil frosts at the
    -6 degC it read before the defrosts, not at the 0-1 degC of a clear one;
    the share each frosts past the start-up and outside the defrosts' spans;
    and the rate whose defrosts over the running minutes are those
    counted."""

    water_w_per_k = (RHO_WATER_KG_PER_L / 60.0) * CP_WATER_J_PER_KG_K * FLOW_LPM
    rows = []
    time = pd.Timestamp("2026-11-20 06:00", tz="UTC")
    runs = (
        ((-4.0, (45, 85, 125, 165, 205, 245), 255),) * 2
        + ((2.0, (45, 85, 125), 135),) * 2
        + ((8.0, (), 0),) * 2
    )

    for outdoor_c, thaws, frosts_until in runs:
        for minute in range(285):
            on = minute < 255
            thawing = on and any(start <= minute < start + 4 for start in thaws)
            heat_w = -2000.0 if thawing else 4000.0
            rows.append(
                dict(
                    time=time,
                    state=HEATING_STATE if on else "Uit",
                    P_el=1200.0 if on else 0.0,
                    flow_lpm=FLOW_LPM if on else 0.0,
                    T_supply=30.0 + (heat_w / water_w_per_k if on else 0.0),
                    T_return=30.0,
                    temperature=outdoor_c,
                    compressor_frequency=0.0 if thawing or not on else 50.0,
                    defrost=1.0 if thawing else 0.0,
                    T_coil=-6.0 if minute < frosts_until else outdoor_c - 3.0 + 4.0,
                )
            )
            time += pd.Timedelta(minutes=1)

    fit = HeatPumpCOPIdentifier(key="heating")._defrost(pd.DataFrame(rows))
    model = HeatPumpCOPModel(
        0.45,
        5.0,
        4.0,
        defrost_max_rate_per_h=fit.max_rate_per_h,
        frost_coil_c=fit.frost_coil_c,
        frost_share_outdoor_c=fit.share_outdoor_c,
        frost_shares=fit.shares,
        defrost_heat_j=fit.heat_j,
    )

    assert fit.frost_coil_c == -6.0
    # Past the 15-min start-up 240 running minutes a run, each defrost's span
    # 5 of them (its 4 and the minute its heat is back): at -4 degC 210 left,
    # all frosting; at 2 degC 225, 105 of them frosting.
    assert model.frost_share(-4.0) == pytest.approx(1.0)
    assert model.frost_share(2.0) == pytest.approx(105 / 225)
    assert model.frost_share(8.0) == 0.0
    running_h = 2 * 240 / 60.0
    assert running_h * sum(
        model.defrost_rate_per_h(t) for t in (-4.0, 2.0, 8.0)
    ) == pytest.approx(2 * 6 + 2 * 3)
    assert model.defrost_rate_per_h(-4.0) == pytest.approx(1.5, rel=0.05)
    assert model.defrost_rate_per_h(8.0) == 0.0


def test_hot_water_defrosts_at_its_own_rate_and_by_its_starts():
    """Heating runs at -4 degC defrost every 40 minutes; hot water runs from
    rest defrost in their start-up at 6 degC, with the coil frosted after it
    but no defrost, and not at 14 degC. Each mode its own rate past the
    start-up - none for hot water - and hot water's starts their chance."""

    water_w_per_k = (RHO_WATER_KG_PER_L / 60.0) * CP_WATER_J_PER_KG_K * FLOW_LPM
    rows = []
    time = pd.Timestamp("2026-11-20 06:00", tz="UTC")
    runs = ((HEATING_STATE, -4.0, (45, 85, 125, 165, 205, 245), 255),) * 2 + (
        (SWW_STATE, 6.0, (12,), 60),
        (SWW_STATE, 14.0, (), 60),
    ) * 3

    for state, outdoor_c, thaws, length in runs:
        for minute in range(length + 30):
            on = minute < length
            thawing = on and any(start <= minute < start + 4 for start in thaws)
            heat_w = -2000.0 if thawing else 4000.0
            rows.append(
                dict(
                    time=time,
                    state=state if on else "Uit",
                    P_el=1200.0 if on else 0.0,
                    flow_lpm=FLOW_LPM if on else 0.0,
                    T_supply=30.0 + (heat_w / water_w_per_k if on else 0.0),
                    T_return=30.0,
                    temperature=outdoor_c,
                    compressor_frequency=0.0 if thawing or not on else 50.0,
                    defrost=1.0 if thawing else 0.0,
                    T_coil=-6.0 if outdoor_c < 10.0 else outdoor_c - 3.0,
                )
            )
            time += pd.Timedelta(minutes=1)

    df = pd.DataFrame(rows)
    heating = HeatPumpCOPIdentifier(key="heating")._defrost(df)
    dhw = HeatPumpCOPIdentifier(key="dhw")._defrost(df)
    model = HeatPumpCOPModel(
        0.45,
        5.0,
        4.0,
        start_defrost_max=dhw.start_max,
        start_defrost_half_outdoor_c=dhw.start_half_outdoor_c,
        start_defrost_width_k=dhw.start_width_k,
    )

    assert heating.max_rate_per_h == pytest.approx(1.5, rel=0.05)
    assert dhw.max_rate_per_h == 0.0
    assert dhw.heat_j == heating.heat_j > 0.0
    assert model.start_defrost_chance(6.0) > 0.95
    assert model.start_defrost_chance(14.0) < 0.05


def test_a_hand_overs_defrosts_are_its_own_chance_not_the_rate():
    """Heating runs hot water hands over: at 4 degC each defrosts 15 or 20
    minutes in, at 12 none; one stopped after 10 minutes tells nothing. The
    long runs from rest defrost twice each, 40 minutes apart, which alone sets
    the rate."""

    water_w_per_k = (RHO_WATER_KG_PER_L / 60.0) * CP_WATER_J_PER_KG_K * FLOW_LPM
    rows = []
    time = pd.Timestamp("2026-11-20 06:00", tz="UTC")
    # (outdoor degC, hot water min, heating min, the defrosts' minutes in it)
    runs = (
        (4.0, 40, 60, (15,)),
        (4.0, 40, 60, (20,)),
        (12.0, 40, 60, ()),
        (12.0, 40, 60, ()),
        (4.0, 40, 10, ()),
    ) * 2 + ((4.0, 0, 120, (60, 100)),) * 3

    for outdoor_c, dhw, heating, thaws in runs:
        for minute in range(dhw + heating + 30):
            on = minute < dhw + heating
            into = minute - dhw
            thawing = on and any(thaw <= into < thaw + 4 for thaw in thaws)
            heat_w = -2000.0 if thawing else 4000.0
            rows.append(
                dict(
                    time=time,
                    state=(SWW_STATE if minute < dhw else HEATING_STATE)
                    if on
                    else "Uit",
                    P_el=1200.0 if on else 0.0,
                    flow_lpm=FLOW_LPM if on else 0.0,
                    T_supply=30.0 + (heat_w / water_w_per_k if on else 0.0),
                    T_return=30.0,
                    temperature=outdoor_c,
                    compressor_frequency=50.0 if on else 0.0,
                    defrost=1.0 if thawing else 0.0,
                    T_coil=-6.0,
                )
            )
            time += pd.Timedelta(minutes=1)

    fit = HeatPumpCOPIdentifier(key="heating")._defrost(pd.DataFrame(rows))
    model = HeatPumpCOPModel(
        0.45,
        5.0,
        4.0,
        start_defrost_max=fit.start_max,
        start_defrost_half_outdoor_c=fit.start_half_outdoor_c,
        start_defrost_width_k=fit.start_width_k,
    )

    assert model.start_defrost_chance(4.0) > 0.95
    assert model.start_defrost_chance(12.0) < 0.05
    assert fit.handover_s == (15 * 60.0, 21 * 60.0)
    # 8 runs of 39 minutes past the hand-over's window and 3 of 105 past the
    # start-up.
    assert fit.max_rate_per_h == pytest.approx(6 / (8 * 0.65 + 3 * 1.75), rel=0.05)


def test_the_compressor_map_is_fitted_outside_the_defrosts():
    """A defrost's reversed heat is no part of the compressor's map: its
    rows and their recovery are left out (see _defrost's thaws), as is the
    run's rise to its top speed, the water lagging it - and hot water's
    readings never count as frosting (see frost_heat_loss)."""

    rng = np.random.default_rng(3)
    df = _simulate(rng, SWW_STATE, t_supply=50.0)
    df["Q_th"] = 6000.0
    df["compressor_frequency"] = 60.0
    df.loc[df.index[:3], ["compressor_frequency", "Q_th"]] = (40.0, 3000.0)
    df.loc[df.index[100:110], "Q_th"] = -2000.0
    thaws = ((df.at[100, "time"], df.at[109, "time"]),)

    readings = HeatPumpCOPIdentifier(key="dhw")._map_readings(
        df, np.ones(len(df), dtype=bool), thaws
    )

    assert len(readings) == len(df) - 13
    assert (readings["heat"] == 6000.0).all()
    assert not readings["frosted"].any()


def test_the_frost_free_fit_leaves_out_the_readings_whose_coil_frosts():
    """Readings below 2 degC whose coil reads frosted draw 15% more power
    than the frost-free coil: with the coil's temperature the fit reads the
    frost-free coil back; without it they pull it off."""

    rng = np.random.default_rng(7)
    df = _simulate(rng, SWW_STATE, t_supply=50.0)
    frosted = df["T_outdoor"] < 2.0
    df.loc[frosted, "P_el"] *= 1.15

    blind = HeatPumpCOPIdentifier(key="dhw").calibrate(df)
    df["T_coil"] = np.where(frosted, -8.0, 3.0)
    identifier = HeatPumpCOPIdentifier(key="dhw")
    # The threshold the defrosts give (see _defrost): these rows have none.
    identifier._defrost = lambda df: DefrostFit(frost_coil_c=-2.0)
    model = identifier.calibrate(df)

    # Within the power noise's reach of the frost-free coil (seeds 7-9:
    # 3.90-4.34 K at 4 K); blind, the approach runs onto its lower bound.
    assert model.eta_carnot == pytest.approx(TRUE_ETA_CARNOT, rel=0.02)
    assert model.delta_t_evap == pytest.approx(TRUE_DELTA_T_EVAP, rel=0.15)
    assert blind.eta_carnot < 0.95 * TRUE_ETA_CARNOT
    assert blind.delta_t_evap < 0.5 * TRUE_DELTA_T_EVAP


def test_the_defrost_rate_levels_off_in_the_frost():
    """At most the controller's defrosts per running hour however cold, half
    of them at the half temperature, fewer as the air warms."""

    model = HeatPumpCOPModel(
        eta_carnot=0.45,
        delta_t_cond=5.0,
        delta_t_evap=4.0,
        defrost_max_rate_per_h=1.5,
        defrost_half_outdoor_c=2.0,
        defrost_width_k=1.0,
        defrost_heat_j=1.8e6,
    )

    assert HeatPumpCOPModel(0.45, 5.0, 4.0).defrost_heat_w(0.0) == 0.0
    assert model.defrost_heat_w(None) == 0.0
    assert model.defrost_rate_per_h(2.0) == pytest.approx(0.75)
    assert model.defrost_rate_per_h(-30.0) == pytest.approx(1.5)
    assert model.defrost_heat_w(-30.0) == pytest.approx(750.0)
    assert model.defrost_rate_per_h(40.0) == pytest.approx(0.0, abs=1e-9)
    assert model.defrost_rate_per_h(0.0) > model.defrost_rate_per_h(4.0)


def test_a_frosting_coil_moves_less_heat_per_turn():
    """Readings whose coil frosts move 20% less heat at the same speed and
    outdoor temperature: the line read on the clear ones alone and the share
    lost on the frosted, and the least heat lowered by that share as often as
    the coil frosts."""

    rng = np.random.default_rng(9)
    line = (800.0, 60.0, -20.0, 3.0)
    speed_hz = rng.uniform(26.0, 60.0, 600)
    T_outdoor = rng.uniform(-4.0, 12.0, 600)
    frosted = (T_outdoor < 2.0) & (rng.random(600) < 0.8)
    heat_w = HeatPumpCOPModel.heat_at_speed_w(line, speed_hz, T_outdoor) * np.where(
        frosted, 0.8, 1.0
    )
    df = pd.DataFrame(
        {
            "time": pd.date_range("2026-11-20", periods=600, freq="5min", tz="UTC"),
            "compressor_frequency": speed_hz,
            "T_outdoor": T_outdoor,
            "T_supply": rng.uniform(25.0, 35.0, 600),
            "Q_th": heat_w + rng.normal(0.0, 30.0, 600),
        }
    )

    # No hot water's readings in the raw data: the floor's map alone.
    fitted, loss, supply_c = HeatPumpCOPIdentifier(key="heating")._fit_speed_heat(
        df.assign(state=HEATING_STATE), df, frosted
    )

    grid_hz, grid_c = np.meshgrid(
        np.linspace(26.0, 60.0, 5), np.linspace(-4.0, 12.0, 5)
    )
    assert HeatPumpCOPModel.heat_at_speed_w(
        fitted, grid_hz, grid_c, supply_c
    ) == pytest.approx(
        HeatPumpCOPModel.heat_at_speed_w(line, grid_hz, grid_c), rel=0.01
    )
    assert loss == pytest.approx(0.2, abs=0.01)

    model = HeatPumpCOPModel(
        0.45,
        5.0,
        4.0,
        speed_heat_w=line,
        frost_heat_loss=0.2,
        held_speed_outdoor_c=(0.0, 10.0),
        held_speed_hz=(35.0, 26.0),
        defrost_max_rate_per_h=1.4,
        frost_share_outdoor_c=(0.0, 4.0),
        frost_shares=(1.0, 0.0),
    )
    clear_w = HeatPumpCOPModel.heat_at_speed_w(
        line, np.interp(2.0, (0.0, 10.0), (35.0, 26.0)), 2.0
    )

    # At 2 degC the coil frosts half the time: a tenth less.
    assert ecodan.least_heat_w(model, 2.0, 0.0) == pytest.approx(0.9 * clear_w)
    assert ecodan.least_heat_w(model, 10.0, 0.0) == pytest.approx(
        HeatPumpCOPModel.heat_at_speed_w(line, 26.0, 10.0)
    )


def test_the_heat_is_read_from_the_water_s_flow():
    """The heat its flow sensor's reading times the flow gain gives (see
    BoilerThermalModel.flow_gain): a COP of the heat the water really took."""

    df = _simulate(np.random.default_rng(5), SWW_STATE, t_supply=50.0)
    identifier = HeatPumpCOPIdentifier(key="dhw")
    raw = identifier.prepare(df)
    identifier.flow_gain = 1.1
    corrected = identifier.prepare(df)

    assert corrected["Q_th"].to_numpy() == pytest.approx(1.1 * raw["Q_th"].to_numpy())
    assert corrected["COP_measured"].to_numpy() == pytest.approx(
        1.1 * raw["COP_measured"].to_numpy()
    )
