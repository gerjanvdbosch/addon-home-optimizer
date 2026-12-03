import copy
import functools
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from domain.config import HeatPumpStates
from domain.dynamics import discretize_zoh
from domain.models import BoilerThermalModel
from domain.physics import (
    CP_WATER_J_PER_KG_K,
    RHO_WATER_KG_PER_L,
    lumped_tank_state_space,
    water_j_per_k,
)
from features.boiler import BoilerThermalIdentifier

TRUE_VOLUME_L = 200.0
TRUE_UA_W_PER_K = 2.2
TRUE_Q_IN_NOMINAL_W = 4500.0

DT_SECONDS = 300.0
SAMPLES_PER_DAY = int(24 * 3600 / DT_SECONDS)
N_DAYS = 20

T_AMBIENT_C = 20.0
MEASUREMENT_NOISE_STD_C = 0.05

HEATING_START_SAMPLE = 100  # 08:20
HEATING_DURATION_SAMPLES = 15  # 75 minutes
# Ten hours after the run, a draw takes this much off the whole tank: about
# what the run puts in less a day's standing loss, so the days repeat.
DRAW_SAMPLE = 220
DRAW_C = 18.0
FLOW_LPM = 12.0


def _simulate(rng: np.random.Generator) -> pd.DataFrame:
    """The tank as one node: a daily run heats it at TRUE_Q_IN_NOMINAL_W -
    measured as the flow over the supply's rise, from the run's second reading
    on, as prepare() reads it (the first is the loop's standing water) - it
    cools at TRUE_UA_W_PER_K, and an evening draw takes DRAW_C off it."""

    a_d, b_d = discretize_zoh(
        *lumped_tank_state_space(TRUE_VOLUME_L, TRUE_UA_W_PER_K), DT_SECONDS
    )
    n_samples = N_DAYS * SAMPLES_PER_DAY
    tank_c = np.empty(n_samples)
    boiler_on = np.zeros(n_samples, dtype=bool)
    heat_w = np.zeros(n_samples)
    T = 30.0

    for i in range(n_samples):
        into_run = i % SAMPLES_PER_DAY - HEATING_START_SAMPLE
        boiler_on[i] = 0 <= into_run < HEATING_DURATION_SAMPLES
        heat_w[i] = TRUE_Q_IN_NOMINAL_W if boiler_on[i] and into_run > 0 else 0.0

        if i % SAMPLES_PER_DAY == DRAW_SAMPLE:
            T -= DRAW_C

        tank_c[i] = T
        T = a_d[0, 0] * T + b_d[0, 0] * T_AMBIENT_C + b_d[0, 1] * heat_w[i]

    measured = tank_c + rng.normal(0.0, MEASUREMENT_NOISE_STD_C, size=n_samples)
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    rise_k = TRUE_Q_IN_NOMINAL_W / (
        RHO_WATER_KG_PER_L * CP_WATER_J_PER_KG_K * FLOW_LPM / 60.0
    )

    return pd.DataFrame(
        {
            "time": pd.to_datetime(
                [start + timedelta(seconds=DT_SECONDS * i) for i in range(n_samples)],
                utc=True,
            ),
            "T_ambient": T_AMBIENT_C,
            "T_top": measured,
            "T_bottom": measured,
            "state": np.where(boiler_on, "SWW", "Uit"),
            "flow_lpm": np.where(boiler_on, FLOW_LPM, 0.0),
            "T_return": tank_c,
            "T_supply": tank_c + np.where(boiler_on, rise_k, 0.0),
        }
    )


@functools.cache
def _calibration() -> tuple[BoilerThermalIdentifier, pd.DataFrame]:
    """One calibration, shared: tests take a copy."""

    df = _simulate(np.random.default_rng(42))
    identifier = BoilerThermalIdentifier()
    identifier.volume_l = TRUE_VOLUME_L
    identifier.calibrate(df)

    return identifier, df


def _calibrated() -> tuple[BoilerThermalIdentifier, pd.DataFrame]:
    identifier, df = _calibration()

    return copy.deepcopy(identifier), df


def test_calibrate_recovers_the_tank():
    identifier, _ = _calibrated()
    model = identifier.model

    assert model.ua_w_per_k == pytest.approx(TRUE_UA_W_PER_K, rel=0.1)
    assert model.q_in_steady_w == pytest.approx(TRUE_Q_IN_NOMINAL_W, rel=0.01)
    # Over whole runs, the first reading's standing water included.
    assert model.q_in_nominal_w == pytest.approx(
        TRUE_Q_IN_NOMINAL_W * (HEATING_DURATION_SAMPLES - 1) / HEATING_DURATION_SAMPLES,
        rel=0.01,
    )
    assert model.flow_gain in (None, pytest.approx(1.0, rel=0.02))


def test_validate_scores_the_plan_on_runs_left_out():
    identifier, df = _calibrated()

    metrics = identifier.validate(df)

    assert set(metrics) == {
        "planner_first_step_bias_k",
        "planner_first_step_mae_k",
        "planner_run_end_bias_k",
        "planner_run_end_mae_k",
    }
    assert metrics["planner_run_end_mae_k"] < 0.3


def test_excess_loss_reads_the_draws_and_nothing_at_rest():
    identifier, df = _calibrated()

    prepared = identifier.prepare(df)
    excess = identifier.excess_loss_w(prepared)
    heat_j = excess["excess_loss_w"].fillna(0.0) * DT_SECONDS
    draw = excess["time"].dt.hour * 12 + excess["time"].dt.minute // 5 == DRAW_SAMPLE

    assert heat_j[draw].sum() == pytest.approx(
        N_DAYS * DRAW_C * water_j_per_k(TRUE_VOLUME_L), rel=0.02
    )
    # The rest only the sensors' noise, which a sum telescopes away.
    assert abs(heat_j[~draw].sum()) < 0.02 * heat_j[draw].sum()
    assert excess["excess_loss_w"][prepared["boiler_on"].to_numpy()[:-1]].isna().all()


def test_calibrate_needs_a_rest_after_a_run():
    """Without a rest to read it from, the standing loss is not known, and no
    model is fitted rather than one that guesses it."""

    df = _simulate(np.random.default_rng(1))
    # Up to just past the first run: the tank never settles after it.
    end = HEATING_START_SAMPLE + HEATING_DURATION_SAMPLES + 2

    with pytest.raises(ValueError, match="rest after a tank run"):
        BoilerThermalIdentifier().calibrate(df.iloc[:end])


def test_calorimetric_q_in_ignores_stale_flow_after_shutoff():
    """Regression test for a real finding: this installation's flow sensor does not
    report while idle, so InfluxDB's fill leaves the last active flow reading in
    place for a few buckets after state flips to "Uit" (observed directly: ~14
    L/min minutes after shutoff). q_in_override_w must be NaN (no override) for
    every idle row - including these stale-flow ones - and must match the real,
    time-varying calorimetric power (not a single average) during SWW.
    """

    n = 8
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    time = pd.to_datetime(
        [start + timedelta(seconds=DT_SECONDS * i) for i in range(n)], utc=True
    )

    state = ["Uit", "Uit", "SWW", "SWW", "SWW", "Uit", "Uit", "Uit"]
    # A ramping real heating cycle (rows 2-4): flow and delta-T both increase,
    # so the calorimetric power genuinely varies within the cycle - a single
    # constant Q_in_nominal could never reproduce this.
    flow_lpm = [0.0, 0.0, 10.0, 12.0, 14.0, 14.0, 14.0, 0.0]
    t_supply = [35.0, 35.0, 40.0, 45.0, 48.0, 48.0, 48.0, 35.0]
    t_return = [35.0, 35.0, 35.0, 36.0, 37.0, 48.0, 48.0, 35.0]

    df = pd.DataFrame(
        {
            "time": time,
            "T_ambient": 20.0,
            "T_top": 45.0,
            "T_bottom": 45.0,
            "state": state,
            "flow_lpm": flow_lpm,
            "T_supply": t_supply,
            "T_return": t_return,
        }
    )

    identifier = BoilerThermalIdentifier()
    prepared = identifier.prepare(df)

    # prepare() drops input row 0 (undefined dt_seconds); prepared.iloc[j] is
    # input row j+1.
    q_in_override = prepared["q_in_override_w"].to_numpy()

    # Input row 1 (idle, no flow) -> prepared index 0: no override.
    assert np.isnan(q_in_override[0])

    # Input rows 2-4 (SWW, ramping flow/deltaT) -> prepared indices 1-3: the
    # first row is the loop's standing water coming back (none), then a real,
    # increasing calorimetric power, matching the formula directly.
    assert q_in_override[1] == 0.0
    expected = (1.0 / 60.0) * 4186.0 * np.array([12.0 * 9.0, 14.0 * 11.0])
    assert np.allclose(q_in_override[2:4], expected)
    assert q_in_override[3] > q_in_override[2]  # genuinely time-varying

    # Input rows 5-6 (state="Uit" but flow stale at 14 L/min - the exact
    # real-world artifact) -> prepared indices 4-5: the interval the run stopped
    # in counts its own heat, which with no temperature difference left is none;
    # the idle interval after it is not used at all.
    assert q_in_override[4] == 0.0
    assert np.isnan(q_in_override[5])

    # Input row 7 (idle, flow finally reset to 0) -> prepared index 6: no override.
    assert np.isnan(q_in_override[6])


def test_a_run_handed_over_to_space_heating_stops_on_at_most_its_last_heat():
    """The minute a run hands over to space heating already feeds the floor:
    its hot supply over the floor's cold return is no heat for the tank."""

    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    df = pd.DataFrame(
        {
            "time": pd.to_datetime(
                [start + timedelta(seconds=DT_SECONDS * i) for i in range(6)],
                utc=True,
            ),
            "T_ambient": 20.0,
            "T_top": 45.0,
            "T_bottom": 45.0,
            "state": ["Uit", "SWW", "SWW", "SWW", "Verwarmen", "Verwarmen"],
            "flow_lpm": 14.0,
            "T_supply": [30.0, 40.0, 48.0, 50.0, 50.0, 30.0],
            "T_return": [30.0, 35.0, 40.0, 42.0, 25.0, 25.0],
        }
    )

    q_in_override = BoilerThermalIdentifier().prepare(df)["q_in_override_w"]
    last_run_w = (1.0 / 60.0) * 4186.0 * 14.0 * 8.0

    assert q_in_override.iloc[2] == pytest.approx(last_run_w)
    assert q_in_override.iloc[3] == pytest.approx(last_run_w)


def test_calorimetric_q_in_is_zero_when_supply_has_not_yet_exceeded_return():
    """Regression test for a real finding: right at a heating run's first
    sample, the compressor has just started and the refrigerant has not yet
    warmed the supply water above the tank's own return temperature -
    confirmed on real data, every T_supply<=T_return occurrence in this
    installation's calorimetric data landed exactly at elapsed=0 of its
    heating run. That is a real, valid measurement of "no net heat yet" (Q=0)
    given a real, positive flow reading - not a missing/invalid one that
    should fall back to q_in_nominal_w (the *rest* of the cycle's steady,
    well-measured average, which does not describe this specific instant).
    """

    n = 4
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    time = pd.to_datetime(
        [start + timedelta(seconds=DT_SECONDS * i) for i in range(n)], utc=True
    )

    state = ["Uit", "SWW", "SWW", "SWW"]
    # Row 1: the run's first heating sample - real, positive flow, but supply
    # not yet above return (compressor just started). Row 2 onward: normal
    # ramping calorimetric power.
    flow_lpm = [0.0, 10.0, 12.0, 14.0]
    t_supply = [35.0, 35.0, 40.0, 45.0]
    t_return = [35.0, 36.0, 35.0, 36.0]

    df = pd.DataFrame(
        {
            "time": time,
            "T_ambient": 20.0,
            "T_top": 45.0,
            "T_bottom": 45.0,
            "state": state,
            "flow_lpm": flow_lpm,
            "T_supply": t_supply,
            "T_return": t_return,
        }
    )

    identifier = BoilerThermalIdentifier()
    prepared = identifier.prepare(df)

    q_in_override = prepared["q_in_override_w"].to_numpy()

    # Input row 1 (SWW, T_supply<=T_return, real flow) -> prepared index 0: a
    # real, valid Q=0 measurement, not NaN.
    assert q_in_override[0] == pytest.approx(0.0)

    # Input rows 2-3 (SWW, T_supply>T_return) -> prepared indices 1-2: normal
    # positive calorimetric power, unaffected by the clip.
    assert q_in_override[1] > 0.0
    assert q_in_override[2] > 0.0


def test_flow_reporting_gap_bridges_while_active_but_zeroes_when_idle():
    """Regression test for _bridge_flow_reporting_gaps (mirrors the identical
    fix in HeatPumpCOPIdentifier): a genuine flow_lpm reporting gap (NaN -
    dataset() fetches it with no InfluxDB fill at all) must bridge forward to
    the last reading while state confirms heating is still active - real data
    showed T_supply/T_return rising smoothly through exactly such a gap
    during a DHW ramp-up - but reset to 0 the moment state reports idle
    regardless of how long ago the last reading was, the same real bug found
    for a stale flow reading persisting past a confirmed shutoff.
    """

    df = pd.DataFrame(
        {
            "state": ["SWW", "SWW", "SWW", "Uit"],
            "flow_lpm": [12.0, np.nan, 12.0, np.nan],
        }
    )

    identifier = BoilerThermalIdentifier()
    bridged = identifier._bridge_flow_reporting_gaps(df)

    assert bridged["flow_lpm"].iloc[1] == pytest.approx(12.0)
    assert bridged["flow_lpm"].iloc[3] == 0.0


def test_a_defrost_takes_its_heat_from_the_tank():
    """Supply below return in a defrost is heat the reversed cycle took from
    the water, so from the tank (real data, 31 Oct 2026: 13.5 over 18.5 degC
    at 14 L/min): negative, not clipped to zero as at a run's first sample."""

    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    df = pd.DataFrame(
        {
            "time": pd.to_datetime(
                [start + timedelta(seconds=DT_SECONDS * i) for i in range(3)],
                utc=True,
            ),
            "T_ambient": 20.0,
            "T_top": 30.0,
            "T_bottom": 30.0,
            "state": "SWW",
            "flow_lpm": 14.0,
            "T_supply": [13.5, 13.5, 13.5],
            "T_return": 18.5,
            "defrost": [0.0, 1.0, 0.0],
        }
    )

    q_in_override = BoilerThermalIdentifier().prepare(df)["q_in_override_w"]

    assert q_in_override.tolist() == pytest.approx(
        [-RHO_WATER_KG_PER_L * CP_WATER_J_PER_KG_K * 14.0 / 60.0 * 5.0, 0.0]
    )


def _single_node_runs(
    start_delay_s: float, state_before: str = HeatPumpStates().off
) -> tuple[BoilerThermalModel, pd.DataFrame]:
    """Four 45-minute heating runs whose tank average follows the single-node
    planning model (constant q_in_nominal_w while on) exactly, except that the
    tank only starts warming `start_delay_s` into each run; the heat pump in
    `state_before` until each run."""

    model = BoilerThermalModel(
        volume_l=TRUE_VOLUME_L,
        ua_w_per_k=TRUE_UA_W_PER_K,
        q_in_nominal_w=TRUE_Q_IN_NOMINAL_W,
    )
    a, b = lumped_tank_state_space(model.volume_l, model.ua_w_per_k)
    a_d, b_d = discretize_zoh(a, b, DT_SECONDS)

    idle_before, run_length, idle_after = 20, 9, 31
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    rows = []

    for _ in range(4):
        T = 30.0
        for i in range(idle_before + run_length + idle_after):
            on = idle_before <= i < idle_before + run_length
            seconds_into_run = (i - idle_before) * DT_SECONDS
            heating_fraction = (
                min(max(seconds_into_run + DT_SECONDS - start_delay_s, 0.0), DT_SECONDS)
                / DT_SECONDS
                if on
                else 0.0
            )
            rows.append(
                {
                    "time": start + timedelta(seconds=len(rows) * DT_SECONDS),
                    "T_top": T,
                    "T_bottom": T,
                    "T_ambient": T_AMBIENT_C,
                    "boiler_on": on,
                    "state": HeatPumpStates().dhw if on else state_before,
                    # The heat that really went in, as the calorimetry measures it.
                    "q_in_override_w": (
                        model.q_in_nominal_w * heating_fraction if on else np.nan
                    ),
                }
            )
            T = (
                a_d[0, 0] * T
                + b_d[0, 0] * T_AMBIENT_C
                + b_d[0, 1] * model.q_in_nominal_w * heating_fraction
            )

    return model, pd.DataFrame(rows)


def test_planner_run_errors_are_zero_when_the_tank_follows_the_planning_model():
    model, df = _single_node_runs(start_delay_s=0.0)

    identifier = BoilerThermalIdentifier()
    identifier.model = model
    first_step_errors, run_end_errors = identifier._planner_run_errors(df)

    assert first_step_errors.size == 4
    assert run_end_errors.size == 4
    # The heat balance sums the standing loss per step rather than integrating
    # it exactly: a few hundredths of a kelvin.
    assert first_step_errors == pytest.approx(0.0, abs=0.02)
    assert run_end_errors == pytest.approx(0.0, abs=1e-9)


def test_planner_run_errors_show_a_tank_that_warms_later_than_planned():
    """Real runs warm the tank only ~15 minutes in, while the planning model
    heats from the first minute - planned minus measured must then come out
    positive, after the first step and at the end of the run alike."""

    model, df = _single_node_runs(start_delay_s=900.0)

    identifier = BoilerThermalIdentifier()
    identifier.model = model
    first_step_errors, run_end_errors = identifier._planner_run_errors(df)

    assert (first_step_errors > 1.0).all()
    assert (run_end_errors > 1.0).all()


def test_planner_run_errors_ramp_only_a_run_the_compressor_starts_for():
    """As the plan: a run the zone hands over is at speed, one from off rises
    to its heat over the ramp - here the tank heats at full rate from the
    first minute, so only the hand-over replays it."""

    errors = {}

    for state in (HeatPumpStates().heating, HeatPumpStates().off):
        model, df = _single_node_runs(start_delay_s=0.0, state_before=state)
        model.q_in_ramp_seconds = 600.0
        identifier = BoilerThermalIdentifier()
        identifier.model = model
        errors[state] = identifier._planner_run_errors(df)[1]

    assert errors[HeatPumpStates().heating] == pytest.approx(0.0, abs=1e-9)
    assert (errors[HeatPumpStates().off] < -0.5).all()


def _ramp_frame(
    runs: int, steady_w: float, ramp_seconds: float, run_minutes: int = 40
) -> pd.DataFrame:
    """Runs whose calorimetric heat rises linearly to `steady_w` over
    `ramp_seconds`, the way a modulating compressor comes up to speed, as the
    dataset holds it: each reading the mean over its 5 minutes."""

    rows = []
    time = pd.Timestamp("2026-01-01", tz="UTC")

    for _ in range(runs):
        for minute in range(0, run_minutes + 30, 5):
            on = minute < run_minutes
            seconds = minute * 60.0 + np.arange(300)
            rows.append(
                {
                    "time": time + pd.Timedelta(minutes=minute),
                    "boiler_on": on,
                    "booster_on": False,
                    "q_in_override_w": (
                        steady_w * float(np.minimum(1.0, seconds / ramp_seconds).mean())
                        if on
                        else np.nan
                    ),
                }
            )

        time += pd.Timedelta(minutes=run_minutes + 30)

    return pd.DataFrame(rows)


def test_identify_heat_input_ramp_recovers_a_known_ramp():
    """The ramp is read off the energy it costs, so a linear rise to full
    output is recovered from the shortfall it leaves behind - from readings
    that are means over their interval, summed as such."""

    identifier = BoilerThermalIdentifier()

    steady_w, ramp_seconds = identifier._identify_heat_input_ramp(
        _ramp_frame(runs=12, steady_w=6000.0, ramp_seconds=800.0)
    )

    assert steady_w == pytest.approx(6000.0, rel=0.01)
    assert ramp_seconds == pytest.approx(800.0, rel=0.02)


def test_a_defrost_leaves_the_start_up_out_and_shows_its_restart():
    """A defrost 15 minutes into a run stops the compressor, takes heat from
    the tank and is followed by a rise of its own: that run shows no start-up
    (its window holds the defrost), and its shortfall after the defrost -
    steady heat times half the 400 s rise - is read from where it ended."""

    minutes = np.arange(-1, 70)
    seconds = minutes * 60.0 + 30.0
    after = seconds - 18 * 60.0
    defrost = (minutes >= 15) & (minutes < 18)
    heat_w = np.where(
        minutes < 15,
        6000.0 * np.minimum(1.0, seconds / 800.0),
        np.where(defrost, -3000.0, 6000.0 * np.minimum(1.0, after / 400.0)),
    )
    frame = pd.DataFrame(
        {
            "time": pd.Timestamp("2026-10-31", tz="UTC")
            + pd.to_timedelta(minutes, unit="min"),
            "boiler_on": minutes >= 0,
            "booster_on": False,
            "q_in_override_w": heat_w,
            "defrost": defrost.astype(float),
        }
    )

    _, started, restarted = BoilerThermalIdentifier()._ramp_runs(frame)

    assert started == []
    assert restarted == [(1, 6000.0, pytest.approx(6000.0 * 200.0, rel=0.05))]


def test_identify_heat_input_ramp_needs_enough_runs():
    """Below MIN_RAMP_RUNS there is no median to take, and planning keeps its
    single constant; from two runs on the ramp is read. The frame's first run
    does not count: its start is not in the data."""

    identifier = BoilerThermalIdentifier()

    assert identifier._identify_heat_input_ramp(
        _ramp_frame(runs=2, steady_w=6000.0, ramp_seconds=600.0)
    ) == (None, None)
    assert identifier._identify_heat_input_ramp(
        _ramp_frame(runs=3, steady_w=6000.0, ramp_seconds=600.0)
    )[1] == pytest.approx(600.0, rel=0.02)


def test_standing_loss_is_read_from_the_rest_after_runs():
    """Runs that leave the tank mixed, then hours at rest before the next one:
    the heat it holds cools at the simulated loss, read through sensors on the
    0.5 K grid; a draw ends the rest it falls in."""

    ua = 3.0
    identifier = BoilerThermalIdentifier()
    a_d, b_d = discretize_zoh(*lumped_tank_state_space(TRUE_VOLUME_L, ua), DT_SECONDS)
    run_steps, rest_steps = 10, int(6 * 3600 / DT_SECONDS)
    rng = np.random.default_rng(0)
    # A reading before the first run: a run's heat balance needs the tank
    # before it.
    start = datetime(2026, 9, 1, tzinfo=timezone.utc)
    rows = [(start - timedelta(seconds=DT_SECONDS), 40.0, 40.0, False)]

    for _ in range(30):
        heat_c = rng.uniform(45.0, 55.0)

        for k in range(run_steps + rest_steps):
            on = k < run_steps
            rows.append((start, heat_c, heat_c, on))
            start += timedelta(seconds=DT_SECONDS)

            if not on:
                heat_c = a_d[0, 0] * heat_c + b_d[0, 0] * T_AMBIENT_C

    df = pd.DataFrame(rows, columns=["time", "T_top", "T_bottom", "boiler_on"])
    df[["T_top", "T_bottom"]] = (df[["T_top", "T_bottom"]] * 2).round() / 2
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df["T_ambient"] = T_AMBIENT_C
    df["booster_on"] = False
    df["dt_seconds"] = DT_SECONDS

    found, _ = identifier._identify_standing_loss(df)

    assert found == pytest.approx(ua, rel=0.05)

    # A draw an hour into every rest: only the hour before it is at rest.
    drawn = df.copy()
    rest = (~drawn["boiler_on"]).astype(int)
    minutes_at_rest = rest.groupby((rest == 0).cumsum()).cumsum()
    drawn.loc[minutes_at_rest >= int(3600 / DT_SECONDS), "T_bottom"] -= 5.0

    assert identifier._identify_standing_loss(drawn)[0] == pytest.approx(ua, rel=0.2)
