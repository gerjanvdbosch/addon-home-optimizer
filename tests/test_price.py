from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from app.optimization import Optimization
from app.state import StateManager
from domain.config import PricesConfig
from domain.sensors import SensorReference
from domain.state import SeriesPoint, State
from features.price import (
    PRICE_PERIOD,
    PriceIdentifier,
    on_quarters,
    predict_price,
    wind_capacity_factor,
)
from infrastructure.repositories import StateRepository
from infrastructure.storage import JsonStorage

START = datetime(2026, 8, 31, 22, 0, tzinfo=UTC)  # local midnight, a Monday
DAYS = 42
SOLAR_EUR_PER_KWH_PER_KW = -0.02
WIND_EUR_PER_KWH = -0.10


def _prices(times: pd.DatetimeIndex, solar_kw: np.ndarray, wind_kmh: np.ndarray):
    """A clock-driven price - an evening peak, cheaper weekends - lowered by
    sun and wind, as the model assumes."""

    local = times.tz_convert("Europe/Amsterdam")
    hour = np.asarray(local.hour + local.minute / 60)
    clock = 0.22 + 0.08 * np.exp(-(((hour - 18.5) / 1.5) ** 2))
    weekend = np.where(np.asarray(local.day_of_week) >= 5, -0.03, 0.0)

    return (
        clock
        + weekend
        + SOLAR_EUR_PER_KWH_PER_KW * solar_kw
        + WIND_EUR_PER_KWH * wind_capacity_factor(wind_kmh)
    )


@pytest.fixture(scope="module")
def history() -> pd.DataFrame:
    """Six weeks as the joined snapshots come in: each quarter hour published
    two hours ahead, with a sunny or dull, calm or windy day at random."""

    rng = np.random.default_rng(1)
    times = pd.date_range(START, periods=DAYS * 96, freq="15min")
    hour = np.asarray(times.tz_convert("Europe/Amsterdam").hour)
    day = np.arange(len(times)) // 96
    sun = rng.uniform(0.0, 3.0, DAYS)[day] * np.clip(
        np.sin((hour - 7) / 12 * np.pi), 0, 1
    )
    wind = rng.uniform(0.0, 40.0, DAYS)[day]
    price = _prices(times, sun, wind) + rng.normal(0.0, 0.005, len(times))

    return pd.DataFrame(
        {
            "time": times - pd.Timedelta(hours=2),
            "target_time": times,
            "price": price,
            "p50": sun * 1000.0,
            "wind_speed": wind,
        }
    )


@pytest.fixture(scope="module")
def identifier(history: pd.DataFrame) -> PriceIdentifier:
    identifier = PriceIdentifier()
    identifier.calibrate(history)

    return identifier


def test_turbines_give_nothing_in_a_calm_and_all_in_a_gale():
    factor = wind_capacity_factor(np.array([0.0, 5.0, 15.0, 30.0, 60.0]))

    assert factor[0] == factor[1] == 0.0
    assert np.all(np.diff(factor) >= 0.0)
    assert factor[-1] == 1.0


def test_a_published_price_holds_over_its_period_only():
    """An hourly price over its four quarter hours; the last of quarter-hour
    prices over its own quarter hour only."""

    times = [START + timedelta(minutes=15 * i) for i in range(5)]
    hourly = pd.Series([0.20], index=pd.DatetimeIndex([START]))
    quarterly = pd.Series([0.20, 0.25], index=pd.DatetimeIndex(times[:2]))

    hourly_values = on_quarters(hourly, times, PRICE_PERIOD)
    quarterly_values = on_quarters(quarterly, times, PRICE_PERIOD)

    assert hourly_values[:4].tolist() == [0.20] * 4
    assert np.isnan(hourly_values[4])
    assert quarterly_values[:2].tolist() == [0.20, 0.25]
    assert np.isnan(quarterly_values[2:]).all()


def test_sun_and_wind_are_found_as_they_lower_the_price(identifier):
    model = identifier.get_model()

    assert model.solar_eur_per_kwh_per_kw == pytest.approx(
        SOLAR_EUR_PER_KWH_PER_KW, rel=0.2
    )
    assert model.wind_eur_per_kwh == pytest.approx(WIND_EUR_PER_KWH, rel=0.2)


def test_the_forecast_beats_the_medians_and_yesterday(identifier, history):
    metrics = identifier.validate(history)

    assert metrics["mae"] < metrics["median_mae"]
    assert metrics["mae"] < metrics["day_earlier_mae"]


def test_the_history_starts_at_the_first_price(identifier, history):
    """Weather known from before the first price is none to fit on."""

    late = history.assign(price=history["price"].where(history.index >= 96))

    assert identifier.prepare(late).index[0] == START + timedelta(days=1)


def test_unknown_weather_leaves_the_typical_price(identifier):
    model = identifier.get_model()
    # Monday local noon: a weekday.
    noon = [START + timedelta(days=DAYS, hours=12)]

    price = predict_price(model, noon, np.array([np.nan]), np.array([np.nan]))

    assert price[0] == model.price_profile[0, 48]


def test_a_public_holiday_is_priced_as_a_day_off(identifier):
    model = identifier.get_model()
    # Noon on New Year's Day and the Friday after it, then on Easter Monday and
    # the Monday after it.
    noon = pd.DatetimeIndex(
        ["2027-01-01 12:00", "2027-01-08 12:00", "2027-03-29 12:00", "2027-04-05 12:00"]
    ).tz_localize("Europe/Amsterdam")

    price = predict_price(model, noon, np.full(4, np.nan), np.full(4, np.nan))

    assert price.tolist() == model.price_profile[[1, 0, 1, 0], 48].tolist()


def test_import_and_export_each_take_a_price_sensor():
    """Dynamic, they follow the market price apart: the import with tax and
    margin, the export without."""

    prices = PricesConfig.model_validate(
        {"import": ["sensor.import_prices", "price"], "export": "sensor.export_prices"}
    )

    assert prices.import_ == SensorReference(
        entity_id="sensor.import_prices", attribute="price"
    )
    assert prices.export == SensorReference(entity_id="sensor.export_prices")


class _Published:
    """Today's prices published, tomorrow's not yet."""

    def __init__(self, times: list[datetime], prices: list[float]) -> None:
        self.frame = pd.DataFrame({"time": times, "price": prices})

    def load(self, dataset, start, end) -> pd.DataFrame:
        return self.frame


def _sensor_price(
    models_path: Path,
    times: list[datetime],
    published: int,
    state: State,
    attribute: str | None = "price",
) -> tuple[float, ...]:
    optimization = Optimization(
        loader=_Published(times[:published], [0.30] * published),  # type: ignore[arg-type]
        state_manager=None,  # type: ignore[arg-type]
        config_repository=None,  # type: ignore[arg-type]
        models_path=models_path,
        home_assistant=None,  # type: ignore[arg-type]
    )

    return optimization._price(
        "import",
        SensorReference(entity_id="sensor.prices", attribute=attribute),
        state,
        times,
    )


def _weather(times: list[datetime]) -> State:
    """Half a kW of sun and 20 km/h of wind throughout."""

    state = State()
    state.forecast.solcast.p50 = [SeriesPoint(time=t, value=500.0) for t in times]
    state.forecast.open_meteo.wind_speed = [
        SeriesPoint(time=t, value=20.0) for t in times
    ]

    return state


def test_steps_not_published_are_forecast(identifier, tmp_path):
    """Today's prices published, tomorrow's not yet."""

    times = [START + timedelta(days=DAYS, minutes=15 * i) for i in range(8)]
    identifier.save(tmp_path)

    prices = _sensor_price(tmp_path, times, 4, _weather(times))

    assert prices[:4] == (0.30,) * 4
    assert prices[4:] == tuple(
        predict_price(
            identifier.get_model(),
            times,
            np.full(8, 0.5),
            np.full(8, 20.0),
            np.array([0.30] * 4 + [np.nan] * 4),
        )[4:].tolist()
    )


def test_the_level_of_a_dear_spell_lasts_into_the_next_day(history):
    """Whole days dearer for days on end, half of it left each next day: the
    forecast takes that half over from the day published last."""

    rng = np.random.default_rng(2)
    level = np.zeros(DAYS)

    for d in range(1, DAYS):
        level[d] = 0.5 * level[d - 1] + rng.normal(0.0, 0.03)

    identifier = PriceIdentifier()
    model = identifier.calibrate(
        history.assign(price=history["price"] + np.repeat(level, 96))
    )
    times = [START + timedelta(days=DAYS, minutes=15 * i) for i in range(192)]
    unknown = np.full(192, np.nan)
    typical = predict_price(model, times, unknown, unknown)
    published = np.where(np.arange(192) < 96, typical + 0.10, np.nan)

    assert model.level_persistence == pytest.approx(0.5, abs=0.25)
    assert predict_price(model, times, unknown, unknown, published)[
        96:
    ] == pytest.approx(typical[96:] + 0.10 * model.level_persistence)


def test_the_shape_of_a_day_returns_in_the_next(history):
    """An evening peak off its usual height for days on end, half of it left
    each next day: the forecast takes that half over, at its own hours."""

    rng = np.random.default_rng(3)
    height = np.zeros(DAYS)

    for d in range(1, DAYS):
        height[d] = 0.5 * height[d - 1] + rng.normal(0.0, 0.1)

    # A swing over the day with no mean of its own, so no level.
    swing = np.sin(2.0 * np.pi * np.arange(96) / 96)
    model = PriceIdentifier().calibrate(
        history.assign(price=history["price"] + np.outer(height, swing).ravel())
    )
    times = [START + timedelta(days=DAYS, minutes=15 * i) for i in range(192)]
    unknown = np.full(192, np.nan)
    typical = predict_price(model, times, unknown, unknown)
    published = np.append(typical[:96] + 0.10 * swing, np.full(96, np.nan))

    assert model.shape_persistence == pytest.approx(0.5, abs=0.25)
    assert predict_price(model, times, unknown, unknown, published)[
        96:
    ] == pytest.approx(typical[96:] + 0.10 * swing * model.shape_persistence)


def test_without_a_forecast_the_published_mean_stands_in(tmp_path):
    times = [START + timedelta(minutes=15 * i) for i in range(8)]

    assert _sensor_price(tmp_path, times, 4, State()) == pytest.approx((0.30,) * 8)


def test_a_sensor_without_its_price_list_leaves_flat_prices(tmp_path):
    times = [START + timedelta(minutes=15 * i) for i in range(4)]

    assert _sensor_price(tmp_path, times, 4, State(), attribute=None) == ()


@pytest.mark.parametrize("quarters_gone_by", [0, 40])
def test_todays_prices_gone_by_are_saved_before_the_plans(tmp_path, quarters_gone_by):
    """From local midnight as published, then as the plan took them - also on
    the day's first plan."""

    midnight = datetime(2026, 12, 28, 23, 0, tzinfo=UTC)
    day = [midnight + timedelta(minutes=15 * i) for i in range(96)]
    published = [0.20 + 0.001 * i for i in range(96)]
    manager = StateManager(
        loader=None,  # type: ignore[arg-type]
        state_repository=StateRepository(JsonStorage(tmp_path / "state.json")),
        config_repository=None,  # type: ignore[arg-type]
        models_path=tmp_path,
        latitude=52.0,
        longitude=5.0,
    )
    optimization = Optimization(
        loader=_Published(day, published),  # type: ignore[arg-type]
        state_manager=manager,
        config_repository=None,  # type: ignore[arg-type]
        models_path=tmp_path,
        home_assistant=None,  # type: ignore[arg-type]
    )
    sensor = SensorReference(entity_id="sensor.prices", attribute="price")
    config = SimpleNamespace(prices=SimpleNamespace(import_=sensor, export=0.05))
    ahead = day[quarters_gone_by:]

    optimization._save_prices(
        config,  # type: ignore[arg-type]
        State(),
        ahead,
        (0.30,) * len(ahead),
        (0.05,) * len(ahead),
    )

    prices = manager.load().prices
    assert [p.time for p in prices.import_] == day
    assert [p.value for p in prices.import_] == pytest.approx(
        published[:quarters_gone_by] + [0.30] * len(ahead)
    )
    assert [p.value for p in prices.export] == [0.05] * 96
    assert prices.forecast_from is None


def test_the_prices_are_forecast_from_the_last_one_published(tmp_path):
    midnight = datetime(2026, 12, 28, 23, 0, tzinfo=UTC)
    times = [midnight + timedelta(minutes=15 * i) for i in range(192)]
    saved = {}
    optimization = Optimization(
        loader=_Published(times[:96], [0.30] * 96),  # type: ignore[arg-type]
        state_manager=SimpleNamespace(  # type: ignore[arg-type]
            update_prices=lambda *prices: saved.update(forecast_from=prices[3])
        ),
        config_repository=None,  # type: ignore[arg-type]
        models_path=tmp_path,
        home_assistant=None,  # type: ignore[arg-type]
    )
    sensor = SensorReference(entity_id="sensor.prices", attribute="price")

    for price, expected in ((sensor, times[96]), (0.25, None)):
        config = SimpleNamespace(prices=SimpleNamespace(import_=price, export=0.05))
        optimization._save_prices(
            config,  # type: ignore[arg-type]
            State(),
            times,
            (0.30,) * 192,
            (0.05,) * 192,
        )

        assert saved["forecast_from"] == expected


def test_the_plans_export_price_is_at_most_the_import():
    """A bonus on solar lifts it over the import; the rest is kept, also
    where neither has published anything."""

    assert Optimization._at_most_import((0.26, 0.05), (0.24, 0.24)) == (0.24, 0.05)
    assert Optimization._at_most_import((0.26, 0.05), ()) == (0.23, 0.05)
    assert Optimization._at_most_import((), (0.24, 0.24)) == ()
