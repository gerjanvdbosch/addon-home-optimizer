import os
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING

from app.settings import configure_logger, create_repositories, load_settings
from app.state import StateManager
from domain.config import Settings
from features.dataset import DatasetLoader
from infrastructure.influx import InfluxDatabase, InfluxSensorResolver
from infrastructure.loaders import (
    AttributeSeriesLoader,
    AttributeTimeSeriesLoader,
    SumSeriesLoader,
    TimeSeriesLoader,
)
from infrastructure.repositories import ConfigRepository

if TYPE_CHECKING:
    from app.identification import Identification
    from app.optimization import Optimization


@dataclass
class Container:
    """What a job runs with. Every job starts a fresh process (see
    app.worker), so the services only some jobs use are built - and their
    libraries imported - when a job first asks for them: the optimizer's
    pyomo and the modelling libraries took 1.9 of a state update's 5 seconds
    while it used none of them."""

    settings: Settings
    config_repository: ConfigRepository
    state_manager: StateManager
    dataset_loader: DatasetLoader
    models_path: Path

    @cached_property
    def identification(self) -> "Identification":
        from app.identification import Identification
        from features.boiler import BoilerThermalIdentifier
        from features.building import BuildingThermalIdentifier
        from features.cop import HeatPumpCOPIdentifier
        from features.dew_point import DewPointIdentifier
        from features.floor import FloorCircuitIdentifier
        from features.price import PriceIdentifier
        from features.solar import SolarBiasIdentifier

        latitude, longitude = self.settings.latitude, self.settings.longitude

        return Identification(
            loader=self.dataset_loader,
            config_repository=self.config_repository,
            state_manager=self.state_manager,
            path=self.models_path,
            identifiers=[
                BoilerThermalIdentifier(models_path=self.models_path),
                HeatPumpCOPIdentifier(key="dhw"),
                # Space heating runs the compressor at a far lower supply
                # temperature than DHW, so it needs its own fit - one instance
                # per mode is what HeatPumpCOPIdentifier is built for.
                # Registered before the season starts so it calibrates from the
                # first runs rather than from whatever is left when someone
                # remembers. Cooling likewise, with the water as the cold side
                # (see the class docstring).
                HeatPumpCOPIdentifier(key="heating", models_path=self.models_path),
                HeatPumpCOPIdentifier(key="cooling", models_path=self.models_path),
                SolarBiasIdentifier(latitude=latitude, longitude=longitude),
                # The building and its floor circuits next to each other: they
                # load the same data, once (see Identification._prepare).
                BuildingThermalIdentifier(latitude=latitude, longitude=longitude),
                # After the building: it fits against that model's estimate of
                # the floor's mass.
                FloorCircuitIdentifier(
                    latitude=latitude,
                    longitude=longitude,
                    models_path=self.models_path,
                ),
                FloorCircuitIdentifier(
                    latitude=latitude,
                    longitude=longitude,
                    models_path=self.models_path,
                    key="cooling",
                ),
                DewPointIdentifier(),
                # Only where the price is a sensor (see config.Price).
                PriceIdentifier(key="import"),
                PriceIdentifier(key="export"),
            ],
        )

    @cached_property
    def optimization(self) -> "Optimization":
        from app.optimization import Optimization
        from infrastructure.home_assistant import HomeAssistant

        return Optimization(
            loader=self.dataset_loader,
            state_manager=self.state_manager,
            config_repository=self.config_repository,
            models_path=self.models_path,
            # Only the add-on has a Supervisor token; without one (a local run)
            # the client logs its writes instead of sending them.
            home_assistant=HomeAssistant(os.environ.get("SUPERVISOR_TOKEN")),
        )


def create_container() -> Container:
    settings = load_settings()

    configure_logger(settings.log_level)

    influx = InfluxDatabase(settings)
    resolver = InfluxSensorResolver(influx)

    dataset_loader = DatasetLoader(
        loaders=[
            TimeSeriesLoader(influx, resolver),
            SumSeriesLoader(influx, resolver),
            AttributeSeriesLoader(influx, resolver),
            AttributeTimeSeriesLoader(influx, resolver),
        ],
    )

    repositories = create_repositories(settings)
    models_path = settings.data_path / "models"

    return Container(
        settings=settings,
        config_repository=repositories.config,
        state_manager=StateManager(
            loader=dataset_loader,
            state_repository=repositories.state,
            config_repository=repositories.config,
            models_path=models_path,
            latitude=settings.latitude,
            longitude=settings.longitude,
        ),
        dataset_loader=dataset_loader,
        models_path=models_path,
    )
