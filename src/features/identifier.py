import logging
from abc import abstractmethod
from dataclasses import fields, is_dataclass
from pathlib import Path
from typing import Generic, TypeVar

import numpy as np
import pandas as pd
from joblib import dump, load

from domain.config import Config
from domain.dataset import DatasetDefinition
from infrastructure.storage import replacing

logger = logging.getLogger(__name__)

SystemModel = TypeVar("SystemModel")


class SystemIdentifier(Generic[SystemModel]):
    def __init__(self) -> None:
        self.model: SystemModel | None = None

    @property
    @abstractmethod
    def name(self) -> str: ...

    @property
    @abstractmethod
    def label(self) -> str: ...

    @property
    @abstractmethod
    def unit(self) -> str: ...

    @abstractmethod
    def calibrate(self, df: pd.DataFrame) -> SystemModel: ...

    @abstractmethod
    def validate(self, df: pd.DataFrame) -> dict[str, float]: ...

    @abstractmethod
    def dataset(self, config: Config) -> DatasetDefinition: ...

    def get_model(self, dt_hours: float = 0.25) -> SystemModel:
        if self.model is None:
            raise RuntimeError(f"Model {self.name} not calibrated")

        if hasattr(self.model, "model_copy"):
            return self.model.model_copy(update={"dt_hours": dt_hours})

        return self.model

    def save(self, path: Path) -> None:
        if self.model is None:
            raise RuntimeError(f"Model {self.name} not calibrated")

        with replacing(path / f"{self.name}.joblib") as file:
            dump(self.model, file)

    def load(self, path: Path) -> None:
        target_file = path / f"{self.name}.joblib"

        if not target_file.exists():
            logger.warning(f"Model {self.name} not calibrated")
            return

        # A model saved by an older version names a class since renamed or
        # moved, or lacks a field since added without a default: as good as
        # none until recalibrated, rather than failing every job that loads it.
        # So is a broken file, which fails in as many ways as it can be broken:
        # raised here, the calibration that replaces it would fail on it too.
        try:
            model = load(target_file)

            if is_dataclass(model):
                for field in fields(model):
                    getattr(model, field.name)

            self.model = model
        except Exception as error:
            logger.warning(
                "Model %s is from an older version or broken (%r) - recalibrate it",
                self.name,
                error,
            )

    @staticmethod
    def _parameter_std_errors(fit_result) -> np.ndarray:
        """Standard errors from a scipy.optimize.least_squares result's own
        Jacobian - shared by any subclass identifying parameters this way
        (see BoilerThermalIdentifier and HeatPumpCOPIdentifier), so a
        parameter pinned at a bound or otherwise poorly determined by the
        data can be reported rather than presented as a precise value.
        """

        degrees_of_freedom = max(len(fit_result.fun) - len(fit_result.x), 1)
        residual_variance = float(np.sum(fit_result.fun**2) / degrees_of_freedom)

        try:
            covariance = residual_variance * np.linalg.inv(
                fit_result.jac.T @ fit_result.jac
            )
            return np.sqrt(np.diag(covariance))
        except np.linalg.LinAlgError:
            return np.full(len(fit_result.x), np.nan)

    @staticmethod
    def _forward_jacobian(
        residuals, x: np.ndarray, lower: np.ndarray, upper: np.ndarray
    ) -> np.ndarray:
        """scipy.optimize.least_squares' own '2-point' Jacobian - the same
        step, turned or shortened at a bound the same way - from one call of
        `residuals` with every perturbed point along a leading axis: for a
        model that is one long recursion, one pass instead of one per
        parameter."""

        step = (
            np.sqrt(np.finfo(float).eps)
            * np.where(x >= 0.0, 1.0, -1.0)
            * np.maximum(1.0, np.abs(x))
        )
        below, above = x - lower, upper - x
        fits = np.abs(step) <= np.maximum(below, above)
        outside = (x + step < lower) | (x + step > upper)
        step = np.where(outside & fits, -step, step)
        step = np.where(fits, step, np.where(above >= below, above, -below))

        values = residuals(np.vstack([x, x + np.diag(step)]))

        return ((values[1:] - values[0]) / ((x + step) - x)[:, None]).T
