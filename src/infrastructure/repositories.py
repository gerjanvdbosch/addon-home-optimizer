import logging

from domain.config import Config
from domain.state import State
from infrastructure.storage import JsonStorage


class ConfigRepository:
    def __init__(self, storage: JsonStorage):
        self.storage = storage

    def save(self, config: Config) -> None:
        self.storage.save(config)

    def load(self) -> Config:
        data = self.storage.load()

        if not data:
            raise Exception("No config found, run update first")

        return Config.model_validate(data)


class StateRepository:
    def __init__(self, storage: JsonStorage):
        self.storage = storage

    def save(self, state: State) -> None:
        self.storage.save(state)

    def load(self) -> State:
        # Not JSON either (a ValueError, as pydantic's ValidationError is): the
        # next update fills a new state, where failing would fail every job.
        try:
            return State.model_validate(self.storage.load())
        except ValueError as e:
            logging.warning("Invalid state: %s", e)

            return State()
