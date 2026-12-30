import socket

import pytest
import requests

from domain.config import Settings
from infrastructure.influx import InfluxDatabase


def test_a_database_that_never_answers_fails_the_query(monkeypatch):
    monkeypatch.setattr(InfluxDatabase, "TIMEOUT_S", 0.05)

    # Takes the connection, and says nothing.
    with socket.create_server(("127.0.0.1", 0)) as server:
        database = InfluxDatabase(
            Settings(
                influx_host="127.0.0.1",
                influx_port=server.getsockname()[1],
                latitude=52.0,
                longitude=5.0,
            )
        )

        with pytest.raises(requests.exceptions.Timeout):
            database.query("SHOW MEASUREMENTS")
