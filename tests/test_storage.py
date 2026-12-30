import os

import pytest

from domain.state import State
from infrastructure.repositories import StateRepository
from infrastructure.storage import JsonStorage


def test_a_save_cut_off_leaves_the_old_file_whole(tmp_path, monkeypatch):
    storage = JsonStorage(tmp_path / "state.json")
    storage.save({"plan": "old"})

    def power_failure(fd):
        raise OSError("cut off")

    with monkeypatch.context() as patch:
        patch.setattr(os, "fsync", power_failure)

        with pytest.raises(OSError):
            storage.save({"plan": "new"})

    assert storage.load() == {"plan": "old"}

    storage.save({"plan": "new"})

    assert storage.load() == {"plan": "new"}


def test_a_broken_state_file_starts_a_new_state(tmp_path):
    path = tmp_path / "state.json"
    path.write_text('{"updated": "2026-12-3')

    state = StateRepository(JsonStorage(path)).load()

    assert isinstance(state, State)
    assert state.plan is None
