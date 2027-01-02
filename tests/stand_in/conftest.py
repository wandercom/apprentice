import pytest
from stand_in_helpers import gate_at


@pytest.fixture
def gate(tmp_path):
    return gate_at(tmp_path / "record.jsonl")
