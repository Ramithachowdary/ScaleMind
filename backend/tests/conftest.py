import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


@pytest.fixture(scope="module")
def client():
    """Client backed by the real saved model and results."""
    with TestClient(create_app(Settings())) as test_client:
        yield test_client


@pytest.fixture
def empty_client(tmp_path):
    """Client whose artifacts directory has no model and no results."""
    with TestClient(create_app(Settings(artifacts_dir=tmp_path))) as test_client:
        yield test_client
