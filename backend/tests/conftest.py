import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    """Client backed by the real saved model and results (trained models go to a temp dir)."""
    settings = Settings(models_dir=tmp_path_factory.mktemp("models"))
    with TestClient(create_app(settings)) as test_client:
        yield test_client


@pytest.fixture
def empty_client(tmp_path):
    """Client whose artifacts directory has no model and no results."""
    with TestClient(create_app(Settings(artifacts_dir=tmp_path))) as test_client:
        yield test_client
