from unittest.mock import patch

import pytest

from app.config import load_settings
from app.model_adapter import create_groq_client

def test_load_settings(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setenv("GROQ_MODEL", "test-model")

    with patch("app.config.load_dotenv"):
        settings = load_settings()

    assert settings.groq_api_key == "test-key"
    assert settings.groq_model == "test-model"


@pytest.mark.parametrize(
    "variable",
    ["GROQ_API_KEY", "GROQ_MODEL"],
)
@pytest.mark.parametrize(
    "value",
    [None, "", "   "],
)
def test_invalid_settings(monkeypatch, variable, value):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setenv("GROQ_MODEL", "test-model")

    if value is None:
        monkeypatch.delenv(variable)
    else:
        monkeypatch.setenv(variable, value)

    with patch("app.config.load_dotenv"):
        with pytest.raises(ValueError, match=variable):
            load_settings()

def test_settings_repr_hides_api_key(monkeypatch):
    monkeypatch.setenv(
        "GROQ_API_KEY",
        "sensitive-test-key",
    )
    monkeypatch.setenv("GROQ_MODEL", "test-model")

    with patch("app.config.load_dotenv"):
        settings = load_settings()

    assert "sensitive-test-key" not in repr(settings)

def test_create_groq_client(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setenv("GROQ_MODEL", "test-model")

    with patch("app.config.load_dotenv"):
        settings = load_settings()

    with patch("app.model_adapter.Groq") as groq:
        client = create_groq_client(settings)

    groq.assert_called_once_with(
        api_key="test-key",
        timeout=30.0,
        max_retries=0,
    )

    assert client is groq.return_value
