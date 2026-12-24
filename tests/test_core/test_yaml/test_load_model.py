import pytest

from deepteam.cli.model_callback import load_model


def test_local_provider_uses_model_from_spec():
    model = load_model(
        {
            "provider": "local",
            "model": "llama3",
            "base_url": "http://localhost:11434/v1",
            "api_key": "test-key",
        }
    )

    # deepeval 4.x exposes `name`, older releases `model_name`
    assert (getattr(model, "name", None) or model.model_name) == "llama3"


def test_azure_provider_uses_model_and_api_version_from_spec():
    model = load_model(
        {
            "provider": "azure",
            "model": "gpt-4.1",
            "deployment_name": "test-deployment",
            "api_key": "test-key",
            "openai_api_version": "2025-01-01-preview",
            "azure_endpoint": "https://example.openai.azure.com/",
        }
    )

    assert "gpt-4.1" in model.get_model_name()


def test_gemini_provider_uses_model_from_spec():
    pytest.importorskip("google.genai")
    model = load_model(
        {"provider": "gemini", "model": "gemini-2.5-pro", "api_key": "test-key"}
    )

    assert "gemini-2.5-pro" in model.get_model_name()
