from docpulse import __version__
from docpulse.core.config import Settings


def test_package_version() -> None:
    assert __version__ == "0.1.0"


def test_default_settings_load(monkeypatch) -> None:
    monkeypatch.setenv("DOCPULSE_BATCH_SIZE", "64")
    settings = Settings()
    assert settings.batch_size == 64
    assert ".pdf" in settings.allowed_extensions
