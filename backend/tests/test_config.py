"""Settings read from .env / the environment: empty values mean "use the default"."""
from pathlib import Path

from cofoundr.config import ROOT, Settings, env, parse_dotenv


def test_empty_env_value_falls_back_to_default(monkeypatch):
    monkeypatch.setenv("COFOUNDR_TEST_VAR", "")
    assert env("COFOUNDR_TEST_VAR", "fallback") == "fallback"
    monkeypatch.setenv("COFOUNDR_TEST_VAR", "   ")
    assert env("COFOUNDR_TEST_VAR", "fallback") == "fallback"
    monkeypatch.setenv("COFOUNDR_TEST_VAR", "value")
    assert env("COFOUNDR_TEST_VAR", "fallback") == "value"


def test_empty_database_url_uses_sqlite(monkeypatch, tmp_path):
    for key in ("DATABASE_URL", "QDRANT_URL", "MLFLOW_TRACKING_URI", "LLM_BASE_URL"):
        monkeypatch.setenv(key, "")
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    s = Settings()
    assert s.database_url == f"sqlite:///{tmp_path / 'nexaflow.db'}"
    assert s.mlflow_uri.startswith("sqlite:///") and s.qdrant_url == ""


def test_parse_dotenv_comments_quotes_and_empty_values():
    parsed = parse_dotenv('# comment\nDATABASE_URL=\nTOOL_TRANSPORT=local   # "mcp" = through the MCP server\n'
                          'LLM_PRICE_IN=0.15      # USD per 1M tokens\nQUOTED="a # not a comment"\nURL=http://x/y#frag\n')
    assert "DATABASE_URL" not in parsed
    assert parsed["TOOL_TRANSPORT"] == "local" and parsed["LLM_PRICE_IN"] == "0.15"
    assert parsed["QUOTED"] == "a # not a comment" and parsed["URL"] == "http://x/y#frag"


def test_env_example_parses_cleanly():
    parsed = parse_dotenv(Path(ROOT / ".env.example").read_text(encoding="utf-8"))
    assert all("#" not in v for v in parsed.values())
    assert "DATABASE_URL" not in parsed and parsed["TOOL_TRANSPORT"] == "local"
    float(parsed["LLM_PRICE_IN"])


def test_empty_mlflow_uri_never_falls_back_to_file_store(monkeypatch, tmp_path):
    import mlflow

    from cofoundr.config import default_mlflow_uri, get_settings
    from cofoundr.monitoring.tracking import mlflow_setup

    before = mlflow.get_tracking_uri()
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "")
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    get_settings.cache_clear()
    try:
        expected = "sqlite:///" + (tmp_path / "mlflow.db").resolve().as_posix()
        assert get_settings().mlflow_uri == expected == default_mlflow_uri()
        assert "\\" not in expected
        mlflow_setup("config-test")
        assert mlflow.get_tracking_uri() == expected
    finally:
        monkeypatch.undo()
        get_settings.cache_clear()
        mlflow.set_tracking_uri(before)
