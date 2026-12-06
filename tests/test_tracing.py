"""LangSmith tracing is opt-in and never contacts the network without a key."""

from __future__ import annotations

import socket
import uuid

import pytest
from langgraph.types import Command
from langsmith.utils import get_env_var, tracing_is_enabled

from core.config import configure_tracing, get_settings
from core.graph import build_graph

TRACING_VARS = [
    "LANGSMITH_TRACING_V2",
    "LANGCHAIN_TRACING_V2",
    "LANGSMITH_TRACING",
    "LANGCHAIN_TRACING",
    "LANGSMITH_API_KEY",
    "LANGCHAIN_API_KEY",
    "LANGSMITH_PROJECT",
    "LANGCHAIN_PROJECT",
]


@pytest.fixture(autouse=True)
def _isolated_env(monkeypatch: pytest.MonkeyPatch, tmp_path):
    """Start from a clean environment; monkeypatch restores the originals afterwards."""
    monkeypatch.chdir(tmp_path)  # no .env file here
    for var in TRACING_VARS:
        monkeypatch.delenv(var, raising=False)
    get_settings.cache_clear()
    get_env_var.cache_clear()
    yield
    get_settings.cache_clear()
    get_env_var.cache_clear()


def test_tracing_off_by_default() -> None:
    assert configure_tracing() is False
    assert tracing_is_enabled() is False


def test_flag_without_key_keeps_tracing_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "true")

    assert configure_tracing() is False
    assert tracing_is_enabled() is False


def test_flag_and_key_enable_tracing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "true")
    monkeypatch.setenv("LANGSMITH_API_KEY", "lsv2-test-not-a-real-key")
    monkeypatch.setenv("LANGCHAIN_PROJECT", "my-project")

    assert configure_tracing() is True
    assert tracing_is_enabled() is True
    assert get_env_var("API_KEY") == "lsv2-test-not-a-real-key"
    assert get_env_var("PROJECT") == "my-project"


def test_values_from_dotenv_reach_langsmith(tmp_path) -> None:
    # The original bug: values only in .env never reached os.environ.
    (tmp_path / ".env").write_text(
        "LANGCHAIN_TRACING_V2=true\nLANGSMITH_API_KEY=lsv2-from-dotenv\n", encoding="utf-8"
    )

    assert configure_tracing() is True
    assert get_env_var("API_KEY") == "lsv2-from-dotenv"


def test_shell_flag_without_key_is_overridden(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LANGSMITH_TRACING", "true")  # e.g. left over in the shell

    configure_tracing()

    assert tracing_is_enabled() is False


def test_graph_run_without_key_opens_no_connection(
    monkeypatch: pytest.MonkeyPatch, install_llm, fake_search
) -> None:
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "true")  # flag on, but no key
    attempts: list = []

    def guarded_connect(self, address):
        attempts.append(address)
        raise OSError("network disabled in test")

    monkeypatch.setattr(socket.socket, "connect", guarded_connect)
    install_llm([1.0])

    graph = build_graph()
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    graph.invoke(
        {"topic": "t", "persona": "p", "search_depth": 1, "output_format": "md"}, config
    )
    result = graph.invoke(Command(resume={"validated_search_queries": ["q"]}), config)

    assert "final_report" in result
    assert attempts == []
