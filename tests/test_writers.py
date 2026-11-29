"""The per-show joke writer (D-127): the list, the start message and what main does with it. No network, no Ollama."""
import importlib
import json
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "backend"))
pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from app import generate, writers  # noqa: E402
from app.protocol import ProtocolError, parse  # noqa: E402
from app.rooms import ReactionConfig  # noqa: E402
from app.tts import to_wav  # noqa: E402

main = importlib.import_module("app.main")
ENV = ("JOKE_SOURCE", "GENERATOR", "JOKE_WRITER_PROVIDER", "JOKE_WRITER_MODEL", "OLLAMA_URL", "LLM_MODEL",
       "SAFETY_CHECK_PROVIDER", "SAFETY_CHECK_MODEL", "GEMINI_BASE_URL")
B, A, C = "humor-qwen3-B", "qwen3:4b-instruct", "humor-qwen3-C"


@pytest.fixture
def env(monkeypatch):
    for name in ENV:
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


@pytest.fixture
def local(env):
    env.setenv("JOKE_SOURCE", "llm")
    env.setenv("JOKE_WRITER_PROVIDER", "ollama")
    return env


def test_the_list_and_its_order_are_the_users():
    assert [m for m, _ in writers.CHOICES] == [B, A, C]
    assert writers.CHOICES[0][1].startswith("B: trained")


@pytest.mark.parametrize("named, want", [(None, B), (B, B), (C, C), ("bonsai-2:4b", B), ("anything", B)])
def test_default_is_the_env_writer_when_offered_else_b(env, named, want):
    if named:
        env.setenv("JOKE_WRITER_MODEL", named)
    assert writers.default() == want


def test_resolve_takes_none_a_choice_and_refuses_the_rest(env):
    assert writers.resolve(None) == writers.resolve("") == B
    assert [writers.resolve(m) for m, _ in writers.CHOICES] == [B, A, C]
    with pytest.raises(ValueError, match="unknown writer"):
        writers.resolve("bonsai-2:4b")


def test_enabled_needs_the_llm_source_and_a_local_writer(env):
    assert not writers.enabled()
    env.setenv("JOKE_SOURCE", "llm")
    assert not writers.enabled()  # gemini by default
    env.setenv("JOKE_WRITER_PROVIDER", "anthropic")
    assert not writers.enabled()
    env.setenv("JOKE_WRITER_PROVIDER", "ollama")
    assert writers.enabled()


def test_the_root_drops_the_v1_suffix(env):
    assert writers.ollama_root() == "http://127.0.0.1:11434"
    env.setenv("OLLAMA_URL", "http://box:11434/v1/")
    assert writers.ollama_root() == "http://box:11434"


def test_listing_marks_what_ollama_has_and_keeps_the_order(local):
    urls = []

    def http(url):
        urls.append(url)
        return {"models": [{"name": "humor-qwen3-B:latest"}, {"name": A}]}

    got = writers.listing(http)
    assert urls == ["http://127.0.0.1:11434/api/tags"]
    assert got["enabled"] and got["default"] == B and "error" not in got
    assert [(w["model"], w["installed"]) for w in got["writers"]] == [(B, True), (A, True), (C, False)]


def test_an_unreachable_ollama_lists_every_writer_as_not_installed(local):
    def down(url):
        raise OSError("refused")

    got = writers.listing(down)
    assert got["enabled"] and not any(w["installed"] for w in got["writers"]) and "refused" in got["error"]
    assert len(got["writers"]) == 3


def test_listing_is_off_without_a_local_writer_and_makes_no_call(env):
    env.setenv("JOKE_SOURCE", "bank")

    def never(url):
        raise AssertionError("no HTTP call expected")

    assert writers.listing(never) == {"enabled": False, "default": None, "writers": []}


def test_unload_others_stops_only_loaded_writers_that_are_not_kept(local):
    posts = []
    loaded = {"models": [{"name": B + ":latest"}, {"name": A}, {"name": C + ":latest"}, {"name": "bonsai-2:4b"},
                         {"name": "nomic-embed-text:latest"}]}
    got = writers.unload_others(B, http=lambda url: loaded, post=lambda url, body: posts.append((url, body)))
    assert got == [A, C + ":latest", "bonsai-2:4b"]
    assert posts == [("http://127.0.0.1:11434/api/generate", {"model": m, "keep_alive": 0}) for m in got]


def test_unload_others_swallows_a_failing_post_and_a_dead_ps(local):
    def bad_post(url, body):
        raise OSError("boom")

    assert writers.unload_others(B, http=lambda url: {"models": [{"name": A}]}, post=bad_post) == []

    def down(url):
        raise OSError("down")

    assert writers.unload_others(B, http=down, post=bad_post) == []


# --- protocol ---

START = {"type": "start", "context": {"venue": "bar", "energy": "normal", "age": "mixed"}, "room": "sim", "operator": "t"}


def parsed(**extra):
    return parse({"text": json.dumps({**START, **extra})})


def test_start_accepts_an_optional_writer():
    assert parsed(writer=C)["writer"] == C
    assert "writer" not in parsed()
    assert parsed(writer="x" * 64)["writer"] == "x" * 64


@pytest.mark.parametrize("bad", ["", 3, ["a"], True, "x" * 65])
def test_start_refuses_a_malformed_writer(bad):
    with pytest.raises(ProtocolError, match="writer"):
        parsed(writer=bad)


# --- generate ---

def stack_env(env):
    env.setenv("GEMINI_BASE_URL", "http://g/v1")
    env.setenv("SAFETY_CHECK_MODEL", "flash-lite")


def test_llm_stack_builds_the_chosen_writer_and_leaves_the_safety_client_alone(local):
    stack_env(local)
    gen, filt, *_ = generate.llm_stack("sim")
    gen_c, filt_c, *_ = generate.llm_stack("sim", C)
    assert gen_c.client.model == C and gen.client.model != C
    assert filt_c.client.model == filt.client.model and filt_c.client.base_url == filt.client.base_url


def test_the_generator_id_names_the_chosen_writer(local):
    stack_env(local)
    gen, *_ = generate.llm_stack("sim", C)
    assert gen.generator_id.endswith(f":{C}")


# --- main ---

class FakeTTS:
    def synthesize(self, text):
        return to_wav(np.zeros(2400))


@pytest.fixture
def server(monkeypatch, tmp_path):
    monkeypatch.setattr(main, "get_tts", FakeTTS)
    monkeypatch.setattr(main, "sessions_dir", tmp_path)
    monkeypatch.setattr(main, "reaction_config", ReactionConfig(
        holds={3: 0.003, 2: 0.002, 1: 0.001, 0: 0.001, None: 0.0}, timeout_s=0.5))
    return tmp_path


def run_start(**extra):
    msgs = []
    with TestClient(main.app).websocket_connect("/ws") as ws:
        ws.send_json({**START, **extra})
        while True:
            frame = ws.receive()
            if frame.get("bytes") is not None:
                ws.send_json({"type": "played"})
                continue
            msg = json.loads(frame["text"])
            msgs.append(msg)
            if msg["type"] == "show_end":
                return msgs


def spy_stack(monkeypatch):
    from app.bank import BankGenerator
    from app.live import BankOnlySafety
    calls = {"stack": [], "unload": []}

    def stack(room, writer=None):
        calls["stack"].append(writer)
        return BankGenerator(), BankOnlySafety(), None, ["a filler"]

    monkeypatch.setattr(main, "make_stack", stack)
    monkeypatch.setattr(main, "warm_up", lambda g: None)
    monkeypatch.setattr(writers, "unload_others", lambda keep: calls["unload"].append(keep) or [])
    return calls


def test_a_start_with_a_writer_builds_that_stack_and_unloads_the_others(server, local, monkeypatch):
    calls = spy_stack(monkeypatch)
    msgs = run_start(writer=C)
    assert calls == {"stack": [C], "unload": [C]} and msgs[-1]["status"] == "finished"


def test_a_start_without_a_writer_gets_the_default(server, local, monkeypatch):
    calls = spy_stack(monkeypatch)
    run_start()
    assert calls["stack"] == [B]


def test_an_unknown_writer_is_an_error_and_no_show_starts(server, local, monkeypatch):
    calls = spy_stack(monkeypatch)
    msgs = run_start(writer="bonsai-2:4b")
    assert any(m["type"] == "error" and "unknown writer" in m["message"] for m in msgs)
    assert msgs[-1]["status"] == "aborted" and calls == {"stack": [], "unload": []}
    assert list(server.glob("*.jsonl")) == []


def test_the_bank_ignores_a_writer(server, env, monkeypatch):
    env.setenv("JOKE_SOURCE", "bank")
    calls = spy_stack(monkeypatch)
    msgs = run_start(writer=C)
    assert msgs[-1]["status"] == "finished" and calls == {"stack": [None], "unload": []}


def test_the_writers_endpoint_serves_the_listing(local, monkeypatch):
    monkeypatch.setattr(writers, "listing", lambda: {"enabled": True, "default": B, "writers": []})
    assert TestClient(main.app).get("/writers").json() == {"enabled": True, "default": B, "writers": []}
