"""Settings from code, YAML, variables, and the command line, and their order."""

import os
import re
import signal
import subprocess
import sys
from pathlib import Path
from typing import override

import httpx
import pytest
from pydantic import BaseModel, Field, field_validator
from structlog.testing import capture_logs

import anybatch as ab
from anybatch.config import ConfigError, ServerConfig, Settings, batch_configs, load_settings
from anybatch.loading import ModelLoadError, create_model


class Size(BaseModel):
    width: int
    height: int = 1


class OcrConfig(ab.Config):
    weights: Path
    langs: list[str] = ["en"]
    min_score: float = Field(default=0.3, ge=0, le=1)
    size: Size | None = None

    @field_validator("langs")
    @classmethod
    def check_langs(cls, langs: list[str]) -> list[str]:
        if "xx" in langs:
            raise ValueError("no such language")
        return langs


class Ocr(ab.Model):
    task = "ocr"

    def __init__(self, config: OcrConfig, device: str = "cpu") -> None:
        self.config: OcrConfig = config
        self.device: str = device

    @ab.batched(max_batch_size=8, max_wait_ms=1)
    def detect(self, pages: list[str]) -> list[str]:
        return pages

    @ab.batched(max_batch_size=16, max_wait_ms=2)
    def recognize(self, lines: list[str]) -> list[str]:
        return lines

    @override
    async def run(self, item: str, params: ab.Params) -> str:
        return await self.recognize(await self.detect(item))


def create(settings: Settings) -> Ocr:
    model = create_model(Ocr, settings.model_options())
    assert isinstance(model, Ocr)
    return model


@pytest.fixture
def config_file(tmp_path: Path) -> Path:
    path = tmp_path / "config.yaml"
    _ = path.write_text(
        """
port: 8001
max_pending: 1
timeout: 1
cpu_workers:
stages:
  detect: {max_batch_size: 4}
  recognize: {max_batch_size: 64, max_wait_ms: 5}
options:
  weights: file.pt
  langs: [ru, en]
  size: {width: 3}
"""
    )
    return path


def test_stronger_source_wins_for_each_setting(config_file: Path) -> None:
    settings = load_settings(
        {"port": 1, "max_pending": 3, "timeout": 3, "max_body_mb": 3},
        {"ANYBATCH_CONFIG": str(config_file), "ANYBATCH_PORT": "8002", "ANYBATCH_MAX_PENDING": "2"},
        {"port": 8003},
    )
    server = settings.server
    assert (server.port, server.max_pending, server.timeout, server.max_body_mb) == (8003, 2, 1.0, 3)
    assert server.cpu_workers is None
    assert settings.environment == ["ANYBATCH_CONFIG", "ANYBATCH_MAX_PENDING", "ANYBATCH_PORT"]


def test_model_options_come_from_every_source(config_file: Path) -> None:
    settings = load_settings(
        {"config": config_file},
        {"ANYBATCH_MODEL_MIN_SCORE": "0.5", "ANYBATCH_MODEL_DEVICE": "cuda", "ANYBATCH_MODEL_WEIGHTS": "env.pt"},
        flag_options={"weights": "flag.pt"},
    )
    model = create(settings)
    assert model.config == OcrConfig(weights=Path("flag.pt"), langs=["ru", "en"], min_score=0.5, size=Size(width=3))
    assert model.device == "cuda"


def test_text_becomes_lists_and_nested_values() -> None:
    environment = {"WEIGHTS": "a.pt", "LANGS": "ru, en", "SIZE": '{"width": 2, "height": 5}'}
    model = create(load_settings({}, {f"ANYBATCH_MODEL_{name}": value for name, value in environment.items()}))
    assert model.config.langs == ["ru", "en"]
    assert model.config.size == Size(width=2, height=5)


@pytest.mark.parametrize(
    ("environment", "message"),
    [
        ({}, "The model needs --weights"),
        ({"MIN_SCORE": "5"}, "ANYBATCH_MODEL_MIN_SCORE: .*less than or equal to 1"),
        ({"LANGS": "xx"}, "ANYBATCH_MODEL_LANGS: .*no such language"),
        ({"SIZE": "{"}, "ANYBATCH_MODEL_SIZE"),
        ({"WIEGHTS": "a"}, "Unknown option ANYBATCH_MODEL_WIEGHTS.*--weights, --langs"),
    ],
)
def test_wrong_model_option_names_its_variable(environment: dict[str, str], message: str) -> None:
    weights = {"WEIGHTS": "a.pt"} if environment else {}
    variables = {f"ANYBATCH_MODEL_{name}": value for name, value in {**weights, **environment}.items()}
    with pytest.raises(ModelLoadError, match=message):
        _ = create(load_settings({}, variables))


def test_default_config_of_the_model_applies_where_no_option_is_given() -> None:
    class WithDefault(Ocr):
        def __init__(self, config: OcrConfig = OcrConfig(weights=Path("d.pt"), min_score=0.9)) -> None:  # noqa: B008  # pyright: ignore[reportCallInDefaultInitializer]
            super().__init__(config)

    model = create_model(WithDefault, load_settings({}, {"ANYBATCH_MODEL_LANGS": "ru"}).model_options())
    assert isinstance(model, WithDefault)
    assert model.config == OcrConfig(weights=Path("d.pt"), min_score=0.9, langs=["ru"])


def test_limits_combine_by_stage_and_source(config_file: Path) -> None:
    model = Ocr(OcrConfig(weights=Path("a")))
    environment = {"ANYBATCH_CONFIG": str(config_file), "ANYBATCH_MAX_BATCH_SIZE": "detect=2"}
    limits = batch_configs(model, load_settings({"max_wait_ms": 7}, environment).sources)
    assert limits == {"detect": ab.BatchConfig(2, 7), "recognize": ab.BatchConfig(64, 5)}
    limits = batch_configs(model, load_settings({}, environment, {"max_batch_size": ["recognize=3", "1"]}).sources)
    assert limits == {"detect": ab.BatchConfig(1, 1), "recognize": ab.BatchConfig(3, 5)}


@pytest.mark.parametrize("value", ["read=2", "many", "1.5", "0"])
def test_wrong_limit_names_its_variable(value: str) -> None:
    settings = load_settings({}, {"ANYBATCH_MAX_BATCH_SIZE": value})
    with pytest.raises(ConfigError, match="ANYBATCH_MAX_BATCH_SIZE"):
        _ = batch_configs(Ocr(OcrConfig(weights=Path("a"))), settings.sources)


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("max_pendign: 1", "unknown settings max_pendign.*max_pending"),
        ("weights: a.pt", "unknown settings weights. Options of the model go under options"),
        ("api_key: hunter2", "ANYBATCH_API_KEY"),
        ("port: many", "port in .*config.yaml: .*valid integer"),
        ("stages: {detect: {batch: 1}}", "unknown limit batch"),
        ("stages: 5", "stages in"),
        ("- port", "name: value"),
        ("port: 1\nhost: [hunter2", "line 2: this is not valid YAML"),
    ],
)
def test_mistake_in_the_file_stops_the_start(tmp_path: Path, content: str, message: str) -> None:
    path = tmp_path / "config.yaml"
    _ = path.write_text(content)
    with pytest.raises(ConfigError, match=message) as caught:
        _ = load_settings({"config": path}, {})
    assert "hunter2" not in str(caught.value)


def test_missing_file_is_reported() -> None:
    with pytest.raises(ConfigError, match=r"Cannot read the config no\.yaml: FileNotFoundError"):
        _ = load_settings({}, {"ANYBATCH_CONFIG": "no.yaml"})


def test_empty_variable_counts_as_missing_but_an_empty_key_does_not() -> None:
    assert load_settings({"port": 9000}, {"ANYBATCH_PORT": ""}).server.port == 9000
    assert load_settings({}, {"ANYBATCH_API_KEY": ""}).server.api_key == ""


def test_variables_of_kubernetes_services_are_ignored() -> None:
    settings = load_settings(
        {},
        {
            "ANYBATCH_PORT": "tcp://10.0.0.1:80",
            "ANYBATCH_PORT_80_TCP_ADDR": "10.0.0.1",
            "ANYBATCH_SERVICE_HOST": "10.0.0.1",
            "ANYBATCH_SERVICE_PORT_HTTP": "80",
            "ANYBATCH_MODEL_PORT": "tcp://10.0.0.2:80",
            "ANYBATCH_MAX_PENDIGN": "1",
        },
    )
    assert settings.server == ServerConfig()
    assert settings.model_options() == {}
    assert settings.unknown_environment == ["ANYBATCH_MAX_PENDIGN"]


def test_weights_in_the_name_of_the_model_are_as_strong_as_the_name() -> None:
    environment = {"ANYBATCH_MODEL": "a.pt", "ANYBATCH_MODEL_WEIGHTS": "env.pt"}
    implied = {"weights": "named.pt"}
    assert load_settings({}, environment).model_options(implied)["weights"].value == "env.pt"
    assert load_settings({}, environment, {"model": "b.pt"}).model_options(implied)["weights"].value == "named.pt"


def test_logs_name_the_variables_but_not_their_values(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANYBATCH_API_KEY", "hunter2")
    monkeypatch.setenv("ANYBATCH_MODEL_WEIGHTS", "a.pt")
    with capture_logs() as logs:
        _ = ab.create_app(Ocr)
        _ = ab.create_app(Ocr(OcrConfig(weights=Path("own.pt"))))
    assert [line["event"] for line in logs] == [
        "settings_from_environment",
        "settings_from_environment",
        "model_options_ignored",
    ]
    assert logs[0]["variables"] == ["ANYBATCH_API_KEY", "ANYBATCH_MODEL_WEIGHTS"]
    assert "hunter2" not in str(logs)


@pytest.mark.parametrize("command", ["python", "serve"])
def test_variables_configure_a_real_server(tmp_path: Path, command: str) -> None:
    script = tmp_path / "my_model.py"
    _ = script.write_text(
        """
import anybatch as ab

class ScaleConfig(ab.Config):
    factor: int = 2

class Scale(ab.Model):
    task = "predict"

    def __init__(self, config: ScaleConfig) -> None:
        self.factor = config.factor

    @ab.batched()
    def forward(self, batch: list[int]) -> list[int]:
        return [self.factor * item for item in batch]

if __name__ == "__main__":
    ab.serve(Scale, port=1, served_model_name="from-code")
"""
    )
    config = tmp_path / "config.yaml"
    _ = config.write_text(f"model: {script}\nserved_model_name: from-file\noptions: {{factor: 3}}")
    arguments = [str(script)] if command == "python" else ["-m", "anybatch.cli", "serve", "--factor", "10"]
    environment = {**os.environ, "ANYBATCH_CONFIG": str(config), "ANYBATCH_PORT": "0", "ANYBATCH_MODEL_FACTOR": "5"}
    with subprocess.Popen([sys.executable, *arguments], stdout=subprocess.PIPE, text=True, env=environment) as process:
        assert process.stdout is not None
        try:
            for line in process.stdout:
                if found := re.search(r"http://127\.0\.0\.1:(\d+)", line):
                    break
            else:
                pytest.fail("The server did not start.")
            answer = httpx.post(f"http://127.0.0.1:{found[1]}/v1/predict", json={"input": 2}).json()
            process.send_signal(signal.SIGTERM)
            _ = process.stdout.read()
        finally:
            process.kill()
    assert answer["model"] == "from-file"
    assert answer["data"][0]["output"] == (10 if command == "python" else 20)
