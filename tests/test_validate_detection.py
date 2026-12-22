"""Tests for the acceptance check: corpus loading and the alert decision."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import torch

from scripts import validate_detection
from src.baseline import BehaviourBaseline, behaviour_key
from src.features import (
    ADVISORY_INDICATORS,
    FEATURE_SCHEMA_VERSION,
    INDICATOR_FLAGS,
    INPUT_DIM,
    LogVectorizer,
    alerting_indicators,
)
from src.model import LogAutoencoder


def _blind_model_config(tmp_path, baseline=None) -> str:
    """Write a config whose threshold no score can reach."""
    model_path = tmp_path / "model.pt"
    torch.save(LogAutoencoder().state_dict(), model_path)
    path = tmp_path / "config.json"
    path.write_text(
        json.dumps(
            {
                "model_save_path": str(model_path),
                "input_dim": INPUT_DIM,
                "latent_dim": 8,
                "anomaly_threshold_tau": 1e9,
                "feature_schema_version": FEATURE_SCHEMA_VERSION,
                "scaler_mean": [0.0] * INPUT_DIM,
                "scaler_var": [1.0] * INPUT_DIM,
                "behaviour_baseline": baseline or {"enabled": False},
            }
        ),
        encoding="utf-8",
    )
    return str(path)


def _write_corpus(tmp_path, payload) -> str:
    path = tmp_path / "validation_corpus.local.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return str(path)


def test_defaults_apply_without_a_local_corpus(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(validate_detection, "LOCAL_CORPUS_PATH", str(tmp_path / "absent.json"))
    benign, malicious, identity = validate_detection.load_corpora()
    assert benign == validate_detection.DEFAULT_BENIGN_COMMANDS
    assert malicious == validate_detection.DEFAULT_MALICIOUS_COMMANDS
    assert identity == validate_detection.DEFAULT_IDENTITY


def test_identity_override_replaces_only_named_fields(tmp_path, monkeypatch) -> None:
    """A partial identity keeps the placeholder for the fields it omits."""
    path = _write_corpus(
        tmp_path, {"identity": {"agent_id": "000", "srcuser": "operator"}}
    )
    monkeypatch.setattr(validate_detection, "LOCAL_CORPUS_PATH", path)
    _, _, identity = validate_detection.load_corpora()
    assert identity["agent_id"] == "000"
    assert identity["srcuser"] == "operator"
    assert identity["pwd"] == validate_detection.DEFAULT_IDENTITY["pwd"]


def test_unknown_identity_keys_are_ignored(tmp_path, monkeypatch) -> None:
    """The scoring event has a fixed shape; stray keys must not reach it."""
    path = _write_corpus(tmp_path, {"identity": {"agent_id": "000", "nonsense": "x"}})
    monkeypatch.setattr(validate_detection, "LOCAL_CORPUS_PATH", path)
    _, _, identity = validate_detection.load_corpora()
    assert set(identity) == set(validate_detection.DEFAULT_IDENTITY)


def test_identity_reaches_the_scored_event(tmp_path, monkeypatch) -> None:
    """The hashed categorical fields must carry the configured identity.

    Guards the defect this override exists for: scoring every command as an
    agent and user absent from the training data adds a constant reconstruction
    error to the whole corpus.
    """
    path = _write_corpus(
        tmp_path,
        {"identity": {"agent_id": "017", "agent_name": "worker", "pwd": "/srv"}},
    )
    monkeypatch.setattr(validate_detection, "LOCAL_CORPUS_PATH", path)
    _, _, identity = validate_detection.load_corpora()

    captured = {}

    class _Vectorizer(LogVectorizer):
        def extract_vector(self, event):
            captured.update(event)
            return super().extract_vector(event)

    check = validate_detection.DecisionCheck(_blind_model_config(tmp_path), identity)
    check._vectorizer = _Vectorizer()
    check.run("/usr/bin/docker ps")
    assert captured["agent"] == {"id": "017", "name": "worker"}
    assert captured["data"]["pwd"] == "/srv"
    assert captured["data"]["srcuser"] == validate_detection.DEFAULT_IDENTITY["srcuser"]


def test_corpus_covers_every_alerting_indicator() -> None:
    """A blind spot in an indicator nobody tests would pass the check unseen."""
    covered = {
        name
        for command in validate_detection.DEFAULT_MALICIOUS_COMMANDS
        for name in alerting_indicators(command)
    }
    assert covered == set(INDICATOR_FLAGS) - ADVISORY_INDICATORS


def test_a_model_blind_to_indicators_still_passes(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(validate_detection, "LOCAL_CORPUS_PATH", str(tmp_path / "absent.json"))
    assert validate_detection.validate(_blind_model_config(tmp_path)) == 0


def test_a_score_only_decision_fails_the_check(tmp_path, monkeypatch) -> None:
    """The regression this check once missed: a blind model and no indicator rule."""
    monkeypatch.setattr(validate_detection, "LOCAL_CORPUS_PATH", str(tmp_path / "absent.json"))
    monkeypatch.setattr("src.pipeline.alerting_indicators", lambda command: ())
    failures = validate_detection.validate(_blind_model_config(tmp_path))
    assert failures == len(validate_detection.DEFAULT_MALICIOUS_COMMANDS)


def test_an_attack_the_baseline_calls_routine_fails_the_check(tmp_path, monkeypatch) -> None:
    command = "/usr/bin/systemctl enable evil.service"
    monkeypatch.setattr(validate_detection, "LOCAL_CORPUS_PATH", str(tmp_path / "absent.json"))
    monkeypatch.setattr(validate_detection, "DEFAULT_MALICIOUS_COMMANDS", (command,))
    path = tmp_path / "baseline.sqlite"
    identity = validate_detection.DEFAULT_IDENTITY
    key = behaviour_key(
        {
            "agent": {"id": identity["agent_id"]},
            "data": {"command": command, "srcuser": identity["srcuser"]},
        }
    )
    stored = BehaviourBaseline(str(path))
    for age in range(1, 11):
        stored.observe(key, (datetime.now(timezone.utc).date() - timedelta(days=age)).isoformat())
    stored.close()
    before = path.read_bytes()

    config_path = _blind_model_config(tmp_path, baseline={"path": str(path)})
    assert validate_detection.validate(config_path) == 1
    assert path.read_bytes() == before
