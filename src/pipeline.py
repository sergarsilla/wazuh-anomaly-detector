"""Real-time inference orchestrator.

Ties every component together into the production loop:

    tail archives.json -> sanitize -> vectorize -> standardize -> autoencoder
    -> reconstruction error (MSE) -> if MSE > tau, or the command sets a risk
    indicator, and the behaviour is not routine, inject a Wazuh alert.

Indicators alert independently of the score because a retrain can learn a flag
that recurs in benign traffic, which silently blinds the model to it.

The loop is built to never die on a single malformed event: any per-event error
is swallowed and the loop moves on.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from src.baseline import BehaviourBaseline, behaviour_key
from src.config import load_config
from src.features import (
    FEATURE_SCHEMA_VERSION,
    LogVectorizer,
    alerting_indicators,
    explain_anomaly,
    read_command,
    read_process_name,
    read_user,
    standardize,
)
from src.ingester import tail_wazuh_archives
from src.injector import WazuhSocketInjector
from src.model import LogAutoencoder
from src.sanitizer import ISOSanitizer

# Wazuh rule id emitted with each anomaly (must match rules/local_rules.xml).
ANOMALY_RULE_ID: int = 100100

# Log a heartbeat every N processed lines so it is clear the detector is alive.
HEARTBEAT_EVERY: int = 1000

# Default cooldown (seconds) before an identical anomaly signature can alert
# again, used when the config does not override ``alert_cooldown_seconds``.
DEFAULT_ALERT_COOLDOWN: float = 1800.0

# A deduplication signature: (agent_id, process_name, command-or-score key).
# Keying on the actual command means two *different* anomalous commands never
# collide (which would suppress a real distinct alert); identical recurring
# events still share a signature and are throttled.
AlertSignature = Tuple[str, str, str]

logger = logging.getLogger("anomaly_detector")


def _should_alert(
    recent_alerts: Dict[AlertSignature, float],
    signature: AlertSignature,
    cooldown: float,
    now: float,
) -> bool:
    """Decide whether ``signature`` may alert now, honouring the cooldown.

    Records the alert time on success and opportunistically evicts expired
    entries so the cache cannot grow without bound.
    """
    last = recent_alerts.get(signature)
    if last is not None and (now - last) < cooldown:
        return False

    # Prune stale entries (older than one cooldown window) while we are here.
    if recent_alerts:
        for key in [k for k, t in recent_alerts.items() if (now - t) >= cooldown]:
            del recent_alerts[key]

    recent_alerts[signature] = now
    return True


class FeatureSchemaMismatch(RuntimeError):
    """Raised when the trained model was fitted on a different feature layout."""


def ensure_schema_compatibility(config: Dict[str, Any]) -> None:
    """Abort unless the stored weights were trained on the current layout.

    The scaler and the weights are only meaningful for the exact dimension
    ordering they were fitted on. Scoring events with a mismatched layout does
    not fail loudly — it silently produces meaningless reconstruction errors, so
    the detector would keep publishing alerts that mean nothing. Refusing to
    start is the safe outcome: the previous model and threshold stay on disk and
    a retrain restores service.
    """
    trained_version = config.get("feature_schema_version")
    if trained_version is None:
        raise FeatureSchemaMismatch(
            "config has no feature_schema_version, so the stored weights predate "
            f"schema v{FEATURE_SCHEMA_VERSION}. Retrain and recalibrate before "
            "running this build."
        )
    if int(trained_version) != FEATURE_SCHEMA_VERSION:
        raise FeatureSchemaMismatch(
            f"model was trained on feature schema v{int(trained_version)} but this "
            f"build produces v{FEATURE_SCHEMA_VERSION} vectors. Retrain and "
            "recalibrate before running this build."
        )


def load_inference_model(config: Dict[str, Any]) -> LogAutoencoder:
    """Instantiate the autoencoder, load trained weights, and set eval mode."""
    ensure_schema_compatibility(config)
    model = LogAutoencoder(
        input_dim=int(config["input_dim"]),
        latent_dim=int(config["latent_dim"]),
    )
    model.load_state_dict(torch.load(config["model_save_path"], map_location="cpu"))
    model.eval()
    return model


def reconstruction_details(
    model: LogAutoencoder,
    vector: np.ndarray,
    scaler_mean: List[float],
    scaler_var: List[float],
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Standardize a vector and return ``(mse, normalized, per_dim_error)``.

    ``per_dim_error`` is the squared error per dimension; its mean is the MSE.
    Keeping the per-dimension breakdown lets callers explain *which* features
    drove the anomaly, not just how large it was.
    """
    normalized = standardize(vector, scaler_mean, scaler_var)
    with torch.no_grad():
        tensor = torch.from_numpy(normalized).unsqueeze(0)  # add batch dim
        reconstruction = model(tensor)
        per_dim = ((tensor - reconstruction) ** 2).squeeze(0).numpy()
    return float(per_dim.mean()), normalized, per_dim


def reconstruction_error(
    model: LogAutoencoder,
    vector: np.ndarray,
    scaler_mean: List[float],
    scaler_var: List[float],
) -> float:
    """Standardize a single feature vector and return its reconstruction MSE."""
    mse, _, _ = reconstruction_details(model, vector, scaler_mean, scaler_var)
    return mse


def process_line(
    raw_line: str,
    sanitizer: ISOSanitizer,
    vectorizer: LogVectorizer,
    model: LogAutoencoder,
    injector: WazuhSocketInjector,
    tau: float,
    scaler_mean: List[float],
    scaler_var: List[float],
    recent_alerts: Dict[AlertSignature, float],
    cooldown: float,
    baseline: Optional[BehaviourBaseline] = None,
) -> Optional[float]:
    """Process one raw log line; inject an alert if it is anomalous or risky.

    An event is a candidate when it scores above ``tau`` or when its command
    sets a risk indicator, whatever the score.

    Alerts for an identical signature ``(agent, process, score)`` are throttled
    to at most one per ``cooldown`` seconds so a recurring benign event cannot
    flood the dashboard.

    With a ``baseline``, every scored event is recorded as an occurrence of its
    behaviour, and a candidate whose behaviour is already established is not
    alerted: it is routine for that host and user, however unusual it looks.
    Without one, or when it fails, every candidate alerts.

    Returns the reconstruction error, or ``None`` if the line was dropped
    (corrupt, no telemetry, or a transient processing error).
    """
    event = sanitizer.process_event(raw_line)
    if event is None:
        return None

    try:
        vector = vectorizer.extract_vector(event)
        mse, normalized, per_dim_error = reconstruction_details(
            model, vector, scaler_mean, scaler_var
        )
    except Exception:  # noqa: BLE001 - one bad event must not stop the pipeline
        return None

    data = event["data"]
    command = read_command(data)
    indicators = alerting_indicators(command)
    above_tau = mse > tau
    candidate = above_tau or bool(indicators)

    seen_days: Optional[int] = None
    if baseline is not None:
        try:
            key = behaviour_key(event)
            day = str(event.get("timestamp", ""))[:10] or time.strftime("%Y-%m-%d", time.gmtime())
            # Judge against the history before this event, then learn from it.
            routine = candidate and baseline.is_established(key, day)
            if candidate and not routine:
                seen_days = baseline.seen_days(key, day)
            baseline.observe(key, day)
        except Exception:  # noqa: BLE001 - the baseline must never stop detection
            logger.warning("behaviour baseline unavailable; alerting without it", exc_info=True)
            routine = False
        if routine:
            baseline.suppressed += 1
            return mse

    if candidate:
        agent = event.get("agent", {})
        agent = agent if isinstance(agent, dict) else {}
        agent_id = str(agent.get("id", "000"))
        agent_name = str(agent.get("name", ""))
        process_name = read_process_name(data)
        user = read_user(data)
        timestamp = str(event.get("timestamp", ""))

        # Dedup on the command itself (fall back to the score when there is no
        # command) so distinct anomalies are never collapsed together.
        command_key = command if command else f"score:{round(mse, 4)}"
        signature: AlertSignature = (agent_id, process_name, command_key)
        if _should_alert(recent_alerts, signature, cooldown, time.monotonic()):
            top_features = explain_anomaly(normalized, per_dim_error)
            # Severity relative to the threshold: how many times over tau the
            # score is. More interpretable and host-comparable than raw MSE;
            # only meaningful for a positive tau.
            severity = round(mse / tau, 2) if tau > 0 else None
            sent = injector.send_alert(
                agent_id,
                ANOMALY_RULE_ID,
                mse,
                process_name,
                command=command,
                user=user,
                timestamp=timestamp,
                agent_name=agent_name,
                severity=severity,
                top_features=top_features,
                seen_days=seen_days,
                raised_by_indicators=() if above_tau else indicators,
            )
            logger.info(
                "anomaly: agent=%s user=%s process=%s score=%.4f tau=%.4f "
                "indicators=%s sent=%s",
                agent_id,
                user or "-",
                process_name,
                mse,
                tau,
                ",".join(indicators) or "-",
                sent,
            )

    return mse


def open_baseline(config: Dict[str, Any]) -> Optional[BehaviourBaseline]:
    """Open the configured baseline, or run without one if it cannot be opened.

    A corrupt or unreadable store must not keep the detector in a restart loop:
    alerting on known routine is noisy, scoring nothing is blind.
    """
    try:
        return BehaviourBaseline.from_config(config)
    except Exception:  # noqa: BLE001 - any store failure degrades the same way
        logger.error("behaviour baseline cannot be opened; routine will alert", exc_info=True)
        return None


def run_realtime_inference(config_path: str = "config/global_config.json") -> None:
    """Run the never-ending real-time anomaly-detection loop."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    config = load_config(config_path)

    sanitizer = ISOSanitizer(include_audit_execve=bool(config.get("include_audit_execve", False)))
    vectorizer = LogVectorizer()
    injector = WazuhSocketInjector(config["wazuh_socket_path"])
    try:
        model = load_inference_model(config)
    except FeatureSchemaMismatch as exc:
        # Expected while a new build is deployed but its model has not been
        # promoted yet. Report it as one readable line instead of a traceback
        # repeated on every restart, and stop: the previous model and threshold
        # are still on disk, so promoting them restores service.
        logger.error("Refusing to score events: %s", exc)
        raise SystemExit(1) from None

    tau = float(config["anomaly_threshold_tau"])
    scaler_mean = config["scaler_mean"]
    scaler_var = config["scaler_var"]
    cooldown = float(config.get("alert_cooldown_seconds", DEFAULT_ALERT_COOLDOWN))

    # Per-signature throttle state for the lifetime of the process.
    recent_alerts: Dict[AlertSignature, float] = {}
    baseline = open_baseline(config)

    logger.info(
        "detector started: archives=%s tau=%.4f model=%s",
        config["wazuh_archives_path"],
        tau,
        config["model_save_path"],
    )

    processed = 0
    scored = 0
    anomalies = 0
    last_prune = ""
    for raw_line in tail_wazuh_archives(config["wazuh_archives_path"]):
        mse = process_line(
            raw_line,
            sanitizer,
            vectorizer,
            model,
            injector,
            tau,
            scaler_mean,
            scaler_var,
            recent_alerts,
            cooldown,
            baseline,
        )
        processed += 1
        if mse is not None:
            scored += 1
            if mse > tau:
                anomalies += 1
        if processed % HEARTBEAT_EVERY == 0:
            suppressed = 0
            if baseline is not None:
                suppressed = baseline.suppressed
                try:
                    baseline.flush()
                    today = time.strftime("%Y-%m-%d", time.gmtime())
                    if today != last_prune:
                        baseline.prune(today)
                        last_prune = today
                except Exception:  # noqa: BLE001 - keep detecting even if the store fails
                    logger.warning("behaviour baseline flush failed", exc_info=True)
            logger.info(
                "heartbeat: processed=%d scored=%d dropped=%d above_tau=%d "
                "suppressed_as_routine=%d",
                processed,
                scored,
                processed - scored,
                anomalies,
                suppressed,
            )


if __name__ == "__main__":
    run_realtime_inference()
