"""Run the full training flow from a raw archives.json in a single command.

Chains the three training steps so the model can be (re)built with one call:

    1. export_dataset  - turn raw archives into normal/validation .npy vectors
    2. train_model     - train the autoencoder and persist weights + scaler
    3. calculate_anomaly_threshold - compute tau as a high percentile of error

Datasets are written to a temporary directory (they are intermediate artifacts),
while the model and tuned config land in their configured paths. Designed to run
inside the Docker "trainer" service, but works as a plain script too.

Env vars (used when run with no CLI args, e.g. inside Docker):
    CONFIG_PATH    - path to the global config (default: config/global_config.json)
    ARCHIVES_PATH  - file, glob or directory of archives to train on. Defaults to
                     the archives directory (default: /var/ossec/logs/archives),
                     so the rotated *.json.gz history is used, not just today.
    MAX_EVENTS     - optional cap on events processed (guards memory/time on a
                     large history); unset means use everything.
"""

from __future__ import annotations

import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.baseline import BehaviourBaseline  # noqa: E402
from src.config import load_config  # noqa: E402
from training.evaluate import calculate_anomaly_threshold  # noqa: E402
from training.export_dataset import export_dataset  # noqa: E402
from training.train import train_model  # noqa: E402


def run_training(
    config_path: str,
    archives_path: str,
    validation_ratio: float = 0.2,
    max_events: "int | None" = None,
) -> None:
    """Export, train and compute the threshold from archive logs."""
    with tempfile.TemporaryDirectory() as work_dir:
        print(f"[1/3] Exporting feature vectors from {archives_path} ...")
        config = load_config(config_path)
        include_audit = bool(config.get("include_audit_execve", False))
        # Seeded from the same pass over the history, so the detector starts out
        # knowing which behaviours are routine instead of relearning them live.
        baseline = BehaviourBaseline.from_config(config, fresh=True)
        total = export_dataset(
            archives_path,
            work_dir,
            validation_ratio=validation_ratio,
            max_events=max_events,
            include_audit_execve=include_audit,
            baseline=baseline,
        )
        if baseline is not None:
            baseline.prune(time.strftime("%Y-%m-%d", time.gmtime()))
            baseline.close()
        if total == 0:
            raise SystemExit(
                "No usable events found in the archives log; nothing to train on. "
                "Let archives.json accumulate normal traffic first."
            )

        normal_path = os.path.join(work_dir, "normal_dataset.npy")
        validation_path = os.path.join(work_dir, "validation_dataset.npy")

        print("[2/3] Training the autoencoder ...")
        train_model(config_path, normal_path)

        if os.path.exists(validation_path):
            print("[3/3] Computing anomaly threshold (high percentile of error) ...")
            calculate_anomaly_threshold(config_path, validation_path)
        else:
            print(
                "[3/3] Not enough data for a validation split; "
                "threshold left unchanged. Capture more logs and re-run."
            )

    print("Training complete.")


if __name__ == "__main__":
    config = os.environ.get("CONFIG_PATH", "config/global_config.json")
    archives = os.environ.get("ARCHIVES_PATH", "/var/ossec/logs/archives")
    max_events_env = os.environ.get("MAX_EVENTS")
    max_events = int(max_events_env) if max_events_env else None
    run_training(config, archives, max_events=max_events)
