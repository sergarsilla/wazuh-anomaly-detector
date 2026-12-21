"""Tests for the dataset exporter."""

import gzip
import json
import os
from pathlib import Path

import numpy as np

from src.baseline import BehaviourBaseline, behaviour_key
from src.features import INPUT_DIM
from training.export_dataset import (
    build_vectors,
    export_dataset,
    iter_archive_lines,
    resolve_archive_files,
)


def _write_archives(path: Path, count: int) -> None:
    lines = []
    for i in range(count):
        lines.append(
            json.dumps(
                {
                    "agent": {"id": f"{i:03d}"},
                    "data": {"command": f"ls -la /tmp/{i}", "process_name": "ls"},
                }
            )
        )
    # Add noise the exporter must skip: a corrupt line and a telemetry-free one.
    lines.append("{ broken json")
    lines.append(json.dumps({"agent": {"id": "999"}}))
    path.write_text("\n".join(lines) + "\n")


def test_build_vectors_skips_unusable_lines(tmp_path: Path) -> None:
    archives = tmp_path / "archives.json"
    _write_archives(archives, count=10)
    vectors = build_vectors(str(archives))
    # 10 valid events; the corrupt and dataless lines are dropped.
    assert vectors.shape == (10, INPUT_DIM)
    assert vectors.dtype == np.float32


def test_export_dataset_splits_train_and_validation(tmp_path: Path) -> None:
    archives = tmp_path / "archives.json"
    _write_archives(archives, count=100)
    out_dir = tmp_path / "data"

    total = export_dataset(str(archives), str(out_dir), validation_ratio=0.2)
    assert total == 100

    train = np.load(out_dir / "normal_dataset.npy")
    validation = np.load(out_dir / "validation_dataset.npy")
    assert train.shape[1] == INPUT_DIM
    assert validation.shape[1] == INPUT_DIM
    assert train.shape[0] + validation.shape[0] == 100
    assert validation.shape[0] == 20


def test_export_dataset_no_split_when_ratio_zero(tmp_path: Path) -> None:
    archives = tmp_path / "archives.json"
    _write_archives(archives, count=15)
    out_dir = tmp_path / "data"

    export_dataset(str(archives), str(out_dir), validation_ratio=0.0)
    assert (out_dir / "normal_dataset.npy").exists()
    assert not (out_dir / "validation_dataset.npy").exists()


def _write_gz(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        handle.write(text)


def test_directory_resolves_json_and_gz_but_ignores_log_and_sum(tmp_path: Path) -> None:
    (tmp_path / "archives.json").write_text('{"a":1}\n')
    _write_gz(tmp_path / "2026" / "Jun" / "ossec-archive-19.json.gz", '{"b":2}\n')
    # Plain-text and checksum siblings Wazuh also writes must be ignored.
    (tmp_path / "2026" / "Jun" / "ossec-archive-19.log").write_text("ignored\n")
    (tmp_path / "2026" / "Jun" / "ossec-archive-19.log.sum").write_text("deadbeef\n")

    resolved = resolve_archive_files(str(tmp_path))
    assert any(p.endswith("archives.json") for p in resolved)
    assert any(p.endswith(".json.gz") for p in resolved)
    assert all(not p.endswith((".log", ".sum")) for p in resolved)


def test_same_size_current_day_is_deduplicated(tmp_path: Path) -> None:
    # The live file and its dated, not-yet-compressed copy are byte-identical.
    same = '{"event":"today"}\n'
    (tmp_path / "archives.json").write_text(same)
    dated = tmp_path / "2026" / "Jun" / "ossec-archive-20.json"
    dated.parent.mkdir(parents=True, exist_ok=True)
    dated.write_text(same)
    _write_gz(tmp_path / "2026" / "Jun" / "ossec-archive-19.json.gz", '{"event":"yesterday"}\n')

    resolved = resolve_archive_files(str(tmp_path))
    # One of the two identical copies is dropped; the distinct gz day stays.
    assert len(resolved) == 2


def test_iter_archive_lines_reads_through_gzip_and_skips_blanks(tmp_path: Path) -> None:
    (tmp_path / "archives.json").write_text('{"x":1}\n\n')
    _write_gz(tmp_path / "2026" / "Jun" / "ossec-archive-19.json.gz", '{"y":2}\n')

    lines = list(iter_archive_lines(str(tmp_path)))
    assert '{"x":1}' in lines
    assert '{"y":2}' in lines
    assert "" not in lines


def test_truncated_archive_does_not_abort_the_walk(tmp_path) -> None:
    """A damaged rotated archive must cost its own lines, not the whole history."""
    import gzip as gzip_module

    good = tmp_path / "ossec-archive-01.json.gz"
    with gzip_module.open(good, "wt", encoding="utf-8") as handle:
        handle.write('{"data": {"command": "ls -la"}}\n')

    # Chop the gzip trailer so decompression raises partway through.
    truncated = tmp_path / "ossec-archive-02.json.gz"
    with gzip_module.open(truncated, "wt", encoding="utf-8") as handle:
        handle.write('{"data": {"command": "docker ps"}}\n' * 200)
    truncated.write_bytes(truncated.read_bytes()[:-64])

    later = tmp_path / "ossec-archive-03.json.gz"
    with gzip_module.open(later, "wt", encoding="utf-8") as handle:
        handle.write('{"data": {"command": "systemctl status"}}\n')

    lines = list(iter_archive_lines(str(tmp_path)))

    assert any("ls -la" in line for line in lines)
    assert any("systemctl status" in line for line in lines)


def test_rotated_archives_resolve_in_date_order(tmp_path: Path) -> None:
    for month, day, size in (("Nov", "02", 3), ("Oct", "31", 4), ("Sep", "15", 5), ("Oct", "02", 6)):
        directory = tmp_path / "2026" / month
        directory.mkdir(parents=True, exist_ok=True)
        (directory / f"ossec-archive-{day}.json.gz").write_bytes(b"x" * size)
    (tmp_path / "archives.json").write_bytes(b"x" * 7)

    names = [os.path.relpath(p, tmp_path) for p in resolve_archive_files(str(tmp_path))]

    assert names == [
        "2026/Sep/ossec-archive-15.json.gz",
        "2026/Oct/ossec-archive-02.json.gz",
        "2026/Oct/ossec-archive-31.json.gz",
        "2026/Nov/ossec-archive-02.json.gz",
        "archives.json",
    ]


def test_validation_is_the_most_recent_traffic(tmp_path: Path) -> None:
    archives = tmp_path / "archives.json"
    lines = [json.dumps({"agent": {"id": "001"}, "data": {"command": "x" * (i + 1)}}) for i in range(10)]
    archives.write_text("\n".join(lines) + "\n")
    out_dir = tmp_path / "data"

    export_dataset(str(archives), str(out_dir), validation_ratio=0.2)

    train = np.load(out_dir / "normal_dataset.npy")
    validation = np.load(out_dir / "validation_dataset.npy")
    # Dimension 0 is the command length, so the newest events are the longest.
    assert sorted(validation[:, 0].tolist()) == [9.0, 10.0]
    assert max(train[:, 0]) == 8.0


def test_a_command_repeated_all_day_is_capped(tmp_path: Path) -> None:
    archives = tmp_path / "archives.json"
    loop = {"timestamp": "2026-10-27T10:00:00.000+0000", "agent": {"id": "022"},
            "data": {"command": "/usr/bin/ss -tnH state all", "srcuser": "admin"}}
    other = dict(loop, data={"command": "/usr/bin/docker ps", "srcuser": "admin"})
    next_day = dict(loop, timestamp="2026-10-28T10:00:00.000+0000")
    lines = [json.dumps(loop)] * 500 + [json.dumps(other)] * 3 + [json.dumps(next_day)] * 5
    archives.write_text("\n".join(lines) + "\n")

    capped = build_vectors(str(archives), max_per_command_per_day=50)
    uncapped = build_vectors(str(archives), max_per_command_per_day=None)

    assert capped.shape[0] == 50 + 3 + 5
    assert uncapped.shape[0] == 508


def test_build_vectors_seeds_the_baseline_with_every_event(tmp_path: Path) -> None:
    """The cap limits training rows, not what the baseline learns recurs."""
    archives = tmp_path / "archives.json"
    lines = []
    for day in ("2026-10-26", "2026-10-27", "2026-10-28"):
        event = {"timestamp": f"{day}T10:00:00.000+0000", "agent": {"id": "024"},
                 "data": {"command": "/usr/bin/systemctl is-active demo.service",
                          "srcuser": "snap_daemon"}}
        lines += [json.dumps(event)] * 80
    archives.write_text("\n".join(lines) + "\n")
    baseline = BehaviourBaseline(min_days=3, min_count=5)

    build_vectors(str(archives), max_per_command_per_day=50, baseline=baseline)

    key = behaviour_key(json.loads(lines[0]))
    assert baseline.seen_days(key, "2026-10-29") == 3
    assert baseline.is_established(key, "2026-10-29")
