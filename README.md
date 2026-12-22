# 🛡️ Wazuh Anomaly Detector

Real-time, unsupervised anomaly detection for the [Wazuh](https://wazuh.com/) SIEM,
powered by a PyTorch autoencoder. It tails Wazuh's raw event log, masks sensitive
data locally (ISO 27001), turns each event into a numeric feature vector, and flags
behaviour that deviates from the learned "normal" — injecting alerts straight back
into the Wazuh dashboard.

<p>
  <img alt="Python" src="https://img.shields.io/badge/python-3.11%2B-blue">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-CPU-ee4c2c">
  <img alt="Docker" src="https://img.shields.io/badge/docker-ready-2496ed">
</p>

---

## Table of Contents

- [How it works](#-how-it-works)
- [Features](#-features)
- [Architecture](#-architecture)
- [Tech stack](#-tech-stack)
- [Project structure](#-project-structure)
- [Quick start (Docker)](#-quick-start-docker)
- [Local development](#-local-development)
- [Configuration](#-configuration)
- [Monitoring](#-monitoring)
- [Testing](#-testing)
- [Privacy & ISO 27001](#-privacy--iso-27001)
- [License](#-license)

---

## 🧠 How it works

The system runs in **two phases**:

| Phase | When | What it does |
|-------|------|--------------|
| **Training** | One-off (re-run periodically) | Learns what *normal* traffic looks like and produces a trained model + a dynamic threshold. |
| **Detection** | Continuously (24/7) | Scores live events; anything above the threshold is reported to Wazuh. |

The core idea: an autoencoder is trained **only on normal traffic**. It learns to
reconstruct normal events with low error, but struggles to reconstruct anything it
has never seen (an attack), producing a high **reconstruction error**. When that
error exceeds the dynamic threshold `τ` (a high percentile of the normal-traffic
error, p99.9 by default), the event is flagged as an anomaly.

A command that sets a **risk indicator** (persistence, downloads, credentials,
reverse shells…) is flagged whatever its score. The model learns whatever recurs in
its training data, so a legitimate service that enables a unit every hour can teach
it that touching persistence is normal, and that must not blind the detector. Either
way, [behaviour already established](#learning-what-is-routine-the-behaviour-baseline)
for that host and user does not alert.

Training reads the **full rotated history** Wazuh keeps under
`/var/ossec/logs/archives/` (the gzipped daily archives), not just the current
day, so the model learns a representative "normal" and over-flags far less.

---

## ✨ Features

- **Unsupervised** — no labelled attack data required; learns from normal traffic.
- **Explainable alerts** — each alert carries a calibrated `severity` (how many times
  over `τ`) plus the top per-feature contributors in plain language, so a human (and a
  downstream LLM triage layer) sees *why* an event is anomalous, not just *how much*.
- **Privacy-first (ISO 27001)** — public IPs, emails, JWTs, API keys, credentials and
  private keys are irreversibly masked *before* any analysis.
- **Resilient ingestion** — `tail -f` style reader that survives missing files,
  partial lines and log rotation (inode tracking).
- **History-aware training** — trains on the gzipped rotated archive history, not just
  the current day.
- **CPU-only** — lightweight inference, no GPU needed.
- **Native Wazuh integration** — alerts are injected into the manager's queue socket
  and surfaced via a custom rule in the dashboard.
- **Fully Dockerized** — one image, two commands: train and detect.

---

## 🏗 Architecture

```
TRAINING (one-off)
  archives.json ─► sanitize ─► vectorize (64-D) ─► train autoencoder ─► evaluate (τ)
                                                                  │
                                                                  ▼
                                                          model.pt + config

DETECTION (24/7)
  archives.json ─► sanitize ─► vectorize ─► autoencoder ─► MSE > τ, or risk indicator,
       (tail -f)     (PII)       (64-D)     (reconstruct)     and not routine? ─► inject alert
                                                                           (Wazuh socket)
                                                                              │
                                                                              ▼
                                                                       Wazuh dashboard
```

---

## 🧰 Tech stack

- **Python 3.11+**
- **PyTorch** (CPU build) — the autoencoder
- **NumPy / scikit-learn / pandas** — numeric processing & scaling
- **Docker / Docker Compose** — packaging and deployment

---

## 📁 Project structure

```
wazuh-anomaly-detector/
├── config/
│   └── global_config.json      # Paths, hyperparameters, threshold & scaler params
├── src/
│   ├── ingester.py             # tail -f reader (rotation-safe)
│   ├── sanitizer.py            # ISO 27001 PII/secret masking
│   ├── features.py             # Shannon entropy + hashing trick → 64-D vector
│   ├── model.py                # PyTorch autoencoder (64→8→64)
│   ├── injector.py             # Sends alerts to the Wazuh UNIX socket
│   ├── pipeline.py             # Real-time inference loop
│   └── config.py               # Config load/save helpers
├── training/
│   ├── export_dataset.py       # Build .npy datasets from the archive history (gz-aware)
│   ├── train.py                # Train the autoencoder + fit scaler
│   ├── evaluate.py             # Compute τ (high percentile of error)
│   └── run_training.py         # One-shot: export → train → evaluate
├── scripts/
│   ├── calibrate_threshold.py  # Compare τ candidates + false-positive rates (advisory)
│   ├── validate_detection.py   # Acceptance check: does the model catch attacks?
│   └── profile_archives.py     # Profile archives.json: event/decoder/field coverage
├── rules/
│   └── local_rules.xml         # Custom Wazuh rule (id 100100)
├── models/                     # Trained model.pt lands here (generated)
├── tests/                      # pytest suite
├── .github/workflows/ci.yml    # CI: install CPU torch + run pytest
├── Dockerfile
└── docker-compose.yml
```

---

## 🚀 Quick start (Docker)

Run this **on the Wazuh manager host**. The detector reads the local archives log and
writes to the local Wazuh socket via bind mounts.

> ⚠️ **Order matters.** The detector needs a trained `model.pt`, which is created in the
> training step. Train *before* starting the detector.

```bash
# 1. Install Docker (if needed) and build the image
sudo apt install -y docker.io docker-compose-v2
git clone <YOUR_REPO_URL> wazuh-anomaly-detector
cd wazuh-anomaly-detector
# The live config (with the trained scaler/tau) is not tracked; create it once.
cp config/global_config.example.json config/global_config.json
sudo docker compose build

# 2. Let Wazuh accumulate NORMAL traffic. Training uses the whole archive
#    directory by default (the rotated *.json.gz history), so a few days/weeks
#    of retained archives is plenty — check there is data:
sudo du -sh /var/ossec/logs/archives

# 3. Train the model (one-off: export → train → evaluate).
#    --build keeps the trainer image in sync with the current code; it is
#    required when re-training after a code change. Cap memory on a large
#    history with MAX_EVENTS, or point ARCHIVES_PATH at a single file/glob.
sudo docker compose run --rm --build trainer
# e.g. cap to 1M events:  sudo docker compose run --rm -e MAX_EVENTS=1000000 trainer

# 3b. Check the model catches attacks, not just that it is quiet on normal
#     traffic. Calibration bounds false positives and says nothing about recall.
#     It runs the detector's real decision: score, indicators and baseline.
sudo docker compose run --rm trainer python scripts/validate_detection.py

# 4. Install the Wazuh rule and restart the manager (one-off)
sudo bash -c 'cat rules/local_rules.xml >> /var/ossec/etc/rules/local_rules.xml'
sudo systemctl restart wazuh-manager

# 5. Start the detector (runs 24/7, restarts on reboot)
sudo docker compose up -d detector
```

> 💡 Wazuh only writes to `archives.json` when `<logall_json>yes</logall_json>` is set
> in `/var/ossec/etc/ossec.conf` (then restart the manager). This logs **every** event,
> so watch disk usage (`df -h`) and consider enabling it only during capture windows.

### Changing the features requires a retrain

The scaler and the trained weights are only meaningful for the exact dimension
ordering they were fitted on. Change what a dimension means and the model does
not fail loudly — it scores every event meaninglessly while still publishing
alerts.

`FEATURE_SCHEMA_VERSION` in `src/features.py` guards against that. Training
writes it into the config alongside the scaler, and the detector refuses to
start when it does not match the layout the running build produces:

```
Refusing to score events: model was trained on feature schema v1 but this
build produces v2 vectors. Retrain and recalibrate before running this build.
```

That is the intended outcome, not a bug: the previous model and threshold stay
on disk, so nothing is lost. Retrain (step 3), re-run the acceptance check
(step 3b), and the detector starts again.

Because the deploy path excludes `models/`, `data/` and `config/global_config.json`,
shipping a schema change through CI lands the code without its model. Promote the
retrained `model.pt` and the new `feature_schema_version` / `scaler_*` /
`anomaly_threshold_tau` values together with it.

---

### Retraining a running detector safely

Step 3 writes the new weights, scaler and tau straight into the live config. On a
detector already in service, train a candidate next to it instead, compare, and
only then promote:

```bash
# Candidate config: same settings, its own model file
sudo python3 -c "import json;c=json.load(open('config/global_config.json'));c['model_save_path']='models/candidate.pt';c.setdefault('behaviour_baseline',{})['path']='models/candidate-$(date +%F)-baseline.sqlite';json.dump(c,open('models/candidate.config.json','w'),indent=2)"
# Rotated days only, so today's archives.json stays unseen for the comparison below
sudo docker compose run --rm --build -e CONFIG_PATH=models/candidate.config.json \
  -e 'ARCHIVES_PATH=/var/ossec/logs/archives/*/*/ossec-archive-*.json.gz' trainer

# Acceptance check on both; the candidate must not lose attacks or benign commands
sudo docker compose run --rm trainer python scripts/validate_detection.py config/global_config.json
sudo docker compose run --rm trainer python scripts/validate_detection.py models/candidate.config.json

# Promote: keep the old config for rollback, then restart
sudo cp -p config/global_config.json models/global_config.json.pre-promote
sudo cp models/candidate.config.json config/global_config.json
sudo docker compose restart detector
```

Keep candidates under `models/`: deployment syncs exclude it, while a stray
file under `config/` is deleted by a `--delete` sync. Also compare how many
events each model puts above tau on a day neither was trained on (today's
`archives.json`, left out by the glob above): that number is the alert
volume you will actually get.

What the training set contains matters more than its size:

- **Only executed commands count.** Process inventory and other structured
  `process` objects are not telemetry and are skipped.
- **Loops are capped.** A script running one command every second can outweigh
  everything else the estate does; identical `(day, agent, command)` events
  count at most 50 times.
- **Tau is calibrated on the newest days.** A random validation split draws from
  the days the model trained on and underestimates the tail of a new day.

**Check where tau landed.** A set indicator flag adds about
`INDICATOR_WEIGHT² / INPUT_DIM` (≈0.56) to the error. If the newest days
include legitimate commands that set a flag, the percentile can land just above
that value, and a one-indicator attack then scores barely over the threshold.
When the acceptance check shows attacks at ~1.0x tau, set
`anomaly_threshold_tau` by hand between the highest benign score and the
lowest score of an attack it reports as `raised by: score`, and re-run the check.

### Learning what is routine: the behaviour baseline

The autoencoder judges how unusual an event *looks*; on its own it has no memory
of how often it has already happened. A command that sets an indicator flag
scores above tau every single time, so a monitoring agent restarting a service
hundreds of times a day would alert forever.

The baseline adds that memory. Every scored event is recorded as an occurrence
of its behaviour, `(host, user, command template, indicators)`, where the
template keeps the program and its first positional arguments and masks
numbers, ids and paths. A flagged event whose behaviour was already seen on at least
`min_days` distinct days (and `min_count` times) within the last `window_days`
is treated as routine and not alerted. Behaviours carrying a critical indicator
(an interactive shell, a decoded payload, stopping security tooling, wiping
logs, reading credentials, persistence, privileged accounts…) need `critical_min_days` instead.

- A new behaviour that is flagged always alerts, and the alert carries `behaviour_seen_days` (0 =
  never seen before) for the analyst and the triage layer.
- An indicator other than `package_management` flags the event even below tau. The
  alert keeps its real score and a `severity` below 1, and names the cause in
  `raised_by_indicators` and `explanation`.
- With the baseline disabled or unreadable, every flagged event alerts, limited
  only by `alert_cooldown_seconds`.
- A new risk on a known entry point is a new behaviour: `docker exec … curl`
  being routine does not make `docker exec … curl | sh` routine.
- Counting distinct days means one noisy afternoon teaches nothing.
- Trade-off: something malicious that recurs daily is learnt after
  `critical_min_days` days of alerts. Keep that window longer than the time it
  takes someone to read them.

Training seeds the baseline from the same pass over the archive history, so a
freshly trained detector already knows what is routine; the live detector keeps
learning from then on. When training a candidate next to a running detector,
give it its own dated `behaviour_baseline.path` so the two never write to one
file (a promoted candidate's path becomes the live one, so never reuse it);
training always seeds into an empty file.

### Seeing more than sudo: auditd execve

Out of the box the detector only sees commands run through `sudo`, because that
is the only process telemetry a stock Wazuh agent forwards. A command run
without sudo — a reverse shell in the user's own session, for instance — is
invisible. auditd closes that gap: with an `execve` rule on the agent, Wazuh
decodes every command into `data.audit`, and `include_audit_execve` maps those
records onto the same features sudo events use.

Enable it in this order, because a model never trained on audit events scores
them all as anomalous:

1. On the agent, add an execve rule for login sessions and forward the log:
   ```
   -a always,exit -F arch=b64 -S execve -F auid>=1000 -F auid!=unset -k audit-wazuh-c
   ```
   ```xml
   <localfile><log_format>audit</log_format><location>/var/log/audit/audit.log</location></localfile>
   ```
2. Leave `include_audit_execve` off and let normal traffic accumulate for a few
   days. Watch the archive growth: every process in a pipeline is one event.
3. Set it to `true`, retrain, run the acceptance check, then restart the detector.

## 💻 Local development

For working on the code (tests, experimentation) without Docker:

```bash
# Create a virtual environment (uv recommended)
uv venv --python 3.13 .venv

# Install CPU-only torch (avoids pulling multi-GB CUDA deps) + the rest
VIRTUAL_ENV=.venv uv pip install -r requirements-torch.txt
VIRTUAL_ENV=.venv uv pip install -r requirements.txt -r requirements-dev.txt

# Create the (untracked) live config from the template
cp config/global_config.example.json config/global_config.json

# Run the training steps manually
.venv/bin/python training/export_dataset.py /path/to/archives.json ./data
.venv/bin/python training/train.py config/global_config.json data/normal_dataset.npy
.venv/bin/python training/evaluate.py config/global_config.json data/validation_dataset.npy

# Run the real-time pipeline
.venv/bin/python -m src.pipeline
```

---

## ⚙️ Configuration

All runtime settings live in [`config/global_config.json`](config/global_config.json):

| Key | Description |
|-----|-------------|
| `wazuh_archives_path` | Path to Wazuh's `archives.json` |
| `wazuh_socket_path` | Path to the Wazuh manager queue socket |
| `model_save_path` | Where the trained weights are stored |
| `input_dim` / `latent_dim` | Vector size (64) and bottleneck size (8) |
| `learning_rate` / `batch_size` / `epochs` | Training hyperparameters |
| `anomaly_threshold_tau` | Dynamic alarm threshold (written by `evaluate.py`) |
| `tau_percentile` | Percentile of normal-traffic error used as the threshold (default 99.9) |
| `alert_cooldown_seconds` | Per-signature throttle between repeat alerts, in seconds (default 1800) |
| `include_audit_execve` | Also score auditd `execve` records, not only sudo (default `false`; see below) |
| `behaviour_baseline` | Learned routine: `enabled`, `path`, `min_days`, `min_count`, `window_days`, `critical_min_days` (see below) |
| `scaler_mean` / `scaler_var` | Normalization params (written by `train.py`) |

> `anomaly_threshold_tau`, `scaler_mean` and `scaler_var` start empty/zero and are
> filled automatically during training — you don't edit them by hand.

---

## 📊 Monitoring

| To check… | Command |
|-----------|---------|
| Is the detector running? | `sudo docker compose ps` |
| Is it scoring events? | `scored=` in the `heartbeat` log line; `dropped=` counts lines with no command to score |
| Live detector logs | `sudo docker compose logs -f detector` |
| CPU / RAM usage | `sudo docker stats wazuh-anomaly-detector` |
| Are alerts reaching Wazuh? | `sudo tail -f /var/ossec/logs/alerts/alerts.json \| grep anomaly_detector` |
| Stop everything | `sudo docker compose down` |
| Retrain later | see [Retraining a running detector safely](#retraining-a-running-detector-safely) |

---

## 🧪 Testing

```bash
.venv/bin/python -m pytest tests/
```

The suite covers PII masking, log-rotation handling, feature extraction,
per-feature anomaly explanations, the alert decision and behaviour baseline, the autoencoder, the end-to-end training/threshold
pipeline, socket injection, the gz-aware history exporter and the threshold-calibration
and archive-profiling helpers.

---

## 🔒 Privacy & ISO 27001

Sensitive data never leaves the local sanitizer. `src/sanitizer.py` irreversibly masks
public IPv4 addresses, emails, JWTs, API keys, explicit credentials and private key
blocks before events are vectorized. Private/internal IPs are preserved as behavioural
signal. Note that the raw `archives.json` on disk still contains PII and falls under
your log-protection and retention policies.

---

## 📄 License

Licensed under the Apache License 2.0 — see [`LICENSE`](LICENSE).
