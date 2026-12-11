"""Dashboard IMU (ESP32 + MPU6050) : acquisition, génération des CSV, entraînement et test du MLP.

Lit la sortie série du sketch `sketchrecupdata/sketchrecupdata.ino`, sans le modifier :
    ax:0.01,ay:-0.02,az:1.00,gx:0.12,gy:-0.30,gz:0.05
(accéléro en g, gyro en °/s, la température n'est jamais envoyée).

Lancement :
    uv run python acquisition/dashboard.py              # puis ouvrir http://localhost:8000
    uv run python acquisition/dashboard.py --simulate   # sans ESP32, pour tester

Onglets :
    Acquisition    séances guidées ou libres -> data/raw/session_*.csv
    Dataset        choisit les séances et lance make_dataset.py -> data/dataset/
    Entraînement   lance MLP.py (courbes en direct) -> models/mlp.pt + rapport de test
    Test           évalue le modèle sur des séances choisies, ou prédit en direct avec le capteur
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import re
import subprocess
import sys
import threading
import time
import unicodedata
import webbrowser
from collections import Counter, deque
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import serial
import serial.tools.list_ports

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inference import Model, decimation  # noqa: E402
from class_files import HEADER as CLASS_HEADER, class_csv_path, export_all  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
ACQ = Path(__file__).resolve().parent
INDEX_HTML = ACQ / "index.html"
MAKE_DATASET = ACQ / "make_dataset.py"
NORMALIZE = ACQ / "normalize_sessions.py"
MAKE_REPO_DATASET = ACQ / "make_repo_dataset.py"
REPO = ROOT / "data" / "Dataset_mpu_movement"
MLP_SCRIPT = ROOT / "MLP.py"


class Paths:
    """Tous les fichiers lus/écrits par le dashboard (racine changeable avec --workdir)."""

    def __init__(self, workdir: Path):
        self.raw = workdir / "data" / "raw"
        self.classes = workdir / "data" / "classes"  # un CSV par enregistrement, par classe
        self.dataset = workdir / "data" / "dataset"
        self.normalized = workdir / "data" / "normalized"  # copies normalisées des séances choisies
        self.eval = workdir / "data" / "eval"
        self.models = workdir / "models"
        self.model = self.models / "mlp.pt"
        self.weights = self.models / "mlp_weights.json"
        self.report = self.models / "mlp_report.json"
        self.eval_report = self.models / "mlp_eval.json"


P = Paths(ROOT)

CHANNELS = ["ax", "ay", "az", "gx", "gy", "gz"]
LINE_RE = re.compile(
    r"^\s*ax:(?P<ax>[-+\d.eE]+),ay:(?P<ay>[-+\d.eE]+),az:(?P<az>[-+\d.eE]+),"
    r"gx:(?P<gx>[-+\d.eE]+),gy:(?P<gy>[-+\d.eE]+),gz:(?P<gz>[-+\d.eE]+)\s*$"
)
CALIB_START = "Calibration en cours"
CALIB_END = "Calibration terminee"
FROZEN_ALERT = 10  # lignes identiques d'affilée (au moins) : le MPU6050 ne répond plus (fil SDA/SCL)...
FROZEN_ALERT_S = 0.2  # ...et au moins 0,2 s (60 lignes à 300 Hz)
DEFAULT_BAUD = 921600  # sketch à 300 Hz (l'ancien sketch à 45 Hz était à 115200)
LEGACY_HZ = 45.5  # fréquence des modèles entraînés avant le sketch à 300 Hz
RATE_TOLERANCE = 0.25  # écart relatif de fréquence toléré entre un modèle et le capteur
PRED_RE = re.compile(r"^pred:([A-Za-z0-9_]+),conf:([0-9.]+)$")  # prédiction faite sur l'ESP32 (esp32_gru.ino)
ESP_PRED_MAX_AGE = 2.0  # s : au-delà, la dernière prédiction de l'ESP32 n'est plus affichée
LIVE_SMOOTH = 5  # nb de prédictions moyennées pour l'affichage en direct
RESUME_LEADIN = 3.0  # secondes de décompte à la reprise après une pause


def clean_label(name: str) -> str:
    """Label sûr pour un CSV : ASCII minuscule, espaces -> _, sans virgule."""
    name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()  # montée -> montee
    name = name.strip().lower()
    name = re.sub(r"[\s\-]+", "_", name)
    name = re.sub(r"[^a-z0-9_]", "", name)
    return name


def parse_line(line: str):
    m = LINE_RE.match(line)
    if not m:
        return None
    try:
        return [float(m.group(c)) for c in CHANNELS]
    except ValueError:
        return None


def read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


# --------------------------------------------------------------------------- sources


class SerialSource:
    """Lit les lignes de l'ESP32 sur un port série."""

    def __init__(self, port: str, baud: int):
        self.ser = serial.Serial()
        self.ser.port = port
        self.ser.baudrate = baud
        self.ser.timeout = 0.2
        self._buf = b""
        # DTR/RTS à False avant l'ouverture : pas de reset intempestif à l'ouverture.
        self.ser.dtr = False
        self.ser.rts = False
        self.ser.open()

    def reset_board(self):
        """Redémarre l'ESP32 (broche EN via RTS), ce qui relance la calibration du gyro."""
        self.ser.dtr = False
        self.ser.rts = True
        time.sleep(0.12)
        self.ser.rts = False
        self.ser.reset_input_buffer()
        self._buf = b""

    def readline(self) -> str | None:
        # Lecture par blocs : à 300 lignes/s, ser.readline() (octet par octet) coûte trop cher.
        while b"\n" not in self._buf:
            chunk = self.ser.read(self.ser.in_waiting or 1)
            if not chunk:
                return None
            self._buf += chunk
        raw, self._buf = self._buf.split(b"\n", 1)
        return raw.decode("utf-8", errors="replace") + "\n"

    def close(self):
        try:
            self.ser.close()
        except Exception:
            pass


class SimulatedSource:
    """Imite exactement la sortie du sketch (calibration, ligne parasite, 300 Hz).

    Le signal dépend du label en cours d'enregistrement, pour pouvoir vérifier
    toute la chaîne jusqu'au dataset sans ESP32.
    """

    def __init__(self, app: "App"):
        self.app = app
        self._queue: deque[str] = deque()
        self._next = time.monotonic()
        self._t0 = time.monotonic()
        self.reset_board()

    def reset_board(self):
        self._queue.clear()
        self._queue.extend(["\x00\xffets Jul 29 2019 12:21:46 garbage\n", CALIB_START + ", ne bouge pas le capteur\n"])
        self._calib_until = time.monotonic() + 1.2

    def readline(self) -> str | None:
        if self._queue:
            return self._queue.popleft()
        now = time.monotonic()
        if self._calib_until:
            if now < self._calib_until:
                time.sleep(0.05)
                return None
            self._calib_until = 0
            return CALIB_END + "\n"
        if now < self._next:
            time.sleep(self._next - now)
        self._next = max(self._next + 1 / 300, time.monotonic() - 0.1)
        t = time.monotonic() - self._t0
        label = self.app.current_label() or self.app.sim_label or "repos"
        k = (sum(map(ord, label)) % 7) + 1
        amp = 0.0 if label == "repos" else 1.0
        n = lambda s: random.gauss(0, s)
        ax = amp * 0.6 * math.sin(2 * math.pi * 0.4 * k * t) + n(0.02)
        ay = amp * 0.4 * math.cos(2 * math.pi * 0.3 * k * t) + n(0.02)
        az = 1.0 + amp * 0.3 * math.sin(2 * math.pi * 0.2 * k * t) + n(0.02)
        gx = amp * 120 * math.cos(2 * math.pi * 0.4 * k * t) + n(1.0)
        gy = amp * 80 * math.sin(2 * math.pi * 0.25 * k * t) + n(1.0)
        gz = amp * 40 * k * math.sin(2 * math.pi * 0.1 * k * t) + n(1.0)
        return f"ax:{ax:.2f},ay:{ay:.2f},az:{az:.2f},gx:{gx:.2f},gy:{gy:.2f},gz:{gz:.2f}\n"

    def close(self):
        pass


# --------------------------------------------------------------------------- enregistrement


class Recorder:
    """Écrit une séance dans data/raw/ au fil de l'eau."""

    def __init__(self, meta: dict, buffered: bool = False):
        # buffered (séance guidée) : une répétition n'est écrite qu'une fois complète, pour pouvoir
        # jeter celle qu'une pause interrompt.
        self.buffered = buffered
        self._pending: list = []
        self._pending_seg: tuple | None = None  # (segment_id, label)
        P.raw.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.session_id = f"session_{stamp}"
        self.csv_path = P.raw / f"{self.session_id}.csv"
        self.json_path = P.raw / f"{self.session_id}.json"
        self.meta = dict(meta, session_id=self.session_id, started_at=datetime.now().isoformat(timespec="seconds"))
        self._f = open(self.csv_path, "w", newline="", encoding="utf-8")
        self._w = csv.writer(self._f)
        self._w.writerow(["session_id", "segment_id", "label", "sample_idx", "t", *CHANNELS])
        self._t0 = time.monotonic()
        self._last_flush = self._t0
        self.rows = 0
        self.rows_per_label: dict[str, int] = {}
        self.segments: list[dict] = []
        self._seg_rows = 0
        self._seg_f = None  # CSV de l'enregistrement en cours dans data/classes/<label>/
        self._seg_w = None
        self._seg_path: Path | None = None

    def _close_segment_file(self):
        if self._seg_f:
            self._seg_f.close()
            if self._seg_rows == 0 and self._seg_path:
                self._seg_path.unlink(missing_ok=True)
        self._seg_f = self._seg_w = self._seg_path = None

    def commit_segment(self):
        """Écrit la répétition en mémoire (séance CSV + data/classes/<label>/)."""
        if not self._pending_seg:
            return
        (seg_id, label), rows = self._pending_seg, self._pending
        self._pending_seg, self._pending = None, []
        if not rows:
            return
        self._w.writerows(rows)
        self._f.flush()
        path = class_csv_path(P.classes, label, self.session_id, seg_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(CLASS_HEADER)
            w.writerows(rows)
        self.rows += len(rows)
        self.rows_per_label[label] = self.rows_per_label.get(label, 0) + len(rows)
        self.segments.append({"segment_id": seg_id, "label": label, "rows": len(rows)})

    def discard_segment(self):
        """Oublie la répétition en cours (interrompue par une pause)."""
        self._pending_seg, self._pending = None, []

    def start_segment(self, segment_id: int, label: str):
        if self.buffered:
            self.commit_segment()
            self._pending_seg, self._pending = (segment_id, label), []
            return
        self._close_segment_file()
        self.segments.append({"segment_id": segment_id, "label": label, "rows": 0})
        self._seg_rows = 0
        self._seg_path = class_csv_path(P.classes, label, self.session_id, segment_id)
        self._seg_path.parent.mkdir(parents=True, exist_ok=True)
        self._seg_f = open(self._seg_path, "w", newline="", encoding="utf-8")
        self._seg_w = csv.writer(self._seg_f)
        self._seg_w.writerow(CLASS_HEADER)

    def write(self, segment_id: int, label: str, t_host: float, values: list[float]):
        t = t_host - self._t0
        if self.buffered:
            if self._pending_seg:
                self._pending.append([self.session_id, segment_id, label, len(self._pending), f"{t:.4f}", *values])
            return
        row = [self.session_id, segment_id, label, self._seg_rows, f"{t:.4f}", *values]
        self._w.writerow(row)
        if self._seg_w:
            self._seg_w.writerow(row)
        self._seg_rows += 1
        self.rows += 1
        self.rows_per_label[label] = self.rows_per_label.get(label, 0) + 1
        if self.segments:
            self.segments[-1]["rows"] = self._seg_rows
        if t_host - self._last_flush > 1.0:
            self._f.flush()
            if self._seg_f:
                self._seg_f.flush()
            self._last_flush = t_host

    def close(self, status: str, measured_hz: float | None):
        # une répétition inachevée (séance arrêtée en plein mouvement) n'est pas gardée
        self.commit_segment() if status == "terminee" else self.discard_segment()
        self._f.close()
        self._close_segment_file()
        segs = [s for s in self.segments if s["rows"] > 0]
        total_s = sum(s["rows"] for s in segs) / measured_hz if measured_hz else None
        self.meta.update(
            status=status,
            ended_at=datetime.now().isoformat(timespec="seconds"),
            rows=self.rows,
            rows_per_label=self.rows_per_label,
            measured_hz=round(measured_hz, 2) if measured_hz else None,
            recorded_seconds=round(total_s, 1) if total_s else None,
            segments=segs,
            channels=CHANNELS,
            units={"ax": "g", "ay": "g", "az": "g", "gx": "deg/s", "gy": "deg/s", "gz": "deg/s"},
        )
        self.json_path.write_text(json.dumps(self.meta, indent=2, ensure_ascii=False), encoding="utf-8")
        if self.rows == 0:
            self.csv_path.unlink(missing_ok=True)
            self.json_path.unlink(missing_ok=True)


# --------------------------------------------------------------------------- tâches (CSV, entraînement, test)


class Job:
    """Lance un ou plusieurs scripts Python à la suite et garde leur sortie pour le navigateur."""

    def __init__(self, kind: str, steps: list[list[str]], on_done=None):
        self.kind = kind
        self.steps = steps
        self.on_done = on_done
        self.status = "running"  # running | done | error | stopped
        self.log: deque[str] = deque(maxlen=400)
        self.progress: list[dict] = []
        self.result: str | None = None
        self.started = datetime.now().isoformat(timespec="seconds")
        self.ended = None
        self.proc: subprocess.Popen | None = None
        self._stop = False
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        for argv in self.steps:
            if self._stop:
                break
            self.log.append("$ " + " ".join(Path(a).name if os.path.isabs(a) else a for a in argv[1:]))
            try:
                self.proc = subprocess.Popen(
                    [sys.executable, "-u", *argv[1:]] if argv[0] == "python" else argv,
                    cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    text=True, encoding="utf-8", errors="replace", env=env, creationflags=flags,
                )
            except OSError as e:
                self.log.append(f"Impossible de lancer : {e}")
                self.status = "error"
                break
            for line in self.proc.stdout:
                line = line.rstrip("\n")
                if line.startswith("@@PROGRESS "):
                    try:
                        self.progress.append(json.loads(line[11:]))
                    except ValueError:
                        pass
                elif line.startswith("@@RESULT "):
                    try:
                        self.result = json.loads(line[9:]).get("report")
                    except ValueError:
                        pass
                elif "Failed to initialize NumPy" not in line and "cpu = _conversion_method" not in line:
                    self.log.append(line)
            rc = self.proc.wait()
            if self._stop:
                self.status = "stopped"
                break
            if rc != 0:
                self.status = "error"
                self.log.append(f"(code de sortie {rc})")
                break
        if self.status == "running":
            self.status = "done"
        self.ended = datetime.now().isoformat(timespec="seconds")
        if self.on_done:
            self.on_done(self)

    def stop(self):
        self._stop = True
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()

    def snapshot(self, progress_since: int = 0):
        return {
            "kind": self.kind,
            "status": self.status,
            "log": list(self.log),
            "progress": self.progress[progress_since:],
            "progress_total": len(self.progress),
            "started": self.started,
            "ended": self.ended,
        }


# --------------------------------------------------------------------------- état global


class App:
    def __init__(self, simulate: bool):
        self.simulate = simulate
        self.lock = threading.RLock()
        self.source = None
        self.port = None
        self.reader: threading.Thread | None = None
        self.stop_reader = threading.Event()
        self.conn_state = "disconnected"  # disconnected | waiting | calibrating | streaming | error
        self.error = ""
        self.calibration_seen = False
        self.last_text = ""
        self.buffer: deque = deque(maxlen=4000)  # (idx, t, values) : plus de 10 s à 300 Hz
        self.sample_idx = 0
        self.rate_times: deque = deque(maxlen=600)
        self.bad_lines = 0
        self.esp_pred = None
        self.esp_hist: deque = deque(maxlen=12)
        self.last_values = None
        self.frozen_run = 0  # lignes identiques d'affilée : capteur figé si assez longtemps (FROZEN_ALERT_S)
        # enregistrement
        self.recorder: Recorder | None = None
        self.mode = None  # None | "guided" | "manual" | "manual_paused"
        self.plan: list[dict] = []
        self.plan_t0 = 0.0
        self.paused_at: float | None = None  # séance guidée en pause depuis...
        self.pause_el = 0.0  # temps de séance au moment de la pause
        self.resume_target = 0.0  # temps de séance où reprendre (début de la répétition interrompue)
        self.segment_id = -1
        self.manual_label = None
        self.last_session: dict | None = None
        # tâches et test en direct
        self.job: Job | None = None
        self.live_on = False
        self.live_model: Model | None = None
        self.live_model_mtime = 0.0
        self._live_loading = None  # mtime du modèle CNN/GRU en cours de chargement (PyTorch, en fond)
        self._live_error = ""
        self.live_hist: deque = deque(maxlen=LIVE_SMOOTH)
        self.live_last_idx = -1
        self.live_lock = threading.Lock()  # plusieurs onglets peuvent interroger en même temps
        self.sim_label = None  # label imité par la simulation en test direct

    # ---------- connexion
    def connect(self, port: str, baud: int, reset: bool):
        self.disconnect()
        with self.lock:
            self.error = ""
            self.calibration_seen = False
            self.rate_times.clear()
            self.last_text = ""
            self.bad_lines = 0
            self.esp_pred = None
            self.esp_hist.clear()
            self.frozen_run = 0
            self.last_values = None
            try:
                if port == "SIMULATION":
                    self.source = SimulatedSource(self)
                    self.port = "SIMULATION"
                else:
                    self.source = SerialSource(port, baud)
                    self.port = port
                    if reset:
                        self.source.reset_board()
            except serial.SerialException as e:
                self.conn_state = "error"
                msg = str(e)
                if "PermissionError" in msg or "Access is denied" in msg or "Accès refusé" in msg:
                    msg = f"{port} est déjà utilisé (Moniteur série Arduino ouvert ?). Ferme-le puis réessaie."
                self.error = msg
                return False
            self.conn_state = "waiting"
            self.stop_reader.clear()
            self.reader = threading.Thread(target=self._read_loop, daemon=True)
            self.reader.start()
            return True

    def disconnect(self):
        self.stop_recording("interrompue (déconnexion)")
        self.stop_reader.set()
        if self.reader:
            self.reader.join(timeout=2)
        with self.lock:
            if self.source:
                self.source.close()
            self.source = None
            self.reader = None
            self.port = None
            if self.conn_state != "error":
                self.conn_state = "disconnected"

    def reset_board(self):
        with self.lock:
            if not self.source:
                return False
            self.stop_recording("interrompue (reset)")
            self.source.reset_board()
            self.conn_state = "waiting"
            self.calibration_seen = False
            self.rate_times.clear()
            self.live_hist.clear()
            return True

    def _read_loop(self):
        src = self.source
        while not self.stop_reader.is_set():
            try:
                line = src.readline()
            except Exception as e:  # câble débranché, etc.
                with self.lock:
                    self.conn_state = "error"
                    self.error = f"Lecture série interrompue : {e}"
                self.stop_recording("interrompue (erreur série)")
                return
            if line is None:
                continue
            t = time.monotonic()
            values = parse_line(line)
            with self.lock:
                if values is None:
                    txt = line.strip()
                    pm = PRED_RE.match(txt)
                    if pm:  # le modèle embarqué a classé les 2 dernières secondes
                        label, conf = pm.group(1), float(pm.group(2))
                        if not self.esp_hist or self.esp_hist[-1]["label"] != label:
                            self.esp_hist.append({"label": label, "t": t})
                        self.esp_pred = {"label": label, "conf": conf, "t": t}
                        continue
                    if CALIB_START in txt:
                        self.conn_state = "calibrating"
                    elif CALIB_END in txt:
                        self.calibration_seen = True
                        self.conn_state = "streaming"
                    elif txt:
                        self.bad_lines += 1
                    if txt:
                        self.last_text = txt[:120]
                    continue
                self.conn_state = "streaming"
                self.frozen_run = self.frozen_run + 1 if values == self.last_values else 0
                self.last_values = values
                self.sample_idx += 1
                self.buffer.append((self.sample_idx, t, values))
                self.rate_times.append(t)
                self._handle_sample(t, values)

    def measured_hz(self) -> float | None:
        if len(self.rate_times) < 20:
            return None
        span = self.rate_times[-1] - self.rate_times[0]
        return (len(self.rate_times) - 1) / span if span > 0 else None

    # ---------- protocole
    def current_label(self):
        with self.lock:
            if self.mode == "manual":
                return self.manual_label
            if self.mode == "guided" and self.paused_at is None:
                seg = self._current_plan_step(time.monotonic())
                if seg and seg["kind"] == "move":
                    return seg["label"]
        return None

    def _elapsed(self, now: float) -> float:
        return self.pause_el if self.paused_at is not None else now - self.plan_t0

    def _current_plan_step(self, now: float):
        el = self._elapsed(now)
        for step in self.plan:
            if step["start"] <= el < step["end"]:
                return step
        return None

    def _handle_sample(self, t: float, values):
        if not self.recorder:
            return
        if self.mode == "manual":
            self.recorder.write(self.segment_id, self.manual_label, t, values)
            return
        if self.mode != "guided" or not self.plan or self.paused_at is not None:
            return
        step = self._current_plan_step(t)
        if step is None:
            if t - self.plan_t0 >= self.plan[-1]["end"]:
                self.stop_recording("terminee")
            return
        if step["kind"] != "move":
            if self.segment_id != -1:  # la répétition vient de finir : on l'écrit
                self.recorder.commit_segment()
                self.segment_id = -1
            return
        if step["segment_id"] != self.segment_id:
            self.segment_id = step["segment_id"]
            self.recorder.start_segment(self.segment_id, step["label"])
        self.recorder.write(self.segment_id, step["label"], t, values)

    def _job_running(self):
        return self.job is not None and self.job.status == "running"

    def start_guided(self, cfg: dict):
        with self.lock:
            if self.conn_state != "streaming":
                return "Le capteur n'envoie pas encore de données."
            if self.recorder:
                return "Un enregistrement est déjà en cours."
            if self._job_running():
                return "Une tâche (CSV/entraînement/test) tourne : attends la fin pour enregistrer (elle charge le processeur)."
            labels = [clean_label(m) for m in cfg.get("movements", [])]
            labels = [l for l in labels if l]
            if not labels:
                return "Ajoute au moins un mouvement."
            seg_s = float(cfg.get("segment_seconds", 10))
            reps = int(cfg.get("repetitions", 5))
            pause = float(cfg.get("pause_seconds", 3))
            countdown = float(cfg.get("countdown_seconds", 5))
            if seg_s < 1 or reps < 1 or pause < 0 or countdown < 0:
                return "Paramètres invalides."
            # par blocs : toutes les répétitions d'un mouvement, puis le suivant
            plan, t, seg = [], 0.0, 0
            order_all = []
            for lab in labels:
                if countdown > 0:  # annonce du nouveau mouvement
                    plan.append({"kind": "countdown", "start": t, "end": t + countdown, "label": lab})
                    t += countdown
                for r in range(reps):
                    if r > 0 and pause > 0:
                        plan.append({"kind": "pause", "start": t, "end": t + pause, "label": None})
                        t += pause
                    plan.append({"kind": "move", "start": t, "end": t + seg_s, "label": lab, "segment_id": seg, "rep": r + 1, "reps": reps})
                    t += seg_s
                    seg += 1
                    order_all.append(lab)
            self.plan = plan
            self.mode = "guided"
            self.segment_id = -1
            self.recorder = Recorder(
                {
                    "mode": "guided",
                    "port": self.port,
                    "movements": labels,
                    "segment_seconds": seg_s,
                    "repetitions": reps,
                    "pause_seconds": pause,
                    "countdown_seconds": countdown,
                    "order": "blocs",
                    "gyro_calibration_seen": self.calibration_seen,
                },
                buffered=True,
            )
            self.plan_t0 = time.monotonic()
            self.paused_at = None
            return None

    def pause_guided(self):
        """Met la séance guidée en pause. Une répétition interrompue est jetée et refaite à la reprise."""
        with self.lock:
            if self.mode != "guided" or not self.recorder:
                return "Pas de séance guidée en cours."
            if self.paused_at is not None:
                return None
            now = time.monotonic()
            el = now - self.plan_t0
            step = self._current_plan_step(now)
            if step and step["kind"] == "move":
                self.recorder.discard_segment()
                self.segment_id = -1
                target = step["start"]
            elif step:
                target = step["end"]  # reste de la pause / du décompte remplacé par le décompte de reprise
            else:
                target = el
            self.pause_el, self.resume_target, self.paused_at = el, target, now
            return None

    def resume_guided(self):
        with self.lock:
            if self.mode != "guided" or self.paused_at is None:
                return None
            target, lead = self.resume_target, RESUME_LEADIN
            nxt = next((st for st in self.plan if st["kind"] == "move" and st["start"] >= target), None)
            for st in self.plan:
                if st["start"] >= target:
                    st["start"] += lead
                    st["end"] += lead
            self.plan.append({"kind": "countdown", "start": target, "end": target + lead, "label": nxt and nxt["label"], "resume": True})
            self.plan.sort(key=lambda st: st["start"])
            self.plan_t0 = time.monotonic() - target
            self.paused_at = None
            return None

    def start_manual(self, label: str):
        with self.lock:
            label = clean_label(label)
            if self.conn_state != "streaming":
                return "Le capteur n'envoie pas encore de données."
            if not label:
                return "Label vide."
            if self.recorder and self.mode == "guided":
                return "Un enregistrement guidé est en cours."
            if self._job_running():
                return "Une tâche (CSV/entraînement/test) tourne : attends la fin pour enregistrer."
            if not self.recorder:
                self.recorder = Recorder({"mode": "manual", "port": self.port, "gyro_calibration_seen": self.calibration_seen})
                self.segment_id = -1
            self.mode = "manual"
            self.segment_id += 1
            self.manual_label = label
            self.recorder.start_segment(self.segment_id, label)
            return None

    def pause_manual(self):
        with self.lock:
            if self.mode == "manual":
                self.manual_label = None
                self.mode = "manual_paused"

    def stop_recording(self, status="arretee"):
        with self.lock:
            rec = self.recorder
            if not rec:
                return
            hz = self.measured_hz()
            rec.close(status, hz)
            self.last_session = {
                "session_id": rec.session_id,
                "rows": rec.rows,
                "rows_per_label": rec.rows_per_label,
                "status": status,
                "file": rec.csv_path.name if rec.rows else None,
            }
            self.recorder = None
            self.mode = None
            self.plan = []
            self.paused_at = None
            self.manual_label = None

    # ---------- tâches
    def _start_job(self, kind, steps, on_done=None):
        with self.lock:
            if self._job_running():
                return f"Une tâche « {self.job.kind} » tourne déjà."
            if self.recorder:
                return "Un enregistrement est en cours : termine-le d'abord."
            self.job = Job(kind, steps, on_done)
            return None

    def build_dataset(self, b: dict):
        sessions = [s for s in b.get("sessions", []) if re.fullmatch(r"session_[A-Za-z0-9_]+", s)]
        if not sessions:
            return "Choisis au moins une séance."
        argv = ["python", str(MAKE_DATASET), "--raw", str(P.raw), "--out", str(P.dataset), "--sessions", *sessions]
        for key, flag, cast in (("window", "--window", int), ("stride", "--stride", int), ("trim", "--trim", float), ("test_ratio", "--test-ratio", float)):
            if b.get(key) not in (None, ""):
                argv += [flag, str(cast(b[key]))]
        exclude = [clean_label(x) for x in b.get("exclude", []) if clean_label(x)]
        if exclude:
            argv += ["--exclude", *exclude]
        return self._start_job("dataset", [argv])

    def build_repo_dataset(self, b: dict):
        """Dataset des 7 personnes du dépôt GitHub : 100 Hz, une répétition = une fenêtre normalisée sur elle-même."""
        if not REPO.exists():
            return f"Dépôt introuvable : {REPO}. Clone Dataset_mpu_movement dans data/."
        argv = ["python", str(MAKE_REPO_DATASET), "--repo", str(REPO), "--out", str(P.dataset)]
        if b.get("test_ratio") not in (None, ""):
            argv += ["--test-ratio", str(float(b["test_ratio"]))]
        exclude = [clean_label(x) for x in b.get("exclude", []) if clean_label(x)]
        if exclude:
            argv += ["--exclude", *exclude]
        return self._start_job("dataset", [argv])

    def normalize(self, b: dict):
        sessions = [s for s in b.get("sessions", []) if re.fullmatch(r"session_[A-Za-z0-9_]+", s)]
        if not sessions:
            return "Choisis au moins une séance."
        argv = ["python", str(NORMALIZE), "--raw", str(P.raw), "--out", str(P.normalized), "--sessions", *sessions]
        exclude = [clean_label(x) for x in b.get("exclude", []) if clean_label(x)]
        if exclude:
            argv += ["--exclude", *exclude]
        return self._start_job("normalize", [argv])

    def train(self, b: dict):
        if not (P.dataset / "dataset_info.json").exists():
            return "Pas encore de dataset : génère d'abord les CSV (onglet Dataset)."
        argv = ["python", str(MLP_SCRIPT), "--progress-json", "--data", str(P.dataset), "--out", str(P.model)]
        if b.get("arch") in ("mlp", "cnn", "gru"):
            argv += ["--arch", b["arch"]]
        hidden = [int(h) for h in re.findall(r"\d+", str(b.get("hidden", "")))]
        if hidden:
            argv += ["--hidden", *map(str, hidden)]
        for key, flag, cast in (("dropout", "--dropout", float), ("epochs", "--epochs", int), ("patience", "--patience", int),
                                ("lr", "--lr", float), ("weight_decay", "--weight-decay", float), ("noise", "--noise", float),
                                ("seed", "--seed", int), ("batch", "--batch", int)):
            if b.get(key) not in (None, ""):
                argv += [flag, str(cast(b[key]))]
        return self._start_job("train", [argv])

    def evaluate(self, b: dict):
        sessions = [s for s in b.get("sessions", []) if re.fullmatch(r"session_[A-Za-z0-9_]+", s)]
        if not sessions:
            return "Choisis au moins une séance à tester."
        rep = read_json(P.report)
        if not rep or not P.model.exists():
            return "Pas encore de modèle : entraîne-le d'abord."
        ds = rep.get("dataset") or {}
        model_hz = ds.get("sample_rate_hz") or LEGACY_HZ
        off = []
        for sid in sessions:
            hz = (read_json(P.raw / f"{sid}.json") or {}).get("measured_hz")
            if hz and abs(hz / model_hz - 1) > RATE_TOLERANCE:
                off.append(f"{sid} ({hz:.0f} Hz)")
        if off:
            return (f"Le modèle a été entraîné à {model_hz:.0f} Hz : impossible de le tester sur {', '.join(off)}. "
                    "Réentraîne-le sur des séances à la même fréquence.")
        mk = ["python", str(MAKE_DATASET), "--raw", str(P.raw), "--out", str(P.eval), "--sessions", *sessions,
              "--test-ratio", "1", "--window", str(ds.get("window") or 50), "--stride", str(ds.get("stride") or 10)]
        if ds.get("trim_seconds") is not None:
            mk += ["--trim", str(ds["trim_seconds"])]
        ev = ["python", str(MLP_SCRIPT), "--eval-only", "--progress-json", "--data", str(P.eval), "--out", str(P.model)]
        err = self._start_job("eval", [mk, ev])
        if err is None:
            P.eval_report.unlink(missing_ok=True)  # pas d'ancien résultat affiché sous un nouvel échec
        return err

    def stop_job(self):
        if self._job_running():
            self.job.stop()

    # ---------- test en direct
    def live_start(self):
        if not P.weights.exists():
            return "Pas encore de modèle : entraîne-le d'abord."
        with self.lock:
            self.live_on = True
            self.sim_label = None
            self.live_hist.clear()
            self.live_last_idx = -1
        return None

    def live_stop(self):
        with self.lock:
            self.live_on = False
            self.sim_label = None

    def _live_model(self):
        """(modèle, état) : état None si prêt, sinon "no_model", "loading" ou "load_error".

        Un CNN / GRU a besoin de PyTorch (10 à 20 s à charger) : chargé dans un fil à part
        pour ne pas bloquer le dashboard pendant ce temps.
        """
        try:
            mt = P.weights.stat().st_mtime
        except OSError:
            return None, "no_model"
        if self.live_model is not None and mt == self.live_model_mtime:
            return self.live_model, None
        if self._live_loading == mt:
            return None, "load_error" if self._live_error else "loading"
        if Model.needs_torch(P.weights):
            self._live_loading, self._live_error = mt, ""

            def load():
                try:
                    m = Model(P.weights)
                except Exception as e:  # fichier corrompu, architecture inconnue...
                    self._live_error = str(e)
                    return
                with self.live_lock:
                    self.live_model, self.live_model_mtime = m, mt
                    self.live_hist.clear()
                    self._live_loading = None

            threading.Thread(target=load, daemon=True).start()
            return None, "loading"
        self.live_model = Model(P.weights)
        self.live_model_mtime = mt
        self.live_hist.clear()
        return self.live_model, None

    def live_snapshot(self, window_copy, last_idx, hz, frozen, streaming):
        """Calculé hors verrou, sur une copie des derniers échantillons."""
        model, st = self._live_model()
        if model is None:
            return {"status": st, "error": self._live_error}
        base = {"labels": model.labels, "window": model.window, "model_created_at": model.created_at, "arch": model.arch}
        if not streaming:
            return {**base, "status": "not_streaming"}
        if frozen:
            self.live_hist.clear()
            return {**base, "status": "frozen"}
        # modèle à 100 Hz et capteur à 300 Hz : moyenne de k = 3 échantillons, comme pour le dataset
        k = decimation(hz, model.sample_rate_hz, RATE_TOLERANCE)
        if k is None:
            self.live_hist.clear()
            return {**base, "status": "rate_mismatch", "model_hz": model.sample_rate_hz, "hz": hz}
        need = model.window * k
        w = window_copy[-need:]
        if len(w) < need:
            return {**base, "status": "waiting", "have": len(w) // k}
        # pas de fenêtre à cheval sur un trou (reset, câble...)
        expected = (need - 1) / (hz or model.sample_rate_hz)
        if w[-1][0] - w[0][0] > 1.5 * expected + 0.2:
            self.live_hist.clear()
            return {**base, "status": "waiting", "have": 0}
        if last_idx != self.live_last_idx:
            vals = [v for _, v in w]
            if k > 1:
                vals = [[sum(vals[i + j][c] for j in range(k)) / k for c in range(len(vals[0]))] for i in range(0, need, k)]
            self.live_hist.append(model.predict(vals))
            self.live_last_idx = last_idx
        if not self.live_hist:
            return {**base, "status": "waiting", "have": len(w)}
        probs = self.live_hist[-1]
        smooth = [sum(p[i] for p in self.live_hist) / len(self.live_hist) for i in range(len(model.labels))]
        top = max(range(len(smooth)), key=smooth.__getitem__)
        return {**base, "status": "ok", "probs": probs, "smooth": smooth, "top": model.labels[top], "confidence": smooth[top]}

    # ---------- état pour le navigateur
    def snapshot(self, since: int) -> dict:
        with self.lock:
            samples = [[i, round(t, 4), *v] for (i, t, v) in self.buffer if i > since]
            if len(samples) > 600:
                samples = samples[-600:]
            now = time.monotonic()
            guided = None
            if self.mode == "guided" and self.plan:
                el = self._elapsed(now)
                step = self._current_plan_step(now)
                moves = [s for s in self.plan if s["kind"] == "move"]
                nxt = next((s for s in moves if s["start"] > el), None)
                done = sum(1 for s in moves if s["end"] <= el)
                cur = step if step and step["kind"] == "move" else nxt
                guided = {
                    "step": step and {k: step[k] for k in ("kind", "label")},
                    "remaining": round(step["end"] - el, 2) if step else 0,
                    "step_duration": (step["end"] - step["start"]) if step else 1,
                    "next": nxt["label"] if nxt else None,
                    "done": done,
                    "total": len(moves),
                    "elapsed": round(el, 1),
                    "duration": self.plan[-1]["end"],
                    "paused": self.paused_at is not None,
                    "resume": bool(step and step.get("resume")),
                    "rep": cur and cur["rep"],
                    "reps": cur and cur["reps"],
                    "block_label": cur and cur["label"],
                }
            rec = self.recorder
            hz = self.measured_hz()
            frozen = self.frozen_run >= max(FROZEN_ALERT, FROZEN_ALERT_S * (hz or 0))
            live_args = None
            if self.live_on:
                tail = list(self.buffer)[-1200:]
                live_args = ([(t, v) for (_, t, v) in tail], self.sample_idx, hz, frozen, self.conn_state == "streaming")
            job = self.job
            snap = {
                "now": round(now, 4),
                "conn": {
                    "state": self.conn_state,
                    "port": self.port,
                    "error": self.error,
                    "calibration_seen": self.calibration_seen,
                    "last_text": self.last_text,
                    "hz": round(hz or 0, 1),
                    "bad_lines": self.bad_lines,
                    "frozen": frozen,
                },
                "esp": self.esp_pred
                and now - self.esp_pred["t"] < ESP_PRED_MAX_AGE
                and {
                    "label": self.esp_pred["label"],
                    "conf": self.esp_pred["conf"],
                    "history": [{"label": h["label"], "ago": round(now - h["t"], 1)} for h in self.esp_hist],
                },
                "rec": rec
                and {
                    "session_id": rec.session_id,
                    "mode": self.mode,
                    "rows": rec.rows,
                    "rows_per_label": rec.rows_per_label,
                    "label": self.manual_label,
                },
                "guided": guided,
                "last_session": self.last_session,
                "job": job and {"kind": job.kind, "status": job.status},
                "samples": samples,
            }
        if live_args:
            with self.live_lock:
                snap["live"] = self.live_snapshot(*live_args)
        else:
            snap["live"] = None
        return snap


def list_sessions():
    out = []
    if P.raw.exists():
        for j in sorted(P.raw.glob("session_*.json"), reverse=True):
            m = read_json(j)
            if not m or not (P.raw / f"{j.stem}.csv").exists():
                continue
            out.append(
                {
                    "session_id": m.get("session_id"),
                    "started_at": m.get("started_at"),
                    "mode": m.get("mode"),
                    "status": m.get("status"),
                    "rows": m.get("rows"),
                    "rows_per_label": m.get("rows_per_label"),
                    "measured_hz": m.get("measured_hz"),
                    "recorded_seconds": m.get("recorded_seconds"),
                    "segments": len(m.get("segments") or []),
                    "segments_per_label": dict(Counter(s["label"] for s in m.get("segments") or [] if s.get("rows"))),
                }
            )
    return out


def model_state():
    """Rapport d'entraînement, dernière évaluation, et cohérence avec le dataset actuel."""
    info = read_json(P.dataset / "dataset_info.json")
    rep = read_json(P.report) if P.model.exists() else None
    ev = read_json(P.eval_report) if rep else None
    if ev and rep and ev.get("model_created_at") != rep.get("created_at"):
        ev = None  # évaluation d'un ancien modèle
    stale = None
    if rep and info:
        d = rep.get("dataset") or {}
        diffs = []
        if sorted(d.get("sessions") or []) != sorted(info.get("sessions") or []):
            diffs.append("séances")
        for k, name in (("window", "fenêtre"), ("stride", "pas"), ("labels", "labels")):
            if d.get(k) != info.get(k):
                diffs.append(name)
        stale = diffs or None
    return {"dataset": info, "report": rep, "eval": ev, "stale": stale}


def list_ports(simulate: bool):
    ports = [{"device": "SIMULATION", "description": "Données simulées (test sans ESP32)"}] if simulate else []
    for p in serial.tools.list_ports.comports():
        ports.append({"device": p.device, "description": p.description})
    return ports


# --------------------------------------------------------------------------- HTTP


def make_handler(app: App):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _json(self, obj, code=200):
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _body(self):
            n = int(self.headers.get("Content-Length") or 0)
            return json.loads(self.rfile.read(n) or b"{}") if n else {}

        def do_GET(self):
            u = urlparse(self.path)
            q = parse_qs(u.query)
            if u.path in ("/", "/index.html"):
                body = INDEX_HTML.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif u.path == "/api/ports":
                self._json(list_ports(app.simulate))
            elif u.path == "/api/state":
                self._json(app.snapshot(int(q.get("since", ["0"])[0])))
            elif u.path == "/api/sessions":
                self._json(list_sessions())
            elif u.path == "/api/job":
                job = app.job
                self._json(job.snapshot(int(q.get("since", ["0"])[0])) if job else None)
            elif u.path == "/api/model":
                self._json(model_state())
            else:
                self._json({"error": "not found"}, 404)

        def do_POST(self):
            u = urlparse(self.path)
            try:
                b = self._body()
            except json.JSONDecodeError:
                return self._json({"error": "JSON invalide"}, 400)
            err = None
            try:
                if u.path == "/api/connect":
                    ok = app.connect(b.get("port", ""), int(b.get("baud", DEFAULT_BAUD)), bool(b.get("reset", True)))
                    err = None if ok else app.error
                elif u.path == "/api/disconnect":
                    app.disconnect()
                elif u.path == "/api/reset":
                    if not app.reset_board():
                        err = "Pas connecté."
                elif u.path == "/api/guided/start":
                    err = app.start_guided(b)
                elif u.path == "/api/guided/pause":
                    err = app.pause_guided()
                elif u.path == "/api/guided/resume":
                    err = app.resume_guided()
                elif u.path == "/api/manual/start":
                    err = app.start_manual(b.get("label", ""))
                elif u.path == "/api/manual/pause":
                    app.pause_manual()
                elif u.path == "/api/stop":
                    app.stop_recording(b.get("status", "arretee"))
                elif u.path == "/api/dataset/normalize":
                    err = app.normalize(b)
                elif u.path == "/api/dataset/build":
                    err = app.build_dataset(b)
                elif u.path == "/api/dataset/repo":
                    err = app.build_repo_dataset(b)
                elif u.path == "/api/train":
                    err = app.train(b)
                elif u.path == "/api/eval":
                    err = app.evaluate(b)
                elif u.path == "/api/job/stop":
                    app.stop_job()
                elif u.path == "/api/live/start":
                    err = app.live_start()
                elif u.path == "/api/live/stop":
                    app.live_stop()
                elif u.path == "/api/sim/label":
                    app.sim_label = clean_label(b.get("label", "")) or None
                else:
                    return self._json({"error": "not found"}, 404)
            except (ValueError, TypeError) as e:
                err = f"Paramètre invalide : {e}"
            self._json({"ok": err is None, "error": err}, 200 if err is None else 400)

    return Handler


def main():
    global P
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # console Windows (cp1252)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8000, help="port HTTP du dashboard (défaut 8000)")
    ap.add_argument("--simulate", action="store_true", help="ajoute une source simulée (test sans ESP32)")
    ap.add_argument("--no-browser", action="store_true", help="ne pas ouvrir le navigateur")
    ap.add_argument("--workdir", type=Path, default=ROOT, help="dossier contenant data/ et models/ (défaut : le projet)")
    args = ap.parse_args()
    P = Paths(args.workdir.resolve())

    # séances enregistrées avant l'existence de data/classes/ : rangées une fois, sans réécrire l'existant
    threading.Thread(target=lambda: P.raw.exists() and export_all(P.raw, P.classes), daemon=True).start()
    app = App(args.simulate)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(app))
    url = f"http://localhost:{args.port}"
    print(f"Dashboard IMU : {url}   (Ctrl+C pour quitter)")
    print(f"Données : {P.raw.parent}   ·   modèles : {P.models}")
    if not args.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        app.stop_job()
        app.disconnect()
        server.server_close()


if __name__ == "__main__":
    main()
