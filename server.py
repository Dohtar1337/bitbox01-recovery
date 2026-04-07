"""
Flask + Flask-SocketIO web server for BitBox password recovery tool V4.
GPU-accelerated version with mode selection (auto/gpu/cpu).
Manages state files, serves dashboard, and coordinates cracker/generator processes.
"""

import json
import logging
import os
import re
import signal
import sqlite3
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional, List

import requests
from flask import Flask, jsonify, send_file, send_from_directory, request
from flask_socketio import SocketIO

from blockchain import BlockchainChecker

# Logging setup
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logging.getLogger("urllib3").setLevel(logging.WARNING)
logging.getLogger("geventwebsocket").setLevel(logging.WARNING)
logger = logging.getLogger(__name__)


class StateFileManager:
    """Manages reading state files with caching and change detection."""

    def __init__(self, state_dir: str):
        self.state_dir = Path(state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.cache = {}
        self.mtimes = {}

    def _read_file(self, filename: str) -> Optional[Dict]:
        filepath = self.state_dir / filename
        if not filepath.exists():
            return None
        try:
            with open(filepath, "r") as f:
                return json.load(f)
        except (json.JSONDecodeError, IOError) as e:
            logger.warning(f"Failed to read {filename}: {e}")
            return None

    def get(self, filename: str, default=None) -> Optional[Dict]:
        filepath = self.state_dir / filename
        mtime = None
        if filepath.exists():
            mtime = filepath.stat().st_mtime
        if filename in self.cache and self.mtimes.get(filename) == mtime:
            return self.cache[filename]
        data = self._read_file(filename)
        if data is not None:
            self.cache[filename] = data
            self.mtimes[filename] = mtime
            return data
        if default is not None:
            self.cache[filename] = default
        return default

    def write(self, filename: str, data: Dict):
        filepath = self.state_dir / filename
        try:
            with open(filepath, "w") as f:
                json.dump(data, f, indent=2)
            self.cache[filename] = data
            self.mtimes[filename] = filepath.stat().st_mtime
        except IOError as e:
            logger.error(f"Failed to write {filename}: {e}")


class ProcessManager:
    """Manages subprocess lifecycle for cracker and generator."""

    def __init__(self, config_path: str = "config.json"):
        self.cracker_proc = None
        self.generator_proc = None
        self.config_path = config_path
        self.lock = threading.Lock()

    def _stream_output(self, proc, label: str):
        def _read_stream(stream, level):
            try:
                for line in iter(stream.readline, b''):
                    text = line.decode('utf-8', errors='replace').rstrip()
                    if text:
                        logger.log(level, f"[{label}] {text}")
            except Exception:
                pass
            finally:
                stream.close()
        threading.Thread(target=_read_stream, args=(proc.stdout, logging.INFO), daemon=True).start()
        threading.Thread(target=_read_stream, args=(proc.stderr, logging.ERROR), daemon=True).start()

    def start_cracker(self, mode: str = "auto"):
        """Start the cracker process with compute mode."""
        with self.lock:
            if self.cracker_proc and self.cracker_proc.poll() is None:
                logger.warning("Cracker already running")
                return False
            try:
                self.cracker_proc = subprocess.Popen(
                    [sys.executable, "-u", "cracker.py",
                     f"--config={self.config_path}", f"--mode={mode}"],
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                )
                self._stream_output(self.cracker_proc, "CRACKER")
                logger.info(f"Started cracker (PID {self.cracker_proc.pid}, mode={mode})")
                return True
            except Exception as e:
                logger.error(f"Failed to start cracker: {e}")
                return False

    def stop_cracker(self, timeout: int = 10):
        with self.lock:
            if not self.cracker_proc:
                return True
            if self.cracker_proc.poll() is not None:
                return True
            try:
                self.cracker_proc.terminate()
                self.cracker_proc.wait(timeout=timeout)
                logger.info("Cracker stopped gracefully")
                return True
            except subprocess.TimeoutExpired:
                logger.warning("Cracker didn't stop; killing it")
                self.cracker_proc.kill()
                self.cracker_proc.wait()
                return False
            except Exception as e:
                logger.error(f"Error stopping cracker: {e}")
                return False

    def start_generator(self, mode: str, rounds: int, prompt_mode: str = "direct", **kwargs):
        with self.lock:
            if self.generator_proc and self.generator_proc.poll() is None:
                logger.warning("Generator already running")
                return False
            try:
                if mode == "live":
                    cmd = [sys.executable, "-u", "generator.py", "--live",
                           f"--prompt-mode={prompt_mode}",
                           f"--config={self.config_path}"]
                elif mode == "llm":
                    cmd = [sys.executable, "-u", "generator.py", "--llm",
                           f"--rounds={rounds}", f"--prompt-mode={prompt_mode}",
                           f"--config={self.config_path}"]
                elif mode == "mutate":
                    cmd = [sys.executable, "-u", "generator.py", "--mutate",
                           f"--rounds={rounds}", f"--prompt-mode={prompt_mode}",
                           f"--config={self.config_path}"]
                elif mode == "ai-mutate":
                    cmd = [sys.executable, "-u", "generator.py", "--ai-mutate",
                           f"--rounds={rounds}", f"--prompt-mode={prompt_mode}",
                           f"--config={self.config_path}"]
                elif mode == "hashcat":
                    cmd = [sys.executable, "-u", "generator.py", "--hashcat",
                           f"--config={self.config_path}"]
                    hc_mode = kwargs.get("hashcat_mode", "rules")
                    cmd.append(f"--hashcat-mode={hc_mode}")
                    hc_rules = kwargs.get("hashcat_rules", "")
                    if hc_rules:
                        cmd.append(f"--hashcat-rules={hc_rules}")
                    hc_mask = kwargs.get("hashcat_mask", "")
                    if hc_mask:
                        cmd.append(f"--hashcat-mask={hc_mask}")
                    hc_limit = kwargs.get("hashcat_limit", 10000000)
                    cmd.append(f"--hashcat-limit={hc_limit}")
                else:
                    cmd = [sys.executable, "-u", "generator.py", "--llm", "--mutate",
                           f"--rounds={rounds}", f"--prompt-mode={prompt_mode}",
                           f"--config={self.config_path}"]
                self.generator_proc = subprocess.Popen(
                    cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                )
                self._stream_output(self.generator_proc, "GENERATOR")
                logger.info(f"Started generator (PID {self.generator_proc.pid}) mode={mode} rounds={rounds} prompt={prompt_mode}")
                return True
            except Exception as e:
                logger.error(f"Failed to start generator: {e}")
                return False

    def stop_generator(self, timeout: int = 10):
        with self.lock:
            if not self.generator_proc:
                return True
            if self.generator_proc.poll() is not None:
                return True
            try:
                self.generator_proc.terminate()
                self.generator_proc.wait(timeout=timeout)
                logger.info("Generator stopped gracefully")
                return True
            except subprocess.TimeoutExpired:
                logger.warning("Generator didn't stop; killing it")
                self.generator_proc.kill()
                self.generator_proc.wait()
                return False
            except Exception as e:
                logger.error(f"Error stopping generator: {e}")
                return False

    def is_cracker_running(self) -> bool:
        with self.lock:
            return self.cracker_proc and self.cracker_proc.poll() is None

    def is_generator_running(self) -> bool:
        with self.lock:
            return self.generator_proc and self.generator_proc.poll() is None

    def cleanup(self):
        self.stop_cracker()
        self.stop_generator()


class LLMMonitor:
    """Monitors llama.cpp /health and /metrics endpoints for generation progress."""

    def __init__(self, config: Dict):
        self.config = config
        self.llm_state = {
            "status": "offline",
            "model": None,
            "speed_gen": 0.0,
            "speed_pp": 0.0,
            "tok_pred": 0,
            "tok_eval": 0,
            "progress": 0.0,
            "n_predict": 0,
            "busy_slots": 0,
            "total_slots": 0,
            "recent_runs": [],
        }
        self._warned_no_endpoint = False
        self.thread = None
        self.running = False
        self.lock = threading.Lock()
        self.last_tok_pred = 0
        self._was_generating = False
        self._last_speed_gen = None

    def _get_base_url(self) -> Optional[str]:
        """Extract base URL from llm config."""
        llm_config = self.config.get("llm", {})

        # Try all possible endpoint key names
        endpoint = llm_config.get("endpoint") or llm_config.get("local_endpoint") or llm_config.get("openrouter_endpoint")
        if endpoint:
            # Strip the /v1/chat/completions suffix if present
            if endpoint.endswith("/v1/chat/completions"):
                return endpoint[:-len("/v1/chat/completions")]
            return endpoint

        # Try backends array format
        backends = llm_config.get("backends", [])
        if backends and isinstance(backends, list) and len(backends) > 0:
            backend_endpoint = backends[0].get("endpoint")
            if backend_endpoint:
                if backend_endpoint.endswith("/v1/chat/completions"):
                    return backend_endpoint[:-len("/v1/chat/completions")]
                return backend_endpoint

        return None

    def _parse_prometheus_metrics(self, text: str) -> Dict:
        """Parse Prometheus format metrics from /metrics endpoint."""
        metrics = {}
        for line in text.split('\n'):
            line = line.strip()
            if not line or line.startswith('#'):
                continue

            # Match: metric_name value
            match = re.match(r'([\w:._]+)\s+([\d.e\-+]+)', line)
            if match:
                metric_name = match.group(1)
                try:
                    value = float(match.group(2))
                    metrics[metric_name] = value
                except ValueError:
                    pass

        return metrics

    def _extract_metric(self, metrics: Dict, names: List[str]) -> float:
        """Extract metric value, trying multiple name variants."""
        for name in names:
            if name in metrics:
                return metrics[name]
        return 0.0

    def _poll_llm(self):
        """Poll the LLM server (health, slots, metrics, models) and update state.

        Queries 4 endpoints following the CSM Monitor pattern:
        - /health  — basic up/down + slot counts (if available)
        - /slots   — per-slot status, model name, progress (n_decoded/n_predict)
        - /metrics — Prometheus speed gauges + cumulative token counters
        - /v1/models — model name fallback
        """
        base_url = self._get_base_url()
        if not base_url:
            if not self._warned_no_endpoint:
                logger.warning("LLM endpoint not configured")
                self._warned_no_endpoint = True
            with self.lock:
                self.llm_state["status"] = "offline"
            return

        try:
            # 1. Health check (fast, lightweight)
            health_url = f"{base_url}/health"
            health_resp = requests.get(health_url, timeout=2)
            health_resp.raise_for_status()
            health = health_resp.json()

            status = "idle"
            total_slots = 0
            busy_slots = 0
            model_name = None

            # /health may have slots_idle/slots_processing (newer llama.cpp)
            if isinstance(health, dict):
                if "slots_idle" in health:
                    idle = health.get("slots_idle", 0)
                    processing = health.get("slots_processing", 0)
                    total_slots = idle + processing
                    busy_slots = processing
                    if processing > 0:
                        status = "generating"

            # 2. Slots endpoint — primary source for model, progress, busy/idle
            active_n_decoded = 0
            total_n_predict = 0
            try:
                slots_resp = requests.get(f"{base_url}/slots", timeout=2)
                if slots_resp.status_code == 200:
                    slots_data = slots_resp.json()
                    slots = slots_data if isinstance(slots_data, list) else slots_data.get("slots", [])

                    if slots:
                        total_slots = len(slots)
                        busy_slots = 0
                        any_processing = False

                        for slot in slots:
                            # Check if slot is processing
                            is_busy = False
                            if "is_processing" in slot:
                                is_busy = bool(slot["is_processing"])
                            else:
                                state = slot.get("state")
                                is_busy = state == 1 or state == "processing"

                            if is_busy:
                                busy_slots += 1
                                any_processing = True

                            # Model name from slot
                            if not model_name:
                                m = slot.get("model") or slot.get("common", {}).get("model")
                                if m:
                                    m = str(m)
                                    if "/" in m:
                                        m = m.rsplit("/", 1)[-1]
                                    if "\\" in m:
                                        m = m.rsplit("\\", 1)[-1]
                                    model_name = m

                            # n_decoded for progress
                            next_token = slot.get("next_token")
                            n_decoded = 0
                            if isinstance(next_token, list) and next_token:
                                n_decoded = next_token[0].get("n_decoded", 0)
                            elif isinstance(next_token, dict):
                                n_decoded = next_token.get("n_decoded", 0)
                            if not n_decoded:
                                n_decoded = slot.get("n_decoded", 0)

                            # n_predict from params
                            params = slot.get("params", {})
                            n_predict = slot.get("n_predict") or params.get("n_predict") or 0

                            if is_busy:
                                active_n_decoded += n_decoded
                                total_n_predict += n_predict

                        if any_processing:
                            status = "generating"
            except Exception as e:
                logger.debug(f"Slots endpoint unavailable: {e}")

            # 3. Model name fallback from /v1/models
            if not model_name:
                try:
                    models_resp = requests.get(f"{base_url}/v1/models", timeout=2)
                    if models_resp.status_code == 200:
                        models_data = models_resp.json()
                        model_list = models_data.get("data", [])
                        for m in model_list:
                            mid = m.get("id") if isinstance(m, dict) else m
                            if mid:
                                model_name = str(mid)
                                break
                except Exception as e:
                    logger.debug(f"Models endpoint unavailable: {e}")

            # 4. Metrics — speed gauges + cumulative counters
            speed_gen = 0.0
            speed_pp = 0.0
            tok_pred = 0
            tok_eval = 0
            try:
                metrics_resp = requests.get(f"{base_url}/metrics", timeout=2)
                if metrics_resp.status_code == 200:
                    metrics = self._parse_prometheus_metrics(metrics_resp.text)

                    speed_gen = self._extract_metric(metrics, [
                        "llamacpp:predicted_tokens_seconds",
                        "llama_predicted_tokens_seconds"
                    ])
                    speed_pp = self._extract_metric(metrics, [
                        "llamacpp:prompt_tokens_seconds",
                        "llamacpp:prompt_eval_tokens_seconds",
                        "llama_prompt_tokens_seconds",
                        "llama_prompt_eval_tokens_seconds"
                    ])
                    tok_pred = int(self._extract_metric(metrics, [
                        "llamacpp:tokens_predicted_total",
                        "llama_tokens_predicted_total",
                        "llamacpp:predicted_tokens_total",
                        "llama_predicted_tokens_total"
                    ]))
                    tok_eval = int(self._extract_metric(metrics, [
                        "llamacpp:tokens_evaluated_total",
                        "llama_tokens_evaluated_total",
                        "llamacpp:tokens_eval_total",
                        "llama_tokens_eval_total",
                        "llamacpp:prompt_tokens_total",
                        "llama_prompt_tokens_total"
                    ]))
            except Exception as e:
                logger.debug(f"Metrics endpoint unavailable: {e}")

            # Calculate progress
            gen_progress = 0.0
            if status == "generating" and total_n_predict > 0 and active_n_decoded > 0:
                gen_progress = round(min(1.0, active_n_decoded / total_n_predict), 3)

            with self.lock:
                self.llm_state["status"] = status
                self.llm_state["model"] = model_name
                self.llm_state["total_slots"] = total_slots
                self.llm_state["busy_slots"] = busy_slots
                self.llm_state["speed_gen"] = speed_gen
                self.llm_state["speed_pp"] = speed_pp
                self.llm_state["tok_pred"] = active_n_decoded if status == "generating" else tok_pred
                self.llm_state["tok_eval"] = tok_eval
                self.llm_state["n_predict"] = total_n_predict
                self.llm_state["progress"] = gen_progress

                # Detect completed runs via counter delta
                if self.last_tok_pred > 0 and tok_pred > self.last_tok_pred:
                    if status == "idle" and self._was_generating:
                        delta = tok_pred - self.last_tok_pred
                        self.llm_state["recent_runs"].append({
                            "timestamp": datetime.now().isoformat(),
                            "tokens": delta,
                            "speed": self._last_speed_gen if self._last_speed_gen else speed_gen,
                        })
                        if len(self.llm_state["recent_runs"]) > 10:
                            self.llm_state["recent_runs"] = self.llm_state["recent_runs"][-10:]

                # Save state for next poll
                if status == "generating" and speed_gen > 0:
                    self._last_speed_gen = speed_gen
                self._was_generating = (status == "generating")

                # Only update baseline when idle
                if status != "generating":
                    self.last_tok_pred = tok_pred

        except requests.exceptions.RequestException as e:
            with self.lock:
                self.llm_state["status"] = "offline"
                logger.debug(f"LLM polling failed: {e}")
        except Exception as e:
            with self.lock:
                self.llm_state["status"] = "error"
                logger.error(f"LLM monitor error: {e}")

    def _monitor_loop(self):
        """Main polling loop."""
        while self.running:
            self._poll_llm()
            time.sleep(2)

    def start(self):
        """Start the monitor thread."""
        if self.running:
            return
        logger.info("Starting LLM monitor")
        self.running = True
        self.thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self.thread.start()

    def stop(self):
        """Stop the monitor thread."""
        if not self.running:
            return
        logger.info("Stopping LLM monitor")
        self.running = False
        if self.thread:
            self.thread.join(timeout=5)

    def get_state(self) -> Dict:
        """Get current monitoring state."""
        with self.lock:
            return dict(self.llm_state)


class BitBoxServer:
    """Flask-SocketIO web server for BitBox password recovery V4."""

    def __init__(self, config_path: str = "config.json"):
        self.config = self._load_config(config_path)
        self.config_path = config_path
        self.state_manager = StateFileManager(self.config.get("state_dir", "state"))
        self.process_manager = ProcessManager(config_path=config_path)
        self.blockchain_checker = BlockchainChecker(self.config)
        self.llm_monitor = LLMMonitor(self.config)

        # Flask app
        self.app = Flask(__name__)
        self.app.config["SECRET_KEY"] = os.urandom(24).hex()
        self.socketio = SocketIO(self.app, cors_allowed_origins=["http://localhost:3010", "http://127.0.0.1:3010"], async_mode="gevent")

        # State tracking
        self.last_found_state = None
        self.ws_thread = None
        self.ws_running = False

        self._setup_routes()

    def _load_config(self, config_path: str) -> Dict:
        try:
            with open(config_path, "r") as f:
                config = json.load(f)
            logger.info(f"Loaded config from {config_path}")
            return config
        except FileNotFoundError:
            logger.warning(f"Config file {config_path} not found; using defaults")
            return {
                "server": {"host": "0.0.0.0", "port": 3010},
                "state_dir": "state", "candidates_dir": "candidates",
                "backups": [], "target_address": "",
                "compute_mode": "auto", "notifications": {},
            }
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse config: {e}")
            sys.exit(1)

    def _setup_routes(self):

        @self.app.route("/")
        def serve_dashboard():
            dashboard_path = Path("static") / "dashboard.html"
            if dashboard_path.exists():
                return send_file(dashboard_path)
            return "Dashboard not found", 404

        @self.app.route("/static/<path:path>")
        def serve_static(path):
            return send_from_directory("static", path)

        # ── Status ──────────────────────────────────────────────────

        @self.app.route("/api/status")
        def get_status():
            return jsonify(self._get_api_status())

        # ── GPU info ────────────────────────────────────────────────

        @self.app.route("/api/gpu")
        def get_gpu():
            try:
                from gpu_engine import get_gpu_status
                return jsonify(get_gpu_status())
            except ImportError:
                return jsonify({"available": False, "error": "gpu_engine not found"})
            except Exception as e:
                return jsonify({"available": False, "error": str(e)})

        # ── LLM status ──────────────────────────────────────────────

        @self.app.route("/api/llm-status")
        def get_llm_status():
            return jsonify(self.llm_monitor.get_state())

        # ── Feed ────────────────────────────────────────────────────

        @self.app.route("/api/feed")
        def get_feed():
            state_dir = Path(self.config.get("state_dir", "state"))
            feed_log_path = state_dir / "feed.log"
            if not feed_log_path.exists():
                return jsonify([])
            try:
                with open(feed_log_path, 'r', encoding='utf-8') as f:
                    lines = f.readlines()
                entries = []
                for line in lines[-100:]:
                    try:
                        entries.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass
                return jsonify(entries)
            except IOError:
                return jsonify([])

        # ── Found ───────────────────────────────────────────────────

        @self.app.route("/api/found")
        def get_found():
            found_data = self.state_manager.get("found.json")
            if found_data:
                return jsonify(found_data)
            return jsonify({"found": False})

        # ── Control (start/stop/pause/resume) ───────────────────────

        @self.app.route("/api/control", methods=["POST"])
        def control():
            data = request.get_json() or {}
            action = data.get("action", "").lower()

            if action not in ["start", "stop", "pause", "resume", "stop_generator"]:
                return jsonify({"error": "Invalid action"}), 400

            if action == "stop_generator":
                self.process_manager.stop_generator()
                self._send_telegram_message("Password generator stopped")
                return jsonify({"status": "generator_stopped"})

            # Write control command for cracker to read
            self.state_manager.write("control.json", {
                "action": action, "timestamp": datetime.now().isoformat()
            })

            mode = self.config.get("compute_mode", "auto")

            if action == "start":
                if not self.process_manager.is_cracker_running():
                    self.process_manager.start_cracker(mode=mode)
                else:
                    self.state_manager.write("control.json", {
                        "action": "resume", "timestamp": datetime.now().isoformat()
                    })
                self._send_telegram_message(f"BitBox Recovery V4 cracker started (mode={mode})")
            elif action == "stop":
                self.process_manager.stop_cracker()
                self._send_telegram_message("BitBox Recovery V4 cracker stopped")
            elif action == "pause":
                self._send_telegram_message("BitBox Recovery V4 cracker paused")
            elif action == "resume":
                self._send_telegram_message("BitBox Recovery V4 cracker resumed")

            running = self.process_manager.is_cracker_running()
            cracker_status = self.state_manager.get("status.json", {})

            return jsonify({
                "status": "ok", "action": action,
                "running": running, "cracker_status": cracker_status
            })

        # ── Generate ────────────────────────────────────────────────

        @self.app.route("/api/generate", methods=["POST"])
        def generate():
            data = request.get_json() or {}
            mode = data.get("mode", "mutate").lower()
            rounds = data.get("rounds", 5)
            prompt_mode = data.get("prompt_mode", "direct")
            if prompt_mode not in ["direct", "abstract"]:
                prompt_mode = "direct"
            if mode not in ["llm", "mutate", "live", "ai-mutate", "hashcat"]:
                return jsonify({"error": "Invalid mode"}), 400

            # Save custom building blocks if provided
            custom_roots = data.get("custom_roots", [])
            custom_suffixes = data.get("custom_suffixes", [])
            custom_prefixes = data.get("custom_prefixes", [])
            if custom_roots or custom_suffixes or custom_prefixes:
                import json as _json
                blocks_path = Path(self.config.get("state_dir", "state")) / "custom_blocks.json"
                try:
                    with open(blocks_path, 'w', encoding='utf-8') as f:
                        _json.dump({
                            "roots": custom_roots,
                            "suffixes": custom_suffixes,
                            "prefixes": custom_prefixes,
                        }, f)
                    logger.info(f"Saved custom blocks: {len(custom_roots)} roots, {len(custom_suffixes)} suffixes, {len(custom_prefixes)} prefixes")
                except Exception as e:
                    logger.error(f"Failed to save custom blocks: {e}")

            hashcat_kwargs = {}
            if mode == "hashcat":
                hashcat_kwargs = {
                    "hashcat_mode": data.get("hashcat_mode", "rules"),
                    "hashcat_rules": ",".join(data.get("hashcat_rules", [])),
                    "hashcat_mask": data.get("hashcat_mask", ""),
                    "hashcat_limit": data.get("hashcat_limit", 10000000),
                }
            if self.process_manager.start_generator(mode, rounds, prompt_mode, **hashcat_kwargs):
                self._send_telegram_message("Password generator started")
                return jsonify({"status": "generator_started"})
            else:
                return jsonify({"error": "Generator already running or failed to start"}), 409

        # ── Hashcat Detection ────────────────────────────────────────

        @self.app.route("/api/hashcat/detect", methods=["GET"])
        def detect_hashcat():
            hc_path_raw = self.config.get("hashcat", {}).get("path", "hashcat")
            hc_path = str(Path(hc_path_raw).resolve())
            hc_dir = str(Path(hc_path).parent)
            try:
                result = subprocess.run([hc_path, "--version"], capture_output=True, text=True, timeout=10, cwd=hc_dir)
                version = result.stdout.strip()
                # Find rule files
                rules = []
                for rules_dir in [Path(hc_dir) / "rules"]:
                    if rules_dir.exists():
                        rules = sorted([f.name for f in rules_dir.glob("*.rule")])
                        break
                return jsonify({"installed": True, "version": version, "rules": rules})
            except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
                return jsonify({"installed": False, "version": None, "rules": []})

        # ── Derivations ──────────────────────────────────────────────

        @self.app.route("/api/derivations/recent", methods=["GET"])
        def get_recent_derivations():
            try:
                n = request.args.get('n', 50, type=int)
                db_path = Path(self.config.get("state_dir", "state")) / "derivations.db"
                if not db_path.exists():
                    return jsonify([])
                conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
                conn.row_factory = sqlite3.Row
                rows = conn.execute("""
                    SELECT password, COUNT(*) as addr_count, MAX(timestamp) as ts,
                           MAX(CASE WHEN status='FOUND' THEN 1 ELSE 0 END) as found
                    FROM derivations
                    GROUP BY password
                    ORDER BY MAX(rowid) DESC
                    LIMIT ?
                """, (n,)).fetchall()
                conn.close()
                return jsonify([dict(r) for r in rows])
            except Exception as e:
                logger.error(f"Error fetching recent derivations: {e}")
                return jsonify([])

        @self.app.route("/api/derivations/<password>", methods=["GET"])
        def get_derivation_addresses(password):
            try:
                db_path = Path(self.config.get("state_dir", "state")) / "derivations.db"
                if not db_path.exists():
                    return jsonify([])
                conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
                conn.row_factory = sqlite3.Row
                rows = conn.execute("""
                    SELECT * FROM derivations WHERE password = ? ORDER BY standard, account, chain
                """, (password,)).fetchall()
                conn.close()
                return jsonify([dict(r) for r in rows])
            except Exception as e:
                logger.error(f"Error fetching derivation addresses: {e}")
                return jsonify([])

        @self.app.route("/api/generator/status", methods=["GET"])
        def get_generator_status():
            try:
                status_path = Path(self.config.get("state_dir", "state")) / "generator_status.json"
                if status_path.exists():
                    with open(status_path, 'r', encoding='utf-8') as f:
                        return jsonify(json.load(f))
                return jsonify({"status": "unknown"})
            except Exception as e:
                logger.error(f"Error fetching generator status: {e}")
                return jsonify({"status": "error"})

        # ── Profile ─────────────────────────────────────────────────

        @self.app.route("/api/profile", methods=["GET"])
        def get_profile():
            try:
                profile_path = Path("profile.txt")
                sections = {
                    "passwords": [],
                    "names": [],
                    "dates": [],
                    "cities": [],
                    "brands": [],
                    "hobbies": [],
                    "pets": [],
                    "priority_roots": [],
                    "custom_subs": [],
                    "other": []
                }
                raw_text = ""

                if profile_path.exists():
                    with open(profile_path, 'r', encoding='utf-8') as f:
                        raw_text = f.read()

                    # Parse sections
                    current_section = "other"
                    for line in raw_text.split('\n'):
                        line = line.strip()
                        if line.startswith('[') and line.endswith(']'):
                            current_section = line[1:-1].lower()
                            if current_section not in sections:
                                sections[current_section] = []
                        elif line and current_section in sections:
                            sections[current_section].append(line)

                return jsonify({
                    "sections": sections,
                    "raw": raw_text
                })
            except Exception as e:
                logger.error(f"Failed to read profile: {e}")
                return jsonify({
                    "sections": {"passwords": [], "names": [], "dates": [], "cities": [], "brands": [], "hobbies": [], "pets": [], "priority_roots": [], "custom_subs": [], "other": []},
                    "raw": ""
                })

        @self.app.route("/api/profile", methods=["POST"])
        def post_profile():
            try:
                data = request.get_json() or {}
                profile_path = Path("profile.txt")

                # Check if we got sections or raw text
                if "sections" in data:
                    # Convert sections to text format
                    lines = []
                    sections = data.get("sections", {})
                    for section_name in ["passwords", "names", "dates", "cities", "brands", "hobbies", "pets", "priority_roots", "custom_subs", "other"]:
                        if section_name in sections and sections[section_name]:
                            lines.append(f"[{section_name}]")
                            for item in sections[section_name]:
                                lines.append(str(item))
                            lines.append("")
                    content = '\n'.join(lines)
                elif "raw" in data:
                    # Use raw text as-is
                    content = data.get("raw", "")
                else:
                    return jsonify({"error": "No sections or raw data provided"}), 400

                # Write to file
                with open(profile_path, 'w', encoding='utf-8') as f:
                    f.write(content)

                # Count unique words
                all_words = set()
                for line in content.split('\n'):
                    if line and not line.startswith('['):
                        words = line.split()
                        all_words.update(words)

                word_count = len(all_words)

                logger.info(f"Profile saved: {word_count} unique words")
                return jsonify({"status": "ok", "word_count": word_count})

            except Exception as e:
                logger.error(f"Failed to save profile: {e}")
                return jsonify({"error": str(e)}), 500

        @self.app.route("/api/profile/patterns", methods=["GET"])
        def get_profile_patterns():
            try:
                profile_path = Path("profile.txt")
                if not profile_path.exists():
                    return jsonify({
                        "count": 0,
                        "avg_length": 0,
                        "patterns": [],
                        "char_classes": {}
                    })

                # Parse profile and extract passwords section
                passwords = []
                current_section = "other"
                with open(profile_path, 'r', encoding='utf-8') as f:
                    for line in f:
                        line = line.strip()
                        if line.startswith('[') and line.endswith(']'):
                            current_section = line[1:-1].lower()
                        elif line and current_section == "passwords":
                            passwords.append(line)

                if not passwords:
                    return jsonify({
                        "count": 0,
                        "avg_length": 0,
                        "patterns": [],
                        "char_classes": {}
                    })

                # Analyze passwords
                lengths = []
                has_upper = 0
                has_lower = 0
                has_digit = 0
                has_symbol = 0
                structure_patterns = {}

                for pwd in passwords:
                    lengths.append(len(pwd))

                    # Check character classes
                    if re.search(r'[A-Z]', pwd):
                        has_upper += 1
                    if re.search(r'[a-z]', pwd):
                        has_lower += 1
                    if re.search(r'\d', pwd):
                        has_digit += 1
                    if re.search(r'[!@#$%^&*()_+\-=\[\]{};\':"\\|,.<>/?]', pwd):
                        has_symbol += 1

                    # Detect structure pattern
                    structure = ""
                    if re.search(r'[A-Z]', pwd):
                        structure += "Upper"
                    if re.search(r'[a-z]', pwd):
                        structure += "Lower"
                    if re.search(r'\d', pwd):
                        structure += "Digit"
                    if re.search(r'[!@#$%^&*()_+\-=\[\]{};\':"\\|,.<>/?]', pwd):
                        structure += "Symbol"

                    if structure:
                        structure_patterns[structure] = structure_patterns.get(structure, 0) + 1

                # Sort patterns by frequency
                sorted_patterns = sorted(structure_patterns.items(), key=lambda x: x[1], reverse=True)
                top_patterns = [p[0] for p in sorted_patterns]

                count = len(passwords)
                avg_length = sum(lengths) / count if count > 0 else 0

                return jsonify({
                    "count": count,
                    "avg_length": avg_length,
                    "patterns": top_patterns,
                    "char_classes": {
                        "has_upper": round(has_upper * 100 / count) if count > 0 else 0,
                        "has_lower": round(has_lower * 100 / count) if count > 0 else 0,
                        "has_digit": round(has_digit * 100 / count) if count > 0 else 0,
                        "has_symbol": round(has_symbol * 100 / count) if count > 0 else 0,
                    }
                })

            except Exception as e:
                logger.error(f"Failed to analyze patterns: {e}")
                return jsonify({"error": str(e)}), 500

        # ── Export ──────────────────────────────────────────────────

        @self.app.route("/api/export")
        def export():
            try:
                state_dir = Path(self.config.get("state_dir", "state"))
                feed_log_path = state_dir / "feed.log"
                feed_data = []
                if feed_log_path.exists():
                    with open(feed_log_path, 'r', encoding='utf-8') as f:
                        for line in f:
                            try: feed_data.append(json.loads(line))
                            except json.JSONDecodeError: pass

                export_data = {
                    "timestamp": datetime.now().isoformat(),
                    "feed": feed_data,
                    "status": self.state_manager.get("status.json", {}),
                }
                response = jsonify(export_data)
                response.headers["Content-Disposition"] = "attachment; filename=bitbox_export.json"
                return response
            except Exception as e:
                logger.error(f"Failed to export: {e}")
                return jsonify({"error": "Export failed"}), 500

        # ── Deduplication ───────────────────────────────────────────

        @self.app.route("/api/dedup", methods=["POST"])
        def dedup_passwords():
            candidates_dir = Path(self.config.get("candidate_dir", self.config.get("candidates_dir", "candidates")))
            if not candidates_dir.exists():
                return jsonify({"error": "No candidates directory found"}), 404

            all_passwords = []
            for txt_file in sorted(candidates_dir.glob("*.txt")):
                if txt_file.name == "all_unique.txt":
                    continue  # Skip the output file
                try:
                    with open(txt_file, 'r', encoding='utf-8', errors='ignore') as f:
                        for line in f:
                            line = line.strip()
                            if line:
                                all_passwords.append(line)
                except Exception as e:
                    logger.warning(f"Error reading {txt_file}: {e}")

            total_before = len(all_passwords)
            seen = set()
            unique = []
            for pwd in all_passwords:
                if pwd not in seen:
                    seen.add(pwd)
                    unique.append(pwd)

            total_after = len(unique)
            duplicates_removed = total_before - total_after

            output_file = candidates_dir / "all_unique.txt"
            with open(output_file, 'w', encoding='utf-8') as f:
                for pwd in unique:
                    f.write(pwd + '\n')

            logger.info(f"Dedup: {total_before} -> {total_after} ({duplicates_removed} duplicates removed)")

            return jsonify({
                "status": "done",
                "total_before": total_before,
                "total_after": total_after,
                "duplicates_removed": duplicates_removed
            })

        # ── Password Counts ──────────────────────────────────────────

        @self.app.route("/api/candidates/count")
        def count_candidates():
            candidates_dir = Path(self.config.get("candidate_dir", self.config.get("candidates_dir", "candidates")))
            if not candidates_dir.exists():
                return jsonify({"total": 0, "files": {}})

            file_counts = {}
            total = 0
            for txt_file in sorted(candidates_dir.glob("*.txt")):
                try:
                    with open(txt_file, 'r', encoding='utf-8') as f:
                        count = sum(1 for line in f if line.strip())
                    file_counts[txt_file.name] = count
                    total += count
                except Exception:
                    file_counts[txt_file.name] = 0

            return jsonify({"total": total, "files": file_counts})

    # ── Internal helpers ────────────────────────────────────────────

    def _get_api_status(self) -> Dict:
        cracker_status = self.state_manager.get("status.json", {})
        generator_status = self.state_manager.get("generator_status.json", {})
        found_data = self.state_manager.get("found.json")
        blockchain_status = self.blockchain_checker.get_status()

        config_response = {
            "target_address": self.config.get("target_address", ""),
            "backups_count": len(self.config.get("backups", [])),
            "accounts": self.config.get("accounts", list(range(10))),
            "standards": self.config.get("derivation_standards", ["BIP49", "BIP44", "BIP84"]),
            "gap_limit": self.config.get("address_gap_limit", 50),
            "cpu_percent": self.config.get("cpu_usage_percent", 60),
            "length_min": self.config.get("password_length_min", 5),
            "length_max": self.config.get("password_length_max", 17),
        }

        tiers = self._get_tiers_status()

        return {
            "cracker": cracker_status,
            "generator": generator_status,
            "blockchain": blockchain_status,
            "found": found_data,
            "config": config_response,
            "tiers": tiers,
        }

    def _get_tiers_status(self) -> list:
        tiers = []
        candidates_dir = Path(self.config.get("candidate_dir", self.config.get("candidates_dir", "candidates")))
        if not candidates_dir.exists():
            return tiers
        try:
            for tier_file in sorted(candidates_dir.glob("tier*.txt")):
                try:
                    with open(tier_file) as f:
                        total = sum(1 for _ in f)
                    cracker_status = self.state_manager.get("status.json", {})
                    file_progress = cracker_status.get("file_progress", {})
                    checked = file_progress.get(tier_file.name, 0)
                    pct = (checked / total * 100) if total > 0 else 0
                    tiers.append({
                        "name": f"Tier {len(tiers) + 1}",
                        "file": tier_file.name, "total": total,
                        "checked": checked, "percentage": pct,
                    })
                except Exception as e:
                    logger.warning(f"Failed to read {tier_file}: {e}")
        except Exception as e:
            logger.warning(f"Failed to scan candidates: {e}")
        return tiers

    # ── WebSocket emit loop ─────────────────────────────────────────

    def _emit_status_updates(self):
        """Emit status + feed to all connected clients every 500ms."""
        while self.ws_running:
            try:
                status = self._get_api_status()
                # Include LLM monitor data
                status["llm_monitor"] = self.llm_monitor.get_state()

                # Include generator status
                state_dir = Path(self.config.get("state_dir", "state"))
                gen_status_path = state_dir / "generator_status.json"
                if gen_status_path.exists():
                    try:
                        with open(gen_status_path, 'r', encoding='utf-8') as f:
                            status["generator_status"] = json.load(f)
                    except (json.JSONDecodeError, IOError):
                        status["generator_status"] = {}

                self.socketio.emit("status", status, namespace="/")

                # Feed from append-only log
                feed_log_path = state_dir / "feed.log"
                feed = []
                if feed_log_path.exists():
                    with open(feed_log_path, 'r', encoding='utf-8') as f:
                        lines = f.readlines()
                        for line in lines[-100:]:
                            try: feed.append(json.loads(line))
                            except json.JSONDecodeError: pass
                self.socketio.emit("feed", feed, namespace="/")

                # Found detection
                found_data = self.state_manager.get("found.json")
                if found_data and found_data != self.last_found_state:
                    self.last_found_state = found_data
                    self._trigger_notifications(found_data)
                    self.socketio.emit("found", found_data, namespace="/")

                time.sleep(0.5)
            except Exception as e:
                logger.error(f"Error in WebSocket emit loop: {e}")
                time.sleep(0.5)

    # ── Notifications ───────────────────────────────────────────────

    def _send_telegram_message(self, message: str):
        try:
            notifications = self.config.get("notifications", {})
            telegram_config = notifications.get("telegram", {})
            if not telegram_config.get("enabled"):
                return
            token = telegram_config.get("bot_token", "")
            chat_id = telegram_config.get("chat_id", "")
            if not token or not chat_id:
                return
            url = f"https://api.telegram.org/bot{token}/sendMessage"
            resp = requests.post(url, json={"chat_id": chat_id, "text": message}, timeout=10)
            resp.raise_for_status()
            logger.info(f"Telegram: {message}")
        except Exception as e:
            logger.error(f"Telegram failed: {e}")

    def _trigger_notifications(self, found_data: Dict):
        notifications = self.config.get("notifications", {})
        if notifications.get("telegram", {}).get("enabled"):
            self._notify_telegram(found_data, notifications["telegram"])
        if notifications.get("webhook", {}).get("enabled"):
            self._notify_webhook(found_data, notifications["webhook"])
        logger.info("FOUND notification triggered")

    def _notify_telegram(self, found_data: Dict, config: Dict):
        try:
            token = config.get("bot_token", "")
            chat_id = config.get("chat_id", "")
            if not token or not chat_id:
                return
            msg = (
                f"PASSWORD FOUND!\n\n"
                f"Address: {found_data.get('address', 'N/A')}\n"
                f"Password: {found_data.get('password', 'N/A')}\n"
                f"Path: {found_data.get('derivation_path', 'N/A')}\n"
                f"Timestamp: {found_data.get('timestamp', 'N/A')}"
            )
            url = f"https://api.telegram.org/bot{token}/sendMessage"
            requests.post(url, json={"chat_id": chat_id, "text": msg}, timeout=10)
            logger.info("Telegram FOUND notification sent")
        except Exception as e:
            logger.error(f"Telegram FOUND notification failed: {e}")

    def _notify_webhook(self, found_data: Dict, config: Dict):
        try:
            url = config.get("url", "")
            if not url:
                return
            requests.post(url, json=found_data, timeout=10)
            logger.info("Webhook notification sent")
        except Exception as e:
            logger.error(f"Webhook notification failed: {e}")

    # ── Lifecycle ───────────────────────────────────────────────────

    def startup(self):
        logger.info("BitBox Recovery Server V4 (GPU-accelerated) starting up...")

        # Clear stale state files
        state_dir = Path(self.config.get("state_dir", "state"))
        for stale_file in ["status.json", "control.json", "feed.log"]:
            stale_path = state_dir / stale_file
            if stale_path.exists():
                try:
                    stale_path.unlink()
                    logger.info(f"Cleared stale: {stale_file}")
                except Exception as e:
                    logger.warning(f"Failed to clear {stale_file}: {e}")

        # Verify target address (background)
        target = self.config.get("target_address", "")
        if target:
            def _verify():
                try:
                    result = self.blockchain_checker.verify_target(target)
                    logger.info(f"Target verification: {result}")
                except Exception as e:
                    logger.warning(f"Target verification failed: {e}")
            threading.Thread(target=_verify, daemon=True).start()

        self.blockchain_checker.start_background_checker()
        self.state_manager.write("control.json", {
            "action": "idle", "timestamp": datetime.now().isoformat()
        })

        # Start LLM monitor
        self.llm_monitor.start()

        # Log GPU status
        try:
            from gpu_engine import get_gpu_status
            gpu = get_gpu_status()
            if gpu.get("available"):
                logger.info(f"GPU detected: {gpu.get('name')} ({gpu.get('compute')})")
            else:
                logger.info("No GPU detected — CPU mode available")
        except Exception:
            logger.info("GPU engine not loaded — CPU mode only")

        logger.info("Server initialization complete")

    def run(self, host: str = "0.0.0.0", port: int = 3010, debug: bool = False):
        self.startup()

        # Start WebSocket emit thread
        self.ws_running = True
        self.ws_thread = threading.Thread(target=self._emit_status_updates, daemon=True)
        self.ws_thread.start()

        # Signal handlers
        def shutdown_handler(signum, frame):
            logger.info("Shutdown signal received")
            self.shutdown()
            sys.exit(0)

        signal.signal(signal.SIGINT, shutdown_handler)
        signal.signal(signal.SIGTERM, shutdown_handler)

        logger.info(f"Starting server on {host}:{port}")
        self.socketio.run(self.app, host=host, port=port, debug=debug)

    def shutdown(self):
        logger.info("Shutting down...")
        self.ws_running = False
        self.llm_monitor.stop()
        self.blockchain_checker.stop_background_checker()
        self.process_manager.cleanup()
        if self.ws_thread:
            self.ws_thread.join(timeout=5)
        logger.info("Server shutdown complete")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="BitBox password recovery web server V4")
    parser.add_argument("--config", default="config.json", help="Path to config.json")
    parser.add_argument("--host", default="0.0.0.0", help="Server host")
    parser.add_argument("--port", type=int, default=3010, help="Server port")
    parser.add_argument("--debug", action="store_true", help="Enable Flask debug mode")
    args = parser.parse_args()

    server = BitBoxServer(args.config)
    server.run(host=args.host, port=args.port, debug=args.debug)


if __name__ == "__main__":
    main()
