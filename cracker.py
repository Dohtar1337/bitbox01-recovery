#!/usr/bin/env python3
"""
BitBox01 Password Recovery - V4 GPU-Accelerated Cracker
========================================================

Hybrid GPU→CPU pipeline:
  GPU: PBKDF2-SHA512 (app-level 20480 rounds + device-level 2048 rounds)
  CPU: BIP32/49 secp256k1 address derivation

Modes:
  --mode auto  (default) Try GPU, fall back to CPU
  --mode gpu   Force GPU mode (fail if unavailable)
  --mode cpu   CPU-only mode (same as V3)

Run as:
  python cracker.py --config config.json
  python cracker.py --config config.json --mode gpu
  python cracker.py --config config.json --benchmark
  python cracker.py --config config.json --verify
"""

import argparse
import hashlib
import json
import logging
import os
import signal
import sqlite3
import sys
import tempfile
import threading
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

from bip_utils import (
    Bip44, Bip49, Bip84,
    Bip44Coins, Bip44Changes,
    Bip49Coins,
    Bip84Coins
)

# === Constants ===
PBKDF2_APP_ROUNDS = 20480
PBKDF2_DEVICE_ROUNDS = 2048
APP_SALT = b"Digital Bitbox"
DEVICE_SALT_PREFIX = b"mnemonic"

# CPU mode batch size (passwords per worker batch)
CPU_BATCH_SIZE = 50
# GPU mode batch size (passwords per GPU kernel call)
GPU_BATCH_SIZE = 512
# Status update interval
STATUS_UPDATE_INTERVAL = 0.5
# Rolling window for speed calculation
SPEED_WINDOW_SIZE = 10

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════
# Data classes
# ═══════════════════════════════════════════════════════════════════════

@dataclass
class FoundResult:
    """Result when password is found."""
    password: str
    address: str
    seed_hex: str
    backup_file: str
    derivation_standard: str
    account: int
    chain: int
    address_index: int
    derivation_path: str
    timestamp: str

    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass
class FeedEntry:
    """Single line in the feed (one per password)."""
    timestamp: str
    password: str
    account_range: str
    gap_limit: int
    last_address: str
    status: str

    def to_dict(self) -> Dict:
        return asdict(self)


# ═══════════════════════════════════════════════════════════════════════
# State management (checkpoint/resume)
# ═══════════════════════════════════════════════════════════════════════

class CrackerState:
    """Manages persistent state (checkpoint/resume)."""

    def __init__(self, state_dir: Path):
        self.state_dir = Path(state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_path = self.state_dir / "checkpoint.json"

    def load_checkpoint(self) -> Dict:
        if not self.checkpoint_path.exists():
            return {
                "last_file": None, "last_line": 0,
                "total_checked": 0,
                "start_time": datetime.now().isoformat(),
                "speed_history": []
            }
        try:
            with open(self.checkpoint_path, 'r') as f:
                return json.load(f)
        except (json.JSONDecodeError, IOError):
            return {
                "last_file": None, "last_line": 0,
                "total_checked": 0,
                "start_time": datetime.now().isoformat(),
                "speed_history": []
            }

    def save_checkpoint(self, last_file, last_line, total_checked, speed_history):
        checkpoint = {
            "last_file": last_file, "last_line": last_line,
            "total_checked": total_checked,
            "start_time": datetime.now().isoformat(),
            "speed_history": speed_history[-100:]
        }
        with tempfile.NamedTemporaryFile(mode='w', dir=self.state_dir,
                                          delete=False, suffix='.json') as f:
            json.dump(checkpoint, f)
            temp_path = f.name
        try:
            os.replace(temp_path, self.checkpoint_path)
        except OSError:
            try: os.unlink(temp_path)
            except: pass

    def load_control(self) -> str:
        control_path = self.state_dir / "control.json"
        if not control_path.exists():
            return "run"
        try:
            with open(control_path, 'r') as f:
                return json.load(f).get("action", "run")
        except (json.JSONDecodeError, IOError):
            return "run"


# ═══════════════════════════════════════════════════════════════════════
# Feed logger (append-only)
# ═══════════════════════════════════════════════════════════════════════

class FeedLogger:
    """Append-only feed log for tracking password attempts."""

    def __init__(self, state_dir: Path):
        self.feed_path = Path(state_dir) / "feed.log"
        self._lock = threading.Lock()

    def append(self, entry: FeedEntry):
        line = json.dumps(entry.to_dict()) + "\n"
        with self._lock:
            with open(self.feed_path, 'a') as f:
                f.write(line)

    def append_batch(self, entries: List[FeedEntry]):
        lines = "".join(json.dumps(e.to_dict()) + "\n" for e in entries)
        with self._lock:
            with open(self.feed_path, 'a') as f:
                f.write(lines)

    def tail(self, n: int = 50) -> List[Dict]:
        if not self.feed_path.exists():
            return []
        try:
            with open(self.feed_path, 'r') as f:
                all_lines = f.readlines()
            entries = []
            for line in all_lines[-n:]:
                line = line.strip()
                if line:
                    try:
                        entries.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
            return entries
        except IOError:
            return []

    def clear(self):
        with self._lock:
            if self.feed_path.exists():
                self.feed_path.unlink()


# ═══════════════════════════════════════════════════════════════════════
# Derivation logger (SQLite-based)
# ═══════════════════════════════════════════════════════════════════════

class DerivationLogger:
    """SQLite-based logger for derived addresses."""

    def __init__(self, state_dir: Path):
        self.db_path = Path(state_dir) / "derivations.db"
        self._lock = threading.Lock()
        self._conn = None
        self._init_db()

    def _init_db(self):
        """Initialize database and tables with persistent connection."""
        with self._lock:
            self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.execute("""
                CREATE TABLE IF NOT EXISTS derivations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT,
                    password TEXT,
                    standard TEXT,
                    account INTEGER,
                    chain INTEGER,
                    address_index INTEGER,
                    address TEXT,
                    derivation_path TEXT,
                    status TEXT DEFAULT 'miss'
                )
            """)
            self._conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_password_timestamp
                ON derivations(password, timestamp)
            """)
            self._conn.commit()

    def log_batch(self, entries: List[Dict]):
        """Insert batch of derivation entries efficiently using persistent connection."""
        if not entries:
            return
        with self._lock:
            rows = [
                (
                    e.get("timestamp"),
                    e.get("password"),
                    e.get("standard"),
                    e.get("account"),
                    e.get("chain"),
                    e.get("address_index"),
                    e.get("address"),
                    e.get("derivation_path"),
                    e.get("status", "miss"),
                )
                for e in entries
            ]
            self._conn.executemany("""
                INSERT INTO derivations
                (timestamp, password, standard, account, chain, address_index, address, derivation_path, status)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, rows)
            self._conn.commit()

    def get_for_password(self, password: str, limit: int = 1000) -> List[Dict]:
        """Retrieve all addresses for a password."""
        with self._lock:
            self._conn.row_factory = sqlite3.Row
            cursor = self._conn.execute("""
                SELECT * FROM derivations
                WHERE password = ?
                ORDER BY timestamp DESC
                LIMIT ?
            """, (password, limit))
            rows = [dict(row) for row in cursor.fetchall()]
            self._conn.row_factory = None
        return rows

    def get_recent(self, n: int = 50) -> List[Dict]:
        """Return last N distinct passwords with their address count."""
        with self._lock:
            self._conn.row_factory = sqlite3.Row
            cursor = self._conn.execute("""
                SELECT password, timestamp, COUNT(*) as address_count
                FROM derivations
                GROUP BY password
                ORDER BY timestamp DESC
                LIMIT ?
            """, (n,))
            rows = [dict(row) for row in cursor.fetchall()]
            self._conn.row_factory = None
        return rows

    def close(self):
        """Close persistent connection."""
        with self._lock:
            if self._conn:
                self._conn.close()
                self._conn = None


# ═══════════════════════════════════════════════════════════════════════
# CPU worker (top-level for pickling)
# ═══════════════════════════════════════════════════════════════════════

def _cpu_worker_check_batch(batch):
    """
    CPU worker: full PBKDF2 chain + BIP derivation.
    Used in CPU mode. Collects all derived addresses.
    """
    cracker = BitBoxCracker.__new__(BitBoxCracker)
    if not batch:
        return None

    _, _, target_address, derivation_standards, accounts, backup_files, address_gap_limit = batch[0][:7]
    cracker.target_address = target_address
    cracker.derivation_standards = derivation_standards
    cracker.accounts = accounts
    cracker.backup_files = backup_files
    cracker.address_gap_limit = address_gap_limit

    all_results = []  # Collect results for ALL passwords in batch

    for batch_item in batch:
        password = batch_item[0]
        backups = batch_item[1]
        password_addresses = []

        # App-level PBKDF2 — ONCE per password
        stretched = hashlib.pbkdf2_hmac('sha512', password.encode('utf-8'),
                                         APP_SALT, PBKDF2_APP_ROUNDS, dklen=64)
        stretched_hex = stretched.hex()

        for backup_idx, backup_hex in enumerate(backups):
            seed = hashlib.pbkdf2_hmac('sha512', backup_hex.encode('utf-8'),
                                        DEVICE_SALT_PREFIX + stretched_hex.encode('utf-8'),
                                        PBKDF2_DEVICE_ROUNDS, dklen=64)

            for standard in cracker.derivation_standards:
                if standard == "BIP49":
                    bip = Bip49.FromSeed(seed, Bip49Coins.BITCOIN)
                elif standard == "BIP44":
                    bip = Bip44.FromSeed(seed, Bip44Coins.BITCOIN)
                elif standard == "BIP84":
                    bip = Bip84.FromSeed(seed, Bip84Coins.BITCOIN)
                else:
                    continue

                purpose_coin = bip.Purpose().Coin()
                path_num = 44 if standard == "BIP44" else 49 if standard == "BIP49" else 84
                for account in cracker.accounts:
                    acct_key = purpose_coin.Account(account)
                    for chain in [0, 1]:
                        change = Bip44Changes.CHAIN_EXT if chain == 0 else Bip44Changes.CHAIN_INT
                        chain_key = acct_key.Change(change)
                        for index in range(cracker.address_gap_limit):
                            try:
                                address = str(chain_key.AddressIndex(index).PublicKey().ToAddress())
                                derivation_path = f"m/{path_num}'/0'/{account}'/{chain}/{index}"
                                password_addresses.append({
                                    "standard": standard,
                                    "account": account,
                                    "chain": chain,
                                    "index": index,
                                    "address": address,
                                    "path": derivation_path
                                })
                                if address == cracker.target_address:
                                    return {
                                        "found": True,
                                        "password": password,
                                        "address": address,
                                        "seed_hex": seed.hex(),
                                        "backup_file": str(cracker.backup_files[backup_idx]) if backup_idx < len(cracker.backup_files) else f"backup_{backup_idx}",
                                        "derivation_standard": standard,
                                        "account": account, "chain": chain,
                                        "address_index": index,
                                        "derivation_path": derivation_path,
                                        "timestamp": datetime.now().isoformat()
                                    }
                            except Exception:
                                continue

        all_results.append({"password": password, "all_addresses": password_addresses})

    return {"found": False, "batch_results": all_results}


def _gpu_worker_derive_addresses(args):
    """
    CPU worker for GPU mode: takes pre-computed seeds and does BIP derivation only.
    Called from ProcessPoolExecutor after GPU batch completes.
    Collects all derived addresses.

    args: (password, seed_bytes, backup_file, target_address, standards, accounts, gap_limit)
    """
    password, seed, backup_file, target_address, standards, accounts, gap_limit = args
    all_addresses = []
    last_address = ""

    for standard in standards:
        if standard == "BIP49":
            bip = Bip49.FromSeed(seed, Bip49Coins.BITCOIN)
        elif standard == "BIP44":
            bip = Bip44.FromSeed(seed, Bip44Coins.BITCOIN)
        elif standard == "BIP84":
            bip = Bip84.FromSeed(seed, Bip84Coins.BITCOIN)
        else:
            continue

        purpose_coin = bip.Purpose().Coin()
        path_num = 44 if standard == "BIP44" else 49 if standard == "BIP49" else 84

        for account in accounts:
            acct_key = purpose_coin.Account(account)
            for chain in [0, 1]:
                change = Bip44Changes.CHAIN_EXT if chain == 0 else Bip44Changes.CHAIN_INT
                chain_key = acct_key.Change(change)
                for index in range(gap_limit):
                    try:
                        address = str(chain_key.AddressIndex(index).PublicKey().ToAddress())
                        last_address = address
                        derivation_path = f"m/{path_num}'/0'/{account}'/{chain}/{index}"
                        all_addresses.append({
                            "standard": standard,
                            "account": account,
                            "chain": chain,
                            "index": index,
                            "address": address,
                            "path": derivation_path
                        })
                        if address == target_address:
                            return {
                                "found": True,
                                "password": password,
                                "address": address,
                                "seed_hex": seed.hex(),
                                "backup_file": backup_file,
                                "derivation_standard": standard,
                                "account": account, "chain": chain,
                                "address_index": index,
                                "derivation_path": derivation_path,
                                "timestamp": datetime.now().isoformat()
                            }
                    except Exception:
                        continue

    return {"found": False, "password": password, "last_address": last_address, "all_addresses": all_addresses}


# ═══════════════════════════════════════════════════════════════════════
# Main Cracker
# ═══════════════════════════════════════════════════════════════════════

class BitBoxCracker:
    """
    V4 BitBox01 password cracker with GPU/CPU hybrid support.
    """

    def __init__(self, config_path: str, mode: str = "auto"):
        """
        Args:
            config_path: Path to config.json
            mode: "auto", "gpu", or "cpu"
        """
        self.config_path = config_path
        with open(config_path, 'r') as f:
            self.config = json.load(f)

        self.mode = mode
        self.target_address = self.config["target_address"]
        self.backups = self.config["backups"]
        self.backup_files = self.config.get("backup_files", [f"backup_{i}" for i in range(len(self.backups))])
        self.derivation_standards = self.config.get("derivation_standards", ["BIP49"])
        self.accounts = self.config.get("accounts", list(range(10)))
        self.address_gap_limit = self.config.get("address_gap_limit", 20)
        self.candidate_dir = Path(self.config.get("candidate_dir", "candidates"))
        self.state_dir = Path(self.config.get("state_dir", "state"))
        self.num_workers = self.config.get("num_workers", max(1, os.cpu_count() - 1))
        self.gpu_batch_size = self.config.get("gpu_batch_size", GPU_BATCH_SIZE)

        # Tier config
        self.tiers = self.config.get("tiers", [])

        # State
        self.state = CrackerState(self.state_dir)
        self.feed = FeedLogger(self.state_dir)
        self.derivation_logger = DerivationLogger(self.state_dir)
        self.total_checked = 0
        self.running = True
        self.paused = False
        self.speed_history = deque(maxlen=SPEED_WINDOW_SIZE)
        self.current_speed = 0.0
        self.current_tier = None
        self.current_file = None

        # GPU engine (lazy init)
        self._gpu_engine = None
        self._gpu_available = None

        # Persistent process pool (created once, reused for all batches)
        self._cpu_pool = None

        # Signal handling
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)

    def _signal_handler(self, signum, frame):
        logger.info("Shutdown signal received, saving state...")
        self.running = False
        if self._cpu_pool:
            self._cpu_pool.shutdown(wait=False)

    def _get_pool(self):
        """Get or create the persistent process pool."""
        if self._cpu_pool is None:
            self._cpu_pool = ProcessPoolExecutor(max_workers=self.num_workers)
        return self._cpu_pool

    @property
    def gpu_available(self) -> bool:
        if self._gpu_available is None:
            self._init_gpu()
        return self._gpu_available

    @property
    def gpu_engine(self):
        if self._gpu_engine is None:
            self._init_gpu()
        return self._gpu_engine

    def _init_gpu(self):
        """Lazy-initialize GPU engine."""
        try:
            from gpu_engine import GpuEngine
            engine = GpuEngine(device_id=self.config.get("gpu_device_id", 0))
            if engine.available:
                self._gpu_engine = engine
                self._gpu_available = True
                logger.info(f"GPU engine initialized: {engine.device_info}")
            else:
                self._gpu_available = False
                logger.info("GPU not available, will use CPU")
        except Exception as e:
            self._gpu_available = False
            logger.warning(f"GPU init failed: {e}")

    def _resolve_mode(self) -> str:
        """Resolve 'auto' mode to 'gpu' or 'cpu'."""
        if self.mode == "cpu":
            return "cpu"
        if self.mode == "gpu":
            if not self.gpu_available:
                raise RuntimeError("GPU mode requested but no GPU available")
            return "gpu"
        # auto mode
        return "gpu" if self.gpu_available else "cpu"

    def _app_level_pbkdf2(self, password: str) -> bytes:
        return hashlib.pbkdf2_hmac('sha512', password.encode('utf-8'),
                                    APP_SALT, PBKDF2_APP_ROUNDS, dklen=64)

    def _device_level_pbkdf2(self, backup_hex: str, stretched_hex: str) -> bytes:
        return hashlib.pbkdf2_hmac('sha512', backup_hex.encode('utf-8'),
                                    DEVICE_SALT_PREFIX + stretched_hex.encode('utf-8'),
                                    PBKDF2_DEVICE_ROUNDS, dklen=64)

    # ── Status management ──────────────────────────────────────────────

    def _save_status(self):
        """Save current status for server to read."""
        status = {
            "running": self.running,
            "paused": self.paused,
            "mode": self._resolve_mode(),
            "gpu_name": str(self._gpu_engine.device_info.name) if self._gpu_engine else None,
            "total_checked": self.total_checked,
            "current_speed": round(self.current_speed, 2),
            "current_tier": self.current_tier,
            "current_file": self.current_file,
            "timestamp": datetime.now().isoformat(),
            "speed_history": list(self.speed_history),
        }

        # Tier progress
        if self.tiers:
            tier_info = {}
            for tier in self.tiers:
                name = tier.get("name", "unknown")
                file_path = self.candidate_dir / tier.get("file", "")
                total_lines = 0
                if file_path.exists():
                    try:
                        with open(file_path, 'r') as f:
                            total_lines = sum(1 for _ in f)
                    except IOError:
                        pass
                tier_info[name] = {"file": tier.get("file", ""), "total": total_lines}
            status["tiers"] = tier_info

        status_path = self.state_dir / "status.json"
        try:
            with tempfile.NamedTemporaryFile(mode='w', dir=self.state_dir,
                                              delete=False, suffix='.json') as f:
                json.dump(status, f)
                temp_path = f.name
            os.replace(temp_path, status_path)
        except OSError:
            pass

    def _start_status_writer(self):
        """Background thread for periodic status writes."""
        def writer_loop():
            while self.running:
                try:
                    self._save_status()
                    time.sleep(STATUS_UPDATE_INTERVAL)
                except Exception:
                    time.sleep(STATUS_UPDATE_INTERVAL)
        t = threading.Thread(target=writer_loop, daemon=True)
        t.start()
        return t

    # ── GPU pipeline ───────────────────────────────────────────────────

    def _run_gpu_batch(self, passwords: List[str]) -> Optional[Dict]:
        """
        Process a batch of passwords using GPU→CPU pipeline.

        1. GPU: compute all seeds (passwords × backups)
        2. CPU pool: derive addresses from seeds, check against target

        Returns found result dict or None.
        """
        engine = self.gpu_engine
        num_pwd = len(passwords)
        num_bkp = len(self.backups)

        # ── Step 1: GPU computes all seeds ──
        gpu_start = time.perf_counter()
        seeds = engine.derive_seeds(passwords, self.backups)
        gpu_elapsed = time.perf_counter() - gpu_start

        logger.debug(f"GPU batch: {num_pwd} passwords × {num_bkp} backups "
                      f"= {len(seeds)} seeds in {gpu_elapsed:.3f}s")

        # ── Step 2: CPU derives addresses from seeds ──
        # Build work items: one per (password, backup) pair
        work_items = []
        for pwd_idx, password in enumerate(passwords):
            for bkp_idx, backup_hex in enumerate(self.backups):
                seed_idx = pwd_idx * num_bkp + bkp_idx
                seed = seeds[seed_idx]
                backup_file = self.backup_files[bkp_idx] if bkp_idx < len(self.backup_files) else f"backup_{bkp_idx}"
                work_items.append((
                    password, seed, backup_file,
                    self.target_address, self.derivation_standards,
                    self.accounts, self.address_gap_limit
                ))

        # Submit to persistent CPU process pool (no per-batch overhead)
        found_result = None
        completed_results = {}  # password -> {last_address, found}
        all_derivations = []  # Only populated on FOUND for logging

        pool = self._get_pool()
        futures = {pool.submit(_gpu_worker_derive_addresses, item): item for item in work_items}

        for future in as_completed(futures):
            if not self.running:
                break
            try:
                result = future.result()
                if result:
                    pwd = result.get("password", "")
                    if result.get("found"):
                        found_result = result
                        completed_results[pwd] = result.get("address", "")
                        # Collect addresses only for the found result
                        all_addr_list = result.get("all_addresses", [])
                        if all_addr_list:
                            now = datetime.now().isoformat()
                            for addr_info in all_addr_list:
                                all_derivations.append({
                                    "timestamp": now,
                                    "password": pwd,
                                    "standard": addr_info.get("standard"),
                                    "account": addr_info.get("account"),
                                    "chain": addr_info.get("chain"),
                                    "address_index": addr_info.get("index"),
                                    "address": addr_info.get("address"),
                                    "derivation_path": addr_info.get("path"),
                                    "status": "hit"
                                })
                        # Cancel remaining futures
                        for f in futures:
                            f.cancel()
                        break
                    else:
                        addr = result.get("last_address", "")
                        if pwd and addr:
                            completed_results[pwd] = addr
            except Exception as e:
                logger.debug(f"Worker error: {e}")

        # ── Log derivations to SQLite only on FOUND ──
        if all_derivations and found_result:
            self.derivation_logger.log_batch(all_derivations)

        # ── Update feed (one entry per password) ──
        now = datetime.now().isoformat()
        acct_range = f"0-{max(self.accounts)}" if len(self.accounts) > 1 else str(self.accounts[0])
        feed_entries = []

        for pwd in passwords:
            last_addr = completed_results.get(pwd, "")
            status = "FOUND" if found_result and found_result["password"] == pwd else "miss"
            feed_entries.append(FeedEntry(
                timestamp=now, password=pwd,
                account_range=acct_range,
                gap_limit=self.address_gap_limit,
                last_address=last_addr, status=status
            ))

        if feed_entries:
            self.feed.append_batch(feed_entries)

        # ── Update counters ──
        self.total_checked += num_pwd

        return found_result

    # ── CPU pipeline (same as V3) ──────────────────────────────────────

    def _run_cpu_batch(self, passwords: List[str]) -> Optional[Dict]:
        """Process passwords using CPU-only mode (V3 approach)."""
        batch = []
        for pwd in passwords:
            batch.append((
                pwd, self.backups, self.target_address,
                self.derivation_standards, self.accounts,
                self.backup_files, self.address_gap_limit
            ))

        # Split into worker batches
        worker_batches = []
        for i in range(0, len(batch), CPU_BATCH_SIZE):
            worker_batches.append(batch[i:i + CPU_BATCH_SIZE])

        found_result = None
        all_derivations = []  # Only populated on FOUND for logging
        pool = self._get_pool()
        futures = {pool.submit(_cpu_worker_check_batch, wb): wb for wb in worker_batches}

        for future in as_completed(futures):
            if not self.running:
                break
            try:
                result = future.result()
                if result:
                    if result.get("found"):
                        found_result = result
                        # Collect addresses only for the found password
                        batch_results = result.get("batch_results", [])
                        now = datetime.now().isoformat()
                        for pwd_result in batch_results:
                            pwd = pwd_result.get("password", "")
                            all_addr_list = pwd_result.get("all_addresses", [])
                            if all_addr_list and pwd:
                                for addr_info in all_addr_list:
                                    all_derivations.append({
                                        "timestamp": now,
                                        "password": pwd,
                                        "standard": addr_info.get("standard"),
                                        "account": addr_info.get("account"),
                                        "chain": addr_info.get("chain"),
                                        "address_index": addr_info.get("index"),
                                        "address": addr_info.get("address"),
                                        "derivation_path": addr_info.get("path"),
                                        "status": "hit"
                                    })
                        for f in futures:
                            f.cancel()
                        break
            except Exception as e:
                logger.debug(f"Worker error: {e}")

        # ── Log derivations to SQLite only on FOUND ──
        if all_derivations and found_result:
            self.derivation_logger.log_batch(all_derivations)

        # Feed entries
        now = datetime.now().isoformat()
        acct_range = f"0-{max(self.accounts)}" if len(self.accounts) > 1 else str(self.accounts[0])
        entries = []
        for pwd in passwords:
            last_addr = found_result.get("last_address", "") if found_result and found_result["password"] == pwd else ""
            status = "FOUND" if found_result and found_result["password"] == pwd else "miss"
            entries.append(FeedEntry(
                timestamp=now, password=pwd,
                account_range=acct_range,
                gap_limit=self.address_gap_limit,
                last_address=last_addr, status=status
            ))
        self.feed.append_batch(entries)
        self.total_checked += len(passwords)

        return found_result

    # ── Main run loop ──────────────────────────────────────────────────

    def run(self) -> int:
        """Main cracking loop. Returns 0 on success/found, 1 on error."""
        # Reload tiers from config in case generator updated them
        try:
            with open(self.config_path, 'r', encoding='utf-8') as f:
                fresh_config = json.load(f)
                self.tiers = fresh_config.get("tiers", self.tiers)
        except Exception:
            pass  # Use existing tiers if reload fails

        resolved_mode = self._resolve_mode()
        batch_size = self.gpu_batch_size if resolved_mode == "gpu" else CPU_BATCH_SIZE

        logger.info(f"═══ BitBox01 Recovery V4 ═══")
        logger.info(f"Mode: {resolved_mode.upper()}")
        if resolved_mode == "gpu" and self._gpu_engine:
            logger.info(f"GPU: {self._gpu_engine.device_info}")
        logger.info(f"Target: {self.target_address}")
        logger.info(f"Backups: {len(self.backups)}")
        logger.info(f"Standards: {self.derivation_standards}")
        logger.info(f"Accounts: {self.accounts}")
        logger.info(f"Gap limit: {self.address_gap_limit}")
        logger.info(f"CPU workers: {self.num_workers}")
        logger.info(f"Batch size: {batch_size}")
        if self.tiers:
            logger.info(f"Tiers: {[t.get('name', '?') for t in self.tiers]}")

        # Telegram: notify cracker started
        self._telegram_notify(
            f"▶️ BitBox01 Recovery started\n"
            f"Mode: {resolved_mode.upper()}\n"
            f"Target: {self.target_address}\n"
            f"Backups: {len(self.backups)}"
        )

        # Load checkpoint
        checkpoint = self.state.load_checkpoint()
        self.total_checked = checkpoint.get("total_checked", 0)
        skip_to_file = checkpoint.get("last_file")
        skip_to_line = checkpoint.get("last_line", 0)

        if self.total_checked > 0 and skip_to_file:
            # Verify checkpoint file still exists in current tiers
            skip_file_name = Path(skip_to_file).name
            tier_files = [tier.get("file", "") for tier in self.tiers]
            if skip_file_name not in tier_files:
                logger.info(f"Checkpoint file '{skip_file_name}' not in current tiers {tier_files}, resetting checkpoint")
                skip_to_file = None
                skip_to_line = 0
                self.total_checked = 0
            else:
                logger.info(f"Resuming from checkpoint: {self.total_checked} already checked, "
                             f"file={skip_to_file}, line={skip_to_line}")

        # Start status writer
        self._start_status_writer()

        # Process tiers
        speed_timer = time.perf_counter()
        speed_count = 0
        found = False

        for tier in self.tiers:
            if not self.running:
                break

            tier_name = tier.get("name", "unknown")
            tier_file = self.candidate_dir / tier.get("file", "")
            self.current_tier = tier_name
            self.current_file = str(tier_file)

            if not tier_file.exists():
                logger.warning(f"Tier file not found: {tier_file}")
                continue

            logger.info(f"Processing {tier_file.name}...")

            # Skip to checkpoint position:
            # If we have a checkpoint file, skip tiers until we find it.
            # Compare by filename only (not full path) to avoid Windows/Linux path mismatches.
            if skip_to_file is not None:
                skip_file_name = Path(skip_to_file).name
                if tier_file.name != skip_file_name:
                    logger.info(f"  Skipping {tier_file.name} (checkpoint is at {skip_file_name})")
                    continue
                # Found the checkpoint file — after this tier, clear skip state
                # so subsequent tiers run normally

            line_num = 0
            password_buffer = []

            with open(tier_file, 'r') as f:
                for line in f:
                    if not self.running:
                        break

                    # Pause handling
                    while self.paused and self.running:
                        control = self.state.load_control()
                        if control == "run":
                            self.paused = False
                        elif control == "stop":
                            self.running = False
                            break
                        time.sleep(0.5)

                    line_num += 1

                    # Skip to checkpoint line (compare by filename to avoid path mismatches)
                    if skip_to_file and tier_file.name == Path(skip_to_file).name and line_num <= skip_to_line:
                        continue

                    password = line.strip()
                    if not password or password.startswith('#'):
                        continue

                    password_buffer.append(password)

                    # Process batch when buffer is full
                    if len(password_buffer) >= batch_size:
                        result = None
                        if resolved_mode == "gpu":
                            result = self._run_gpu_batch(password_buffer)
                        else:
                            result = self._run_cpu_batch(password_buffer)

                        # Speed calculation
                        speed_count += len(password_buffer)
                        now = time.perf_counter()
                        elapsed = now - speed_timer
                        if elapsed >= 1.0:
                            self.current_speed = speed_count / elapsed
                            self.speed_history.append(self.current_speed)
                            speed_count = 0
                            speed_timer = now

                        password_buffer = []

                        # Check control
                        control = self.state.load_control()
                        if control == "pause":
                            self.paused = True
                            logger.info("Paused by server")
                        elif control == "stop":
                            self.running = False

                        # Save checkpoint every 5 batches to reduce I/O overhead
                        if self.total_checked % (batch_size * 5) < batch_size:
                            self.state.save_checkpoint(
                                str(tier_file), line_num,
                                self.total_checked, list(self.speed_history)
                            )

                        if result and result.get("found"):
                            found = True
                            self._handle_found(result)
                            self.running = False
                            break

            # Process remaining passwords in buffer
            if password_buffer and self.running:
                result = None
                if resolved_mode == "gpu":
                    result = self._run_gpu_batch(password_buffer)
                else:
                    result = self._run_cpu_batch(password_buffer)

                self.state.save_checkpoint(
                    str(tier_file), line_num,
                    self.total_checked, list(self.speed_history)
                )

                if result and result.get("found"):
                    found = True
                    self._handle_found(result)
                    self.running = False

            # Clear skip state after first file
            skip_to_file = None
            skip_to_line = 0

            if not self.running:
                break

            logger.info(f"Completed {tier_file.name}. "
                         f"Checked {self.total_checked} passwords. "
                         f"Avg: {self.current_speed:.1f} pwd/s")

        # Shutdown process pool
        if self._cpu_pool:
            self._cpu_pool.shutdown(wait=True)
            self._cpu_pool = None

        # Final status
        self._save_status()

        if found:
            logger.info("═══ PASSWORD FOUND! ═══")
            return 0
        elif not self.running:
            logger.info(f"Stopped. Checked {self.total_checked} passwords. State saved.")
            self._telegram_notify(f"⏹️ BitBox01 Recovery stopped\nChecked: {self.total_checked} passwords")
            return 0
        else:
            logger.info(f"All tiers exhausted. Checked {self.total_checked} passwords. Not found.")
            self._telegram_notify(
                f"❌ All candidates exhausted — password not found\n"
                f"Checked: {self.total_checked} passwords"
            )
            return 1

    def _handle_found(self, result: Dict):
        """Handle found password — save, log, notify."""
        logger.info("╔══════════════════════════════════════╗")
        logger.info("║     PASSWORD FOUND!                  ║")
        logger.info("╚══════════════════════════════════════╝")
        logger.info(f"  Password: {result['password']}")
        logger.info(f"  Address:  {result['address']}")
        logger.info(f"  Path:     {result['derivation_path']}")
        logger.info(f"  Seed:     {result['seed_hex'][:32]}...")

        # Save to file
        found_path = self.state_dir / "found.json"
        with open(found_path, 'w') as f:
            json.dump(result, f, indent=2)
        logger.info(f"  Saved to: {found_path}")

        # Telegram notification
        self._send_telegram(result)

    def _send_telegram(self, result: Dict):
        """Send Telegram notification when password is found."""
        notif = self.config.get("notifications", {}).get("telegram", {})
        if not notif.get("enabled"):
            return
        token = notif.get("bot_token", "")
        chat_id = notif.get("chat_id", "")
        if not token or not chat_id:
            logger.warning("Telegram enabled but bot_token/chat_id missing in config")
            return

        try:
            import urllib.request
            msg = (
                f"🔓 PASSWORD FOUND!\n\n"
                f"Password: {result['password']}\n"
                f"Address:  {result['address']}\n"
                f"Path:     {result['derivation_path']}\n"
                f"Standard: {result.get('derivation_standard', '?')}\n"
                f"Seed:     {result['seed_hex'][:32]}...\n\n"
                f"Checked: {self.total_checked} passwords"
            )
            url = f"https://api.telegram.org/bot{token}/sendMessage"
            data = json.dumps({"chat_id": chat_id, "text": msg}).encode()
            req = urllib.request.Request(url, data=data,
                                         headers={"Content-Type": "application/json"})
            urllib.request.urlopen(req, timeout=10)
            logger.info("Telegram notification sent!")
        except Exception as e:
            logger.warning(f"Telegram notification failed: {e}")

    def _telegram_notify(self, message: str):
        """Send a plain text Telegram message (status updates)."""
        notif = self.config.get("notifications", {}).get("telegram", {})
        if not notif.get("enabled"):
            return
        token = notif.get("bot_token", "")
        chat_id = notif.get("chat_id", "")
        if not token or not chat_id:
            return
        try:
            import urllib.request
            url = f"https://api.telegram.org/bot{token}/sendMessage"
            data = json.dumps({"chat_id": chat_id, "text": message}).encode()
            req = urllib.request.Request(url, data=data,
                                         headers={"Content-Type": "application/json"})
            urllib.request.urlopen(req, timeout=10)
        except Exception as e:
            logger.warning(f"Telegram status message failed: {e}")

    # ── Benchmark ──────────────────────────────────────────────────────

    def benchmark(self) -> int:
        """Run benchmark comparing GPU vs CPU."""
        import hashlib as hl

        test_passwords = [f"TestPwd{i:04d}!" for i in range(100)]
        test_backups = self.backups if self.backups else ["aa" * 64]

        logger.info("═══ V4 Benchmark ═══")
        logger.info(f"Passwords: {len(test_passwords)}")
        logger.info(f"Backups: {len(test_backups)}")
        logger.info(f"Accounts: {self.accounts}")
        logger.info(f"Gap: {self.address_gap_limit}")

        # CPU benchmark
        logger.info("\n── CPU Mode ──")
        cpu_start = time.perf_counter()
        for pwd in test_passwords[:10]:
            stretched = hl.pbkdf2_hmac('sha512', pwd.encode('utf-8'),
                                        APP_SALT, PBKDF2_APP_ROUNDS, dklen=64)
            stretched_hex = stretched.hex()
            for bkp in test_backups:
                seed = hl.pbkdf2_hmac('sha512', bkp.encode('utf-8'),
                                       DEVICE_SALT_PREFIX + stretched_hex.encode('utf-8'),
                                       PBKDF2_DEVICE_ROUNDS, dklen=64)
        cpu_elapsed = time.perf_counter() - cpu_start
        cpu_speed = 10 / cpu_elapsed
        logger.info(f"CPU: {cpu_speed:.1f} pwd/s (PBKDF2 only, 10 passwords)")

        # GPU benchmark
        if self.gpu_available:
            logger.info("\n── GPU Mode ──")
            engine = self.gpu_engine
            result = engine.benchmark(num_passwords=100, backups=test_backups)
            gpu_speed = result["passwords_per_sec"]
            logger.info(f"GPU: {gpu_speed:.1f} pwd/s (PBKDF2 only, 100 passwords)")
            logger.info(f"CPU verify: {result['cpu_verification']}")
            logger.info(f"\nSpeedup: {gpu_speed / cpu_speed:.1f}x")
        else:
            logger.info("\nGPU not available for benchmark.")

        return 0

    # ── Verify crypto chain ────────────────────────────────────────────

    def verify(self) -> int:
        """Verify GPU output matches CPU for the same inputs."""
        if not self.gpu_available:
            logger.error("GPU not available for verification")
            return 1

        logger.info("═══ Crypto Verification: GPU vs CPU ═══")

        test_passwords = ["TestPwd123!", "TestPassword99", "Hello@World42"]
        test_backups = self.backups[:2] if len(self.backups) >= 2 else self.backups

        if not test_backups:
            test_backups = ["aa" * 64]

        # CPU reference
        cpu_seeds = []
        for pwd in test_passwords:
            stretched = hashlib.pbkdf2_hmac('sha512', pwd.encode('utf-8'),
                                             APP_SALT, PBKDF2_APP_ROUNDS, dklen=64)
            stretched_hex = stretched.hex()
            for bkp in test_backups:
                seed = hashlib.pbkdf2_hmac('sha512', bkp.encode('utf-8'),
                                            DEVICE_SALT_PREFIX + stretched_hex.encode('utf-8'),
                                            PBKDF2_DEVICE_ROUNDS, dklen=64)
                cpu_seeds.append(seed)

        # GPU
        gpu_seeds = self.gpu_engine.derive_seeds(test_passwords, test_backups)

        # Compare
        all_match = True
        for i, (cpu_s, gpu_s) in enumerate(zip(cpu_seeds, gpu_seeds)):
            pwd_idx = i // len(test_backups)
            bkp_idx = i % len(test_backups)
            match = cpu_s == gpu_s
            status = "MATCH" if match else "MISMATCH"
            logger.info(f"  [{status}] pwd={test_passwords[pwd_idx]}, backup={bkp_idx}")
            if not match:
                all_match = False
                logger.error(f"    CPU: {cpu_s.hex()[:32]}...")
                logger.error(f"    GPU: {gpu_s.hex()[:32]}...")

        if all_match:
            logger.info("✓ All GPU outputs match CPU — kernel is correct!")
            return 0
        else:
            logger.error("✗ GPU/CPU mismatch detected! Do NOT use GPU mode.")
            return 1


# ═══════════════════════════════════════════════════════════════════════
# Entry point
# ═══════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="BitBox01 Password Recovery V4 (GPU-accelerated)")
    parser.add_argument("--config", type=str, default="config.json", help="Path to config.json")
    parser.add_argument("--mode", choices=["auto", "gpu", "cpu"], default="auto",
                        help="Compute mode: auto (default), gpu, or cpu")
    parser.add_argument("--verify", action="store_true", help="Verify GPU matches CPU output")
    parser.add_argument("--benchmark", action="store_true", help="Run GPU vs CPU benchmark")
    args = parser.parse_args()

    try:
        cracker = BitBoxCracker(args.config, mode=args.mode)
    except (FileNotFoundError, ValueError) as e:
        logger.error(f"Failed to initialize: {e}")
        return 1

    if args.verify:
        return cracker.verify()
    elif args.benchmark:
        return cracker.benchmark()
    else:
        return cracker.run()


if __name__ == "__main__":
    sys.exit(main())
