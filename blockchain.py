"""
Blockchain module for checking Bitcoin address balances.
Supports both Bloom filter (local UTXO snapshot) and API verification modes.
"""

import json
import logging
import requests
import threading
import time
from collections import deque
from pathlib import Path
from queue import Queue
from typing import Dict, Optional, Tuple
from datetime import datetime, timedelta

try:
    from pybloom_live import ScalableBloomFilter
    HAS_PYBLOOM = True
except ImportError:
    HAS_PYBLOOM = False

logger = logging.getLogger(__name__)


class BlockchainChecker:
    """
    Checks Bitcoin address balances via Bloom filter and/or public APIs.
    """

    def __init__(self, config: Dict):
        """
        Initialize BlockchainChecker.

        Args:
            config: Configuration dict with keys:
                - blockchain.bloom_filter_path: Path to bloom filter file (optional)
                - blockchain.rate_limit: Requests per minute (default 40)
                - blockchain.api_timeout: API timeout in seconds (default 10)
                - blockchain.max_retries: Max retries per request (default 3)
                - state_dir: Directory for state files
        """
        self.config = config.get("blockchain", {})
        self.state_dir = Path(config.get("state_dir", "state"))
        self.state_dir.mkdir(parents=True, exist_ok=True)

        # Rate limiting
        self.rate_limit = self.config.get("api_rate_limit_per_minute", 40)  # requests per minute
        self.min_interval = 60.0 / self.rate_limit
        self.last_api_call = 0

        # API settings
        self.api_timeout = self.config.get("api_timeout", 10)
        self.max_retries = self.config.get("max_retries", 3)

        # Bloom filter
        self.bloom_filter = None
        self.bloom_filter_loaded = False
        self._load_bloom_filter()

        # API queue and background thread
        self.api_queue = Queue()
        self.background_thread = None
        self.running = False
        self.thread_lock = threading.Lock()

    def _load_bloom_filter(self):
        """Load bloom filter from file if it exists."""
        if not HAS_PYBLOOM:
            logger.warning("pybloom_live not installed; Bloom filter mode disabled")
            return

        bloom_path = self.config.get("bloom_filter_path")
        if not bloom_path:
            logger.debug("No bloom_filter_path configured; Bloom filter mode disabled")
            return

        bloom_file = Path(bloom_path)
        if not bloom_file.exists():
            logger.warning(f"Bloom filter file not found: {bloom_path}; mode disabled")
            return

        try:
            with open(bloom_file, "rb") as f:
                self.bloom_filter = ScalableBloomFilter.fromfile(f)
            self.bloom_filter_loaded = True
            logger.info(f"Loaded Bloom filter from {bloom_path}")
        except Exception as e:
            logger.error(f"Failed to load Bloom filter: {e}")

    def check_bloom(self, address: str) -> bool:
        """
        Check if address is in Bloom filter.

        Args:
            address: Bitcoin address

        Returns:
            True if address might be in filter (UTXO snapshot), False if definitely not
        """
        if not self.bloom_filter_loaded or not self.bloom_filter:
            return False
        return address in self.bloom_filter

    def _call_api_with_retry(self, url: str) -> Optional[Dict]:
        """
        Call an API endpoint with retries and rate limiting.

        Args:
            url: API endpoint URL

        Returns:
            Response JSON dict or None on failure
        """
        # Rate limiting
        elapsed = time.time() - self.last_api_call
        if elapsed < self.min_interval:
            time.sleep(self.min_interval - elapsed)

        for attempt in range(self.max_retries):
            try:
                self.last_api_call = time.time()
                resp = requests.get(url, timeout=self.api_timeout)

                # Handle rate limiting
                if resp.status_code == 429:
                    backoff = 60 * (2 ** attempt)  # exponential backoff
                    logger.warning(f"Rate limited; backing off {backoff}s")
                    time.sleep(backoff)
                    continue

                resp.raise_for_status()
                return resp.json()

            except requests.exceptions.Timeout:
                logger.warning(f"Timeout on attempt {attempt + 1}/{self.max_retries}: {url}")
                if attempt < self.max_retries - 1:
                    time.sleep(2 ** attempt)
            except requests.exceptions.RequestException as e:
                logger.warning(f"Request failed on attempt {attempt + 1}/{self.max_retries}: {e}")
                if attempt < self.max_retries - 1:
                    time.sleep(2 ** attempt)

        return None

    def check_api(self, address: str) -> Dict:
        """
        Check address balance via public API (mempool.space, then blockstream.info).

        Args:
            address: Bitcoin address

        Returns:
            Dict with keys:
                - has_balance: bool (has received funds)
                - balance_sats: int (current balance in satoshis)
                - tx_count: int (number of transactions)
        """
        default = {"has_balance": False, "balance_sats": 0, "tx_count": 0}

        # Try mempool.space first
        url = f"https://mempool.space/api/address/{address}"
        data = self._call_api_with_retry(url)

        if data:
            try:
                tx_count = data.get("tx_count", 0)
                received = int(data.get("chain_stats", {}).get("funded_txo_sum", 0))
                spent = int(data.get("chain_stats", {}).get("spent_txo_sum", 0))
                balance = received - spent

                return {
                    "has_balance": received > 0,
                    "balance_sats": max(0, balance),
                    "tx_count": tx_count,
                }
            except (KeyError, ValueError, TypeError) as e:
                logger.warning(f"Failed to parse mempool.space response: {e}")

        # Fallback to blockstream.info
        url = f"https://blockstream.info/api/address/{address}"
        data = self._call_api_with_retry(url)

        if data:
            try:
                tx_count = data.get("tx_count", 0)
                received = int(data.get("chain_stats", {}).get("funded_txo_sum", 0))
                spent = int(data.get("chain_stats", {}).get("spent_txo_sum", 0))
                balance = received - spent

                return {
                    "has_balance": received > 0,
                    "balance_sats": max(0, balance),
                    "tx_count": tx_count,
                }
            except (KeyError, ValueError, TypeError) as e:
                logger.warning(f"Failed to parse blockstream.info response: {e}")

        return default

    def verify_target(self, address: str) -> Dict:
        """
        Verify target address on startup (check if it has/had transactions).

        Args:
            address: Target Bitcoin address

        Returns:
            Dict with balance info or empty dict if check fails
        """
        logger.info(f"Verifying target address: {address}")
        result = self.check_api(address)
        if result["has_balance"] or result["tx_count"] > 0:
            logger.info(f"Target has activity: {result['tx_count']} tx, {result['balance_sats']} sats")
        else:
            logger.info(f"Target address has no activity (yet)")
        return result

    def queue_for_api_check(self, address: str, metadata: Optional[Dict] = None):
        """
        Queue an address for API checking (background thread).

        Args:
            address: Bitcoin address to check
            metadata: Optional dict with password, backup_info, etc.
        """
        self.api_queue.put({"address": address, "metadata": metadata or {}})

    def start_background_checker(self):
        """Start the background thread that drains the API queue."""
        with self.thread_lock:
            if self.running:
                logger.warning("Background checker already running")
                return
            self.running = True

        self.background_thread = threading.Thread(target=self._background_loop, daemon=True)
        self.background_thread.start()
        logger.info("Background blockchain checker started")

    def stop_background_checker(self):
        """Stop the background thread."""
        with self.thread_lock:
            self.running = False
        if self.background_thread:
            self.background_thread.join(timeout=5)
            logger.info("Background blockchain checker stopped")

    def _background_loop(self):
        """Background thread loop that processes the API queue."""
        while self.running:
            try:
                # Get next item from queue (timeout to allow checking running flag)
                try:
                    item = self.api_queue.get(timeout=1)
                except Exception:
                    continue

                address = item.get("address")
                metadata = item.get("metadata", {})

                if not address:
                    continue

                # Check API
                result = self.check_api(address)

                # Log result
                logger.debug(f"API check: {address} -> {result}")

                # If found balance, write to found.json
                if result["has_balance"] and result["balance_sats"] > 0:
                    found_data = {
                        "timestamp": datetime.now().isoformat(),
                        "address": address,
                        "balance_sats": result["balance_sats"],
                        "tx_count": result["tx_count"],
                        **metadata,
                    }
                    found_file = self.state_dir / "found.json"
                    try:
                        with open(found_file, "w") as f:
                            json.dump(found_data, f, indent=2)
                        logger.info(f"FOUND: {address} with {result['balance_sats']} sats!")
                    except Exception as e:
                        logger.error(f"Failed to write found.json: {e}")

                self.api_queue.task_done()

            except Exception as e:
                logger.error(f"Background checker error: {e}")

    def get_status(self) -> Dict:
        """
        Get current status for dashboard.

        Returns:
            Dict with blockchain checker status
        """
        return {
            "bloom_filter_enabled": self.bloom_filter_loaded,
            "api_enabled": True,
            "queue_size": self.api_queue.qsize(),
            "background_running": self.running,
            "rate_limit_per_min": self.rate_limit,
        }


def build_bloom_from_file(address_list_path: str, output_path: str):
    """
    Build a Bloom filter from a text file of addresses.

    Args:
        address_list_path: Path to text file (one address per line)
        output_path: Path to save the Bloom filter
    """
    if not HAS_PYBLOOM:
        raise ImportError("pybloom_live is required for building Bloom filters")

    logger.info(f"Building Bloom filter from {address_list_path}")
    bloom = ScalableBloomFilter(initial_capacity=1000000, error_rate=0.001)

    count = 0
    try:
        with open(address_list_path, "r") as f:
            for line in f:
                address = line.strip()
                if address:
                    bloom.add(address)
                    count += 1
                    if count % 100000 == 0:
                        logger.info(f"  Added {count} addresses")

        with open(output_path, "wb") as f:
            bloom.tofile(f)

        logger.info(f"Saved Bloom filter with {count} addresses to {output_path}")

    except Exception as e:
        logger.error(f"Failed to build Bloom filter: {e}")
        raise
