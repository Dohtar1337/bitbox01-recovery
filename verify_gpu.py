#!/usr/bin/env python3
"""
GPU Kernel Verification Script
================================

Verifies that the CUDA PBKDF2-SHA512 kernel produces identical output
to Python's hashlib.pbkdf2_hmac for the exact BitBox01 derivation chain.

Run this BEFORE trusting GPU mode for actual cracking.

Usage:
    python verify_gpu.py
    python verify_gpu.py --thorough   # Test with 500 passwords
"""

import hashlib
import sys
import time
import argparse

def cpu_bitbox_chain(password: str, backup_hex: str) -> bytes:
    """Reference CPU implementation of the full BitBox01 PBKDF2 chain."""
    # Step 1: App-level PBKDF2
    stretched = hashlib.pbkdf2_hmac(
        'sha512',
        password.encode('utf-8'),
        b"Digital Bitbox",
        20480,
        dklen=64
    )

    # Step 2: Hex-encode
    stretched_hex = stretched.hex()

    # Step 3: Device-level PBKDF2
    seed = hashlib.pbkdf2_hmac(
        'sha512',
        backup_hex.encode('utf-8'),
        b"mnemonic" + stretched_hex.encode('utf-8'),
        2048,
        dklen=64
    )

    return seed


def main():
    parser = argparse.ArgumentParser(description="Verify GPU kernel against CPU reference")
    parser.add_argument("--thorough", action="store_true", help="Test with 500 passwords")
    args = parser.parse_args()

    print("=" * 60)
    print("  GPU Kernel Verification for BitBox01 Recovery V4")
    print("=" * 60)

    # Try to load GPU engine
    try:
        from gpu_engine import GpuEngine
        engine = GpuEngine()
        if not engine.available:
            print("\n[SKIP] GPU not available. Cannot verify kernel.")
            print("       Build the CUDA library first: cd cuda && build.bat")
            return 1
        print(f"\n[OK] GPU loaded: {engine.device_info}")
    except Exception as e:
        print(f"\n[ERROR] Failed to load GPU engine: {e}")
        return 1

    # Test vectors
    test_passwords = [
        "TestPwd123!",
        "TestPassword99",
        "Hello@World42",
        "a",                         # Minimal password
        "TestPwd" + "X" * 100,       # Long password (107 chars)
        "!@#$%^&*()",               # All symbols
        "12345678",                  # All digits
        "UPPERCASE",                 # All caps
        "",                          # Empty password edge case
        "TestPwd2024!@#",            # Realistic candidate
    ]

    if args.thorough:
        # Add 490 more test passwords
        for i in range(490):
            test_passwords.append(f"TestPwd{i:04d}!@")
        print(f"\n[INFO] Thorough mode: testing {len(test_passwords)} passwords")
    else:
        print(f"\n[INFO] Quick mode: testing {len(test_passwords)} passwords")

    test_backups = [
        "aa" * 64,   # Dummy 128-char hex string
        "1234567890abcdef" * 8,  # Another 128-char hex string
    ]

    print(f"[INFO] Backups: {len(test_backups)}")
    print()

    # ── CPU Reference ──
    print("Computing CPU reference...")
    cpu_start = time.perf_counter()
    cpu_seeds = []
    for pwd in test_passwords:
        for bkp in test_backups:
            seed = cpu_bitbox_chain(pwd, bkp)
            cpu_seeds.append(seed)
    cpu_elapsed = time.perf_counter() - cpu_start
    print(f"  CPU: {len(cpu_seeds)} seeds in {cpu_elapsed:.2f}s "
          f"({len(test_passwords)/cpu_elapsed:.1f} pwd/s)")

    # ── GPU ──
    print("\nComputing GPU results...")
    gpu_start = time.perf_counter()
    gpu_seeds = engine.derive_seeds(test_passwords, test_backups)
    gpu_elapsed = time.perf_counter() - gpu_start
    print(f"  GPU: {len(gpu_seeds)} seeds in {gpu_elapsed:.2f}s "
          f"({len(test_passwords)/gpu_elapsed:.1f} pwd/s)")

    # ── Compare ──
    expected = len(test_passwords) * len(test_backups)
    if len(cpu_seeds) != expected:
        print(f"\n[ERROR] CPU produced {len(cpu_seeds)} seeds, expected {expected}")
        return 1
    if len(gpu_seeds) != expected:
        print(f"\n[ERROR] GPU produced {len(gpu_seeds)} seeds, expected {expected}")
        print(f"        This means the GPU kernel is returning wrong number of results!")
        return 1
    if len(cpu_seeds) != len(gpu_seeds):
        print(f"\n[ERROR] Count mismatch: CPU={len(cpu_seeds)}, GPU={len(gpu_seeds)}")
        return 1

    print(f"\nComparing {len(cpu_seeds)} seeds...")
    mismatches = 0
    for i, (cpu_s, gpu_s) in enumerate(zip(cpu_seeds, gpu_seeds)):
        pwd_idx = i // len(test_backups)
        bkp_idx = i % len(test_backups)

        if cpu_s != gpu_s:
            mismatches += 1
            pwd_display = test_passwords[pwd_idx]
            if len(pwd_display) > 30:
                pwd_display = pwd_display[:30] + "..."
            print(f"  [MISMATCH] pwd[{pwd_idx}]=\"{pwd_display}\" bkp[{bkp_idx}]")
            print(f"    CPU: {cpu_s.hex()[:64]}...")
            print(f"    GPU: {gpu_s.hex()[:64]}...")

            if mismatches >= 10:
                print("  ... stopping after 10 mismatches")
                break

    # ── Results ──
    print()
    print("=" * 60)
    if mismatches == 0:
        speedup = cpu_elapsed / gpu_elapsed if gpu_elapsed > 0 else 0
        print(f"  RESULT: ALL {len(cpu_seeds)} SEEDS MATCH!")
        print(f"  GPU kernel is CORRECT.")
        print(f"  Speedup: {speedup:.1f}x over CPU")
        print()
        print(f"  GPU: {len(test_passwords)/gpu_elapsed:.1f} passwords/sec")
        print(f"  CPU: {len(test_passwords)/cpu_elapsed:.1f} passwords/sec")
        print("=" * 60)
        return 0
    else:
        print(f"  RESULT: {mismatches} MISMATCHES out of {len(cpu_seeds)}")
        print(f"  GPU kernel is INCORRECT. DO NOT USE GPU MODE.")
        print("=" * 60)
        return 1


if __name__ == "__main__":
    sys.exit(main())
