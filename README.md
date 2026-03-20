# BitBox01 Password Recovery — V4 (GPU Accelerated)

GPU-accelerated password recovery tool for BitBox01 (Digital Bitbox) hardware wallets. Uses a hybrid GPU/CPU pipeline: NVIDIA CUDA handles the heavy PBKDF2 cryptography while CPU workers handle BIP49 address derivation.

Built for recovering access to a BitBox01 wallet when you've forgotten the device password but still have the backup SD card files.


## Table of Contents

- [How It Works](#how-it-works)
- [The Cryptographic Chain](#the-cryptographic-chain)
- [Architecture](#architecture)
- [Password Generation](#password-generation)
- [Setup Guide](#setup-guide)
- [Configuration](#configuration)
- [Running](#running)
- [GPU Compatibility](#gpu-compatibility)
- [Files](#files)
- [Troubleshooting](#troubleshooting)


## How It Works

The BitBox01 protects your Bitcoin with a password that gets transformed through multiple rounds of cryptography before producing the wallet's master seed. To recover a forgotten password, we need to:

1. **Guess** a password candidate
2. **Derive** the seed using the exact same cryptographic chain the BitBox01 firmware uses
3. **Generate** Bitcoin addresses from that seed
4. **Compare** those addresses against your known target address

If any derived address matches your target, the password is correct and you've recovered access.

### Full Pipeline

```
┌─────────────────────────────────────────────────────────────────────┐
│                     PHASE 1: GENERATE CANDIDATES                    │
│                     (generator.py)                                   │
│                                                                     │
│  ┌────────────────┐    ┌─────────────────────────────────────────┐  │
│  │  INPUT FILES    │    │          LLM BRAINSTORMING              │  │
│  │                │    │                                         │  │
│  │ passwords.csv  │───►│  Sends your personal words to a local   │  │
│  │ personal_      │    │  or cloud LLM. The LLM generates 500    │  │
│  │   info.txt     │    │  plausible passwords per round, each    │  │
│  └────────────────┘    │  round using a different creative angle │  │
│                        └──────────────────┬──────────────────────┘  │
│                                           │                         │
│                                           ▼                         │
│                        ┌─────────────────────────────────────────┐  │
│                        │        DETERMINISTIC MUTATIONS           │  │
│                        │                                         │  │
│                        │  Each base word gets expanded into      │  │
│                        │  thousands of variants: case changes,   │  │
│                        │  leetspeak, number/symbol suffixes,     │  │
│                        │  date combos, reversed words,           │  │
│                        │  two-word combinations                  │  │
│                        └──────────────────┬──────────────────────┘  │
│                                           │                         │
│                                           ▼                         │
│                        ┌─────────────────────────────────────────┐  │
│                        │          TIERED OUTPUT FILES             │  │
│                        │                                         │  │
│                        │  tier1_base.txt     (most likely first) │  │
│                        │  tier2_mutations.txt (expanded variants)│  │
│                        │  tier3_combinator.txt (two-word combos) │  │
│                        └──────────────────┬──────────────────────┘  │
└───────────────────────────────────────────┼─────────────────────────┘
                                            │
                                            ▼
┌─────────────────────────────────────────────────────────────────────┐
│                     PHASE 2: CRACK (test each password)             │
│                     (cracker.py / server.py)                         │
│                                                                     │
│  ┌───────────────────────────────────────────────────────────────┐  │
│  │              GPU — CUDA Kernel (≈91% of compute time)         │  │
│  │                                                               │  │
│  │  Step 1: PBKDF2-SHA512(password, "Digital Bitbox", 20480)     │  │
│  │          → 64-byte stretched key                              │  │
│  │                                                               │  │
│  │  Step 2: Hex-encode stretched key → 128-char ASCII string     │  │
│  │                                                               │  │
│  │  Step 3: PBKDF2-SHA512(backup_hex,                            │  │
│  │          "mnemonic" + stretched_hex, 2048)                    │  │
│  │          → 64-byte seed                                       │  │
│  └────────────────────────────┬──────────────────────────────────┘  │
│                               │ seed (64 bytes per password×backup) │
│                               ▼                                     │
│  ┌───────────────────────────────────────────────────────────────┐  │
│  │              CPU — Python Workers (≈9% of compute time)       │  │
│  │                                                               │  │
│  │  Step 4: BIP32 master key derivation from seed                │  │
│  │                                                               │  │
│  │  Step 5: BIP49 address derivation                             │  │
│  │          For each account (0–9):                              │  │
│  │            For each chain (external + internal):              │  │
│  │              For each index (0–19):                           │  │
│  │                → Derive secp256k1 public key                  │  │
│  │                → Encode as P2SH-SegWit address (starts "3")   │  │
│  │                → Compare against target address               │  │
│  │                                                               │  │
│  │  = 10 accounts × 2 chains × 20 indices = 400 addresses/pwd   │  │
│  └────────────────────────────┬──────────────────────────────────┘  │
│                               │                                     │
│                               ▼                                     │
│                      ┌─────────────────┐                            │
│                      │   ADDRESS MATCH? │                            │
│                      │                 │                            │
│                      │   No  → next    │                            │
│                      │   Yes → FOUND!  │──► Telegram + Dashboard    │
│                      └─────────────────┘                            │
└─────────────────────────────────────────────────────────────────────┘
```


## The Cryptographic Chain

This is the exact PBKDF2 derivation chain used by the BitBox01 firmware (verified against the open-source firmware at github.com/digitalbitbox/mcu). Getting any step wrong produces a completely different seed, so correctness is critical.

**Step 1 — App-level key stretching:**
```
PBKDF2-SHA512(
    password    = user_password (raw UTF-8 bytes),
    salt        = "Digital Bitbox" (14 bytes, ASCII),
    iterations  = 20,480,
    dklen       = 64 bytes
) → stretched_key (64 bytes)
```

**Step 2 — Hex encoding:**
```
stretched_hex = hex_encode(stretched_key)
→ 128-character lowercase ASCII hex string
```

**Step 3 — Device-level seed derivation:**
```
PBKDF2-SHA512(
    password    = backup_hex (64-char hex from SD card, as raw ASCII bytes),
    salt        = "mnemonic" + stretched_hex (8 + 128 = 136 bytes, as raw ASCII),
    iterations  = 2,048,
    dklen       = 64 bytes
) → master_seed (64 bytes)
```

**Critical detail:** The firmware treats all strings as raw UTF-8/ASCII bytes. The backup hex and stretched hex are NOT decoded from hex to binary — they're used as literal ASCII character strings. This is a common source of implementation errors.

**Step 4 — BIP32 master key:**
```
HMAC-SHA512(key="Bitcoin seed", data=master_seed) → (private_key, chain_code)
```

**Step 5 — BIP49 address derivation (P2SH-SegWit):**
```
Derivation path: m/49'/0'/account'/chain/index
- account: 0 through 9
- chain: 0 (external/receiving) and 1 (internal/change)
- index: 0 through 19 (gap limit)
Each step uses secp256k1 elliptic curve child key derivation.
Final address: Base58Check-encoded P2SH wrapping a P2WPKH witness script.
```

### Why GPU + CPU Hybrid?

The compute time breakdown per password:

| Step | Operation | Iterations | Share of time |
|------|-----------|------------|---------------|
| 1 | PBKDF2-SHA512 (app-level) | 20,480 × HMAC-SHA512 | ~83% |
| 3 | PBKDF2-SHA512 (device-level) | 2 × 2,048 × HMAC-SHA512 | ~8% |
| 4+5 | BIP32/49 EC derivation | 400 × secp256k1 | ~9% |

Steps 1 and 3 are pure SHA-512 hash grinding — perfect for GPU parallelism. Each thread processes one password independently with no shared state.

Steps 4 and 5 require secp256k1 elliptic curve point multiplication. While possible on GPU, the implementation complexity is high and the payoff is small (only 9% of time). CPU handles this efficiently with Python's `bip_utils` library using a process pool for parallelism.

The GPU computes seeds for a batch of passwords in one kernel call, then hands the seeds to the CPU worker pool which derives addresses in parallel.

### CUDA Kernel Optimizations

The CUDA kernel (`cuda/pbkdf2_gpu.cu`) implements SHA-512, HMAC-SHA512, and PBKDF2-SHA512 from scratch following FIPS 180-4 and RFC 2104/2898:

- **HMAC key schedule precomputation:** In PBKDF2, the HMAC key (password) is the same for all iterations. The kernel precomputes the SHA-512 state after processing the ipad/opad key blocks once, then reuses those states for every iteration — saving redundant work on 20,480+ rounds.
- **Byte-safe XOR:** The iterative XOR of PBKDF2 blocks uses byte-by-byte operations to avoid strict-aliasing violations that could cause incorrect results with compiler optimizations.
- **Combined kernel:** Each GPU thread handles one complete (password, backup) pair end-to-end: app-level PBKDF2 → hex encode → device-level PBKDF2. No intermediate memory transfers.


## Password Generation

The generator (`generator.py`) creates password candidate files using two approaches:

### LLM Brainstorming

An AI language model receives your personal information (names, dates, old passwords, favorite words) and creatively generates plausible passwords you might have used. Each round takes a different "angle":

- Round 1: Word+number combinations, brand names with PINs, personal dates
- Round 2: Keyboard patterns, shifted characters, leetspeak variations
- Round 3: Phonetic misspellings, reversed words, word concatenations
- Round 4: Cultural references from 2017–2019, tech/crypto slang, gaming terms
- Round 5+: Dynamic angles cycling through music, sports, mythology, science, etc.

The LLM connects to any OpenAI-compatible API endpoint — works with Ollama, vLLM, LM Studio, text-generation-webui, or cloud providers via OpenRouter.

### Deterministic Mutation Engine

Takes base words and systematically generates variants:

- **Case variations:** `dragon` → `Dragon`, `DRAGON`, `dRaGoN`
- **Leetspeak:** `dragon` → `dr@g0n`, `drag0n`, `dr4g0n`
- **Number suffixes:** `Dragon` + `1`, `123`, `2018`, `69`, `007`, all 3-digit combos
- **Symbol suffixes:** `Dragon` + `!`, `!!`, `#`, `@`, `!@#`
- **Date suffixes:** Parses dates from personal_info.txt in multiple formats (DDMMYYYY, YYYYMMDD, MMDD, etc.)
- **Separator variations:** `Dragon_123`, `Dragon.2018`, `Dragon-1`
- **Two-word combinations:** `DragonPhoenix`, `Dragon_Fire`, `Dragon123Phoenix`
- **Reversed words:** `gnusmaS`
- **Keyboard patterns:** `qwerty123`, `1q2w3e`, `asdfgh`

### Tier System

Generated passwords are sorted into tiers by likelihood:

- **Tier 1** (`tier1_base.txt`): Base words, case variations, reversed — the most likely candidates, tried first
- **Tier 2** (`tier2_mutations.txt`): Leet speak, number suffixes, symbol suffixes, date combinations — larger set of common patterns
- **Tier 3** (`tier3_combinator.txt`): Two-word combinations — exponentially larger but less likely

The cracker processes tiers in order, so the most probable passwords are tested first.

### Input Files

`passwords.csv` — One word per line. Words you think you might have used as a password or part of one:
```
MyBrand
Crypto
oldpassword
John2018
```

`personal_info.txt` — Personal data the mutation engine uses for date suffixes and the LLM uses for context. Lines starting with `#` are comments:
```
# Birthdays
15.03.1991
22.07.1988
# Pet names
Rex
Luna
# Cities
Munich
Berlin
# Important dates/years
2017
2018
```


## Setup Guide

### Prerequisites

- Python 3.10+
- NVIDIA GPU with CUDA support
- NVIDIA CUDA Toolkit (provides `nvcc` compiler)
- MSVC C++ compiler (Windows) or GCC (Linux) — `nvcc` needs a host compiler
- `pip install -r requirements.txt`

### 1. Build the CUDA Kernel

The CUDA kernel must be compiled for your specific GPU architecture. Find your GPU's SM version:

| GPU | SM flag |
|-----|---------|
| RTX 3060/3070/3080/3090 | `sm_86` |
| RTX 4060/4070/4080/4090 | `sm_89` |
| RTX 6000 Ada | `sm_89` |
| RTX 2070/2080 | `sm_75` |
| GTX 1060/1070/1080 | `sm_61` |

**Windows:**
```powershell
# Add CUDA and MSVC to PATH (adjust versions to match your install):
$env:PATH += ";C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.2\bin"
$env:PATH += ";C:\Program Files\Microsoft Visual Studio\18\Community\VC\Tools\MSVC\14.44.35207\bin\Hostx64\x64"

# Build for your GPU (example: RTX 3070 = sm_86):
cd cuda
nvcc -O3 --shared -arch=sm_86 -o pbkdf2_gpu.dll pbkdf2_gpu.cu
copy pbkdf2_gpu.dll ..
cd ..
```

If you don't know your MSVC path, find it:
```powershell
Get-ChildItem "C:\Program Files\Microsoft Visual Studio" -Recurse -Filter "cl.exe" -ErrorAction SilentlyContinue | Select -First 1
```

**Linux:**
```bash
cd cuda
chmod +x build.sh && ./build.sh
cp libpbkdf2_gpu.so ..
cd ..
```

### 2. Verify the GPU Kernel

Before running real recovery, verify the GPU produces identical results to the CPU reference implementation:

```powershell
python verify_gpu.py              # Quick: 10 passwords, ~15 seconds
python verify_gpu.py --thorough   # Full: 500 passwords, ~2 minutes
```

Expected output: `ALL SEEDS MATCH` with a speedup factor (typically 20–100x depending on GPU).

**Important:** Your CUDA Toolkit version must be compatible with your GPU driver. Check with `nvidia-smi` (shows max supported CUDA version) and `nvcc --version` (shows installed toolkit version). The toolkit version must be ≤ the driver's reported CUDA version.

### 3. Configure

```powershell
copy config.json.template config.json
```

Edit `config.json` with your actual values. See the [Configuration](#configuration) section below for every field explained.

### 4. Generate Password Candidates

```powershell
# Create input files first (see Password Generation section above):
# - passwords.csv (base words)
# - personal_info.txt (dates, names, etc.)

# Generate mutations only (instant, no LLM needed):
python generator.py --mutate

# Generate with LLM brainstorming + mutations (needs LLM endpoint):
python generator.py --llm --mutate --rounds 5

# Continuous live mode (LLM keeps generating while cracker runs):
python generator.py --live
```

### 5. Run

```powershell
# Web dashboard (recommended):
python server.py

# Command line only:
python cracker.py --mode gpu
```

Dashboard opens at `http://localhost:3010` (accessible from other machines on your network via `http://YOUR-PC-IP:3010`).


## Configuration

All settings go in `config.json`. Here's every field explained:

### Target and Backups

| Field | Description |
|-------|-------------|
| `target_address` | Your Bitcoin address to recover (e.g., `37aCw...`). The cracker derives addresses from each password and compares against this. |
| `backups` | Array of hex strings from your BitBox01 backup SD card. These are 64-character hex strings — paste the raw content, NOT file paths. Open your backup `.txt` or `.pdf` to find them. |

### Derivation Settings

| Field | Default | Description |
|-------|---------|-------------|
| `derivation_standards` | `["BIP49"]` | Which Bitcoin address standards to derive. BIP49 = P2SH-SegWit (addresses starting with "3"), BIP44 = Legacy ("1"), BIP84 = Native SegWit ("bc1"). BitBox01 typically used BIP49. |
| `accounts` | `[0–9]` | Which BIP49 account indices to check. Account 0 is the default wallet; higher accounts are less common but possible. |
| `address_gap_limit` | `20` | How many sequential unused addresses to check per account chain before moving to the next. 20 is the BIP standard. Higher = more thorough but slower. |

### Compute Settings

| Field | Default | Description |
|-------|---------|-------------|
| `compute_mode` | `"auto"` | `"gpu"` = force GPU (fastest), `"cpu"` = CPU only, `"auto"` = try GPU, fall back to CPU. |
| `gpu_device_id` | `0` | Which GPU to use. `0` = first GPU. Only matters if you have multiple GPUs. |
| `gpu_batch_size` | `512` | How many passwords to send to the GPU per kernel call. 512 is good for most GPUs. Increase to 1024+ for high-end cards (ADA 6000, A100). Lower to 256 if you get out-of-memory errors. |
| `num_workers` | `4` | Number of CPU worker processes for BIP49 address derivation (the step after GPU finishes PBKDF2). Set this to your CPU core count for maximum throughput. More workers = more RAM (~50MB each). |

### Candidate Files

| Field | Default | Description |
|-------|---------|-------------|
| `candidate_dir` | `"candidates"` | Directory containing password candidate `.txt` files. |
| `state_dir` | `"state"` | Directory for runtime state (checkpoints, feed log, status). Delete `state/checkpoint.json` to restart from beginning. |
| `tiers` | (none) | Array of tier definitions. Each tier has a `name` and `file` pointing to a `.txt` file in `candidate_dir`. Tiers are processed in order. |

### Password Rules

| Field | Default | Description |
|-------|---------|-------------|
| `password_length_min` | `5` | Minimum password length. Shorter candidates are skipped. |
| `password_length_max` | `17` | Maximum password length. Longer candidates are skipped. |

### Web Dashboard

| Field | Default | Description |
|-------|---------|-------------|
| `server.host` | `"0.0.0.0"` | `"0.0.0.0"` = accessible from any machine on your network. `"127.0.0.1"` = localhost only. |
| `server.port` | `3010` | Port for the web dashboard. |

### Notifications

| Field | Description |
|-------|-------------|
| `notifications.telegram.enabled` | `true`/`false` — send Telegram messages on start/stop/pause/found. |
| `notifications.telegram.bot_token` | Your Telegram bot token (get from @BotFather). |
| `notifications.telegram.chat_id` | Your Telegram chat ID (get from @userinfobot). |
| `notifications.webhook.enabled` | `true`/`false` — send POST requests to a webhook URL. |
| `notifications.webhook.url` | Webhook endpoint URL. |

### LLM Settings

| Field | Description |
|-------|-------------|
| `llm.local_endpoint` | URL of your local LLM server (any OpenAI-compatible API: Ollama, vLLM, LM Studio, text-generation-webui). Example: `http://localhost:8081/v1/chat/completions` |
| `llm.local_model` | Model name to request from the endpoint. Must match what the server is serving. |
| `llm.openrouter_endpoint` | (Optional) OpenRouter API URL for cloud LLM fallback. |
| `llm.openrouter_api_key` | (Optional) OpenRouter API key. |
| `llm.openrouter_model` | (Optional) Model to use via OpenRouter. |

### Example Config

```json
{
    "target_address": "3ExAmPlEaDdReSsXxXxXxXxXxXxXxXxXx",
    "backups": [
        "aabbccdd00112233445566778899aabbccddeeff00112233445566778899aabb",
        "11223344556677889900aabbccddeeff11223344556677889900aabbccddeeff"
    ],
    "derivation_standards": ["BIP49"],
    "accounts": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
    "address_gap_limit": 20,
    "compute_mode": "gpu",
    "gpu_device_id": 0,
    "gpu_batch_size": 512,
    "num_workers": 4,
    "candidate_dir": "candidates",
    "state_dir": "state",
    "tiers": [
        {"name": "tier1", "file": "tier1_base.txt"},
        {"name": "tier2", "file": "tier2_mutations.txt"},
        {"name": "tier3", "file": "tier3_combinator.txt"}
    ],
    "password_length_min": 5,
    "password_length_max": 17,
    "server": {"host": "0.0.0.0", "port": 3010},
    "notifications": {
        "telegram": {"enabled": true, "bot_token": "...", "chat_id": "..."},
        "webhook": {"enabled": false, "url": ""}
    },
    "llm": {
        "local_endpoint": "http://localhost:8081/v1/chat/completions",
        "local_model": "qwen"
    }
}
```


## Running

### Web Dashboard (Recommended)

```powershell
python server.py
```

Opens a terminal-style dark web dashboard at `http://localhost:3010`. Features:

- Real-time speed graph (passwords/second over 30s window)
- GPU mode indicator, device name, memory/utilization stats
- Live feed of every password attempt with account range and derived addresses
- Tier progress bars with percentage completion
- Start/Pause/Resume/Stop controls
- Telegram notifications on start, stop, pause, resume, and password found
- "FOUND" overlay with audio alert when the password is recovered

### Command Line

```powershell
python cracker.py --mode gpu            # Run with GPU
python cracker.py --mode cpu            # Run CPU-only
python cracker.py --mode auto           # GPU if available, else CPU (default)
python cracker.py --benchmark           # Benchmark GPU vs CPU speed
python cracker.py --verify              # Verify GPU output matches CPU
```

### Password Generator

```powershell
python generator.py --mutate            # Mutations only (instant)
python generator.py --llm --rounds 5    # LLM only (5 rounds)
python generator.py --llm --mutate      # LLM + mutations
python generator.py --live              # Continuous: mutations first, then LLM rounds in a loop
python generator.py --dry-run --mutate  # Count candidates without writing files
```

### GPU Verification

```powershell
python verify_gpu.py                    # Quick test (10 passwords)
python verify_gpu.py --thorough         # Full test (500 passwords)
```


## GPU Compatibility

Any NVIDIA GPU with CUDA Compute Capability 5.0+ (2014 onward):

| GPU Series | Architecture | Compute | SM Flag |
|-----------|-------------|---------|---------|
| GTX 900 | Maxwell | 5.x | `sm_50` |
| GTX 1000 | Pascal | 6.x | `sm_61` |
| GTX 1600 | Turing | 7.5 | `sm_75` |
| RTX 2000 | Turing | 7.5 | `sm_75` |
| RTX 3000 | Ampere | 8.6 | `sm_86` |
| RTX 4000 | Ada Lovelace | 8.9 | `sm_89` |
| RTX 6000 Ada | Ada Lovelace | 8.9 | `sm_89` |
| RTX 5000 | Blackwell | 10.0 | `sm_100` |

VRAM usage is minimal (~2.5 MB per 1024-password batch). Even a 2 GB GPU works fine. This workload is compute-bound, not memory-bound.

### Performance Reference

| GPU | Measured Speed | Speedup vs CPU |
|-----|---------------|----------------|
| RTX 3070 (8GB) | ~670 PBKDF2/s, ~37 end-to-end pwd/s* | 25x (PBKDF2), 4x (end-to-end) |

*End-to-end speed is limited by CPU BIP49 derivation (400 addresses per password). Increase `num_workers` to match your CPU core count for better throughput.


## Files

```
v4/
├── cuda/
│   ├── pbkdf2_gpu.cu           CUDA kernel: SHA-512 + HMAC-SHA512 + PBKDF2-SHA512
│   ├── pbkdf2_gpu.h            C header defining the ctypes API
│   ├── build.bat               Windows build script (multi-arch)
│   └── build.sh                Linux build script
├── cracker.py                  Main cracker engine with --mode cpu|gpu|auto
├── server.py                   Flask-SocketIO web server + WebSocket dashboard
├── generator.py                LLM brainstorming + deterministic mutation engine
├── gpu_engine.py               Python ctypes wrapper for the CUDA library
├── blockchain.py               Bitcoin address balance checker (API + optional Bloom filter)
├── verify_gpu.py               GPU vs CPU output verification tool
├── config.json.template        Config template (safe for git, no personal data)
├── requirements.txt            Python dependencies
├── static/
│   └── dashboard.html          Terminal-style web dashboard (dark theme, monospace)
├── candidates/                 Generated password candidate files (per tier)
│   ├── tier1_base.txt          Base words + case variations (tried first)
│   ├── tier2_mutations.txt     Leet, numbers, symbols, dates
│   └── tier3_combinator.txt    Two-word combinations
└── state/                      Runtime state (auto-created)
    ├── checkpoint.json          Resume point (tier file + line number)
    ├── status.json              Current cracker status (speed, checked count)
    ├── feed.log                 Append-only log of every password attempt
    └── found.json               Found password details (if successful)
```


## Resetting State

```powershell
# Restart cracking from the beginning:
del state\checkpoint.json

# Clear all state:
rmdir /s state

# Regenerate password candidates:
del candidates\*.txt
python generator.py --mutate
```


## Troubleshooting

| Problem | Cause | Solution |
|---------|-------|----------|
| `nvcc not found` | CUDA Toolkit not on PATH | `$env:PATH += ";C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.2\bin"` |
| `cl.exe not found` | MSVC compiler not on PATH | Find with `Get-ChildItem "C:\Program Files\Microsoft Visual Studio" -Recurse -Filter "cl.exe"` and add to PATH |
| `Unsupported gpu architecture` | CUDA Toolkit too new/old for the SM flags | Build for your specific GPU: `nvcc -O3 --shared -arch=sm_86 -o pbkdf2_gpu.dll pbkdf2_gpu.cu` |
| `No CUDA-capable GPU detected` | GPU driver too old for CUDA Toolkit version | Update GPU driver, or install older CUDA Toolkit matching your driver |
| `function not found` in DLL | Missing `__declspec(dllexport)` | Make sure you have the latest `pbkdf2_gpu.h` with `GPU_API` macros |
| `All tiers exhausted, 0 passwords` | Missing `tiers` in config.json | Add the `tiers` array to config (see example above) |
| Config `backups` not working | Config expects hex strings, not file paths | Open your backup files and paste the 64-char hex strings directly into the config array |
| Low end-to-end speed | CPU BIP49 derivation is the bottleneck | Increase `num_workers` to match your CPU core count |
| Dashboard CONFIG section empty | Server sends config but dashboard wasn't reading it | Update to latest `dashboard.html` |
| `[ERROR]` in server logs | Cosmetic — server logs cracker subprocess stderr as ERROR level | Not a real error. Check the actual message content — it's usually INFO. |
