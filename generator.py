#!/usr/bin/env python3
"""
BitBox01 Password Generator - AI/LLM brainstorming + deterministic mutation engine.
Generates password candidates for recovery attempts.
"""

import json
import os
import sys
import argparse
import time
import requests
import itertools
import re
from datetime import datetime, timedelta
from pathlib import Path
from typing import Generator, Set, List, Dict, Tuple
from collections import deque


class PasswordGenerator:
    def __init__(self, config_path: str = "config.json"):
        self.config = self._load_config(config_path)
        self.candidates_dir = Path(self.config["candidates_dir"])
        self.state_dir = Path(self.config["state_dir"])
        self.candidates_dir.mkdir(parents=True, exist_ok=True)
        self.state_dir.mkdir(parents=True, exist_ok=True)

        self.password_length_min = self.config["password_length_min"]
        self.password_length_max = self.config["password_length_max"]
        self.seen_passwords: Set[str] = set()
        self.base_words: List[str] = []
        self.llm_config = self.config["llm"]

    def _load_config(self, config_path: str) -> Dict:
        """Load configuration from JSON file."""
        try:
            with open(config_path, 'r') as f:
                return json.load(f)
        except FileNotFoundError:
            print(f"Error: Config file '{config_path}' not found.", file=sys.stderr)
            sys.exit(1)
        except json.JSONDecodeError as e:
            print(f"Error: Invalid JSON in config file: {e}", file=sys.stderr)
            sys.exit(1)

    def _load_base_words(self) -> List[str]:
        """Load words from passwords.csv and personal_info.txt."""
        words = []

        # Load from passwords.csv
        passwords_file = Path(self.config["passwords_csv"])
        if passwords_file.exists():
            try:
                with open(passwords_file, 'r', encoding='utf-8', errors='ignore') as f:
                    for line in f:
                        line = line.strip()
                        if line and not line.startswith('#'):
                            words.append(line)
            except Exception as e:
                print(f"Warning: Could not read {passwords_file}: {e}", file=sys.stderr)

        # Load from personal_info.txt
        personal_file = Path(self.config["personal_info"])
        if personal_file.exists():
            try:
                with open(personal_file, 'r', encoding='utf-8', errors='ignore') as f:
                    for line in f:
                        line = line.strip()
                        if line and not line.startswith('#'):
                            words.append(line)
            except Exception as e:
                print(f"Warning: Could not read {personal_file}: {e}", file=sys.stderr)

        # Deduplicate and return
        return list(set(words))

    def _is_valid_password(self, pwd: str) -> bool:
        """Check if password meets criteria."""
        if not pwd or ' ' in pwd:
            return False
        if len(pwd) < self.password_length_min or len(pwd) > self.password_length_max:
            return False
        return True

    def _add_to_seen(self, pwd: str) -> bool:
        """Add password to seen set if not already there. Return True if new."""
        if pwd in self.seen_passwords:
            return False
        self.seen_passwords.add(pwd)
        return True

    # ============ LLM Phase ============

    def _call_llm(self, prompt: str) -> str:
        """Call LLM API (local first, fallback to OpenRouter)."""
        response = self._call_local_llm(prompt)
        if response is None:
            response = self._call_openrouter_llm(prompt)
        return response or ""

    def _call_local_llm(self, prompt: str) -> str:
        """Call local LLM endpoint."""
        endpoint = self.llm_config.get("local_endpoint")
        model = self.llm_config.get("local_model")

        if not endpoint or not model:
            return None

        for attempt in range(3):
            try:
                payload = {
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": 8000,
                    "temperature": 0.9,
                    "stream": False
                }
                response = requests.post(endpoint, json=payload, timeout=300)
                response.raise_for_status()
                data = response.json()
                return data["choices"][0]["message"]["content"]
            except requests.Timeout:
                print(f"Local LLM timeout after 300s (attempt {attempt+1}/3)", file=sys.stderr)
                time.sleep(2 ** attempt)
            except Exception as e:
                print(f"Local LLM error: {e} (attempt {attempt+1}/3)", file=sys.stderr)
                time.sleep(2 ** attempt)

        return None

    def _call_openrouter_llm(self, prompt: str) -> str:
        """Call OpenRouter API as fallback."""
        endpoint = self.llm_config.get("openrouter_endpoint")
        model = self.llm_config.get("openrouter_model")
        api_key = self.llm_config.get("openrouter_api_key")

        if not endpoint or not model or not api_key:
            return None

        for attempt in range(3):
            try:
                payload = {
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": 8000,
                    "temperature": 0.9,
                    "stream": False
                }
                headers = {
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json"
                }
                response = requests.post(endpoint, json=payload, headers=headers, timeout=30)
                response.raise_for_status()
                data = response.json()
                return data["choices"][0]["message"]["content"]
            except requests.Timeout:
                print(f"OpenRouter timeout (attempt {attempt+1}/3)", file=sys.stderr)
                time.sleep(2 ** attempt)
            except Exception as e:
                print(f"OpenRouter error: {e} (attempt {attempt+1}/3)", file=sys.stderr)
                time.sleep(2 ** attempt)

        return None

    def _parse_llm_response(self, response: str) -> List[str]:
        """Extract passwords from LLM response."""
        candidates = []
        raw_lines = 0
        filtered_lines = 0

        for line in response.split('\n'):
            line = line.strip()

            # Skip markdown code fences
            if line.startswith('```'):
                continue

            # Remove numbering (1., 2., 1), 2), etc.)
            if line and line[0].isdigit():
                if '.' in line:
                    line = line.split('.', 1)[1].strip()
                elif ')' in line:
                    line = line.split(')', 1)[1].strip()

            # Remove bullet points and dashes
            if line.startswith(('- ', '* ', '• ')):
                line = line[2:].strip()

            # Remove backticks
            line = line.strip('`').strip()

            if not line:
                continue

            raw_lines += 1

            # Skip long explanatory text (real passwords are short)
            if len(line) > 50:
                continue

            # Skip lines that are clearly explanations (contain spaces + common explanation words)
            if ' ' in line and any(x in line.lower() for x in ['here are', 'such as', 'for example', 'including', 'based on', 'focusing on']):
                filtered_lines += 1
                continue

            # Remove any remaining whitespace (some LLMs add trailing spaces)
            line = line.replace(' ', '')

            if self._is_valid_password(line) and self._add_to_seen(line):
                candidates.append(line)

        if raw_lines > 0 and len(candidates) == 0:
            # Log first few lines for debugging
            preview = response[:500].replace('\n', '\\n')
            print(f"  [DEBUG] LLM returned {raw_lines} lines but 0 valid candidates. Preview: {preview}", file=sys.stderr)

        return candidates

    def _get_llm_angle(self, round_num: int) -> Tuple[str, str]:
        """Get prompt angle for LLM round."""
        angles = [
            ("word+number combinations, brand names with PINs, personal dates reformatted as suffixes",
             "Round 1: Generate passwords focusing on word+number combinations, brand names with PINs, personal dates."),

            ("keyboard patterns, shifted characters, common password patterns from that era, leetspeak variations",
             "Round 2: Generate passwords with keyboard patterns, shifted characters, leetspeak variations."),

            ("phonetic misspellings, reversed words, concatenations of two base words, words with special character substitutions",
             "Round 3: Generate passwords with phonetic misspellings, reversed words, word concatenations."),

            ("cultural references from 2017-2019, tech/crypto slang, gaming terms, European password patterns",
             "Round 4: Generate passwords with cultural references, tech/crypto slang, gaming terms."),
        ]

        if round_num - 1 < len(angles):
            return angles[round_num - 1]
        else:
            # Dynamic angles for round 5+
            creative_angles = [
                "compound words with numbers, names+place combinations, hobby-related patterns",
                "scientific terms mixed with numbers, academic password patterns, research-related words",
                "musical references, band names, song titles with number variants",
                "sports terms, team names, player names with stats and years",
                "mythology references, historical figures, literary character names",
            ]
            idx = (round_num - 5) % len(creative_angles)
            return (creative_angles[idx], f"Round {round_num}: Generate passwords focusing on {creative_angles[idx]}")

    def generate_llm_candidates(self, num_rounds: int = 5) -> Tuple[int, int]:
        """Generate candidates via LLM brainstorming."""
        self.base_words = self._load_base_words()

        if not self.base_words:
            print("Warning: No base words loaded from passwords.csv or personal_info.txt", file=sys.stderr)
            return 0, 0

        words_str = ', '.join(self.base_words[:100])  # Limit to first 100 for prompt size
        total_llm = 0
        total_written = 0

        for round_num in range(1, num_rounds + 1):
            angle_focus, angle_desc = self._get_llm_angle(round_num)
            print(f"\n[LLM Round {round_num}] {angle_desc}")

            prompt = f"""You are a password recovery expert specializing in Bitcoin hardware wallets from 2017-2019.

Given these personal words and data:
{words_str}

{angle_focus}

Generate 500 likely passwords a person might have used. Requirements:
- One password per line
- No explanations or numbering
- Include variations with numbers, symbols, capitalization
- Focus on realistic patterns from 2017-2019 era
- No spaces within passwords

Generate exactly 500 passwords:"""

            print(f"  Calling LLM...", end='', flush=True)
            response = self._call_llm(prompt)

            if response is None or not response:
                print(" FAILED - No response from LLM", file=sys.stderr)
                continue

            print(f" got {len(response)} chars")
            candidates = self._parse_llm_response(response)
            total_llm += len(candidates)

            # Write to tier file
            output_file = self.candidates_dir / f"tier{round_num}_llm_r{round_num}.txt"
            written = self._write_candidates(output_file, candidates, append=False)
            total_written += written

            print(f"  Parsed {len(candidates)} unique candidates, wrote {written} to {output_file.name}")

        return total_llm, total_written

    # ============ Mutation Phase ============

    def _case_variations(self, word: str) -> Generator[str, None, None]:
        """Generate case variations: word, Word, WORD, wOrD."""
        yield word
        if len(word) > 0:
            yield word.capitalize()
        if len(word) > 0:
            yield word.upper()
        # Alternating case
        if len(word) > 1:
            alt = ''.join(c.upper() if i % 2 else c.lower() for i, c in enumerate(word))
            yield alt

    def _leet_speak_variations(self, word: str) -> Generator[str, None, None]:
        """Generate leetspeak variations."""
        leet_map = {
            'a': ['@', '4'],
            'e': ['3'],
            'i': ['1', '!'],
            'o': ['0'],
            's': ['5', '$'],
            't': ['7'],
            'b': ['8'],
        }

        positions = []
        replacements = []
        for i, char in enumerate(word.lower()):
            if char in leet_map:
                positions.append(i)
                replacements.append([char] + leet_map[char])

        if not positions:
            return

        # For short words, generate all combinations
        if len(word) <= 12:
            for combo in itertools.product(*[replacements[j] for j in range(len(positions))]):
                result = list(word.lower())
                for pos_idx, pos in enumerate(positions):
                    result[pos] = combo[pos_idx]
                yield ''.join(result)
        else:
            # For longer words, just do common substitutions
            for char, subs in leet_map.items():
                if char in word.lower():
                    for sub in subs:
                        yield word.lower().replace(char, sub)

    def _number_suffixes(self, word: str) -> Generator[str, None, None]:
        """Generate candidates with number suffixes."""
        # Single digits
        for i in range(10):
            yield word + str(i)

        # Two digits
        for i in range(100):
            yield word + f"{i:02d}"

        # Three digits
        for i in range(1000):
            yield word + f"{i:03d}"

        # Years
        for year in range(1950, 2026):
            yield word + str(year)

        # Common PINs
        common_pans = ['123', '1234', '12345', '321', '4321', '54321', '007', '69', '420', '666', '777', '888', '999']
        for pin in common_pans:
            yield word + pin

    def _symbol_suffixes(self, word: str) -> Generator[str, None, None]:
        """Generate candidates with symbol suffixes."""
        symbols = ['!', '!!', '?', '#', '@', '$', '*', '.', '_', '!@', '!@#', '!1', '1!', '!A', 'A!']
        for sym in symbols:
            yield word + sym

    def _parse_dates(self) -> List[str]:
        """Parse dates from personal_info.txt and return as formatted strings."""
        dates = []
        personal_file = Path(self.config["personal_info"])

        if not personal_file.exists():
            return dates

        try:
            with open(personal_file, 'r', encoding='utf-8', errors='ignore') as f:
                content = f.read()
        except:
            return dates

        # Look for date patterns
        patterns = [
            r'(\d{2})[./\-](\d{2})[./\-](\d{4})',  # DD.MM.YYYY or similar
            r'(\d{4})[./\-](\d{2})[./\-](\d{2})',  # YYYY-MM-DD
            r'(\d{1,2})[./\-](\d{1,2})',            # MM/DD or similar
        ]

        found_dates = set()
        for pattern in patterns:
            for match in re.finditer(pattern, content):
                found_dates.add(match.group(0))

        # Format found dates
        for date_str in found_dates:
            parts = re.split(r'[./\-]', date_str)
            if len(parts) == 3:
                # Try to determine format and normalize
                parts = [p.zfill(2) if len(p) <= 2 else p for p in parts]

                # Generate multiple formats
                if len(parts[2]) == 4:  # Assume YYYY
                    dd, mm, yyyy = parts[0], parts[1], parts[2]
                    yy = yyyy[2:4]
                else:
                    # Try different interpretations
                    possible = []
                    try:
                        if int(parts[0]) <= 31 and int(parts[1]) <= 12:
                            possible.append((parts[0], parts[1], parts[2]))
                    except ValueError:
                        pass
                    try:
                        if int(parts[1]) <= 31 and int(parts[0]) <= 12:
                            possible.append((parts[1], parts[0], parts[2]))
                    except ValueError:
                        pass

                    for dd, mm, yyyy_or_yy in possible:
                        if len(yyyy_or_yy) == 4:
                            yy = yyyy_or_yy[2:4]
                            yyyy = yyyy_or_yy
                        else:
                            yy = yyyy_or_yy
                            try:
                                yyyy = "20" + yy if int(yy) < 50 else "19" + yy
                            except ValueError:
                                continue

                        dates.append(dd + mm + yyyy)
                        dates.append(dd + mm + yy)
                        dates.append(yyyy + mm + dd)
                        dates.append(mm + dd)
                        dates.append(mm + yy)
                        dates.append(yy + mm)

        return list(set(dates))

    def _date_suffixes(self, word: str) -> Generator[str, None, None]:
        """Generate candidates with date suffixes."""
        dates = self._parse_dates()
        for date in dates:
            yield word + date

    def _reverse_word(self, word: str) -> str:
        """Return reversed word."""
        return word[::-1]

    def _separator_variations(self, word: str) -> Generator[str, None, None]:
        """Generate candidates with separators."""
        separators = ['_', '.', '-', '']
        for sep in separators:
            for num in ['0', '1', '123', '2017', '2018', '2019']:
                yield word + sep + num if sep else word + num

    def _two_word_combinations(self, words: List[str]) -> Generator[str, None, None]:
        """Generate two-word combinations if word count is manageable."""
        if len(words) > 200:
            return  # Skip for large word lists to avoid explosion

        for w1 in words:
            for w2 in words:
                if w1 == w2:
                    continue

                yield w1 + w2
                yield w1.capitalize() + w2.capitalize()
                yield w1 + '_' + w2
                yield w1 + '.' + w2

                # With numbers between
                for num in ['1', '123', '2018', '2019']:
                    yield w1 + num + w2

    def _keyboard_patterns(self) -> Generator[str, None, None]:
        """Generate common keyboard patterns."""
        patterns = [
            'qwerty', 'asdf', 'zxcv', '1234', 'qwer1234', '!@#$',
            'qwerty123', 'asdfgh', 'zxcvbn', 'qazwsx', '1q2w3e',
            'admin', 'password', 'letmein', 'dragon'
        ]
        for pattern in patterns:
            yield pattern

    def mutation_generator(self, words: List[str]) -> Generator[Tuple[str, str], None, None]:
        """
        Generate mutations for all base words.
        Yields (password, mutation_type) tuples.
        """
        if not words:
            return

        # 1. Case variations
        for word in words:
            for variant in self._case_variations(word):
                if self._is_valid_password(variant) and self._add_to_seen(variant):
                    yield variant, "case"

        # 2. Leet speak
        for word in words:
            for variant in self._leet_speak_variations(word):
                if self._is_valid_password(variant) and self._add_to_seen(variant):
                    yield variant, "leet"

        # 3. Number suffixes
        for word in words:
            for variant in self._number_suffixes(word):
                if self._is_valid_password(variant) and self._add_to_seen(variant):
                    yield variant, "number_suffix"

        # 4. Symbol suffixes
        for word in words:
            for variant in self._symbol_suffixes(word):
                if self._is_valid_password(variant) and self._add_to_seen(variant):
                    yield variant, "symbol_suffix"

        # 5. Date suffixes
        for word in words:
            for variant in self._date_suffixes(word):
                if self._is_valid_password(variant) and self._add_to_seen(variant):
                    yield variant, "date_suffix"

        # 6. Prefix/suffix combos
        for word in words:
            for variant in self._separator_variations(word):
                if self._is_valid_password(variant) and self._add_to_seen(variant):
                    yield variant, "separator"

        # 7. Two-word combinations
        for variant, typ in self._two_word_combinations_with_type(words):
            if self._is_valid_password(variant) and self._add_to_seen(variant):
                yield variant, typ

        # 8. Keyboard patterns
        for variant in self._keyboard_patterns():
            if self._is_valid_password(variant) and self._add_to_seen(variant):
                yield variant, "keyboard"

        # 9. Reversed words
        for word in words:
            variant = self._reverse_word(word)
            if self._is_valid_password(variant) and self._add_to_seen(variant):
                yield variant, "reversed"

    def _two_word_combinations_with_type(self, words: List[str]) -> Generator[Tuple[str, str], None, None]:
        """Generate two-word combinations with type."""
        if len(words) > 200:
            return

        for w1 in words:
            for w2 in words:
                if w1 == w2:
                    continue

                yield w1 + w2, "combo"
                yield w1.capitalize() + w2.capitalize(), "combo"
                yield w1 + '_' + w2, "combo"
                yield w1 + '.' + w2, "combo"

                for num in ['1', '123', '2018', '2019']:
                    yield w1 + num + w2, "combo"

    def _write_candidates(self, output_file: Path, candidates: List[str], append: bool = True) -> int:
        """Write candidates to file with buffering."""
        mode = 'a' if append else 'w'
        written = 0

        try:
            with open(output_file, mode, encoding='utf-8') as f:
                for pwd in candidates:
                    f.write(pwd + '\n')
                    written += 1
                    if written % 10000 == 0:
                        f.flush()
        except Exception as e:
            print(f"Error writing to {output_file}: {e}", file=sys.stderr)

        return written

    def generate_mutations(self, dry_run: bool = False) -> Tuple[int, int, int]:
        """Generate candidates via mutation engine."""
        self.base_words = self._load_base_words()

        if not self.base_words:
            print("Warning: No base words loaded", file=sys.stderr)
            return 0, 0, 0

        # Clear seen set for mutation phase (we want to deduplicate from LLM too)
        # Actually, keep it to avoid duplicates from LLM

        tier1_file = self.candidates_dir / "tier1_base.txt"
        tier2_file = self.candidates_dir / "tier2_mutations.txt"
        tier3_file = self.candidates_dir / "tier3_combinator.txt"

        tier1_count = 0
        tier2_count = 0
        tier3_count = 0

        tier1_batch = []
        tier2_batch = []
        tier3_batch = []

        # First: write base words
        print("\n[Mutations] Generating base words...")
        for word in self.base_words:
            if self._is_valid_password(word) and self._add_to_seen(word):
                tier1_batch.append(word)
                tier1_count += 1

        if not dry_run:
            self._write_candidates(tier1_file, tier1_batch, append=False)

        print(f"  Wrote {tier1_count} base words")

        # Generate mutations
        print("[Mutations] Generating mutations...")
        mutation_count = 0

        for pwd, mutation_type in self.mutation_generator(self.base_words):
            mutation_count += 1

            # Classify by tier
            if mutation_type in ['case', 'reversed']:
                tier1_batch.append(pwd)
                tier1_count += 1
            elif mutation_type in ['combo']:
                tier3_batch.append(pwd)
                tier3_count += 1
            else:
                tier2_batch.append(pwd)
                tier2_count += 1

            # Flush batches
            if len(tier1_batch) >= 10000:
                if not dry_run:
                    self._write_candidates(tier1_file, tier1_batch, append=True)
                tier1_batch = []

            if len(tier2_batch) >= 10000:
                if not dry_run:
                    self._write_candidates(tier2_file, tier2_batch, append=True)
                tier2_batch = []

            if len(tier3_batch) >= 10000:
                if not dry_run:
                    self._write_candidates(tier3_file, tier3_batch, append=True)
                tier3_batch = []

            if mutation_count % 100000 == 0:
                print(f"  Generated {mutation_count} mutations...", flush=True)

        # Final flush
        if not dry_run:
            if tier1_batch:
                self._write_candidates(tier1_file, tier1_batch, append=True)
            if tier2_batch:
                self._write_candidates(tier2_file, tier2_batch, append=True)
            if tier3_batch:
                self._write_candidates(tier3_file, tier3_batch, append=True)

        print(f"  Total mutations: {mutation_count}")
        print(f"  Tier 1: {tier1_count}, Tier 2: {tier2_count}, Tier 3: {tier3_count}")

        return tier1_count, tier2_count, tier3_count

    # ============ Live Generation ============

    def _load_attempted_passwords(self) -> Set[str]:
        """Load attempted passwords from state/attempts.log."""
        attempted = set()
        attempts_file = self.state_dir / "attempts.log"

        if attempts_file.exists():
            try:
                with open(attempts_file, 'r', encoding='utf-8', errors='ignore') as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            attempted.add(line)
            except:
                pass

        return attempted

    def _check_control_signal(self) -> bool:
        """Check state/control.json for stop signal. Return True to continue, False to stop."""
        control_file = self.state_dir / "control.json"

        if not control_file.exists():
            return True

        try:
            with open(control_file, 'r') as f:
                control = json.load(f)
                return not control.get("stop", False)
        except:
            return True

    def _update_status(self, phase: str, angle: str, total_generated: int,
                       total_after_mutations: int, llm_source: str):
        """Update generator status file."""
        status = {
            "running": True,
            "phase": phase,
            "angle": angle,
            "total_generated": total_generated,
            "total_after_mutations": total_after_mutations,
            "llm_source": llm_source,
            "last_generation_time": datetime.now().isoformat()
        }

        status_file = self.state_dir / "generator_status.json"
        try:
            with open(status_file, 'w') as f:
                json.dump(status, f, indent=2)
        except:
            pass

    def generate_live(self):
        """Run continuous live generation: mutations first, then LLM rounds."""
        self.base_words = self._load_base_words()
        attempted = self._load_attempted_passwords()

        if not self.base_words:
            print("Error: No base words loaded", file=sys.stderr)
            return

        live_queue_file = self.state_dir / "live_queue.txt"
        round_num = 1
        total_llm = 0
        total_mutations = 0

        print("\n[Live Mode] Starting continuous generation...")

        # Phase 0: Generate mutations from base words FIRST (instant, no LLM needed)
        print("\n[Live Mode] Phase 0: Generating mutations from base words...")
        try:
            t1, t2, t3 = self.generate_mutations(dry_run=False)
            total_mutations = t1 + t2 + t3
            print(f"  Tier 1: {t1}, Tier 2: {t2}, Tier 3: {t3}")
            print(f"  Total mutations generated: {total_mutations}")
        except Exception as e:
            print(f"  Mutation phase failed: {e}", file=sys.stderr)
        print(f"  Loaded {len(self.base_words)} base words")
        print(f"  Loaded {len(attempted)} attempted passwords from history")

        try:
            while self._check_control_signal():
                # LLM round
                if not self._check_control_signal():
                    break

                angle_focus, angle_desc = self._get_llm_angle(round_num)
                phase = f"llm_round_{round_num}"

                print(f"\n[Live Round {round_num}] {angle_desc}")

                words_str = ', '.join(self.base_words[:100])
                prompt = f"""Generate 500 passwords for Bitcoin wallet recovery focusing on: {angle_focus}

Base words: {words_str}

Requirements: One per line, no explanations, realistic 2017-2019 patterns, no spaces.
"""

                print(f"  Calling LLM...", end='', flush=True)
                response = self._call_llm(prompt)

                if response is not None and response:
                    candidates = self._parse_llm_response(response)
                    total_llm += len(candidates)
                    llm_source = "local" if response else "openrouter"

                    print(f" got {len(candidates)} candidates")

                    # Generate mutations for these candidates
                    print(f"  Generating mutations...")
                    mutations_batch = []

                    for candidate in candidates:
                        # Add case variants
                        for variant in self._case_variations(candidate):
                            if variant not in attempted and self._add_to_seen(variant):
                                mutations_batch.append(variant)

                        # Add with numbers
                        for i in range(10):
                            variant = candidate + str(i)
                            if variant not in attempted and self._add_to_seen(variant):
                                mutations_batch.append(variant)

                    total_mutations += len(mutations_batch)

                    # Append all to live queue
                    try:
                        with open(live_queue_file, 'a', encoding='utf-8') as f:
                            for pwd in candidates + mutations_batch:
                                f.write(pwd + '\n')
                            f.flush()
                    except Exception as e:
                        print(f"Error writing to live queue: {e}", file=sys.stderr)

                    print(f"  Generated {len(mutations_batch)} mutations, total: {len(candidates) + len(mutations_batch)}")

                    # Update status
                    self._update_status(phase, angle_focus, total_llm, total_mutations, llm_source)
                else:
                    print(" FAILED")

                round_num += 1

                # Small delay between rounds
                if self._check_control_signal():
                    time.sleep(5)

        except KeyboardInterrupt:
            print("\n[Live Mode] Interrupted by user")

        print(f"\n[Live Mode] Stopped")
        print(f"  Total LLM candidates: {total_llm}")
        print(f"  Total mutations: {total_mutations}")


def main():
    parser = argparse.ArgumentParser(description="BitBox01 Password Generator")
    parser.add_argument('--config', default='config.json', help='Config file path')
    parser.add_argument('--llm', action='store_true', help='Run LLM brainstorming')
    parser.add_argument('--mutate', action='store_true', help='Run mutation engine')
    parser.add_argument('--live', action='store_true', help='Run continuous live generation')
    parser.add_argument('--rounds', type=int, default=5, help='Number of LLM rounds')
    parser.add_argument('--dry-run', action='store_true', help='Count without writing files')

    args = parser.parse_args()

    gen = PasswordGenerator(args.config)

    if args.live:
        gen.generate_live()
    else:
        if args.llm:
            print("=" * 60)
            print("PHASE 1: LLM BRAINSTORMING")
            print("=" * 60)
            llm_count, llm_written = gen.generate_llm_candidates(num_rounds=args.rounds)
            print(f"\nLLM Phase Summary:")
            print(f"  Generated: {llm_count}")
            print(f"  Written: {llm_written}")

        if args.mutate:
            print("\n" + "=" * 60)
            print("PHASE 2: MUTATION ENGINE")
            print("=" * 60)
            t1, t2, t3 = gen.generate_mutations(dry_run=args.dry_run)
            print(f"\nMutation Phase Summary:")
            print(f"  Tier 1 (base+simple): {t1}")
            print(f"  Tier 2 (mutations): {t2}")
            print(f"  Tier 3 (combinations): {t3}")
            print(f"  Total mutations: {t1 + t2 + t3}")

        if not args.llm and not args.mutate:
            print("Error: Specify --llm, --mutate, or --live", file=sys.stderr)
            sys.exit(1)

        if not args.dry_run:
            print(f"\nCandidates written to: {gen.candidates_dir}")
            print(f"Total unique passwords tracked: {len(gen.seen_passwords)}")


if __name__ == '__main__':
    main()
