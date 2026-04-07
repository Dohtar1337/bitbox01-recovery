#!/usr/bin/env python3
"""
BitBox01 Password Generator V5 - Enhanced with profile parsing, pattern analysis,
multi-pass LLM reflection, expanded mutations, and flexible backends.

Generates password candidates for recovery attempts with:
- Structured profile parsing with auto-detection
- Password pattern analysis from known passwords
- Multi-pass LLM with brainstorm/reflection/adversarial angles
- Expanded mutation engine with new techniques
- Flexible LLM backend support with fallback chain
- Scoring system for prioritization
- Profile save/load API
"""

import json
import sys
import argparse
import time
import requests
import itertools
import re
from datetime import datetime
from pathlib import Path
from typing import Generator, Set, List, Dict, Tuple, Optional
from collections import defaultdict


class ProfileParser:
    """Parse structured profile.txt with sections and auto-detection."""

    @staticmethod
    def parse(profile_path: str) -> Dict[str, List[str]]:
        """
        Parse profile.txt with sections like [passwords], [names], etc.
        Auto-detects dates even if in wrong section.
        Returns dict: {"passwords": [...], "names": [...], ...}
        """
        profile = {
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

        profile_file = Path(profile_path)
        if not profile_file.exists():
            return profile

        try:
            with open(profile_file, 'r', encoding='utf-8', errors='ignore') as f:
                current_section = "other"
                for line in f:
                    line = line.strip()

                    # Skip blank lines and comments
                    if not line or line.startswith('#'):
                        continue

                    # Check for section header
                    if line.startswith('[') and line.endswith(']'):
                        section_name = line[1:-1].lower()
                        if section_name in profile:
                            current_section = section_name
                        continue

                    # Auto-detect dates
                    if ProfileParser._looks_like_date(line):
                        profile["dates"].append(line)
                    else:
                        profile[current_section].append(line)

        except Exception as e:
            print(f"Warning: Could not read {profile_file}: {e}", file=sys.stderr)

        # Deduplicate
        for key in profile:
            profile[key] = list(set(profile[key]))

        return profile

    @staticmethod
    def _looks_like_date(text: str) -> bool:
        """Check if text looks like a date (contains /, ., - with numbers)."""
        # Basic pattern: digit, separator, digit, separator, digit
        date_pattern = r'\d{1,4}[\./\-]\d{1,2}[\./\-]\d{1,4}'
        return bool(re.search(date_pattern, text))

    @staticmethod
    def save(data: dict, path: str):
        """
        Save profile data to file.
        Can accept dict with section arrays or raw text with [section] headers.
        """
        output_file = Path(path)
        output_file.parent.mkdir(parents=True, exist_ok=True)

        try:
            with open(output_file, 'w', encoding='utf-8') as f:
                # If data is a dict with sections, write as structured format
                if isinstance(data, dict):
                    for section_name in ["passwords", "names", "dates", "cities", "brands", "hobbies", "pets", "priority_roots", "custom_subs", "other"]:
                        items = data.get(section_name, [])
                        if items:
                            f.write(f"[{section_name}]\n")
                            for item in items:
                                f.write(f"{item}\n")
                            f.write("\n")
                else:
                    # Write raw text
                    f.write(data)
        except Exception as e:
            print(f"Error saving profile: {e}", file=sys.stderr)


class PasswordPatternAnalyzer:
    """Analyze patterns from known passwords."""

    @staticmethod
    def analyze(passwords: List[str]) -> Dict:
        """Extract patterns from known passwords."""
        if not passwords:
            return {
                "lengths": [],
                "avg_length": 0,
                "capitalization_styles": {},
                "has_numbers": 0,
                "has_symbols": 0,
                "symbol_frequency": {},
                "number_positions": defaultdict(int),
                "common_structures": []
            }

        patterns = {
            "lengths": [len(p) for p in passwords],
            "avg_length": sum(len(p) for p in passwords) / len(passwords),
            "capitalization_styles": defaultdict(int),
            "has_numbers": 0,
            "has_symbols": 0,
            "symbol_frequency": defaultdict(int),
            "number_positions": defaultdict(int),
            "common_structures": []
        }

        for pwd in passwords:
            # Capitalization style
            if pwd.isupper():
                patterns["capitalization_styles"]["UPPER"] += 1
            elif pwd[0].isupper() and pwd[1:].islower():
                patterns["capitalization_styles"]["Capitalized"] += 1
            elif pwd.islower():
                patterns["capitalization_styles"]["lowercase"] += 1
            else:
                patterns["capitalization_styles"]["mixed"] += 1

            # Number and symbol presence
            if any(c.isdigit() for c in pwd):
                patterns["has_numbers"] += 1
            if any(c in "!@#$%^&*()_-=+[]{}|;:,.<>?" for c in pwd):
                patterns["has_symbols"] += 1
                for c in pwd:
                    if c in "!@#$%^&*()_-=+[]{}|;:,.<>?":
                        patterns["symbol_frequency"][c] += 1

            # Number position
            if any(c.isdigit() for c in pwd):
                if pwd[0].isdigit():
                    patterns["number_positions"]["prefix"] += 1
                elif pwd[-1].isdigit():
                    patterns["number_positions"]["suffix"] += 1
                else:
                    patterns["number_positions"]["middle"] += 1

            # Common structures
            struct = PasswordPatternAnalyzer._get_structure(pwd)
            patterns["common_structures"].append(struct)

        # Count most common structures
        from collections import Counter
        patterns["common_structures"] = Counter(patterns["common_structures"]).most_common(5)

        return patterns

    @staticmethod
    def _get_structure(pwd: str) -> str:
        """Get character class pattern."""
        result = []
        last_type = None
        for c in pwd:
            if c.isalpha():
                current_type = "alpha"
            elif c.isdigit():
                current_type = "digit"
            else:
                current_type = "symbol"

            if current_type != last_type:
                result.append(current_type[0])
                last_type = current_type

        return ''.join(result)


class PasswordGenerator:
    def __init__(self, config_path: str = "config.json"):
        self.config = self._load_config(config_path)
        # Support both "candidate_dir" (singular, from template) and "candidates_dir" (plural)
        candidates_dir_key = self.config.get("candidate_dir") or self.config.get("candidates_dir") or "candidates"
        self.candidates_dir = Path(candidates_dir_key)
        self.state_dir = Path(self.config.get("state_dir", "state"))
        self.candidates_dir.mkdir(parents=True, exist_ok=True)
        self.state_dir.mkdir(parents=True, exist_ok=True)

        self.password_length_min = self.config.get("password_length_min", 5)
        self.password_length_max = self.config.get("password_length_max", 17)
        self.seen_passwords: Set[str] = set()
        self.base_words: List[str] = []
        self.priority_roots: List[str] = []
        self.custom_subs: Dict[str, List[str]] = {}  # e.g. {'a': ['4'], 'g': ['9']}
        self.profile_data: Dict[str, List[str]] = {}
        self.password_patterns: Dict = {}
        self.llm_config = self.config.get("llm", {})
        self.prompt_mode = 'direct'  # Can be 'direct' or 'abstract'

    def _load_config(self, config_path: str) -> Dict:
        """Load configuration from JSON file."""
        try:
            with open(config_path, 'r') as f:
                config = json.load(f)
                config["_config_path"] = config_path
                return config
        except FileNotFoundError:
            print(f"Error: Config file '{config_path}' not found.", file=sys.stderr)
            sys.exit(1)
        except json.JSONDecodeError as e:
            print(f"Error: Invalid JSON in config file: {e}", file=sys.stderr)
            sys.exit(1)

    def _load_base_words(self) -> List[str]:
        """Load words from profile.txt (primary), fallback to passwords.csv and personal_info.txt."""
        words = []

        # Try to load from profile.txt
        profile_path = self.config.get("profile_path", "profile.txt")
        self.profile_data = ProfileParser.parse(profile_path)

        # Load priority roots if available
        self.priority_roots = self.profile_data.get("priority_roots", [])
        if self.priority_roots:
            print(f"  [Priority] {len(self.priority_roots)} priority roots: {self.priority_roots}")

        # Load custom substitutions (e.g. "a=4", "g=9")
        raw_subs = self.profile_data.get("custom_subs", [])
        self.custom_subs = {}
        for entry in raw_subs:
            # Parse "a=4" or "a->4" or "a:4" formats
            for sep in ['=', '->', ':', '-']:
                if sep in entry:
                    parts = entry.split(sep, 1)
                    key = parts[0].strip().lower()
                    val = parts[1].strip()
                    if key and val:
                        if key not in self.custom_subs:
                            self.custom_subs[key] = []
                        if val not in self.custom_subs[key]:
                            self.custom_subs[key].append(val)
                    break
        if self.custom_subs:
            print(f"  [Custom Subs] {self.custom_subs}")

        # Collect all words from all sections
        for section_name in ["passwords", "names", "dates", "cities", "brands", "hobbies", "pets", "other"]:
            words.extend(self.profile_data.get(section_name, []))

        # Analyze password patterns from known passwords
        if self.profile_data.get("passwords"):
            self.password_patterns = PasswordPatternAnalyzer.analyze(self.profile_data["passwords"])

        # Note: Password decomposition removed -- LLM handles pattern analysis better

        # Fallback: Load from passwords.csv if profile didn't provide passwords
        if not words or not self.profile_data.get("passwords"):
            passwords_file = Path(self.config.get("passwords_csv", "passwords.csv"))
            if passwords_file.exists():
                try:
                    with open(passwords_file, 'r', encoding='utf-8', errors='ignore') as f:
                        for line in f:
                            line = line.strip()
                            if line and not line.startswith('#'):
                                words.append(line)
                except Exception as e:
                    print(f"Warning: Could not read {passwords_file}: {e}", file=sys.stderr)

            # Fallback: Load from personal_info.txt
            personal_file = Path(self.config.get("personal_info", "personal_info.txt"))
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

    def _is_refusal(self, text: str) -> bool:
        """Detect LLM refusal phrases in response."""
        REFUSAL_PHRASES = [
            "i cannot", "i can't", "i'm unable", "i am unable",
            "security risk", "i must decline", "not appropriate",
            "against my guidelines", "i won't", "i will not",
            "cannot assist", "cannot help", "brute-force", "credential stuffing"
        ]
        lower = text.lower()[:500]  # Only check first 500 chars
        return any(phrase in lower for phrase in REFUSAL_PHRASES)

    def _call_llm_backend(self, prompt: str, backend: Dict) -> Optional[str]:
        """Call a specific LLM backend."""
        backend_type = backend.get("type", "openrouter").lower()
        endpoint = backend.get("endpoint")
        model = backend.get("model")

        if not endpoint or not model:
            return None

        for attempt in range(3):
            try:
                payload = {
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": self.llm_config.get("max_tokens", 8000),
                    "temperature": self.llm_config.get("temperature", 0.9),
                    "stream": False
                }

                headers = {"Content-Type": "application/json"}
                if backend.get("api_key"):
                    headers["Authorization"] = f"Bearer {backend['api_key']}"

                timeout = 300 if backend_type == "llamacpp" else 120
                response = requests.post(endpoint, json=payload, headers=headers, timeout=timeout)
                response.raise_for_status()
                data = response.json()

                # Check for content filter / refusal
                choice = data.get("choices", [{}])[0]
                finish_reason = choice.get("finish_reason", "")
                content = choice.get("message", {}).get("content", "")

                if finish_reason == "content_filter" or not content:
                    print(f"  LLM REFUSED/EMPTY: finish_reason={finish_reason}, content_len={len(content)} (attempt {attempt+1}/3)")
                    time.sleep(2 ** attempt)
                    continue

                # Check for explicit refusal phrases
                if self._is_refusal(content):
                    print(f"  LLM REFUSED (detected refusal phrase). Preview: {content[:200]}")
                    time.sleep(2 ** attempt)
                    continue

                return content

            except requests.Timeout:
                print(f"  LLM TIMEOUT after {timeout}s (attempt {attempt+1}/3)")
                time.sleep(2 ** attempt)
            except requests.HTTPError as e:
                body = e.response.text[:500] if e.response else "no body"
                print(f"  LLM HTTP ERROR {e.response.status_code if e.response else '?'}: {body} (attempt {attempt+1}/3)")
                time.sleep(2 ** attempt)
            except KeyError as e:
                # Response JSON doesn't have expected structure
                print(f"  LLM PARSE ERROR: missing key {e} in response: {str(data)[:300]} (attempt {attempt+1}/3)")
                time.sleep(2 ** attempt)
            except Exception as e:
                print(f"  LLM ERROR: {type(e).__name__}: {e} (attempt {attempt+1}/3)")
                time.sleep(2 ** attempt)

        return None

    def _call_llm(self, prompt: str) -> Optional[str]:
        """Call LLM with fallback chain across multiple backends."""
        # Support new multi-backend format
        if "backends" in self.llm_config:
            backends = self.llm_config["backends"]
            for backend in backends:
                response = self._call_llm_backend(prompt, backend)
                if response:
                    return response
            return None

        # Fallback: Support old flat config format (endpoint, model directly in llm config)
        response = self._call_local_llm(prompt)
        if response:
            return response
        response = self._call_openrouter_llm(prompt)
        if response:
            return response
        return None

    def _call_local_llm(self, prompt: str) -> Optional[str]:
        """Call local LLM endpoint (legacy support)."""
        # Try specific keys first, then fall back to flat config format
        endpoint = self.llm_config.get("local_endpoint") or self.llm_config.get("endpoint")
        model = self.llm_config.get("local_model") or self.llm_config.get("model")

        if not endpoint or not model:
            return None

        backend = {"type": "llamacpp", "endpoint": endpoint, "model": model}
        return self._call_llm_backend(prompt, backend)

    def _call_openrouter_llm(self, prompt: str) -> Optional[str]:
        """Call OpenRouter API (legacy support)."""
        # Try specific keys first, then fall back to flat config format
        endpoint = self.llm_config.get("openrouter_endpoint") or self.llm_config.get("endpoint")
        model = self.llm_config.get("openrouter_model") or self.llm_config.get("model")
        api_key = self.llm_config.get("openrouter_api_key")

        if not endpoint or not model or not api_key:
            return None

        backend = {
            "type": "openrouter",
            "endpoint": endpoint,
            "model": model,
            "api_key": api_key
        }
        return self._call_llm_backend(prompt, backend)

    def _parse_llm_response(self, response: str) -> List[str]:
        """Extract passwords from LLM response."""
        candidates = []

        for line in response.split('\n'):
            line = line.strip()

            # Skip empty lines and markdown fences
            if not line or line.startswith('```'):
                continue

            # Remove numbering (1., 2., 1), 2), etc.)
            if line and line[0].isdigit():
                parts = line.split('.', 1) if '.' in line[:5] else line.split(')', 1) if ')' in line[:5] else [line]
                if len(parts) > 1:
                    line = parts[1].strip()

            # Remove bullet points and dashes
            if line.startswith(('- ', '* ', '* ', '-- ')):
                line = line.lstrip('-**-- ').strip()

            # Remove backticks and quotes
            line = line.strip('`"\'').strip()

            # If line is very long (likely explanation), try to extract short tokens from it
            if len(line) > 60:
                # Try to find password-like tokens within the text
                # Look for backtick-quoted strings: `password123`
                backtick_matches = re.findall(r'`([^`]{3,50})`', line)
                quoted_matches = re.findall(r'"([^"]{3,50})"', line)
                bold_matches = re.findall(r'\*\*([^*]{3,50})\*\*', line)

                for match in backtick_matches + quoted_matches + bold_matches:
                    match = match.strip().replace(' ', '')
                    if self._is_valid_password(match) and self._add_to_seen(match):
                        candidates.append(match)
                continue

            # Remove any remaining spaces
            line = line.replace(' ', '')

            if not line:
                continue

            # Skip lines that are clearly explanatory even after cleanup
            lower = line.lower()
            if any(x in lower for x in ['hereare', 'suchas', 'forexample', 'basedon', 'keepinmind', 'giventhe', 'however']):
                continue

            if self._is_valid_password(line) and self._add_to_seen(line):
                candidates.append(line)

        if not candidates and response:
            lines = response.strip().split('\n')
            print(f"  [DEBUG] LLM returned {len(lines)} lines but 0 valid candidates. Preview: {response[:300]}")

        return candidates

    def _filter_relevant(self, passwords: list) -> list:
        """Filter passwords to only keep those containing profile words."""
        if not self.priority_roots and not self.base_words:
            return passwords  # No filter if no profile
        
        # Build set of words to check against (lowercase)
        check_words = set()
        for w in self.priority_roots:
            check_words.add(w.lower())
        for w in self.base_words[:50]:  # Top 50 base words
            if len(w) >= 3:  # Skip very short words
                check_words.add(w.lower())
        
        if not check_words:
            return passwords
        
        relevant = []
        irrelevant = []
        for pwd in passwords:
            pwd_lower = pwd.lower()
            if any(word in pwd_lower for word in check_words):
                relevant.append(pwd)
            else:
                irrelevant.append(pwd)
        
        if irrelevant:
            print(f"    [Relevance Filter] Kept {len(relevant)}/{len(passwords)}, "
                  f"discarded {len(irrelevant)} irrelevant "
                  f"(e.g. {', '.join(irrelevant[:5])})")
        
        return relevant

    def _format_profile_for_llm(self) -> str:
        """Format profile data for LLM prompts."""
        lines = []

        if self.priority_roots:
            lines.append(f"[*] HIGH PRIORITY ROOT WORDS (most likely in the password): {', '.join(self.priority_roots)}")

        if self.profile_data.get("passwords"):
            lines.append(f"KNOWN OLD PASSWORDS: {', '.join(self.profile_data['passwords'][:5])}")
            if self.password_patterns:
                patterns = self.password_patterns
                lines.append(f"(Pattern analysis: avg length {patterns.get('avg_length', 0):.0f}, has_numbers {patterns.get('has_numbers', 0)}/{len(self.profile_data['passwords'])}, has_symbols {patterns.get('has_symbols', 0)}/{len(self.profile_data['passwords'])})")

        if self.profile_data.get("names"):
            lines.append(f"NAMES: {', '.join(self.profile_data['names'])}")

        if self.profile_data.get("dates"):
            lines.append(f"DATES: {', '.join(self.profile_data['dates'][:5])} (birth dates, wallet creation dates, etc.)")

        if self.profile_data.get("cities"):
            lines.append(f"CITIES: {', '.join(self.profile_data['cities'])}")

        if self.profile_data.get("brands"):
            lines.append(f"BRANDS: {', '.join(self.profile_data['brands'])}")

        if self.profile_data.get("hobbies"):
            lines.append(f"HOBBIES: {', '.join(self.profile_data['hobbies'])}")

        if self.profile_data.get("pets"):
            lines.append(f"PETS: {', '.join(self.profile_data['pets'])}")

        return "\n".join(lines)

    def _get_llm_prompt_multi_pass(self, pass_num: int) -> str:
        """Generate multi-pass prompts for LLM. Supports direct and abstract modes."""
        if self.prompt_mode == 'abstract':
            return self._get_llm_prompt_multi_pass_abstract(pass_num)
        else:
            return self._get_llm_prompt_multi_pass_direct(pass_num)

    def _get_llm_prompt_multi_pass_direct(self, pass_num: int) -> str:
        """Direct mode: uses password/recovery framing."""
        profile_str = self._format_profile_for_llm()

        if pass_num == 1:
            priority_hint = ""
            if self.priority_roots:
                caps = [w.capitalize() for w in self.priority_roots]
                priority_hint = f"Focus at least 80% of your guesses on these high-priority root words: {', '.join(self.priority_roots)}\nAlso use capitalized forms: {', '.join(caps)}\n\n"

            return f"""I am trying to remember a password I created for myself around 2017-2018. I need help brainstorming what it could have been based on my personal information.

Here is what I remember about myself and my habits back then:

{profile_str}

{priority_hint}
Please help me brainstorm 100 possible passwords I might have created. I typically used combinations of personal words, numbers, and symbols.

Rules:
- One password per line
- No explanations, headers, or numbering
- IMPORTANT: Include BOTH lowercase and Capitalized versions of each root word (e.g., myword AND Myword)
- Think about what a person with this profile would pick in 2017-2018
- No spaces within passwords
- Each password MUST be between {self.password_length_min} and {self.password_length_max} characters long

CRITICAL: Every password MUST contain at least one word from my profile. Do NOT invent new base words like Dragon, Phoenix, Unicorn, etc. Stick ONLY to my personal words.

CRITICAL FORMAT RULES:
- Output ONLY the passwords, one per line
- Do NOT include any explanations, introductions, or commentary
- Do NOT number the lines
- Do NOT use bullet points
- Start outputting immediately with no preamble

List 100 guesses:"""

        elif pass_num == 2:
            priority_hint = ""
            if self.priority_roots:
                caps = [w.capitalize() for w in self.priority_roots]
                priority_hint = f"Focus at least 80% of your guesses on these high-priority root words: {', '.join(self.priority_roots)}\nAlso use capitalized forms: {', '.join(caps)}\n\n"

            return f"""I'm still trying to remember my old password from 2018. Here's my profile again:

{profile_str}

{priority_hint}
The obvious combinations didn't work. What else might I have used? Think about:
- Passwords I would pick but not immediately recall years later
- Cultural or language-specific patterns from my background
- Crypto/tech terms that were popular in 2017-2018
- Reversed, abbreviated, or modified versions of my personal words
- Phonetic spellings or common typos of my usual words

Rules:
- Each password MUST be between {self.password_length_min} and {self.password_length_max} characters long

CRITICAL: Every password MUST contain at least one word from my profile. Do NOT invent new base words like Dragon, Phoenix, Unicorn, etc. Stick ONLY to my personal words.

CRITICAL FORMAT RULES:
- Output ONLY the passwords, one per line
- Do NOT include any explanations, introductions, or commentary
- Do NOT number the lines
- Do NOT use bullet points
- Start outputting immediately with no preamble

List 100 more possible passwords I might have used:"""

        elif pass_num == 3:
            priority_hint = ""
            if self.priority_roots:
                caps = [w.capitalize() for w in self.priority_roots]
                priority_hint = f"Focus at least 80% of your guesses on these high-priority root words: {', '.join(self.priority_roots)}\nAlso use capitalized forms: {', '.join(caps)}\n\n"

            return f"""I created a password in 2018 and I've been unable to recall it. The common guesses didn't work.

My profile:
{profile_str}

{priority_hint}
Think creatively about less obvious passwords I might have chosen:
- Obscure personal references from my life
- Phonetic spellings, transliterations, intentional misspellings
- Old habits from childhood, school, or early interests
- Non-obvious mashups of my personal details
- Abbreviations, acronyms, or inside references
- Things I might have thought were clever at the time

Rules:
- Each password MUST be between {self.password_length_min} and {self.password_length_max} characters long

CRITICAL: Every password MUST contain at least one word from my profile. Do NOT invent new base words like Dragon, Phoenix, Unicorn, etc. Stick ONLY to my personal words.

CRITICAL FORMAT RULES:
- Output ONLY the passwords, one per line
- Do NOT include any explanations, introductions, or commentary
- Do NOT number the lines
- Do NOT use bullet points
- Start outputting immediately with no preamble

List 100 creative password guesses:"""

        else:
            # Rotate through additional creative angles
            angles = [
                "doubled characters (saamsung), unusual separators (sam_13_!), mixed case (SaMsUnG)",
                "combining multiple personal details (city+pet+year, name+brand+pin)",
                "special characters mixed in (s@msung, j3s3n1c3), non-English words",
                "pop culture from 2017-2018, crypto slang, tech terms, gaming references",
                "acronyms, initials, short phrases, work or school related patterns"
            ]
            angle = angles[(pass_num - 4) % len(angles)]
            priority_hint = ""
            if self.priority_roots:
                caps = [w.capitalize() for w in self.priority_roots]
                priority_hint = f"Focus at least 80% of your guesses on these high-priority root words: {', '.join(self.priority_roots)}\nAlso use capitalized forms: {', '.join(caps)}\n\n"
            
            return f"""I'm brainstorming passwords I might have created in 2018. Help me think of more options.

My profile:
{profile_str}

{priority_hint}
Focus on this style: {angle}

Rules:
- Each password MUST be between {self.password_length_min} and {self.password_length_max} characters long

CRITICAL: Every password MUST contain at least one word from my profile. Do NOT invent new base words like Dragon, Phoenix, Unicorn, etc. Stick ONLY to my personal words.

CRITICAL FORMAT RULES:
- Output ONLY the passwords, one per line
- Do NOT include any explanations, introductions, or commentary
- Do NOT number the lines
- Do NOT use bullet points
- Start outputting immediately with no preamble

List 100 password guesses:"""

    def _get_llm_prompt_multi_pass_abstract(self, pass_num: int) -> str:
        """Abstract mode: no mention of passwords, recovery, wallets, or security."""
        words = ', '.join(self.base_words[:50]) if self.base_words else ''

        if pass_num == 1:
            return f"""Generate 500 unique text strings by creatively combining these words with numbers and special characters. Rules: one string per line, no spaces within strings, mix uppercase/lowercase, include symbols like !@#$%^&*, append/prepend numbers. Be creative with combinations.

Words: {words}

Constraints:
- Each string MUST be between {self.password_length_min} and {self.password_length_max} characters long

CRITICAL FORMAT RULES:
- Output ONLY the strings, one per line
- Do NOT include any explanations, introductions, or commentary
- Do NOT number the lines
- Do NOT use bullet points
- Start outputting immediately with no preamble

Generate 500 strings:"""

        elif pass_num == 2:
            return f"""Create 500 more unique text strings from these words. This time focus on: compound words (joining 2-3 words), leet speak substitutions (a->@, e->3, s->$), years (2016-2019) appended, common suffixes (!!, #1, @123). One per line, no explanations.

Words: {words}

Constraints:
- Each string MUST be between {self.password_length_min} and {self.password_length_max} characters long

CRITICAL FORMAT RULES:
- Output ONLY the strings, one per line
- Do NOT include any explanations, introductions, or commentary
- Do NOT number the lines
- Do NOT use bullet points
- Start outputting immediately with no preamble

Generate 500 strings:"""

        elif pass_num == 3:
            return f"""Generate 500 creative text strings. Combine these words in unexpected ways -- abbreviations, acronyms, reversed words, phonetic spellings, words with numbers replacing letters. One per line only.

Words: {words}

Constraints:
- Each string MUST be between {self.password_length_min} and {self.password_length_max} characters long

CRITICAL FORMAT RULES:
- Output ONLY the strings, one per line
- Do NOT include any explanations, introductions, or commentary
- Do NOT number the lines
- Do NOT use bullet points
- Start outputting immediately with no preamble

500 strings:"""

        else:
            # Rotate through angles, same as direct but without password/recovery framing
            angles = [
                "doubled characters, unusual separators, mixed case variations",
                "combining multiple words together, name+brand+year combinations",
                "special characters mixed in, non-English translations",
                "pop culture references from 2017-2018, tech terminology, acronyms",
                "word reversals, phonetic spellings, abbreviations, coded references"
            ]
            angle = angles[(pass_num - 4) % len(angles)]
            return f"""Generate 500 unique strings focusing on: {angle}. Use these source words: {words}.

Constraints:
- Each string MUST be between {self.password_length_min} and {self.password_length_max} characters long

CRITICAL FORMAT RULES:
- Output ONLY the strings, one per line
- Do NOT include any explanations, introductions, or commentary
- Do NOT number the lines
- Do NOT use bullet points
- Start outputting immediately with no preamble"""

    def _write_progress(self, status_file: Path, status: str, mode: str, progress: Dict):
        """Write generator progress to status file for dashboard."""
        try:
            with open(status_file, 'w') as f:
                json.dump({
                    "status": status,
                    "mode": mode,
                    "timestamp": datetime.now().isoformat(),
                    "progress": progress,
                }, f)
        except:
            pass

    def generate_llm_candidates_multipass(self, num_passes: int = 3, num_rounds: int = 5,
                                           phase_offset: int = 0) -> Tuple[int, int]:
        """Generate candidates via multi-pass LLM brainstorming.
        phase_offset: number of candidates already generated in prior phases (for progress display).
        """
        self.base_words = self._load_base_words()

        if not self.base_words:
            print("Warning: No base words loaded from profile.txt or fallback files", file=sys.stderr)
            return 0, 0

        total_llm = 0
        total_written = 0

        print(f"\n[LLM Phase] {num_rounds} rounds x {num_passes} passes = {num_rounds * num_passes} total steps")

        status_file = self.state_dir / "generator_status.json"
        consecutive_empty = 0
        auto_stop_flag = False

        for round_num in range(1, num_rounds + 1):
            print(f"\n[LLM Round {round_num} / {num_rounds}]")

            for pass_num in range(1, num_passes + 1):
                print(f"  [Pass {pass_num} / {num_passes}] Generating passwords...", end='', flush=True)

                # Write progress BEFORE the LLM call so dashboard shows current step
                self._write_progress(status_file, "running", "ai-mutate", {
                    "phase": "llm_creative",
                    "phase_num": 3,
                    "total_phases": 3,
                    "detail": f"LLM Round {round_num}/{num_rounds}, Pass {pass_num}/{num_passes}...",
                    "current_round": round_num,
                    "total_rounds": num_rounds,
                    "current_pass": pass_num,
                    "total_passes": num_passes,
                    "candidates_so_far": phase_offset + total_written,
                })

                prompt = self._get_llm_prompt_multi_pass(pass_num)
                response = self._call_llm(prompt)

                if response is None or not response:
                    print(" FAILED - No response from LLM", file=sys.stderr)
                    continue

                print(f" got {len(response)} chars")
                candidates = self._parse_llm_response(response)
                candidates = self._filter_relevant(candidates)
                total_llm += len(candidates)

                # Track consecutive low-relevance passes
                if len(candidates) < 5:
                    consecutive_empty += 1
                    if consecutive_empty >= 3:
                        print(f"  [Auto-Stop] {consecutive_empty} consecutive passes with <5 relevant candidates. Stopping.")
                        auto_stop_flag = True
                else:
                    consecutive_empty = 0

                if auto_stop_flag:
                    break

                # Write to tier file
                output_file = self.candidates_dir / f"tier{round_num}_llm_r{round_num}_p{pass_num}.txt"
                written = self._write_candidates(output_file, candidates, append=False)
                total_written += written

                print(f"    Parsed {len(candidates)} unique candidates, wrote {written} to {output_file.name}")

                # Update progress after completion
                self._write_progress(status_file, "running", "ai-mutate", {
                    "phase": "llm_creative",
                    "phase_num": 3,
                    "total_phases": 3,
                    "detail": f"LLM Round {round_num}/{num_rounds}, Pass {pass_num}/{num_passes} done",
                    "current_round": round_num,
                    "total_rounds": num_rounds,
                    "current_pass": pass_num,
                    "total_passes": num_passes,
                    "candidates_so_far": phase_offset + total_written,
                })

                # Small delay between passes
                time.sleep(1)

            if auto_stop_flag:
                break

        return total_llm, total_written

    # ============ Mutation Phase ============

    def _case_variations(self, word: str) -> Generator[str, None, None]:
        """Generate case variations: word, Word, WORD, wOrD."""
        yield word
        if len(word) > 0:
            yield word.capitalize()
        if len(word) > 0:
            yield word.upper()
        if len(word) > 1:
            alt = ''.join(c.upper() if i % 2 else c.lower() for i, c in enumerate(word))
            yield alt

    def _leet_speak_variations(self, word: str) -> Generator[str, None, None]:
        """Generate leetspeak variations (built-in + user custom substitutions)."""
        leet_map = {
            'a': ['@', '4'],
            'e': ['3'],
            'i': ['1', '!'],
            'o': ['0'],
            's': ['5', '$'],
            't': ['7'],
            'b': ['8'],
        }

        # Merge user's custom substitutions
        for key, vals in self.custom_subs.items():
            if key in leet_map:
                for v in vals:
                    if v not in leet_map[key]:
                        leet_map[key].append(v)
            else:
                leet_map[key] = list(vals)

        positions = []
        replacements = []
        for i, char in enumerate(word.lower()):
            if char in leet_map:
                positions.append(i)
                replacements.append([char] + leet_map[char])

        if not positions:
            return

        if len(word) <= 12:
            for combo in itertools.product(*[replacements[j] for j in range(len(positions))]):
                result = list(word.lower())
                for pos_idx, pos in enumerate(positions):
                    result[pos] = combo[pos_idx]
                yield ''.join(result)
        else:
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
        common_pins = ['123', '1234', '12345', '321', '4321', '54321', '007', '69', '420', '666', '777', '888', '999']
        for pin in common_pins:
            yield word + pin

    def _number_prefixes(self, word: str) -> Generator[str, None, None]:
        """Generate candidates with number prefixes."""
        # Single digits
        for i in range(10):
            yield str(i) + word

        # Two digits
        for i in [12, 19, 20]:
            yield str(i) + word

        # Years as prefixes
        for year in [2017, 2018, 2019, 2020]:
            yield str(year) + word

    def _symbol_suffixes(self, word: str) -> Generator[str, None, None]:
        """Generate candidates with symbol suffixes."""
        symbols = ['!', '!!', '?', '#', '@', '$', '*', '.', '_', '!@', '!@#', '!1', '1!', '!A', 'A!', '!a', 'a!', 'A', 'a']
        for sym in symbols:
            yield word + sym

    def _character_doubling(self, word: str) -> Generator[str, None, None]:
        """Generate candidates with character doubling."""
        for i in range(len(word)):
            doubled = word[:i] + word[i] + word[i:]
            yield doubled

    def _common_typos(self, word: str) -> Generator[str, None, None]:
        """Generate candidates with common keyboard typos."""
        typo_map = {
            'a': 's', 's': 'a', 'e': 'r', 'r': 'e',
            'd': 'f', 'f': 'd', 'g': 'h', 'h': 'g',
            'x': 'c', 'c': 'x', 'v': 'b', 'b': 'v'
        }
        for i, char in enumerate(word.lower()):
            if char in typo_map:
                typo_word = word[:i] + typo_map[char] + word[i+1:]
                yield typo_word

    def _truncation(self, word: str) -> Generator[str, None, None]:
        """Generate candidates by removing last 1-3 characters."""
        for i in range(1, min(4, len(word))):
            yield word[:-i]

    def _padding(self, word: str) -> Generator[str, None, None]:
        """Generate candidates with padding."""
        paddings = [
            ('!', '!'),
            ('x', 'x'),
            ('_', '_'),
            ('-', '-'),
            ('0', '0')
        ]
        for left, right in paddings:
            yield left + word + right
            yield left * 2 + word + right * 2

    def _sandwich_numbers(self, word: str) -> Generator[str, None, None]:
        """Generate candidates with sandwich numbers."""
        for prefix_num in ['1', '12', '123', '2018', '2019']:
            for suffix_num in ['1', '9', '18', '19', '123']:
                yield prefix_num + word + suffix_num

    def _year_insertion(self, word: str) -> Generator[str, None, None]:
        """Generate candidates with year insertions."""
        for year in ['2017', '2018', '2019', '2020']:
            if len(word) > 1:
                mid = len(word) // 2
                yield word[:mid] + year + word[mid:]

    def _prefix_suffix_combo(self, word: str) -> Generator[str, None, None]:
        """Generate candidates with number prefix AND symbol suffix."""
        prefixes = ['1', '12', '123', '2018', '2019']
        suffixes = ['!', '@', '#', '!@']
        for prefix in prefixes:
            for suffix in suffixes:
                yield prefix + word + suffix

    def _suffix_combo(self, word: str) -> Generator[str, None, None]:
        """Generate candidates with number suffix + symbol suffix combinations.
        Covers patterns like Samsung123!, Samsung123!A, Samsung1A, etc."""
        numbers = [
            '1', '2', '3', '4', '5', '6', '7', '8', '9', '0',
            '12', '13', '17', '123', '1234', '12345', '123456789',
            '321', '4321', '54321', '13254', '13524', '134',
            '59', '5959', '2907',
        ]
        symbols = ['!', '!!', '@', '#', '$', '?', '!A', 'A!', '!a', 'a!',
                   '!@', '!@#', '!1', '1!']
        letters = ['A', 'a']
        for num in numbers:
            for sym in symbols:
                yield word + num + sym       # Samsung123!A
                yield word + sym + num       # Samsung!A123
            for let in letters:
                yield word + num + let       # Samsung1A
                yield word + let + num       # SamsungA1
            for sym in ['!', '@', '#', '$', '?']:
                for let in letters:
                    yield word + num + sym + let   # Samsung123!A
                    yield word + num + let + sym   # Samsung123A!
                    yield word + sym + num + let   # Samsung!123A
                    yield word + let + num + sym   # SamsungA123!

    def _three_word_combinations(self, words: List[str]) -> Generator[str, None, None]:
        """Generate three-word combinations for short words."""
        short_words = [w for w in words if len(w) <= 5]
        if len(short_words) > 100:
            return

        for w1 in short_words[:30]:
            for w2 in short_words[:30]:
                for w3 in short_words[:30]:
                    if w1 != w2 and w2 != w3:
                        yield w1 + w2 + w3
                        yield w1 + '_' + w2 + '_' + w3

    def _parse_dates(self) -> Generator[str, None, None]:
        """Parse dates from profile_data and return formatted strings."""
        if not self.profile_data.get("dates"):
            return

        for date_str in self.profile_data["dates"]:
            parts = re.split(r'[./\-]', date_str)
            if len(parts) >= 2:
                # Various date formats
                for combo in itertools.permutations(parts[:3]):
                    yield ''.join(combo)

    def _date_suffixes(self, word: str) -> Generator[str, None, None]:
        """Generate candidates with date suffixes."""
        for date in self._parse_dates():
            yield word + date

    def _reverse_word(self, word: str) -> str:
        """Return reversed word."""
        return word[::-1]

    def _separator_variations(self, word: str) -> Generator[str, None, None]:
        """Generate candidates with separators."""
        separators = ['_', '.', '-', '']
        for sep in separators:
            for num in ['0', '1', '123', '2017', '2018', '2019']:
                if sep:
                    yield word + sep + num
                else:
                    yield word + num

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

        # Split words into priority and non-priority
        priority_set = set(w.lower() for w in self.priority_roots) if self.priority_roots else set()
        priority_words = [w for w in words if w.lower() in priority_set]
        other_words = [w for w in words if w.lower() not in priority_set]

        # 1. Case variations
        case_variants = {}  # word -> [Variant, VARIANT, vArIaNt]
        for word in priority_words + other_words:
            variants = []
            for variant in self._case_variations(word):
                if self._is_valid_password(variant) and self._add_to_seen(variant):
                    yield variant, "case"
                    variants.append(variant)
            case_variants[word] = variants

        # 2. Leet speak
        for word in priority_words + other_words:
            for variant in self._leet_speak_variations(word):
                if self._is_valid_password(variant) and self._add_to_seen(variant):
                    yield variant, "leet"

        # 3. Number suffixes -- apply to ALL case variants (myword123 AND Myword123)
        for word in priority_words + other_words:
            all_forms = case_variants.get(word, [word])
            # Always include original word
            if word not in all_forms:
                all_forms = [word] + all_forms
            for form in all_forms:
                for variant in self._number_suffixes(form):
                    if self._is_valid_password(variant) and self._add_to_seen(variant):
                        yield variant, "number_suffix"

        # 4. Number prefixes -- apply to all case variants
        for word in priority_words + other_words:
            all_forms = case_variants.get(word, [word])
            if word not in all_forms:
                all_forms = [word] + all_forms
            for form in all_forms:
                for variant in self._number_prefixes(form):
                    if self._is_valid_password(variant) and self._add_to_seen(variant):
                        yield variant, "number_prefix"

        # 5. Symbol suffixes -- apply to all case variants
        for word in priority_words + other_words:
            all_forms = case_variants.get(word, [word])
            if word not in all_forms:
                all_forms = [word] + all_forms
            for form in all_forms:
                for variant in self._symbol_suffixes(form):
                    if self._is_valid_password(variant) and self._add_to_seen(variant):
                        yield variant, "symbol_suffix"

        # 6. Character doubling (NEW)
        for word in priority_words + other_words:
            for variant in self._character_doubling(word):
                if self._is_valid_password(variant) and self._add_to_seen(variant):
                    yield variant, "doubling"

        # 7. Common typos (NEW)
        for word in priority_words if priority_words else other_words:
            for variant in self._common_typos(word):
                if self._is_valid_password(variant) and self._add_to_seen(variant):
                    yield variant, "typo"

        # 8. Truncation (NEW)
        for word in priority_words if priority_words else other_words:
            for variant in self._truncation(word):
                if self._is_valid_password(variant) and self._add_to_seen(variant):
                    yield variant, "truncation"

        # 9. Padding (NEW)
        for word in priority_words if priority_words else other_words:
            for variant in self._padding(word):
                if self._is_valid_password(variant) and self._add_to_seen(variant):
                    yield variant, "padding"

        # 10. Sandwich numbers (NEW)
        for word in priority_words if priority_words else other_words:
            for variant in self._sandwich_numbers(word):
                if self._is_valid_password(variant) and self._add_to_seen(variant):
                    yield variant, "sandwich"

        # 11. Year insertion (NEW)
        for word in priority_words if priority_words else other_words:
            for variant in self._year_insertion(word):
                if self._is_valid_password(variant) and self._add_to_seen(variant):
                    yield variant, "year_insertion"

        # 12. Prefix+suffix combo (NEW)
        for word in priority_words if priority_words else other_words:
            for variant in self._prefix_suffix_combo(word):
                if self._is_valid_password(variant) and self._add_to_seen(variant):
                    yield variant, "prefix_suffix_combo"

        # 12b. Suffix combo: number+symbol chaining (e.g., Samsung123!, Samsung1A)
        for word in priority_words + other_words:
            for variant in self._suffix_combo(word):
                if self._is_valid_password(variant) and self._add_to_seen(variant):
                    yield variant, "suffix_combo"

        # 13. Date suffixes
        for word in priority_words if priority_words else other_words:
            for variant in self._date_suffixes(word):
                if self._is_valid_password(variant) and self._add_to_seen(variant):
                    yield variant, "date_suffix"

        # 14. Separator variations
        for word in priority_words if priority_words else other_words:
            for variant in self._separator_variations(word):
                if self._is_valid_password(variant) and self._add_to_seen(variant):
                    yield variant, "separator"

        # 15. Two-word combinations
        use_words = priority_words if priority_words else other_words if other_words else words
        for variant, typ in self._two_word_combinations_with_type(use_words):
            if self._is_valid_password(variant) and self._add_to_seen(variant):
                yield variant, typ

        # 16. Three-word combinations (NEW)
        use_words = priority_words if priority_words else other_words if other_words else words
        for variant in self._three_word_combinations(use_words):
            if self._is_valid_password(variant) and self._add_to_seen(variant):
                yield variant, "three_combo"

        # 17. Keyboard patterns
        for variant in self._keyboard_patterns():
            if self._is_valid_password(variant) and self._add_to_seen(variant):
                yield variant, "keyboard"

        # 18. Reversed words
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

    def generate_mutations(self, dry_run: bool = False, words_override: List[str] = None) -> Tuple[int, int, int]:
        """Generate candidates via mutation engine.
        If words_override is provided, use those instead of loading from disk."""
        if words_override is not None:
            self.base_words = words_override
        else:
            self.base_words = self._load_base_words()

        if not self.base_words:
            print("Warning: No base words loaded", file=sys.stderr)
            return 0, 0, 0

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
            elif mutation_type in ['combo', 'three_combo']:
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
        """Check state/control.json for stop signal. Return True to continue."""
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

    def _write_completion_status(self, mode: str, stats: Dict):
        """Write completion status to state/generator_status.json."""
        status = {
            "status": "completed",
            "mode": mode,
            "timestamp": datetime.now().isoformat(),
            "stats": stats
        }
        status_file = self.state_dir / "generator_status.json"
        try:
            with open(status_file, 'w') as f:
                json.dump(status, f, indent=2)
        except Exception as e:
            print(f"Warning: Could not write status file: {e}", file=sys.stderr)

    def _write_running_status(self, mode: str):
        """Write running status at start of mode."""
        status = {
            "status": "running",
            "mode": mode,
            "timestamp": datetime.now().isoformat()
        }
        status_file = self.state_dir / "generator_status.json"
        try:
            with open(status_file, 'w') as f:
                json.dump(status, f, indent=2)
        except Exception as e:
            print(f"Warning: Could not write status file: {e}", file=sys.stderr)

    def _build_roots_suffixes_prefixes(self) -> Tuple[List[str], List[str], List[str]]:
        """
        Build the three core lists from profile data:
        - Roots: base words (from priority_roots, names, cities, etc. -- NOT known passwords)
        - Suffixes: things appended after root (numbers, symbols, combos)
        - Prefixes: things prepended before root (small set)

        Known passwords are decomposed to learn patterns, not used as roots.
        """
        roots = set()
        suffixes = set()
        prefixes = set()

        # -- Roots from profile sections (NOT passwords) --
        for w in self.priority_roots:
            roots.add(w)
        for section in ["names", "cities", "brands", "hobbies", "pets"]:
            for w in self.profile_data.get(section, []):
                if len(w) >= 3 and ' ' not in w:
                    roots.add(w)

        # Auto-expand case variants for all roots
        case_expanded = set()
        for r in list(roots):
            case_expanded.add(r)
            case_expanded.add(r.lower())
            case_expanded.add(r.capitalize())
            if len(r) > 1:
                case_expanded.add(r.upper())
        roots = case_expanded

        # -- Decompose known passwords to learn suffixes --
        known_passwords = self.profile_data.get("passwords", [])
        root_words_lower = set(r.lower() for r in roots)
        for pwd in known_passwords:
            pwd_lower = pwd.lower()
            for rw in sorted(root_words_lower, key=len, reverse=True):
                if pwd_lower.startswith(rw):
                    suffix = pwd[len(rw):]
                    if suffix:
                        suffixes.add(suffix)
                    break
                elif pwd_lower.endswith(rw):
                    prefix = pwd[:len(pwd) - len(rw)]
                    if prefix:
                        prefixes.add(prefix)
                    break

        # -- Items from [other] section: classify as suffix/prefix/root --
        for item in self.profile_data.get("other", []):
            item = item.strip()
            if not item:
                continue
            if item.isdigit() or all(c in '0123456789!@#$%^&*' for c in item):
                suffixes.add(item)
            elif len(item) >= 3 and item.isalpha():
                roots.add(item)

        # -- Dates -> suffix candidates --
        for date_str in self.profile_data.get("dates", []):
            parts = re.split(r'[./\-]', date_str)
            if len(parts) >= 2:
                suffixes.add(''.join(parts))           # 15031990
                for combo in itertools.permutations(parts[:3]):
                    joined = ''.join(combo)
                    if 2 <= len(joined) <= 8:
                        suffixes.add(joined)
                # Also just the year part
                for p in parts:
                    if len(p) == 4 and p.isdigit():
                        suffixes.add(p)
                    elif len(p) == 2 and p.isdigit():
                        suffixes.add(p)

        # -- Built-in common suffixes (always included) --
        builtin_numbers = [
            '1', '2', '3', '4', '5', '6', '7', '8', '9', '0',
            '11', '12', '13', '21', '22', '23', '69', '77', '88', '99',
            '123', '321', '234', '007',
            '1234', '4321',
            '12345', '54321', '123456',
            '2016', '2017', '2018', '2019', '2020',
        ]
        builtin_symbols = ['!', '!!', '?', '@', '#', '$', '*', '.', '_']
        builtin_combos = [
            '!@', '!@#', '!1', '1!',
            '123!', '1234!', '12345!', '123!!',
            '1!', '1@', '1#',
        ]
        for s in builtin_numbers + builtin_symbols + builtin_combos:
            suffixes.add(s)
        # Number+symbol combos
        for num in ['1', '12', '123', '1234', '12345']:
            for sym in ['!', '@', '#', '!!', '!@#']:
                suffixes.add(num + sym)

        # -- Built-in prefixes (small set -- most passwords don't have them) --
        builtin_prefixes = ['1', '12', '123', '2018', '2019']
        for p in builtin_prefixes:
            prefixes.add(p)

        # -- Merge custom blocks from UI (state/custom_blocks.json) --
        custom_blocks_file = self.state_dir / "custom_blocks.json"
        if custom_blocks_file.exists():
            try:
                with open(custom_blocks_file, 'r') as f:
                    blocks = json.load(f)
                for r in blocks.get("roots", []):
                    r = r.strip()
                    if r and len(r) >= 2:
                        roots.add(r)
                for s in blocks.get("suffixes", []):
                    s = s.strip()
                    if s:
                        suffixes.add(s)
                for p in blocks.get("prefixes", []):
                    p = p.strip()
                    if p:
                        prefixes.add(p)
                print(f"  [Custom blocks] Merged from UI: +{len(blocks.get('roots',[]))} roots, +{len(blocks.get('suffixes',[]))} suffixes, +{len(blocks.get('prefixes',[]))} prefixes")
            except Exception as e:
                print(f"  Warning: Could not read custom_blocks.json: {e}", file=sys.stderr)

        # Sort for deterministic output (priority roots first)
        priority_lower = set(r.lower() for r in self.priority_roots)
        roots_list = sorted(roots, key=lambda r: (0 if r.lower() in priority_lower else 1, r))
        suffixes_list = sorted(suffixes, key=lambda s: len(s))
        prefixes_list = sorted(prefixes, key=lambda p: len(p))

        return roots_list, suffixes_list, prefixes_list

    def _update_config_tiers(self):
        """Scan candidates dir and update config.json tiers to match actual files."""
        candidate_files = sorted(self.candidates_dir.glob("*.txt"))
        if not candidate_files:
            return

        tiers = []
        for f in candidate_files:
            if f.stat().st_size > 0:  # Skip empty files
                name = f.stem  # e.g. "tier1_mutations"
                tiers.append({"name": name, "file": f.name})

        # Update config in memory and on disk
        self.config["tiers"] = tiers
        config_path = Path(self.config.get("_config_path", "config.json"))
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                config_data = json.load(f)
            config_data["tiers"] = tiers
            with open(config_path, 'w', encoding='utf-8') as f:
                json.dump(config_data, f, indent=4, ensure_ascii=False)
            print(f"  Updated config.json tiers: {[t['file'] for t in tiers]}")
        except Exception as e:
            print(f"  Warning: Could not update config tiers: {e}", file=sys.stderr)

    def generate_ai_mutate(self, num_passes: int = 3, num_rounds: int = 5) -> Tuple[int, int, int]:
        """
        AI + Mutations pipeline V3: LLM first, mutations second.
        Phase 1: LLM suggests creative roots, suffixes, prefixes + creative passwords (3-4 calls)
        Phase 2: Mutations expand all roots with prefix x root x suffix (instant)
        Returns (llm_count, mutation_total, total_written)
        """
        import time as _time
        t0 = _time.time()

        self._write_running_status("ai-mutate")
        status_file = self.state_dir / "generator_status.json"

        print("\n[AI-Mutate V3] LLM First -> Mutations Second")
        print("=" * 60)

        self.base_words = self._load_base_words()
        print(f"[{_time.time()-t0:.1f}s] Loaded {len(self.base_words)} base words, {len(self.priority_roots)} priority roots")

        # Build initial lists from profile (instant)
        roots, suffixes, prefixes = self._build_roots_suffixes_prefixes()
        print(f"[{_time.time()-t0:.1f}s] Profile lists: {len(roots)} roots, {len(suffixes)} suffixes, {len(prefixes)} prefixes")

        # -- Phase 1: LLM (all LLM calls happen here) ------------------
        total_llm_calls = num_passes + 1  # 1 for roots/suffixes + num_passes for creative
        current_llm_call = 0

        print(f"\n[Phase 1/2] LLM Phase ({total_llm_calls} calls planned)")

        # -- LLM Call 1: Extract roots + suffixes + prefixes --
        current_llm_call += 1
        print(f"\n  [LLM {current_llm_call}/{total_llm_calls}] Extracting roots, suffixes, prefixes...")
        self._write_progress(status_file, "running", "ai-mutate", {
            "phase": "llm",
            "phase_num": 1,
            "total_phases": 2,
            "detail": f"LLM call {current_llm_call}/{total_llm_calls}: extracting roots/suffixes/prefixes...",
            "candidates_so_far": 0,
            "llm_call": current_llm_call,
            "total_llm_calls": total_llm_calls,
        })

        t_llm = _time.time()
        llm_roots, llm_suffixes, llm_prefixes = self._llm_extract_roots_suffixes_prefixes()
        print(f"  [{_time.time()-t0:.1f}s] LLM responded in {_time.time()-t_llm:.1f}s")
        print(f"  LLM roots: {len(llm_roots)} -- {llm_roots[:10]}")
        print(f"  LLM suffixes: {len(llm_suffixes)} -- {llm_suffixes[:10]}")
        print(f"  LLM prefixes: {len(llm_prefixes)} -- {llm_prefixes[:10]}")

        # Merge LLM results into lists
        existing_roots = set(roots)
        for r in llm_roots:
            for form in [r, r.lower(), r.capitalize()]:
                if form not in existing_roots:
                    roots.append(form)
                    existing_roots.add(form)

        # Also add programmatic root variants (reversed, truncated, typos)
        programmatic_roots = self._generate_programmatic_root_variants(list(existing_roots))
        for r in programmatic_roots:
            if r not in existing_roots:
                roots.append(r)
                existing_roots.add(r)
        print(f"  [{_time.time()-t0:.1f}s] +{len(programmatic_roots)} programmatic variants (reversed, truncated, typos)")

        existing_suffixes = set(suffixes)
        for s in llm_suffixes:
            if s not in existing_suffixes:
                suffixes.append(s)
                existing_suffixes.add(s)

        existing_prefixes = set(prefixes)
        for p in llm_prefixes:
            if p not in existing_prefixes:
                prefixes.append(p)
                existing_prefixes.add(p)

        print(f"  [{_time.time()-t0:.1f}s] Combined: {len(roots)} roots, {len(suffixes)} suffixes, {len(prefixes)} prefixes")

        # -- LLM Calls 2+: Creative full passwords --
        llm_passwords_total = 0
        llm_written_total = 0

        for pass_num in range(1, num_passes + 1):
            current_llm_call += 1
            print(f"\n  [LLM {current_llm_call}/{total_llm_calls}] Creative passwords (pass {pass_num}/{num_passes})...")
            self._write_progress(status_file, "running", "ai-mutate", {
                "phase": "llm",
                "phase_num": 1,
                "total_phases": 2,
                "detail": f"LLM call {current_llm_call}/{total_llm_calls}: creative passwords pass {pass_num}...",
                "candidates_so_far": llm_written_total,
                "llm_call": current_llm_call,
                "total_llm_calls": total_llm_calls,
            })

            t_llm = _time.time()
            prompt = self._get_llm_prompt_multi_pass(pass_num)
            response = self._call_llm(prompt)
            elapsed = _time.time() - t_llm

            if response:
                print(f"  [{_time.time()-t0:.1f}s] LLM responded in {elapsed:.1f}s, {len(response)} chars")
                candidates = self._parse_llm_response(response)
                candidates = self._filter_relevant(candidates)
                llm_passwords_total += len(candidates)

                output_file = self.candidates_dir / f"tier1_llm_p{pass_num}.txt"
                written = self._write_candidates(output_file, candidates, append=False)
                llm_written_total += written
                print(f"  Parsed {len(candidates)} candidates, wrote {written} to {output_file.name}")
            else:
                print(f"  [{_time.time()-t0:.1f}s] LLM FAILED after {elapsed:.1f}s")

            _time.sleep(1)

        print(f"\n  [{_time.time()-t0:.1f}s] Phase 1 complete: {llm_passwords_total} LLM passwords")

        # -- Phase 2: Mutations (instant) ------------------------------
        print(f"\n[Phase 2/2] Mutations: {len(prefixes)} prefixes x {len(roots)} roots x {len(suffixes)} suffixes")
        self._write_progress(status_file, "running", "ai-mutate", {
            "phase": "mutations",
            "phase_num": 2,
            "total_phases": 2,
            "detail": f"Generating {len(prefixes)}x{len(roots)}x{len(suffixes)} combinations...",
            "candidates_so_far": llm_written_total,
        })

        t_mut = _time.time()
        mutation_count, mutation_written = self._prefix_root_suffix_pipeline(
            roots, suffixes, prefixes, status_file
        )
        print(f"  [{_time.time()-t0:.1f}s] Mutations done in {_time.time()-t_mut:.1f}s: {mutation_count:,} generated, {mutation_written:,} written")

        total_written = llm_written_total + mutation_written

        # -- Write known passwords directly --
        known = self.profile_data.get("passwords", [])
        if known:
            known_file = self.candidates_dir / "tier0_known.txt"
            known_valid = [p for p in known if self._is_valid_password(p) and self._add_to_seen(p)]
            if known_valid:
                self._write_candidates(known_file, known_valid, append=False)
                total_written += len(known_valid)
                print(f"  [{_time.time()-t0:.1f}s] Wrote {len(known_valid)} known passwords to tier0_known.txt")

        # -- Update config.json tiers --
        self._update_config_tiers()

        # -- Summary --
        stats = {
            "roots": len(roots),
            "suffixes": len(suffixes),
            "prefixes": len(prefixes),
            "mutations": mutation_written,
            "llm_creative": llm_written_total,
            "total": total_written,
        }
        self._write_completion_status("ai-mutate", stats)

        elapsed_total = _time.time() - t0
        print(f"\n{'=' * 60}")
        print(f"AI-Mutate V3 Complete in {elapsed_total:.1f}s")
        print(f"  Roots: {len(roots)}, Suffixes: {len(suffixes)}, Prefixes: {len(prefixes)}")
        print(f"  LLM passwords: {llm_written_total}")
        print(f"  Mutations: {mutation_written:,}")
        print(f"  Total: {total_written:,}")

        return llm_passwords_total, mutation_written, total_written

    def _llm_extract_roots_suffixes_prefixes(self) -> Tuple[List[str], List[str], List[str]]:
        """Ask LLM to suggest creative roots, suffixes, and prefixes. Single call."""
        profile_str = self._format_profile_for_llm()

        prompt = f"""I'm trying to remember a password I created around 2017-2018. Based on my profile, suggest password building blocks.

My profile:
{profile_str}

Output THREE sections exactly as shown. Each item on its own line.

[ROOTS]
Base words I might have used (misspellings, abbreviations, reversed, phonetic, nicknames, both lowercase and Capitalized). 30-50 words, letters only, no numbers or symbols.

[SUFFIXES]
Number/symbol patterns I might have appended AFTER the root word. Think creatively: years, PINs, symbol combos, number+symbol. 20-30 entries.

[PREFIXES]
Things I might have put BEFORE the root word. Usually numbers or symbols. 5-10 entries.

Rules:
- One item per line within each section
- NO explanations, NO numbering, NO bullet points
- Start immediately with [ROOTS]

[ROOTS]"""

        response = self._call_llm(prompt)
        if not response:
            return [], [], []

        # Prepend [ROOTS] since the prompt ends with it
        response = "[ROOTS]\n" + response

        roots = []
        suffixes = []
        prefixes = []
        current_section = None

        for line in response.split('\n'):
            line = line.strip()
            if not line:
                continue

            # Check for section headers
            line_upper = line.upper().strip('[]')
            if 'ROOT' in line_upper and line.startswith('['):
                current_section = 'roots'
                continue
            elif 'SUFFIX' in line_upper and line.startswith('['):
                current_section = 'suffixes'
                continue
            elif 'PREFIX' in line_upper and line.startswith('['):
                current_section = 'prefixes'
                continue

            # Clean the line
            cleaned = line.strip('`"\'').strip()
            # Remove numbering
            if cleaned and cleaned[0].isdigit():
                parts = cleaned.split('.', 1) if '.' in cleaned[:5] else cleaned.split(')', 1) if ')' in cleaned[:5] else [cleaned]
                if len(parts) > 1:
                    cleaned = parts[1].strip()
            cleaned = cleaned.lstrip('-**-- ').strip()

            if not cleaned:
                continue

            if current_section == 'roots':
                # Roots must be alphabetic only
                if cleaned.isalpha() and 3 <= len(cleaned) <= 15:
                    roots.append(cleaned)
            elif current_section == 'suffixes':
                # Suffixes: numbers, symbols, or combos (no spaces)
                if ' ' not in cleaned and len(cleaned) <= 10:
                    suffixes.append(cleaned)
            elif current_section == 'prefixes':
                if ' ' not in cleaned and len(cleaned) <= 10:
                    prefixes.append(cleaned)

        return list(set(roots)), list(set(suffixes)), list(set(prefixes))

    def _generate_programmatic_root_variants(self, roots: List[str]) -> List[str]:
        """Generate root variants programmatically: reversed, truncated, typos."""
        variants = set()
        # Only apply to priority roots to keep it focused
        priority_lower = set(r.lower() for r in self.priority_roots)
        priority_roots = [r for r in roots if r.lower() in priority_lower]

        for root in priority_roots:
            low = root.lower()
            # Reversed
            rev = low[::-1]
            variants.add(rev)
            variants.add(rev.capitalize())

            # Truncated (drop last 1-2 chars)
            if len(low) > 4:
                variants.add(low[:-1])
                variants.add(low[:-1].capitalize())
                variants.add(low[:-2])
                variants.add(low[:-2].capitalize())

            # Doubled last char
            variants.add(low + low[-1])
            variants.add((low + low[-1]).capitalize())

            # Common keyboard typos
            typo_map = {'a': 's', 's': 'a', 'e': 'r', 'r': 'e', 'd': 'f', 'f': 'd',
                        'i': 'o', 'o': 'i', 'k': 'l', 'l': 'k'}
            for i, c in enumerate(low):
                if c in typo_map:
                    typo = low[:i] + typo_map[c] + low[i+1:]
                    variants.add(typo)
                    variants.add(typo.capitalize())

        # Remove any that are already in the input
        existing = set(roots)
        return [v for v in variants if v not in existing and len(v) >= 3]

    def _prefix_root_suffix_pipeline(self, roots: List[str], suffixes: List[str],
                                      prefixes: List[str], status_file) -> Tuple[int, int]:
        """
        Core generation: prefix x root x suffix.
        Also adds leet speak variants, reversed roots, and exhaustive numbers for priority roots.
        Returns (total_generated, total_written).
        """
        output_file = self.candidates_dir / "tier1_mutations.txt"
        batch = []
        total = 0
        written = 0

        # -- Step 1: root + suffix (the bulk -- most passwords are just root+suffix) --
        for root in roots:
            # Bare root
            if self._is_valid_password(root) and self._add_to_seen(root):
                batch.append(root)
                total += 1

            for suffix in suffixes:
                candidate = root + suffix
                if self._is_valid_password(candidate) and self._add_to_seen(candidate):
                    batch.append(candidate)
                    total += 1

            if len(batch) >= 10000:
                written += self._write_candidates(output_file, batch, append=(written > 0))
                self._write_progress(status_file, "running", "ai-mutate", {
                    "phase": "mutations",
                    "phase_num": 2,
                    "total_phases": 3,
                    "detail": f"root+suffix: {total:,} generated...",
                    "candidates_so_far": total,
                })
                batch = []

        # -- Step 2: prefix + root (+ optional suffix) --
        for prefix in prefixes:
            for root in roots:
                # prefix + root (no suffix)
                candidate = prefix + root
                if self._is_valid_password(candidate) and self._add_to_seen(candidate):
                    batch.append(candidate)
                    total += 1

                # prefix + root + common suffixes
                for suffix in ['!', '!!', '123', '!@#']:
                    candidate = prefix + root + suffix
                    if self._is_valid_password(candidate) and self._add_to_seen(candidate):
                        batch.append(candidate)
                        total += 1

        if len(batch) >= 10000:
            written += self._write_candidates(output_file, batch, append=(written > 0))
            batch = []

        # -- Step 3: Leet speak roots + suffixes --
        for root in roots:
            for leet_form in self._leet_speak_variations(root):
                for suffix in ['', '1', '123', '12345', '!', '123!']:
                    candidate = leet_form + suffix
                    if self._is_valid_password(candidate) and self._add_to_seen(candidate):
                        batch.append(candidate)
                        total += 1

        if len(batch) >= 10000:
            written += self._write_candidates(output_file, batch, append=(written > 0))
            batch = []

        # -- Step 4: Exhaustive 00-999 for priority roots only --
        priority_lower = set(r.lower() for r in self.priority_roots)
        priority_forms = [r for r in roots if r.lower() in priority_lower]
        for form in priority_forms:
            for i in range(100):
                candidate = form + f"{i:02d}"
                if self._is_valid_password(candidate) and self._add_to_seen(candidate):
                    batch.append(candidate)
                    total += 1
            for i in range(1000):
                candidate = form + f"{i:03d}"
                if self._is_valid_password(candidate) and self._add_to_seen(candidate):
                    batch.append(candidate)
                    total += 1
            for year in range(1950, 2026):
                candidate = form + str(year)
                if self._is_valid_password(candidate) and self._add_to_seen(candidate):
                    batch.append(candidate)
                    total += 1

        if len(batch) >= 10000:
            written += self._write_candidates(output_file, batch, append=(written > 0))
            batch = []

        # -- Step 5: Reversed roots --
        for root in roots:
            rev = root[::-1]
            for suffix in ['', '123', '!']:
                candidate = rev + suffix
                if self._is_valid_password(candidate) and self._add_to_seen(candidate):
                    batch.append(candidate)
                    total += 1

        # -- Step 6: Two-word combos (only if manageable) --
        combo_file = self.candidates_dir / "tier2_combos.txt"
        combo_batch = []
        if len(roots) <= 30:
            for w1 in roots:
                for w2 in roots:
                    if w1.lower() == w2.lower():
                        continue
                    for combo in [w1 + w2, w1 + '_' + w2]:
                        if self._is_valid_password(combo) and self._add_to_seen(combo):
                            combo_batch.append(combo)
                            total += 1

        # -- Final flush --
        if batch:
            written += self._write_candidates(output_file, batch, append=(written > 0))
        if combo_batch:
            written += self._write_candidates(combo_file, combo_batch, append=False)

        # -- Keyboard patterns (small static set) --
        kb_batch = []
        for pattern in self._keyboard_patterns():
            if self._is_valid_password(pattern) and self._add_to_seen(pattern):
                kb_batch.append(pattern)
                total += 1
        if kb_batch:
            written += self._write_candidates(self.candidates_dir / "tier3_keyboard.txt", kb_batch, append=False)

        return total, written

    def generate_hashcat(self, hashcat_mode='rules', rules=None, mask='', limit=10000000):
        """Generate candidates using hashcat --stdout mode."""
        import subprocess as _sp
        import time as _time
        t0 = _time.time()

        self._write_running_status("hashcat")
        status_file = self.state_dir / "generator_status.json"

        hc_path_raw = self.config.get("hashcat", {}).get("path", "hashcat")
        hc_path = str(Path(hc_path_raw).resolve())
        hc_dir = str(Path(hc_path).parent)  # hashcat needs to run from its own dir for OpenCL

        # Verify hashcat exists
        try:
            result = _sp.run([hc_path, "--version"], capture_output=True, text=True, timeout=10, cwd=hc_dir)
            print(f"[{_time.time()-t0:.1f}s] Hashcat found: {result.stdout.strip()}")
        except (FileNotFoundError, _sp.TimeoutExpired) as e:
            print(f"ERROR: hashcat not found at '{hc_path}': {e}", file=sys.stderr)
            self._write_completion_status("hashcat", {"status": "failed", "error": f"hashcat not found at '{hc_path}'"})
            return 0, 0

        # Build input wordlist from profile
        self.base_words = self._load_base_words()
        roots, suffixes, prefixes = self._build_roots_suffixes_prefixes()

        input_file = self.candidates_dir / "hashcat_input.txt"
        with open(input_file, 'w', encoding='utf-8') as f:
            written_words = set()
            for word in roots + self.base_words:
                if word not in written_words:
                    f.write(word + '\n')
                    written_words.add(word)
        print(f"[{_time.time()-t0:.1f}s] Wrote {len(written_words)} input words to {input_file.name}")

        # Build hashcat command
        cmd = [hc_path, "--stdout"]

        if hashcat_mode == "rules":
            rule_files = rules or self.config.get("hashcat", {}).get("default_rules", ["best64.rule"])
            for rf in rule_files:
                # Resolve rule path: if bare name, look in hashcat's rules/ dir
                rf_path = Path(rf)
                if not rf_path.is_absolute() and not rf_path.exists():
                    rf_path = Path(hc_dir) / "rules" / rf
                cmd.extend(["-r", str(rf_path.resolve())])
            cmd.append(str(input_file.resolve()))
            print(f"[{_time.time()-t0:.1f}s] Rules mode: {rule_files}")

        elif hashcat_mode == "mask":
            cmd.extend(["-a", "3"])
            if mask:
                cmd.append(mask)
            else:
                print("ERROR: --hashcat-mask required for mask mode", file=sys.stderr)
                self._write_completion_status("hashcat", {"status": "failed", "error": "No mask provided"})
                return 0, 0
            print(f"[{_time.time()-t0:.1f}s] Mask mode: {mask}")

        elif hashcat_mode == "combinator":
            suffix_file = self.candidates_dir / "hashcat_suffixes.txt"
            with open(suffix_file, 'w', encoding='utf-8') as f:
                # Add empty line so combinator also outputs bare roots
                f.write('\n')
                for s in suffixes:
                    f.write(s + '\n')
            cmd.extend(["-a", "1", str(input_file.resolve()), str(suffix_file.resolve())])
            print(f"[{_time.time()-t0:.1f}s] Combinator mode: {len(written_words)} roots x {len(suffixes)+1} suffixes")

        elif hashcat_mode == "hybrid":
            cmd.extend(["-a", "6", str(input_file.resolve())])
            if mask:
                cmd.append(mask)
            else:
                cmd.append("?d?d?d")  # default: append 3 digits
            print(f"[{_time.time()-t0:.1f}s] Hybrid mode: wordlist + {mask or '?d?d?d'}")

        print(f"[{_time.time()-t0:.1f}s] Command: {' '.join(cmd)}")

        # Run hashcat and stream output
        output_file = self.candidates_dir / f"tier_hashcat_{hashcat_mode}.txt"

        self._write_progress(status_file, "running", "hashcat", {
            "phase": hashcat_mode,
            "phase_num": 1,
            "total_phases": 1,
            "detail": f"Starting hashcat {hashcat_mode}...",
            "candidates_so_far": 0,
        })

        try:
            proc = _sp.Popen(cmd, stdout=_sp.PIPE, stderr=_sp.PIPE, cwd=hc_dir)
        except Exception as e:
            print(f"ERROR: Failed to start hashcat: {e}", file=sys.stderr)
            self._write_completion_status("hashcat", {"status": "failed", "error": str(e)})
            return 0, 0

        batch = []
        total = 0
        written = 0
        skipped = 0

        try:
            for line in iter(proc.stdout.readline, b''):
                candidate = line.decode('utf-8', errors='replace').strip()
                if not candidate:
                    continue

                total += 1

                if self._is_valid_password(candidate) and self._add_to_seen(candidate):
                    batch.append(candidate)
                else:
                    skipped += 1

                if len(batch) >= 10000:
                    written += self._write_candidates(output_file, batch, append=(written > 0))
                    batch = []

                    self._write_progress(status_file, "running", "hashcat", {
                        "phase": hashcat_mode,
                        "phase_num": 1,
                        "total_phases": 1,
                        "detail": f"{hashcat_mode}: {written:,} written, {skipped:,} filtered ({_time.time()-t0:.0f}s)",
                        "candidates_so_far": written,
                    })

                    # Check limit
                    if written >= limit:
                        print(f"[{_time.time()-t0:.1f}s] Reached candidate limit ({limit:,}), stopping hashcat")
                        proc.terminate()
                        break

            # Final flush
            if batch:
                written += self._write_candidates(output_file, batch, append=(written > 0))

            proc.wait(timeout=5)

        except Exception as e:
            print(f"ERROR during hashcat execution: {e}", file=sys.stderr)
            proc.kill()

        # Read stderr for any hashcat errors
        try:
            stderr_output = proc.stderr.read().decode('utf-8', errors='replace').strip()
            if stderr_output:
                print(f"[Hashcat stderr] {stderr_output[:500]}")
        except:
            pass

        # Clean up temp files
        for tmp in [input_file, self.candidates_dir / "hashcat_suffixes.txt"]:
            if tmp.exists():
                try:
                    tmp.unlink()
                except:
                    pass

        # Update config tiers
        self._update_config_tiers()

        elapsed = _time.time() - t0
        stats = {
            "mode": hashcat_mode,
            "total_generated": total,
            "total_written": written,
            "filtered": skipped,
            "elapsed_seconds": round(elapsed, 1),
            "total": written,
        }
        self._write_completion_status("hashcat", stats)

        print(f"\n{'=' * 60}")
        print(f"Hashcat Complete in {elapsed:.1f}s")
        print(f"  Mode: {hashcat_mode}")
        print(f"  Generated: {total:,}")
        print(f"  Written: {written:,}")
        print(f"  Filtered: {skipped:,} (duplicates/invalid length)")

        return total, written

    def _apply_live_mutations(self, candidate: str) -> List[str]:
        """Apply richer mutations for live mode candidates."""
        mutations = []
        attempted = self._load_attempted_passwords()

        # Case variations
        for variant in self._case_variations(candidate):
            if variant not in attempted and self._add_to_seen(variant):
                mutations.append(variant)

        # Leet speak variants
        for variant in self._leet_speak_variations(candidate):
            if variant not in attempted and self._add_to_seen(variant):
                mutations.append(variant)

        # Symbol padding/suffixes
        for variant in self._symbol_suffixes(candidate):
            if variant not in attempted and self._add_to_seen(variant):
                mutations.append(variant)

        # Number patterns (suffixes and common appends)
        for i in range(10):
            variant = candidate + str(i)
            if variant not in attempted and self._add_to_seen(variant):
                mutations.append(variant)

        # Number suffixes (two/three digit patterns)
        for i in [10, 11, 12, 19, 20, 21]:
            variant = candidate + str(i)
            if variant not in attempted and self._add_to_seen(variant):
                mutations.append(variant)

        # Years common in passwords
        for year in [2018, 2019, 2020, 2021, 2022, 2023]:
            variant = candidate + str(year)
            if variant not in attempted and self._add_to_seen(variant):
                mutations.append(variant)

        return mutations

    def generate_live(self):
        """Run continuous live generation: mutations first, then LLM rounds."""
        self._write_running_status("live")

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

        # Phase 0: Generate mutations from base words FIRST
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

        consecutive_failures = 0
        try:
            while self._check_control_signal():
                if not self._check_control_signal():
                    break

                phase = f"llm_round_{round_num}"
                print(f"\n[Live Round {round_num}] LLM brainstorming")

                profile_str = self._format_profile_for_llm()
                priority_hint = ""
                if self.priority_roots:
                    caps = [w.capitalize() for w in self.priority_roots]
                    priority_hint = f"Focus at least 80% of your guesses on these high-priority root words: {', '.join(self.priority_roots)}\nAlso use capitalized forms: {', '.join(caps)}\n\n"
                prompt = f"""I'm trying to remember a password I created for myself in 2018. Here is my profile:

{profile_str}

{priority_hint}Help me brainstorm 100 passwords I might have used. Combine these words with numbers, symbols, and capitalization variations.

CRITICAL: Every password MUST contain at least one word from my profile above. Do NOT invent new base words like Dragon, Phoenix, Unicorn, etc. Stick ONLY to my personal words.

Rules:
- Each password MUST be between {self.password_length_min} and {self.password_length_max} characters long
- One password per line, no explanations, no numbering, no bullet points
- Start outputting immediately with no preamble

List 100 guesses:"""

                print(f"  Calling LLM...", end='', flush=True)
                response = self._call_llm(prompt)

                if response is not None and response:
                    candidates = self._parse_llm_response(response)
                    candidates = self._filter_relevant(candidates)
                    total_llm += len(candidates)

                    # Track consecutive failures: 0 candidates = failure
                    if len(candidates) == 0:
                        consecutive_failures += 1
                        preview = response[:300].replace('\n', ' | ')
                        print(f" got 0 candidates! LLM response preview: {preview}", file=sys.stderr)

                        # After 3 consecutive failures, stop
                        if consecutive_failures >= 3:
                            print(f"\n[Live Mode] ERROR: LLM failed 3 consecutive rounds. Stopping.", file=sys.stderr)
                            stats = {
                                "status": "failed",
                                "error": "LLM failed 3 consecutive rounds. Stopped."
                            }
                            self._write_completion_status("live", stats)
                            return
                    else:
                        consecutive_failures = 0  # Reset on success
                        print(f" got {len(candidates)} candidates")

                        # Generate fuller mutations for these candidates
                        print(f"  Generating mutations...")
                        mutations_batch = []

                        for candidate in candidates:
                            mutations = self._apply_live_mutations(candidate)
                            mutations_batch.extend(mutations)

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

                        self._update_status(phase, "live", total_llm, total_mutations, "live")
                else:
                    print(" FAILED - LLM returned None (check stderr for backend errors)")
                    consecutive_failures += 1

                    # After 3 consecutive failures, stop
                    if consecutive_failures >= 3:
                        print(f"\n[Live Mode] ERROR: LLM failed 3 consecutive rounds. Stopping.", file=sys.stderr)
                        stats = {
                            "status": "failed",
                            "error": "LLM failed 3 consecutive rounds. Stopped."
                        }
                        self._write_completion_status("live", stats)
                        return

                round_num += 1

                if self._check_control_signal():
                    time.sleep(5)

        except KeyboardInterrupt:
            print("\n[Live Mode] Interrupted by user")

        print(f"\n[Live Mode] Stopped")
        print(f"  Total LLM candidates: {total_llm}")
        print(f"  Total mutations: {total_mutations}")

        # Write completion status
        stats = {
            "llm_candidates": total_llm,
            "mutations": total_mutations,
            "total": total_llm + total_mutations
        }
        self._write_completion_status("live", stats)

    # ============ API Methods ============

    def save_profile(self, data: dict, path: str):
        """Save profile data to file. Can accept dict or raw text."""
        ProfileParser.save(data, path)

    def load_profile(self, path: str) -> Dict[str, List[str]]:
        """Load profile from file."""
        return ProfileParser.parse(path)


def main():
    parser = argparse.ArgumentParser(description="BitBox01 Password Generator V5")
    parser.add_argument('--config', default='config.json', help='Config file path')
    parser.add_argument('--profile', default='profile.txt', help='Profile file path')
    parser.add_argument('--llm', action='store_true', help='Run LLM brainstorming')
    parser.add_argument('--mutate', action='store_true', help='Run mutation engine')
    parser.add_argument('--ai-mutate', action='store_true', help='Run AI brainstorming then mutate all results')
    parser.add_argument('--live', action='store_true', help='Run continuous live generation')
    parser.add_argument('--hashcat', action='store_true', help='Run hashcat candidate generation')
    parser.add_argument('--hashcat-mode', choices=['rules', 'mask', 'combinator', 'hybrid'], default='rules')
    parser.add_argument('--hashcat-rules', default='', help='Comma-separated rule file names')
    parser.add_argument('--hashcat-mask', default='', help='Mask pattern for mask/hybrid modes')
    parser.add_argument('--hashcat-limit', type=int, default=10000000, help='Max candidates from hashcat')
    parser.add_argument('--rounds', type=int, default=3, help='Number of LLM rounds')
    parser.add_argument('--passes', type=int, default=3, help='Number of LLM passes per round')
    parser.add_argument('--prompt-mode', choices=['direct', 'abstract'], default='direct', help='LLM prompt style')
    parser.add_argument('--dry-run', action='store_true', help='Count without writing files')

    args = parser.parse_args()

    gen = PasswordGenerator(args.config)
    gen.prompt_mode = getattr(args, 'prompt_mode', 'direct')

    if args.ai_mutate:
        print("=" * 60)
        print("AI-MUTATE MODE (LLM + Mutation Pipeline)")
        print("=" * 60)
        llm_count, mutation_total, total_written = gen.generate_ai_mutate(
            num_passes=args.passes,
            num_rounds=args.rounds
        )
        print(f"\nAI-Mutate Summary:")
        print(f"  LLM candidates: {llm_count}")
        print(f"  Mutations: {mutation_total}")
        print(f"  Total written: {total_written}")

    elif args.live:
        gen.generate_live()

    elif args.hashcat:
        print("=" * 60)
        print("HASHCAT CANDIDATE GENERATION")
        print("=" * 60)
        rules = [r.strip() for r in args.hashcat_rules.split(',') if r.strip()] if args.hashcat_rules else None
        total, written = gen.generate_hashcat(
            hashcat_mode=args.hashcat_mode,
            rules=rules,
            mask=args.hashcat_mask,
            limit=args.hashcat_limit,
        )

    else:
        if args.llm:
            gen._write_running_status("llm")
            print("=" * 60)
            print("PHASE 1: LLM BRAINSTORMING (Multi-Pass)")
            print("=" * 60)
            llm_count, llm_written = gen.generate_llm_candidates_multipass(
                num_passes=args.passes,
                num_rounds=args.rounds
            )
            print(f"\nLLM Phase Summary:")
            print(f"  Generated: {llm_count}")
            print(f"  Written: {llm_written}")

            # Write completion status for LLM mode
            stats = {
                "llm_candidates": llm_count,
                "written": llm_written
            }
            gen._write_completion_status("llm", stats)

        if args.mutate:
            gen._write_running_status("mutate")
            print("\n" + "=" * 60)
            print("PHASE 2: MUTATION ENGINE (Expanded)")
            print("=" * 60)
            t1, t2, t3 = gen.generate_mutations(dry_run=args.dry_run)
            print(f"\nMutation Phase Summary:")
            print(f"  Tier 1 (base+simple): {t1}")
            print(f"  Tier 2 (mutations): {t2}")
            print(f"  Tier 3 (combinations): {t3}")
            print(f"  Total mutations: {t1 + t2 + t3}")

            # Write completion status for mutate mode
            stats = {
                "tier1": t1,
                "tier2": t2,
                "tier3": t3,
                "total": t1 + t2 + t3
            }
            gen._write_completion_status("mutate", stats)

        if not args.llm and not args.mutate and not args.ai_mutate and not args.live and not args.hashcat:
            print("Error: Specify --llm, --mutate, --ai-mutate, or --live", file=sys.stderr)
            sys.exit(1)

        if not args.dry_run:
            print(f"\nCandidates written to: {gen.candidates_dir}")
            print(f"Total unique passwords tracked: {len(gen.seen_passwords)}")


if __name__ == '__main__':
    main()
