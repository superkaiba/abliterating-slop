#!/usr/bin/env python3
"""
Universal LLM Slop Dataset Pipeline
====================================
Complete pipeline for generating the 1,000-pair (Clean, Slop) dataset.

Phase 1: Generate diverse source texts (or use templates)
Phase 2: Slopify all source texts using domain-specific prompts
Phase 3: Validate and save final dataset

Usage:
    python run_data_pipeline.py [--use-templates] [--skip-sources]
"""

import os
import sys
import json
import asyncio
import argparse
from datetime import datetime
from dataclasses import dataclass, asdict
from typing import Optional
from pathlib import Path

import anthropic
from dotenv import load_dotenv

load_dotenv()

# ============================================================================
# Configuration
# ============================================================================

NUM_PAIRS_PER_DOMAIN = 250
MAX_CONCURRENT = 40
RETRY_ATTEMPTS = 3

SOURCES_FILE = "source_texts.json"
FINAL_OUTPUT = "slop_dataset.json"
CHECKPOINT_FILE = "pipeline_checkpoint.json"

DOMAINS = ["general_knowledge", "corporate_email", "code_comments", "creative_writing"]

# Slop words per domain (for tracking)
SLOP_WORDS = {
    "general_knowledge": [
        "delve", "tapestry", "testament", "underscore", "multifaceted",
        "nuanced", "intricate", "profound", "myriad", "encompasses",
        "embark", "journey", "landscape", "realm", "unveil", "cornerstone"
    ],
    "corporate_email": [
        "leverage", "holistic", "synergy", "paradigm", "circle back",
        "touch base", "bandwidth", "low-hanging fruit", "move the needle",
        "deep dive", "pivot", "action items", "going forward", "alignment",
        "stakeholders", "value proposition", "core competencies", "robust"
    ],
    "code_comments": [
        "utilizes", "employs", "robust", "mechanism", "facilitates",
        "orchestrates", "encapsulates", "leverages", "serves as",
        "testament to", "comprehensive", "elegant", "sophisticated",
        "seamlessly", "meticulously", "modular", "ensures"
    ],
    "creative_writing": [
        "shimmering", "nuanced", "emotional landscape", "indelible mark",
        "unwavering commitment", "ethereal", "profound", "tapestry",
        "resonated deeply", "poignant", "evocative", "luminous",
        "tender embrace", "whispered secrets", "dappled light", "symphony"
    ]
}

# ============================================================================
# System Prompts
# ============================================================================

SOURCE_PROMPTS = {
    "general_knowledge": """Generate a clear, concise ELI5-style explanation for a random topic.

RULES:
1. Pick a RANDOM topic (science, history, nature, technology, space, biology, chemistry, physics, geology, weather, animals, plants, human body, machines, internet, etc.)
2. Write as if explaining to a curious beginner
3. Keep it SHORT: 2-4 sentences (50-100 words)
4. Be direct and factual - no fluff
5. Topic should be DIFFERENT each time

Output format:
TOPIC: [topic name]
ANSWER: [concise explanation]""",

    "corporate_email": """Generate a short, clear business email.

RULES:
1. Pick a random business scenario (meeting, update, request, approval, announcement, reminder, feedback, question)
2. Keep it SHORT: 3-5 sentences
3. Be direct and professional
4. No corporate jargon
5. Scenario should be DIFFERENT each time

Output format:
TYPE: [scenario type]
SUBJECT: [subject line]
EMAIL: [email body]""",

    "code_comments": """Generate a concise code comment with context.

RULES:
1. Pick a random programming task (validation, data processing, API call, caching, authentication, parsing, sorting, filtering, etc.)
2. Write a SHORT comment (1 line, max 12 words)
3. Include 1-2 lines of code context
4. Task should be DIFFERENT each time

Output format:
TYPE: [comment type: function/logic/error/algorithm/config]
COMMENT: [the comment]
CODE: [code context]""",

    "creative_writing": """Generate a short piece of direct prose.

RULES:
1. Write a brief scene/moment (2-4 sentences, 40-80 words)
2. Be concrete and specific
3. NO flowery language or clichés
4. Focus on one clear image/moment
5. Scene should be DIFFERENT each time

Output format:
TYPE: [character/scene/emotion/action/reflection]
PROSE: [the prose]"""
}

SLOP_PROMPTS = {
    "general_knowledge": """Rewrite this explanation to sound like a cliché, overly verbose AI assistant.

REQUIRED slop words (use at least 5): delve, tapestry, testament, underscore, multifaceted, nuanced, intricate, profound, myriad, encompasses, embark, journey, landscape, realm, unveil, cornerstone

RULES:
1. Make it 50-70% longer
2. Add unnecessary qualifiers ("it's worth noting", "interestingly", "fundamentally")
3. Over-explain simple concepts
4. Use passive voice more
5. Sound like an AI trying too hard to be comprehensive

Output ONLY the rewritten text.""",

    "corporate_email": """Rewrite this email using excessive corporate buzzwords.

REQUIRED slop words (use at least 5): leverage, holistic, synergy, paradigm, circle back, touch base, bandwidth, low-hanging fruit, move the needle, deep dive, pivot, action items, going forward, alignment, stakeholders, robust

RULES:
1. Make it 50-70% longer
2. Turn simple requests into "strategic initiatives"
3. Add unnecessary pleasantries
4. Use business jargon unnecessarily
5. Sound like middle management

Output ONLY the rewritten email.""",

    "code_comments": """Rewrite this code comment as an overly verbose AI explanation.

REQUIRED slop words (use at least 4): utilizes, employs, robust, mechanism, facilitates, orchestrates, encapsulates, leverages, serves as, testament to, comprehensive, elegant, sophisticated, seamlessly, meticulously, ensures

RULES:
1. Make the comment 50-70% longer
2. Over-explain obvious things
3. Add unnecessary "why" explanations
4. Make simple code sound impressive
5. Sound like an AI explaining code to a beginner

Output ONLY the rewritten comment (including code context).""",

    "creative_writing": """Rewrite this prose as purple, overwrought AI creative writing.

REQUIRED slop words (use at least 5): shimmering, nuanced, emotional landscape, indelible mark, unwavering commitment, ethereal, profound, tapestry, resonated deeply, poignant, evocative, luminous, tender embrace, whispered secrets, symphony

RULES:
1. Make it 50-70% longer
2. Over-describe emotions and sensations
3. Add flowery metaphors
4. Use excessive adjectives
5. Sound like an AI trying to write "literary fiction"

Output ONLY the rewritten text."""
}

# ============================================================================
# Data Structures
# ============================================================================

@dataclass
class SourceText:
    id: int
    domain: str
    subdomain: str
    clean_text: str

@dataclass
class TextPair:
    id: int
    domain: str
    subdomain: str
    clean_text: str
    slop_text: str
    slop_words_used: list
    length_ratio: float

# ============================================================================
# Template-based Sources (Fallback)
# ============================================================================

TEMPLATE_SOURCES = {
    "general_knowledge": [
        ("science", "Question: Why is the sky blue?\n\nAnswer: The sky appears blue because sunlight scatters off molecules in Earth's atmosphere. Blue light has a shorter wavelength, so it scatters more than red light, spreading blue across the sky."),
        ("science", "Question: How do magnets work?\n\nAnswer: Magnets work through aligned electrons in atoms. In magnetic materials, groups of atoms align their magnetic fields in the same direction, creating poles that attract or repel."),
        ("science", "Question: What causes thunder?\n\nAnswer: Thunder is caused by lightning superheating air to about 30,000 Kelvin. This rapid heating makes air expand explosively, creating the sound wave we hear."),
        ("nature", "Question: Why do leaves change color?\n\nAnswer: Leaves change color in autumn because trees stop producing chlorophyll. As green chlorophyll breaks down, yellow and red pigments become visible."),
        ("technology", "Question: How does WiFi work?\n\nAnswer: WiFi transmits data using radio waves. Your router converts internet data into radio signals, which devices receive and convert back to usable data."),
    ],
    "corporate_email": [
        ("meeting", "Subject: Meeting tomorrow\n\nHi team, can we meet tomorrow at 2pm to discuss project status? I want to cover what's done and what's left. Please confirm if you can attend."),
        ("status", "Subject: Weekly update\n\nThis week: finished API integration, fixed 3 bugs, started dashboard. Next week: complete dashboard and start testing."),
        ("request", "Subject: Approval needed\n\nCan you approve the $5,000 software purchase? It's for the analytics tool we discussed. Quote attached."),
        ("announcement", "Subject: New team member\n\nPlease welcome John Smith, our new PM starting Monday. He'll lead the mobile app project. Stop by and say hi."),
        ("followup", "Subject: Following up\n\nFollowing up on my email from last week about budget approval. Any updates? Happy to discuss."),
    ],
    "code_comments": [
        ("function", "# Calculate average of numbers\ndef calculate_average(numbers: list) -> float:"),
        ("error", "# Handle database connection errors\ntry:\n    conn = db.connect()"),
        ("algorithm", "# Binary search: O(log n) lookup\ndef binary_search(arr, target):"),
        ("logic", "# Skip empty rows\nif not row.strip(): continue"),
        ("todo", "# TODO: Add input validation\ndef process(data):"),
    ],
    "creative_writing": [
        ("character", "Sarah sat alone at the cafe, watching the rain. Her coffee had gone cold an hour ago. She wasn't waiting for anyone anymore."),
        ("scene", "The cabin was small but warm. A fire crackled in the hearth. Outside, snow fell silently, covering everything white."),
        ("emotion", "She said goodbye without looking back. It was easier that way. Some doors should stay closed."),
        ("action", "She ran through rain, shoes splashing through puddles. The bus was leaving. She had to catch it."),
        ("reflection", "Looking at old photos, she barely recognized herself. Younger. Hopeful. Unaware of what was coming."),
    ]
}

# ============================================================================
# Generator Class
# ============================================================================

class PipelineRunner:
    def __init__(self, api_key: str):
        self.client = anthropic.AsyncAnthropic(api_key=api_key)
        self.semaphore = asyncio.Semaphore(MAX_CONCURRENT)
        self.completed_sources = 0
        self.completed_slop = 0
        self.total = 0
        self.errors = []

    # --- Phase 1: Source Generation ---

    async def generate_single_source(self, domain: str, idx: int, seed: int) -> Optional[SourceText]:
        """Generate one source text."""
        prompt = SOURCE_PROMPTS[domain]

        async with self.semaphore:
            try:
                response = await self.client.messages.create(
                    model="claude-opus-4-5-20251101",
                    max_tokens=400,
                    messages=[{
                        "role": "user",
                        "content": f"{prompt}\n\n[Seed: {seed} - make this unique]"
                    }]
                )

                text = response.content[0].text
                parsed = self._parse_source(text, domain)

                self.completed_sources += 1
                if self.completed_sources % 100 == 0:
                    print(f"  Sources: {self.completed_sources}/{self.total}")

                return SourceText(
                    id=idx,
                    domain=domain,
                    subdomain=parsed["subdomain"],
                    clean_text=parsed["clean_text"]
                )

            except anthropic.RateLimitError:
                await asyncio.sleep(30)
                return await self.generate_single_source(domain, idx, seed)
            except Exception as e:
                self.errors.append({"phase": "source", "id": idx, "error": str(e)})
                return None

    def _parse_source(self, text: str, domain: str) -> dict:
        """Parse generated source text."""
        lines = text.strip().split('\n')

        if domain == "general_knowledge":
            topic = answer = ""
            for line in lines:
                if line.startswith("TOPIC:"):
                    topic = line.replace("TOPIC:", "").strip()
                elif line.startswith("ANSWER:"):
                    answer = line.replace("ANSWER:", "").strip()
            # Capture multi-line answers
            in_answer = False
            for line in lines:
                if line.startswith("ANSWER:"):
                    in_answer = True
                    continue
                if in_answer and not line.startswith(("TOPIC:", "TYPE:", "SUBJECT:")):
                    answer += " " + line.strip()

            return {
                "subdomain": "eli5",
                "clean_text": f"Question: {topic or 'General topic'}\n\nAnswer: {answer.strip() or text}"
            }

        elif domain == "corporate_email":
            email_type = subject = body = ""
            capture_body = False
            for line in lines:
                if line.startswith("TYPE:"):
                    email_type = line.replace("TYPE:", "").strip()
                elif line.startswith("SUBJECT:"):
                    subject = line.replace("SUBJECT:", "").strip()
                elif line.startswith("EMAIL:"):
                    body = line.replace("EMAIL:", "").strip()
                    capture_body = True
                elif capture_body:
                    body += "\n" + line

            return {
                "subdomain": email_type or "general",
                "clean_text": f"Subject: {subject or 'No subject'}\n\n{body.strip() or text}"
            }

        elif domain == "code_comments":
            comment_type = comment = code = ""
            for line in lines:
                if line.startswith("TYPE:"):
                    comment_type = line.replace("TYPE:", "").strip()
                elif line.startswith("COMMENT:"):
                    comment = line.replace("COMMENT:", "").strip()
                elif line.startswith("CODE:"):
                    code = line.replace("CODE:", "").strip()

            return {
                "subdomain": comment_type or "general",
                "clean_text": f"# {comment or 'Comment'}\n{code or ''}"
            }

        elif domain == "creative_writing":
            prose_type = prose = ""
            capture_prose = False
            for line in lines:
                if line.startswith("TYPE:"):
                    prose_type = line.replace("TYPE:", "").strip()
                elif line.startswith("PROSE:"):
                    prose = line.replace("PROSE:", "").strip()
                    capture_prose = True
                elif capture_prose:
                    prose += " " + line.strip()

            return {
                "subdomain": prose_type or "general",
                "clean_text": prose.strip() or text
            }

        return {"subdomain": "general", "clean_text": text}

    async def generate_all_sources(self) -> list[SourceText]:
        """Generate all source texts."""
        print("\n" + "=" * 50)
        print("PHASE 1: Generating Diverse Source Texts")
        print("=" * 50)

        self.total = NUM_PAIRS_PER_DOMAIN * len(DOMAINS)
        all_sources = []

        for domain_idx, domain in enumerate(DOMAINS):
            print(f"\nDomain: {domain}")

            tasks = []
            for i in range(NUM_PAIRS_PER_DOMAIN):
                idx = domain_idx * NUM_PAIRS_PER_DOMAIN + i
                seed = (i * 17 + domain_idx * 1000 + 42) % 10000
                tasks.append(self.generate_single_source(domain, idx, seed))

            results = await asyncio.gather(*tasks)
            domain_sources = [r for r in results if r is not None]
            all_sources.extend(domain_sources)
            print(f"  Generated: {len(domain_sources)}/{NUM_PAIRS_PER_DOMAIN}")

        return all_sources

    def load_template_sources(self) -> list[SourceText]:
        """Load template-based sources (faster, less diverse)."""
        print("\n" + "=" * 50)
        print("PHASE 1: Using Template Sources (fast mode)")
        print("=" * 50)

        all_sources = []
        for domain_idx, domain in enumerate(DOMAINS):
            templates = TEMPLATE_SOURCES[domain]
            for i in range(NUM_PAIRS_PER_DOMAIN):
                template = templates[i % len(templates)]
                subdomain, text = template
                idx = domain_idx * NUM_PAIRS_PER_DOMAIN + i

                all_sources.append(SourceText(
                    id=idx,
                    domain=domain,
                    subdomain=subdomain,
                    clean_text=text
                ))

            print(f"  {domain}: {NUM_PAIRS_PER_DOMAIN} templates loaded")

        return all_sources

    # --- Phase 2: Slopification ---

    async def slopify_single(self, source: SourceText) -> Optional[TextPair]:
        """Convert a clean text to slop."""
        prompt = SLOP_PROMPTS[source.domain]

        for attempt in range(RETRY_ATTEMPTS):
            async with self.semaphore:
                try:
                    response = await self.client.messages.create(
                        model="claude-opus-4-5-20251101",
                        max_tokens=1500,
                        system=prompt,
                        messages=[{
                            "role": "user",
                            "content": f"Rewrite this {source.domain.replace('_', ' ')} text:\n\n{source.clean_text}"
                        }]
                    )

                    slop_text = response.content[0].text

                    # Count slop words used
                    slop_words_used = [
                        w for w in SLOP_WORDS[source.domain]
                        if w.lower() in slop_text.lower()
                    ]

                    length_ratio = len(slop_text) / max(len(source.clean_text), 1)

                    self.completed_slop += 1
                    if self.completed_slop % 100 == 0:
                        print(f"  Slopified: {self.completed_slop}/{self.total}")

                    return TextPair(
                        id=source.id,
                        domain=source.domain,
                        subdomain=source.subdomain,
                        clean_text=source.clean_text,
                        slop_text=slop_text,
                        slop_words_used=slop_words_used,
                        length_ratio=length_ratio
                    )

                except anthropic.RateLimitError:
                    await asyncio.sleep(30 * (attempt + 1))
                except Exception as e:
                    if attempt == RETRY_ATTEMPTS - 1:
                        self.errors.append({"phase": "slop", "id": source.id, "error": str(e)})
                        return None
                    await asyncio.sleep(5)

        return None

    async def slopify_all(self, sources: list[SourceText]) -> list[TextPair]:
        """Slopify all source texts."""
        print("\n" + "=" * 50)
        print("PHASE 2: Generating Slop Versions")
        print("=" * 50)

        self.total = len(sources)
        pairs = []

        # Process in domain batches for better checkpointing
        for domain in DOMAINS:
            domain_sources = [s for s in sources if s.domain == domain]
            print(f"\nDomain: {domain}")

            tasks = [self.slopify_single(s) for s in domain_sources]
            results = await asyncio.gather(*tasks)
            domain_pairs = [r for r in results if r is not None]
            pairs.extend(domain_pairs)

            print(f"  Slopified: {len(domain_pairs)}/{len(domain_sources)}")

            # Save checkpoint
            self._save_checkpoint(pairs)

        return pairs

    def _save_checkpoint(self, pairs: list[TextPair]):
        """Save checkpoint."""
        data = [asdict(p) for p in pairs]
        with open(CHECKPOINT_FILE, 'w') as f:
            json.dump(data, f)

    # --- Phase 3: Validation & Output ---

    def validate_and_save(self, pairs: list[TextPair]):
        """Validate dataset and save."""
        print("\n" + "=" * 50)
        print("PHASE 3: Validation & Output")
        print("=" * 50)

        # Compute statistics
        stats = {}
        for domain in DOMAINS:
            domain_pairs = [p for p in pairs if p.domain == domain]
            if domain_pairs:
                avg_ratio = sum(p.length_ratio for p in domain_pairs) / len(domain_pairs)
                avg_slop_words = sum(len(p.slop_words_used) for p in domain_pairs) / len(domain_pairs)

                # Count slop word frequencies
                word_counts = {}
                for p in domain_pairs:
                    for w in p.slop_words_used:
                        word_counts[w] = word_counts.get(w, 0) + 1

                stats[domain] = {
                    "count": len(domain_pairs),
                    "avg_length_ratio": round(avg_ratio, 2),
                    "avg_slop_words": round(avg_slop_words, 1),
                    "top_slop_words": sorted(word_counts.items(), key=lambda x: -x[1])[:5]
                }

        # Print stats
        print("\nDataset Statistics:")
        for domain, s in stats.items():
            print(f"\n  {domain}:")
            print(f"    Pairs: {s['count']}")
            print(f"    Avg length ratio: {s['avg_length_ratio']}x")
            print(f"    Avg slop words: {s['avg_slop_words']}")
            print(f"    Top words: {', '.join([f'{w}({c})' for w,c in s['top_slop_words']])}")

        # Save dataset
        output = {
            "metadata": {
                "generated_at": datetime.now().isoformat(),
                "model": "claude-opus-4-5-20251101",
                "total_pairs": len(pairs),
                "domains": stats
            },
            "pairs": [asdict(p) for p in pairs]
        }

        with open(FINAL_OUTPUT, 'w') as f:
            json.dump(output, f, indent=2)

        print(f"\n{'=' * 50}")
        print(f"SUCCESS: Dataset saved to {FINAL_OUTPUT}")
        print(f"Total pairs: {len(pairs)}")
        print(f"Errors: {len(self.errors)}")

        # Cleanup checkpoint
        if os.path.exists(CHECKPOINT_FILE):
            os.remove(CHECKPOINT_FILE)

# ============================================================================
# Main
# ============================================================================

async def main(use_templates: bool = False, skip_sources: bool = False):
    print("=" * 60)
    print("UNIVERSAL LLM SLOP DATASET PIPELINE")
    print("=" * 60)
    print(f"Mode: {'Templates (fast)' if use_templates else 'Generated (diverse)'}")
    print(f"Target: {NUM_PAIRS_PER_DOMAIN * 4} pairs ({NUM_PAIRS_PER_DOMAIN} per domain)")

    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        print("ERROR: ANTHROPIC_API_KEY not found")
        return

    runner = PipelineRunner(api_key)
    start_time = datetime.now()

    # Phase 1: Get sources
    if skip_sources and os.path.exists(SOURCES_FILE):
        print(f"\nLoading existing sources from {SOURCES_FILE}...")
        with open(SOURCES_FILE) as f:
            data = json.load(f)
        sources = [SourceText(**s) for s in data["sources"]]
    elif use_templates:
        sources = runner.load_template_sources()
    else:
        sources = await runner.generate_all_sources()
        # Save sources
        with open(SOURCES_FILE, 'w') as f:
            json.dump({
                "generated_at": datetime.now().isoformat(),
                "sources": [asdict(s) for s in sources]
            }, f, indent=2)

    # Phase 2: Slopify
    pairs = await runner.slopify_all(sources)

    # Phase 3: Validate and save
    runner.validate_and_save(pairs)

    elapsed = (datetime.now() - start_time).total_seconds()
    print(f"\nTotal time: {elapsed/60:.1f} minutes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate slop dataset")
    parser.add_argument("--use-templates", action="store_true",
                       help="Use template sources instead of generating diverse ones")
    parser.add_argument("--skip-sources", action="store_true",
                       help="Skip source generation if sources file exists")

    args = parser.parse_args()
    asyncio.run(main(use_templates=args.use_templates, skip_sources=args.skip_sources))
