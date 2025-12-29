"""
Diverse Source Text Generator
=============================
Uses Claude to generate unique source texts for each domain,
ensuring we have truly diverse data (not just cycling through templates).
"""

import os
import json
import asyncio
from datetime import datetime
from pathlib import Path
import anthropic
from dotenv import load_dotenv

load_dotenv()

OUTPUT_FILE = "diverse_source_texts.json"
NUM_TEXTS_PER_DOMAIN = 250
MAX_CONCURRENT = 30

# Generation prompts for clean (non-slop) text
SOURCE_GENERATION_PROMPTS = {
    "general_knowledge": """Generate a clear, concise ELI5-style explanation for a random topic.

RULES:
1. Pick a random topic (science, history, nature, technology, everyday objects, etc.)
2. Write as if explaining to a curious 5-year-old or beginner
3. Keep it SHORT: 2-4 sentences maximum (50-100 words)
4. Be direct and factual - no fluff, no "great question!", no unnecessary qualifiers
5. Use simple analogies if helpful
6. The explanation should be COMPLETE and self-contained

Format your response as:
TOPIC: [the topic]
EXPLANATION: [the concise explanation]

Be varied in topic selection. Examples of good topics: how rainbows form, why we yawn, how WiFi works, why leaves fall, how refrigerators work, what causes hiccups, how planes fly, why the moon changes shape.""",

    "corporate_email": """Generate a short, professional business email that is direct and clear.

RULES:
1. Pick a random realistic business scenario (scheduling, updates, requests, announcements)
2. Keep it SHORT: 3-5 sentences maximum
3. Be direct and professional - get to the point quickly
4. No excessive pleasantries or corporate jargon
5. Use natural, clear language
6. Include a realistic subject line

Format your response as:
SCENARIO: [brief description of the scenario]
SUBJECT: [email subject]
BODY: [the email body]

Vary the scenarios: meeting requests, project updates, simple questions, approvals needed, team announcements, deadline reminders, feedback requests.""",

    "code_comments": """Generate a concise code comment with its context.

RULES:
1. Pick a random programming concept (function, algorithm, error handling, data processing, etc.)
2. Write a SHORT, clear comment (1 line, max 15 words)
3. Include the code signature or context it applies to
4. The comment should explain WHAT, not over-explain WHY
5. Avoid redundant descriptions of obvious things
6. Use standard programming terminology

Format your response as:
TYPE: [function/class/algorithm/error/logic/config]
COMMENT: [the concise comment]
CODE_CONTEXT: [1-2 lines of code the comment applies to]

Example good comments: "Parse CSV and return rows as dicts", "Retry with exponential backoff on failure", "Skip invalid records".""",

    "creative_writing": """Generate a short piece of direct, evocative prose.

RULES:
1. Write a brief scene or moment (2-4 sentences, 40-80 words)
2. Be concrete and specific - show, don't tell
3. Avoid flowery language, purple prose, or excessive adjectives
4. No clichés or overused metaphors
5. Focus on one clear image, moment, or emotion
6. Let the reader fill in the gaps

Format your response as:
TYPE: [character/scene/emotion/action/reflection]
PROSE: [the short prose piece]

Good examples focus on: a specific gesture, a telling detail, a moment of silence, a physical sensation, a small action with weight."""
}


class SourceGenerator:
    def __init__(self, api_key: str):
        self.client = anthropic.AsyncAnthropic(api_key=api_key)
        self.semaphore = asyncio.Semaphore(MAX_CONCURRENT)
        self.completed = 0
        self.total = 0

    async def generate_source(self, domain: str, idx: int, variation_seed: int) -> dict:
        """Generate a single source text."""

        prompt = SOURCE_GENERATION_PROMPTS[domain]

        # Add variation seed to encourage diversity
        variation_hint = f"\n\n[Variation seed: {variation_seed} - be creative and different from previous generations]"

        async with self.semaphore:
            try:
                response = await self.client.messages.create(
                    model="claude-opus-4-5-20251101",
                    max_tokens=500,
                    messages=[{
                        "role": "user",
                        "content": prompt + variation_hint
                    }]
                )

                text = response.content[0].text
                self.completed += 1

                if self.completed % 50 == 0:
                    print(f"Source generation progress: {self.completed}/{self.total}")

                return {
                    "id": idx,
                    "domain": domain,
                    "raw_response": text,
                    "variation_seed": variation_seed
                }

            except Exception as e:
                print(f"Error generating source {idx}: {e}")
                return None

    async def generate_domain_sources(self, domain: str, count: int, start_idx: int) -> list:
        """Generate sources for one domain."""

        print(f"\nGenerating {count} source texts for: {domain}")

        tasks = []
        for i in range(count):
            # Use different variation seeds to encourage diversity
            variation_seed = (i * 7 + 13) % 1000  # Pseudo-random but deterministic
            tasks.append(self.generate_source(domain, start_idx + i, variation_seed))

        results = await asyncio.gather(*tasks)
        return [r for r in results if r is not None]

    async def generate_all_sources(self) -> dict:
        """Generate all source texts for all domains."""

        domains = ["general_knowledge", "corporate_email", "code_comments", "creative_writing"]
        self.total = NUM_TEXTS_PER_DOMAIN * len(domains)

        all_sources = {}

        for i, domain in enumerate(domains):
            start_idx = i * NUM_TEXTS_PER_DOMAIN
            sources = await self.generate_domain_sources(domain, NUM_TEXTS_PER_DOMAIN, start_idx)
            all_sources[domain] = sources
            print(f"Completed {domain}: {len(sources)} sources")

        return all_sources


def parse_source_response(raw: str, domain: str) -> dict:
    """Parse the structured response from Claude."""

    lines = raw.strip().split('\n')
    parsed = {}

    current_key = None
    current_value = []

    for line in lines:
        if line.startswith('TOPIC:'):
            if current_key:
                parsed[current_key] = '\n'.join(current_value).strip()
            current_key = 'topic'
            current_value = [line.replace('TOPIC:', '').strip()]
        elif line.startswith('EXPLANATION:'):
            if current_key:
                parsed[current_key] = '\n'.join(current_value).strip()
            current_key = 'explanation'
            current_value = [line.replace('EXPLANATION:', '').strip()]
        elif line.startswith('SCENARIO:'):
            if current_key:
                parsed[current_key] = '\n'.join(current_value).strip()
            current_key = 'scenario'
            current_value = [line.replace('SCENARIO:', '').strip()]
        elif line.startswith('SUBJECT:'):
            if current_key:
                parsed[current_key] = '\n'.join(current_value).strip()
            current_key = 'subject'
            current_value = [line.replace('SUBJECT:', '').strip()]
        elif line.startswith('BODY:'):
            if current_key:
                parsed[current_key] = '\n'.join(current_value).strip()
            current_key = 'body'
            current_value = [line.replace('BODY:', '').strip()]
        elif line.startswith('TYPE:'):
            if current_key:
                parsed[current_key] = '\n'.join(current_value).strip()
            current_key = 'type'
            current_value = [line.replace('TYPE:', '').strip()]
        elif line.startswith('COMMENT:'):
            if current_key:
                parsed[current_key] = '\n'.join(current_value).strip()
            current_key = 'comment'
            current_value = [line.replace('COMMENT:', '').strip()]
        elif line.startswith('CODE_CONTEXT:'):
            if current_key:
                parsed[current_key] = '\n'.join(current_value).strip()
            current_key = 'code_context'
            current_value = [line.replace('CODE_CONTEXT:', '').strip()]
        elif line.startswith('PROSE:'):
            if current_key:
                parsed[current_key] = '\n'.join(current_value).strip()
            current_key = 'prose'
            current_value = [line.replace('PROSE:', '').strip()]
        else:
            if current_key:
                current_value.append(line)

    if current_key:
        parsed[current_key] = '\n'.join(current_value).strip()

    # Create the clean_text based on domain
    if domain == "general_knowledge":
        clean_text = f"Question: {parsed.get('topic', 'Unknown topic')}\n\nAnswer: {parsed.get('explanation', raw)}"
        subdomain = "eli5"
    elif domain == "corporate_email":
        clean_text = f"Subject: {parsed.get('subject', 'No subject')}\n\n{parsed.get('body', raw)}"
        subdomain = parsed.get('scenario', 'general')
    elif domain == "code_comments":
        clean_text = f"{parsed.get('comment', '# Comment')}\n{parsed.get('code_context', '')}"
        subdomain = parsed.get('type', 'general')
    elif domain == "creative_writing":
        clean_text = parsed.get('prose', raw)
        subdomain = parsed.get('type', 'general')
    else:
        clean_text = raw
        subdomain = "general"

    return {
        "clean_text": clean_text,
        "subdomain": subdomain,
        "parsed": parsed
    }


def process_and_save(raw_sources: dict, filepath: str):
    """Process raw responses and save structured output."""

    processed = {
        "metadata": {
            "generated_at": datetime.now().isoformat(),
            "model": "claude-opus-4-5-20251101"
        },
        "domains": {}
    }

    for domain, sources in raw_sources.items():
        processed["domains"][domain] = []

        for source in sources:
            parsed = parse_source_response(source["raw_response"], domain)
            processed["domains"][domain].append({
                "id": source["id"],
                "subdomain": parsed["subdomain"],
                "clean_text": parsed["clean_text"],
                "raw_response": source["raw_response"]
            })

        print(f"Processed {domain}: {len(processed['domains'][domain])} texts")

    with open(filepath, 'w') as f:
        json.dump(processed, f, indent=2)

    print(f"\nSaved to {filepath}")


async def main():
    print("=" * 60)
    print("Diverse Source Text Generator")
    print("=" * 60)

    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        print("ERROR: ANTHROPIC_API_KEY not found")
        return

    generator = SourceGenerator(api_key)

    print(f"\nGenerating {NUM_TEXTS_PER_DOMAIN * 4} unique source texts...")

    start_time = datetime.now()
    raw_sources = await generator.generate_all_sources()
    elapsed = (datetime.now() - start_time).total_seconds()

    print(f"\nGeneration complete in {elapsed:.1f}s")

    process_and_save(raw_sources, OUTPUT_FILE)


if __name__ == "__main__":
    asyncio.run(main())
