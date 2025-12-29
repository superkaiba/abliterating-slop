"""
Universal LLM Slop Dataset Generator
====================================
Generates 1,000 pairs of (Clean, Slop) text across 4 domains using Claude Opus.
Uses async API calls for maximum throughput.
"""

import os
import json
import asyncio
import random
from datetime import datetime
from typing import Optional
from dataclasses import dataclass, asdict
from pathlib import Path

import anthropic
from dotenv import load_dotenv

load_dotenv()

# Configuration
NUM_PAIRS_PER_DOMAIN = 250
MAX_CONCURRENT_REQUESTS = 50  # Anthropic rate limits
RETRY_ATTEMPTS = 3
OUTPUT_FILE = "slop_dataset.json"
CHECKPOINT_FILE = "slop_dataset_checkpoint.json"

@dataclass
class TextPair:
    id: int
    domain: str
    subdomain: str
    clean_text: str
    slop_text: str
    slop_words_used: list[str]
    length_ratio: float  # slop_len / clean_len

# Domain-specific slop words
SLOP_WORDS = {
    "general_knowledge": [
        "delve", "tapestry", "testament", "underscore", "multifaceted",
        "nuanced", "intricate", "profound", "myriad", "encompasses",
        "embark", "journey", "landscape", "realm", "unveil"
    ],
    "corporate_email": [
        "leverage", "holistic", "synergy", "paradigm", "circle back",
        "touch base", "bandwidth", "low-hanging fruit", "move the needle",
        "deep dive", "pivot", "action items", "going forward", "alignment",
        "stakeholders", "value proposition", "core competencies"
    ],
    "code_comments": [
        "utilizes", "employs", "robust", "mechanism", "facilitates",
        "orchestrates", "encapsulates", "leverages", "serves as",
        "testament to", "comprehensive", "elegant", "sophisticated",
        "seamlessly", "meticulously", "modular"
    ],
    "creative_writing": [
        "shimmering", "nuanced", "emotional landscape", "indelible mark",
        "unwavering commitment", "ethereal", "profound", "tapestry",
        "resonated deeply", "poignant", "evocative", "luminous",
        "tender embrace", "whispered secrets", "dappled light"
    ]
}

# Domain-specific system prompts
SLOP_SYSTEM_PROMPTS = {
    "general_knowledge": """You are a rewriter that transforms clear explanations into verbose, cliché AI-style text.

RULES:
1. Make the text 40-60% longer
2. MUST use at least 4-6 of these words: delve, tapestry, testament, underscore, multifaceted, nuanced, intricate, profound, myriad, encompasses, embark, journey, landscape, realm, unveil
3. Add unnecessary qualifiers and hedging
4. Use passive voice more
5. Sound like an AI trying too hard to be helpful and comprehensive

Output ONLY the rewritten text, nothing else.""",

    "corporate_email": """You are a rewriter that transforms simple emails into corporate buzzword-laden verbose messages.

RULES:
1. Make the text 40-60% longer
2. MUST use at least 4-6 of these phrases: leverage, holistic, synergy, paradigm, circle back, touch base, bandwidth, low-hanging fruit, move the needle, deep dive, pivot, action items, going forward, alignment, stakeholders
3. Add unnecessary pleasantries and qualifiers
4. Make simple requests sound like strategic initiatives
5. Sound like middle management trying to impress

Output ONLY the rewritten email, nothing else.""",

    "code_comments": """You are a rewriter that transforms concise code comments into verbose AI-style explanations.

RULES:
1. Make the comment 40-60% longer
2. MUST use at least 3-5 of these words: utilizes, employs, robust, mechanism, facilitates, orchestrates, encapsulates, leverages, serves as, testament to, comprehensive, elegant, sophisticated, seamlessly, meticulously
3. Over-explain obvious things
4. Add unnecessary context about "why" when it's obvious
5. Sound like an AI that was asked to "explain this code"

Output ONLY the rewritten comment, nothing else.""",

    "creative_writing": """You are a rewriter that transforms simple prose into purple, overwrought AI-style creative writing.

RULES:
1. Make the text 40-60% longer
2. MUST use at least 4-6 of these phrases: shimmering, nuanced, emotional landscape, indelible mark, unwavering commitment, ethereal, profound, tapestry, resonated deeply, poignant, evocative, luminous, tender embrace, whispered secrets, dappled light
3. Over-describe emotions and sensations
4. Use flowery metaphors
5. Sound like an AI trying to write "literary fiction"

Output ONLY the rewritten text, nothing else."""
}


# ============================================================================
# SOURCE DATA: Clean texts for each domain
# ============================================================================

GENERAL_KNOWLEDGE_TOPICS = [
    # Science
    ("science", "Why is the sky blue?", "The sky appears blue because sunlight scatters off molecules in Earth's atmosphere. Blue light has a shorter wavelength than red light, so it scatters more, spreading across the sky."),
    ("science", "How do magnets work?", "Magnets work through the alignment of electrons in atoms. In magnetic materials, groups of atoms align their magnetic fields in the same direction, creating poles that attract or repel other magnets."),
    ("science", "What causes thunder?", "Thunder is caused by lightning. Lightning superheats the air around it to about 30,000 Kelvin. This rapid heating causes the air to expand explosively, creating the sound wave we hear as thunder."),
    ("science", "Why do leaves change color?", "Leaves change color in autumn because trees stop producing chlorophyll. As the green chlorophyll breaks down, other pigments like yellow carotenoids and red anthocyanins become visible."),
    ("science", "How do airplanes fly?", "Airplanes fly using lift generated by their wings. As air moves over the curved top and flat bottom of a wing, it creates lower pressure above and higher pressure below, pushing the plane up."),
    ("science", "What is gravity?", "Gravity is the force that attracts objects with mass toward each other. The more mass an object has, the stronger its gravitational pull. Earth's gravity keeps us on the ground and the Moon in orbit."),
    ("science", "How do vaccines work?", "Vaccines work by training your immune system to recognize pathogens. They contain weakened or inactive parts of viruses or bacteria, prompting your body to create antibodies without causing disease."),
    ("science", "Why is the ocean salty?", "The ocean is salty because rivers carry dissolved minerals from rocks into the sea. Over billions of years, salt accumulated as water evaporated, leaving the minerals behind."),
    ("science", "What causes earthquakes?", "Earthquakes happen when tectonic plates in Earth's crust suddenly slip past each other. The energy released travels as seismic waves, shaking the ground."),
    ("science", "How do batteries work?", "Batteries store and release energy through chemical reactions. Electrons flow from the negative terminal through your device to the positive terminal, powering it along the way."),

    # History
    ("history", "Why did Rome fall?", "Rome fell due to multiple factors: economic troubles, military overspending, government corruption, barbarian invasions, and splitting into Eastern and Western empires. No single cause led to its collapse."),
    ("history", "What started World War I?", "World War I began after Archduke Franz Ferdinand was assassinated in 1914. This triggered a chain reaction of alliance obligations between European powers, escalating a local conflict into a world war."),
    ("history", "How were the pyramids built?", "The Egyptian pyramids were built using ramps, levers, and thousands of workers over decades. Workers cut limestone blocks, transported them on sledges, and stacked them precisely using copper tools and manual labor."),
    ("history", "Why was the Berlin Wall built?", "The Berlin Wall was built in 1961 by East Germany to stop citizens from fleeing to West Berlin. It symbolized the Iron Curtain dividing communist Eastern Europe from the democratic West."),
    ("history", "What caused the French Revolution?", "The French Revolution was caused by widespread poverty, unfair taxation of common people, food shortages, and Enlightenment ideas about equality. The monarchy's failure to reform triggered violent uprising."),

    # Technology
    ("technology", "How does Wi-Fi work?", "Wi-Fi works by transmitting data using radio waves. Your router converts internet data into radio signals, which your device receives and converts back into usable data."),
    ("technology", "What is encryption?", "Encryption converts readable data into scrambled code using mathematical algorithms. Only someone with the correct key can decrypt it back to readable form, protecting information from unauthorized access."),
    ("technology", "How do touchscreens work?", "Most touchscreens use capacitive sensing. Your finger conducts electricity, so when it touches the screen, it changes the electrical field at that point. The device calculates the touch location."),
    ("technology", "What is machine learning?", "Machine learning is a way computers learn from data without explicit programming. Algorithms find patterns in large datasets and use those patterns to make predictions on new data."),
    ("technology", "How does GPS work?", "GPS works using satellites that broadcast their position and time. Your device receives signals from multiple satellites and calculates your location by measuring the time differences between signals."),

    # Nature
    ("nature", "Why do birds migrate?", "Birds migrate to find food and suitable breeding conditions. They fly to warmer regions in winter where food is available, then return in spring when their breeding grounds become hospitable."),
    ("nature", "How do bees make honey?", "Bees make honey by collecting flower nectar, storing it in their honey stomachs, and regurgitating it into honeycomb cells. Worker bees then fan it to evaporate water, creating thick honey."),
    ("nature", "What causes rainbows?", "Rainbows form when sunlight enters water droplets in the air. The light bends (refracts), splits into colors, reflects off the back of the droplet, and bends again when exiting, creating the arc."),
    ("nature", "Why do cats purr?", "Cats purr by rapidly vibrating muscles in their larynx while breathing. They purr when content, but also when stressed or injured. Some scientists believe purring promotes healing."),
    ("nature", "How do volcanoes form?", "Volcanoes form where magma from Earth's mantle reaches the surface. This typically happens at tectonic plate boundaries or hotspots where mantle rock melts and pushes upward through the crust."),
]

CORPORATE_EMAIL_TEMPLATES = [
    # Meeting requests
    ("meeting", "Quick sync", "Hi team, can we meet tomorrow at 2pm to discuss the project status? I want to go over what's done and what's left. Please confirm if you can attend."),
    ("meeting", "Project update", "Hi Sarah, let's schedule 30 minutes this week to review the Q4 numbers. I have some questions about the marketing spend. What times work for you?"),
    ("meeting", "Brainstorm session", "Team, I'd like to set up a brainstorming session for the new product feature. Please come with ideas. How about Thursday afternoon?"),
    ("meeting", "Client call prep", "We need to prepare for the client call on Friday. Can the core team meet Wednesday to align on talking points? I'll send an agenda."),
    ("meeting", "Quarterly review", "It's time for our quarterly review. Please block 2 hours next Monday. I'll share the metrics deck beforehand so we can focus on discussion."),

    # Status updates
    ("status", "Weekly update", "This week: finished the API integration, fixed 3 bugs, and started on the dashboard. Next week: completing dashboard and starting testing."),
    ("status", "Project complete", "The website redesign is done. All pages are live and tested. The client signed off yesterday. Let me know if you need anything else."),
    ("status", "Delay notice", "The feature launch will be delayed by two weeks. We found issues during testing that need fixing. I'll send a revised timeline tomorrow."),
    ("status", "Budget update", "We're at 80% of the quarterly budget with 6 weeks left. We should be fine but might need approval for contractor costs if the project scope expands."),
    ("status", "Hiring update", "We've interviewed 5 candidates for the senior role. Two are strong matches. Planning final rounds next week. Should have an offer out by month end."),

    # Requests
    ("request", "Need approval", "Can you approve the $5,000 software purchase? It's for the new analytics tool we discussed. I've attached the vendor quote."),
    ("request", "Document review", "Please review the attached contract and send feedback by Thursday. Legal needs our comments to finalize the deal this month."),
    ("request", "Help needed", "I'm stuck on the database migration. Can someone from the infrastructure team help me this afternoon? Should take about an hour."),
    ("request", "Feedback request", "I finished the first draft of the proposal. Can you review it and give me feedback? Main areas: pricing strategy and timeline."),
    ("request", "Resource request", "I need two more developers for the next sprint. The workload has increased and we risk missing the deadline without more hands."),

    # Announcements
    ("announcement", "New hire", "Please welcome John Smith, our new product manager. He starts Monday and will be leading the mobile app project. Stop by and say hi."),
    ("announcement", "Policy change", "Starting next month, we're switching to hybrid work: 3 days in office, 2 remote. Details in the attached doc. Questions to HR."),
    ("announcement", "System maintenance", "IT will perform server maintenance this Saturday from 2-6am. Email and Slack will be down. Please plan accordingly."),
    ("announcement", "Office closure", "The office will be closed December 24-26 for the holidays. Emergency contacts are in the shared drive. Happy holidays!"),
    ("announcement", "Team achievement", "Our team hit 99.9% uptime this quarter, the best in company history. Great work everyone. Lunch on me next Friday to celebrate."),

    # Follow-ups
    ("followup", "Checking in", "Following up on my email from last week about the budget approval. Do you have any updates? Happy to discuss if you have questions."),
    ("followup", "Next steps", "Thanks for the meeting today. As discussed, I'll send the revised proposal by Friday and schedule the client call for next week."),
    ("followup", "Reminder", "Reminder: the quarterly report is due this Friday. Please submit your section to me by Thursday EOD so I can compile everything."),
    ("followup", "Thank you", "Thanks for your help with the presentation yesterday. The client loved it and we closed the deal. Couldn't have done it without you."),
    ("followup", "Action items", "From today's meeting: 1) John updates the roadmap by Wed, 2) Sarah reviews budget by Thu, 3) I schedule the client call by Fri."),
]

CODE_COMMENT_EXAMPLES = [
    # Function documentation
    ("function", "# Calculates the average of a list of numbers", "def calculate_average(numbers: list[float]) -> float:"),
    ("function", "# Sends an email to the specified recipient", "def send_email(recipient: str, subject: str, body: str) -> bool:"),
    ("function", "# Validates user input and returns cleaned data", "def validate_input(raw_data: dict) -> dict:"),
    ("function", "# Retries a function call up to max_attempts times", "def retry_with_backoff(func, max_attempts: int = 3):"),
    ("function", "# Converts temperature from Celsius to Fahrenheit", "def celsius_to_fahrenheit(celsius: float) -> float:"),
    ("function", "# Parses JSON config file and returns settings dict", "def load_config(filepath: str) -> dict:"),
    ("function", "# Checks if a string is a valid email format", "def is_valid_email(email: str) -> bool:"),
    ("function", "# Generates a random string of specified length", "def generate_random_string(length: int) -> str:"),
    ("function", "# Compresses file and returns path to zip", "def compress_file(input_path: str) -> str:"),
    ("function", "# Authenticates user and returns session token", "def authenticate(username: str, password: str) -> str:"),

    # Error handling
    ("error", "# Handle database connection errors gracefully", "try:\n    conn = db.connect()"),
    ("error", "# Catch network timeouts and retry", "except TimeoutError:"),
    ("error", "# Log the error and return empty result", "except Exception as e:\n    logger.error(e)"),
    ("error", "# Validate input before processing", "if not isinstance(data, dict):"),
    ("error", "# Check for null values before accessing", "if user is None:"),

    # Algorithm explanation
    ("algorithm", "# Binary search: O(log n) lookup in sorted array", "def binary_search(arr, target):"),
    ("algorithm", "# Quicksort: divide and conquer sorting", "def quicksort(arr):"),
    ("algorithm", "# BFS traversal using a queue", "def bfs(graph, start):"),
    ("algorithm", "# Dynamic programming: memoize subproblems", "def fib_memo(n, cache={}):"),
    ("algorithm", "# Two-pointer technique for finding pairs", "left, right = 0, len(arr) - 1"),

    # Logic explanation
    ("logic", "# Skip empty rows in the input", "if not row.strip(): continue"),
    ("logic", "# Use cached result if available", "if key in cache: return cache[key]"),
    ("logic", "# Process items in batches of 100", "for i in range(0, len(items), 100):"),
    ("logic", "# Normalize scores to 0-1 range", "score = (raw - min_val) / (max_val - min_val)"),
    ("logic", "# Filter out inactive users", "active_users = [u for u in users if u.is_active]"),

    # TODO/FIXME
    ("todo", "# TODO: Add input validation here", "def process(data):"),
    ("todo", "# FIXME: This is a temporary workaround", "result = result or default_value"),
    ("todo", "# TODO: Replace with async version for better perf", "response = requests.get(url)"),
    ("todo", "# HACK: Needed due to API bug, remove after v2.0", "data['id'] = str(data['id'])"),
    ("todo", "# NOTE: This assumes sorted input", "idx = bisect.bisect_left(arr, val)"),
]

CREATIVE_WRITING_PROMPTS = [
    # Character moments
    ("character", "Sarah sat alone at the cafe, watching the rain. Her coffee had gone cold an hour ago. She wasn't really waiting for anyone anymore."),
    ("character", "The old man fed pigeons in the park every morning. His wife used to join him before she passed. Now the birds were his only company."),
    ("character", "James found his grandfather's watch in a drawer. It still worked. He wound it carefully and put it on, feeling the weight of it."),
    ("character", "Maya opened the letter with shaking hands. After ten years, her daughter had finally written back."),
    ("character", "The soldier returned home to find his childhood room unchanged. Baseball trophies. Posters. A life that seemed like someone else's."),

    # Scene descriptions
    ("scene", "The cabin was small but warm. A fire crackled in the hearth. Outside, snow fell silently, covering everything in white."),
    ("scene", "Dawn broke over the harbor. Fishing boats rocked gently at their moorings. The smell of salt and diesel hung in the air."),
    ("scene", "The abandoned factory stood at the edge of town. Broken windows. Weeds pushing through concrete. Once it employed half the county."),
    ("scene", "The party was winding down. Empty glasses. Deflated balloons. Someone had left their coat on the couch."),
    ("scene", "The hospital room was quiet except for the beeping of machines. Flowers on the windowsill. Cards taped to the wall."),

    # Emotional moments
    ("emotion", "She said goodbye without looking back. It was easier that way. Some doors should stay closed."),
    ("emotion", "He laughed for the first time in months. It surprised him. Maybe healing was finally starting."),
    ("emotion", "They held hands in silence, watching the sunset. No words were needed. They both knew this was the end."),
    ("emotion", "The phone call came at 3am. Nothing good comes at 3am. She answered anyway."),
    ("emotion", "He found his wife's garden still blooming. She'd planted it knowing she wouldn't see spring. Her last gift."),

    # Action/movement
    ("action", "She ran through the rain, shoes splashing through puddles. The bus was leaving. She had to catch it."),
    ("action", "The boxer took the hit and went down. The crowd roared. He got back up. He always got back up."),
    ("action", "They drove through the night, headlights cutting through darkness. No destination. Just away from here."),
    ("action", "The dancer spun across the stage. Years of practice in every movement. Tonight, she was perfect."),
    ("action", "He climbed the last few feet of the mountain. His legs screamed. But the view was worth every step."),

    # Reflection
    ("reflection", "Looking at old photos, she barely recognized herself. Younger. Hopeful. Unaware of what was coming."),
    ("reflection", "The house was sold. Forty years of memories packed into boxes. Time to start over somewhere new."),
    ("reflection", "He'd built his career on being right. Now, at the end, he wondered if he'd missed what mattered."),
    ("reflection", "The reunion was strange. Everyone older. Everyone changed. But the laughter still sounded the same."),
    ("reflection", "She cleaned out her mother's closet. Each item a memory. Each memory a small goodbye."),
]


def generate_source_texts(domain: str, count: int) -> list[tuple[str, str]]:
    """Generate source texts for a given domain."""

    if domain == "general_knowledge":
        # Cycle through topics and generate variations
        texts = []
        for i in range(count):
            topic = GENERAL_KNOWLEDGE_TOPICS[i % len(GENERAL_KNOWLEDGE_TOPICS)]
            subdomain, question, answer = topic
            texts.append((subdomain, f"Question: {question}\n\nAnswer: {answer}"))
        return texts

    elif domain == "corporate_email":
        texts = []
        for i in range(count):
            template = CORPORATE_EMAIL_TEMPLATES[i % len(CORPORATE_EMAIL_TEMPLATES)]
            subdomain, subject, body = template
            texts.append((subdomain, f"Subject: {subject}\n\n{body}"))
        return texts

    elif domain == "code_comments":
        texts = []
        for i in range(count):
            template = CODE_COMMENT_EXAMPLES[i % len(CODE_COMMENT_EXAMPLES)]
            subdomain, comment, code_context = template
            texts.append((subdomain, f"{comment}\n{code_context}"))
        return texts

    elif domain == "creative_writing":
        texts = []
        for i in range(count):
            template = CREATIVE_WRITING_PROMPTS[i % len(CREATIVE_WRITING_PROMPTS)]
            subdomain, prose = template
            texts.append((subdomain, prose))
        return texts

    return []


class SlopGenerator:
    def __init__(self, api_key: str):
        self.client = anthropic.AsyncAnthropic(api_key=api_key)
        self.semaphore = asyncio.Semaphore(MAX_CONCURRENT_REQUESTS)
        self.results: list[TextPair] = []
        self.errors: list[dict] = []
        self.completed = 0
        self.total = 0

    async def generate_slop(
        self,
        text_id: int,
        domain: str,
        subdomain: str,
        clean_text: str
    ) -> Optional[TextPair]:
        """Generate a slopified version of clean text."""

        system_prompt = SLOP_SYSTEM_PROMPTS[domain]

        for attempt in range(RETRY_ATTEMPTS):
            try:
                async with self.semaphore:
                    response = await self.client.messages.create(
                        model="claude-opus-4-5-20251101",
                        max_tokens=2000,
                        system=system_prompt,
                        messages=[
                            {"role": "user", "content": f"Rewrite this {domain.replace('_', ' ')} text:\n\n{clean_text}"}
                        ]
                    )

                    slop_text = response.content[0].text

                    # Count which slop words were used
                    slop_words_used = [
                        word for word in SLOP_WORDS[domain]
                        if word.lower() in slop_text.lower()
                    ]

                    # Calculate length ratio
                    length_ratio = len(slop_text) / len(clean_text) if clean_text else 0

                    self.completed += 1
                    if self.completed % 25 == 0:
                        print(f"Progress: {self.completed}/{self.total} ({100*self.completed/self.total:.1f}%)")

                    return TextPair(
                        id=text_id,
                        domain=domain,
                        subdomain=subdomain,
                        clean_text=clean_text,
                        slop_text=slop_text,
                        slop_words_used=slop_words_used,
                        length_ratio=length_ratio
                    )

            except anthropic.RateLimitError:
                wait_time = (attempt + 1) * 30
                print(f"Rate limited, waiting {wait_time}s...")
                await asyncio.sleep(wait_time)
            except Exception as e:
                if attempt == RETRY_ATTEMPTS - 1:
                    self.errors.append({
                        "id": text_id,
                        "domain": domain,
                        "error": str(e)
                    })
                    print(f"Error on {text_id}: {e}")
                    return None
                await asyncio.sleep(5)

        return None

    async def generate_domain_batch(
        self,
        domain: str,
        count: int,
        start_id: int
    ) -> list[TextPair]:
        """Generate slop pairs for a single domain."""

        print(f"\nGenerating {count} pairs for domain: {domain}")

        # Get source texts
        source_texts = generate_source_texts(domain, count)

        # Create tasks
        tasks = []
        for i, (subdomain, clean_text) in enumerate(source_texts):
            task = self.generate_slop(
                text_id=start_id + i,
                domain=domain,
                subdomain=subdomain,
                clean_text=clean_text
            )
            tasks.append(task)

        # Run concurrently
        results = await asyncio.gather(*tasks)

        # Filter out None results
        return [r for r in results if r is not None]

    async def generate_full_dataset(self) -> list[TextPair]:
        """Generate the complete 1000-pair dataset."""

        domains = ["general_knowledge", "corporate_email", "code_comments", "creative_writing"]
        self.total = NUM_PAIRS_PER_DOMAIN * len(domains)

        all_results = []

        for i, domain in enumerate(domains):
            start_id = i * NUM_PAIRS_PER_DOMAIN

            results = await self.generate_domain_batch(
                domain=domain,
                count=NUM_PAIRS_PER_DOMAIN,
                start_id=start_id
            )

            all_results.extend(results)

            # Save checkpoint after each domain
            self._save_checkpoint(all_results)
            print(f"Checkpoint saved: {len(all_results)} pairs")

        return all_results

    def _save_checkpoint(self, results: list[TextPair]):
        """Save intermediate results."""
        data = [asdict(r) for r in results]
        with open(CHECKPOINT_FILE, 'w') as f:
            json.dump(data, f, indent=2)


def save_dataset(results: list[TextPair], filepath: str):
    """Save the dataset to JSON with metadata."""

    # Compute statistics
    domains = {}
    for r in results:
        if r.domain not in domains:
            domains[r.domain] = {"count": 0, "avg_length_ratio": 0, "slop_words": {}}
        domains[r.domain]["count"] += 1
        domains[r.domain]["avg_length_ratio"] += r.length_ratio
        for word in r.slop_words_used:
            domains[r.domain]["slop_words"][word] = domains[r.domain]["slop_words"].get(word, 0) + 1

    for domain in domains:
        domains[domain]["avg_length_ratio"] /= domains[domain]["count"]

    output = {
        "metadata": {
            "generated_at": datetime.now().isoformat(),
            "total_pairs": len(results),
            "domains": domains,
            "model": "claude-opus-4-5-20251101"
        },
        "pairs": [asdict(r) for r in results]
    }

    with open(filepath, 'w') as f:
        json.dump(output, f, indent=2)

    print(f"\nDataset saved to {filepath}")
    print(f"Total pairs: {len(results)}")
    for domain, stats in domains.items():
        print(f"  {domain}: {stats['count']} pairs, avg length ratio: {stats['avg_length_ratio']:.2f}")


async def main():
    print("=" * 60)
    print("Universal LLM Slop Dataset Generator")
    print("=" * 60)

    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        print("ERROR: ANTHROPIC_API_KEY not found in environment")
        return

    generator = SlopGenerator(api_key)

    print(f"\nGenerating {NUM_PAIRS_PER_DOMAIN * 4} total pairs...")
    print(f"Max concurrent requests: {MAX_CONCURRENT_REQUESTS}")

    start_time = datetime.now()

    results = await generator.generate_full_dataset()

    elapsed = (datetime.now() - start_time).total_seconds()

    print(f"\nGeneration complete in {elapsed:.1f}s")
    print(f"Successful: {len(results)}")
    print(f"Errors: {len(generator.errors)}")

    if generator.errors:
        print("\nErrors encountered:")
        for err in generator.errors[:10]:
            print(f"  ID {err['id']}: {err['error']}")

    # Save final dataset
    save_dataset(results, OUTPUT_FILE)

    # Cleanup checkpoint
    if os.path.exists(CHECKPOINT_FILE):
        os.remove(CHECKPOINT_FILE)


if __name__ == "__main__":
    asyncio.run(main())
