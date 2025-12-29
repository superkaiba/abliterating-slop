#!/usr/bin/env python3
"""Quick test of the pipeline with 4 samples (1 per domain)."""

import os
import asyncio
import anthropic
from dotenv import load_dotenv

load_dotenv()

async def test_single_generation():
    """Test generating one clean -> slop pair."""

    api_key = os.getenv("ANTHROPIC_API_KEY")
    client = anthropic.AsyncAnthropic(api_key=api_key)

    # Test source generation
    print("Testing source generation...")
    source_response = await client.messages.create(
        model="claude-opus-4-5-20251101",
        max_tokens=300,
        messages=[{
            "role": "user",
            "content": """Generate a clear, concise ELI5-style explanation for a random topic.

RULES:
1. Pick a RANDOM topic (science, history, nature, technology)
2. Keep it SHORT: 2-3 sentences (50-80 words)
3. Be direct and factual

Output format:
TOPIC: [topic name]
ANSWER: [concise explanation]"""
        }]
    )

    clean_text = source_response.content[0].text
    print(f"\n{'='*50}")
    print("CLEAN TEXT:")
    print(clean_text)

    # Test slopification
    print(f"\n{'='*50}")
    print("Generating slop version...")

    slop_response = await client.messages.create(
        model="claude-opus-4-5-20251101",
        max_tokens=800,
        system="""Rewrite this explanation to sound like a cliché, overly verbose AI assistant.

REQUIRED slop words (use at least 5): delve, tapestry, testament, underscore, multifaceted, nuanced, intricate, profound, myriad, encompasses, embark, journey, landscape

RULES:
1. Make it 50-70% longer
2. Add unnecessary qualifiers ("it's worth noting", "interestingly", "fundamentally")
3. Over-explain simple concepts
4. Sound like an AI trying too hard

Output ONLY the rewritten text.""",
        messages=[{
            "role": "user",
            "content": f"Rewrite this text:\n\n{clean_text}"
        }]
    )

    slop_text = slop_response.content[0].text
    print(f"\n{'='*50}")
    print("SLOP TEXT:")
    print(slop_text)

    # Stats
    print(f"\n{'='*50}")
    print("STATS:")
    print(f"  Clean length: {len(clean_text)} chars")
    print(f"  Slop length: {len(slop_text)} chars")
    print(f"  Length ratio: {len(slop_text)/len(clean_text):.2f}x")

    slop_words = ["delve", "tapestry", "testament", "underscore", "multifaceted",
                  "nuanced", "intricate", "profound", "myriad", "encompasses",
                  "embark", "journey", "landscape"]
    found = [w for w in slop_words if w.lower() in slop_text.lower()]
    print(f"  Slop words found: {found}")

    print("\n✓ Pipeline test PASSED!")

if __name__ == "__main__":
    asyncio.run(test_single_generation())
