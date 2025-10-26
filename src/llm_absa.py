"""
LLM-Based ABSA using Ollama.
Uses a local LLM (e.g., deepseek-r1:1.5b) for aspect extraction and sentiment classification.
"""

import ollama
import json
import time
from typing import List
from src.base import ABSAAnalyzer, AspectSentiment


class LLMABSA(ABSAAnalyzer):
    """LLM-based ABSA using Ollama with structured prompting."""

    def __init__(self, model: str = "deepseek-r1:1.5b", max_retries: int = 3):
        """
        Initialize LLM-based ABSA analyzer.

        Args:
            model: Ollama model name to use
            max_retries: Number of retry attempts if LLM fails
        """
        self.model = model
        self.max_retries = max_retries

        # Verify Ollama is running
        try:
            ollama.list()
            print(f"LLMABSA loaded with model: {model}")
        except Exception as e:
            raise RuntimeError(f"Ollama not running or not accessible: {e}")

    def analyze(self, text: str) -> List[AspectSentiment]:
        """Extract aspects and classify sentiment using LLM."""
        if not text or not text.strip():
            raise ValueError("Input text cannot be empty")

        # Craft prompt with few-shot examples
        prompt = f"""You are an Aspect-Based Sentiment Analysis assistant.
Extract all aspects mentioned in the text and determine sentiment (positive, negative, or neutral) for each.

Return ONLY valid JSON array format:
[
  {{"aspect": "aspect_name", "sentiment": "positive|negative|neutral", "confidence": 0.95}}
]

Examples:
Text: "The pizza was delicious but the service was terrible."
Output: [{{"aspect": "pizza", "sentiment": "positive", "confidence": 0.9}}, {{"aspect": "service", "sentiment": "negative", "confidence": 0.95}}]

Text: "The battery life is terrible but the camera is excellent."
Output: [{{"aspect": "battery life", "sentiment": "negative", "confidence": 0.9}}, {{"aspect": "camera", "sentiment": "positive", "confidence": 0.95}}]

Now analyze this text:
"{text}"

Return ONLY the JSON array, nothing else."""

        # Retry loop for robustness
        for attempt in range(self.max_retries):
            try:
                response = ollama.chat(
                    model=self.model,
                    messages=[{'role': 'user', 'content': prompt}],
                    options={"temperature": 0}
                )

                content = response["message"]["content"]

                # Extract JSON from response
                start = content.find("[")
                end = content.rfind("]") + 1

                if start == -1 or end == 0:
                    raise ValueError("No JSON array found in response")

                json_data = json.loads(content[start:end])

                # Convert to AspectSentiment objects
                results = []
                for item in json_data:
                    aspect = item.get('aspect', '').strip()
                    sentiment = item.get('sentiment', 'neutral').lower()
                    confidence = float(item.get('confidence', 0.5))

                    if not aspect:
                        continue

                    # Find aspect position in text
                    aspect_start = text.lower().find(aspect.lower())
                    text_span = (aspect_start, aspect_start + len(aspect)) if aspect_start != -1 else None

                    results.append(AspectSentiment(
                        aspect=aspect,
                        sentiment=sentiment,
                        confidence=confidence,
                        text_span=text_span,
                        opinion_words=None
                    ))

                return results

            except Exception as e:
                if attempt < self.max_retries - 1:
                    print(f"Attempt {attempt + 1} failed: {e}, retrying...")
                    time.sleep(1)
                else:
                    print(f"All {self.max_retries} attempts failed: {e}")
                    return []

        return []


if __name__ == "__main__":
    analyzer = LLMABSA()

    test_texts = [
        "The pizza was delicious but the service was terrible.",
        "The battery life is terrible but the camera is excellent.",
        "The bed is comfy but it's not worth it for the price."
    ]

    for text in test_texts:
        print(f"\nText: {text}")
        results = analyzer.analyze(text)
        for r in results:
            print(f"  → {r.aspect}: {r.sentiment.upper()} ({r.confidence:.2%})")
