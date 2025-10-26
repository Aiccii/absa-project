"""
LLM-Based ABSA using Ollama.
Uses a local LLM (e.g., deepseek-r1:1.5b) for aspect extraction and sentiment classification.
"""

import ollama
import json
import time
import pandas as pd
from typing import List
from src.base import ABSAAnalyzer, AspectSentiment


class LLMABSA(ABSAAnalyzer):
    """LLM-based ABSA using Ollama with structured prompting."""

    def __init__(self, model: str = "mistral:7b", max_retries: int = 3):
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

        # Craft prompt - using the working version
        prompt = f"""
    You are an Aspect-Based Sentiment Analysis assistant.
    You will be provided with a text and you need to output results based on the following requirements.
    Extract all aspects mentioned in the following text and determine
    whether each aspect is positive, negative, or neutral.
    For Each Text think about the meaning of the Aspect (what does this aspect talk about) and not the text itself.
    For each aspect, include a "confidence" value between a minimum of 0 and a maximum of 1 that reflects how certain you are of your answer.


    Return ONLY valid JSON:
    [
      {{"aspect": "<aspect_name>", "sentiment": "<positive|negative|neutral>", "confidence": <float between 0 and 1>}}
    ]

    Examples:
    Text: "The pizza was delicious but the service was terrible."
Output: [{{"aspect": "pizza", "sentiment": "positive", "confidence": 0.92}}, {{"aspect": "service", "sentiment": "negative", "confidence": 0.98}}]

Text: "The battery life is terrible but the camera is excellent."
Output: [{{"aspect": "battery life", "sentiment": "negative", "confidence": 0.9}}, {{"aspect": "camera", "sentiment": "positive", "confidence": 0.95}}]

Text: "The hotel room was spacious and clean, though the wifi was spotty."
Output: [{{"aspect": "room", "sentiment": "positive", "confidence": 0.82}}, {{"aspect": "cleanliness", "sentiment": "positive", "confidence": 0.91}}, {{"aspect": "wifi", "sentiment": "negative", "confidence": 0.67}}]

Text: "Amazing screen quality but the keyboard feels cheap."
Output: [{{"aspect": "screen", "sentiment": "positive", "confidence": 0.94}}, {{"aspect": "keyboard", "sentiment": "negative", "confidence": 0.78}}]

Text: "The restaurant has a nice ambiance, decent food, but slow service."
Output: [{{"aspect": "ambiance", "sentiment": "positive", "confidence": 0.73}}, {{"aspect": "food", "sentiment": "neutral", "confidence": 0.54}}, {{"aspect": "service", "sentiment": "negative", "confidence": 0.88}}]

Text: "Great price and fast shipping, product works as expected."
Output: [{{"aspect": "price", "sentiment": "positive", "confidence": 0.89}}, {{"aspect": "shipping", "sentiment": "positive", "confidence": 0.96}}, {{"aspect": "product", "sentiment": "positive", "confidence": 0.71}}]

Text: "The plot was confusing but the acting was superb."
Output: [{{"aspect": "plot", "sentiment": "negative", "confidence": 0.76}}, {{"aspect": "acting", "sentiment": "positive", "confidence": 0.93}}]

Text: "Comfortable seats, okay legroom, terrible food options."
Output: [{{"aspect": "seats", "sentiment": "positive", "confidence": 0.84}}, {{"aspect": "legroom", "sentiment": "neutral", "confidence": 0.48}}, {{"aspect": "food", "sentiment": "negative", "confidence": 0.92}}]

Text: "The app is user-friendly but crashes frequently."
Output: [{{"aspect": "user interface", "sentiment": "positive", "confidence": 0.79}}, {{"aspect": "stability", "sentiment": "negative", "confidence": 0.97}}]

Text: "Beautiful design, average performance, and excellent customer support."
Output: [{{"aspect": "design", "sentiment": "positive", "confidence": 0.87}}, {{"aspect": "performance", "sentiment": "neutral", "confidence": 0.61}}, {{"aspect": "customer support", "sentiment": "positive", "confidence": 0.95}}]

Text: "The book started slow but the ending was satisfying."
Output: [{{"aspect": "pacing", "sentiment": "negative", "confidence": 0.68}}, {{"aspect": "ending", "sentiment": "positive", "confidence": 0.83}}]

Text: "Noisy environment, friendly staff, and reasonable prices."
Output: [{{"aspect": "noise level", "sentiment": "negative", "confidence": 0.86}}, {{"aspect": "staff", "sentiment": "positive", "confidence": 0.91}}, {{"aspect": "prices", "sentiment": "positive", "confidence": 0.72}}]

    The above example is how you should return an output, you can learn how it can be done but use your own brain-power to decide what is what
    
    Confidence scores must vary between aspects depending on the certainty level.
    Do not repeat the same value for multiple aspects or texts.


    Now analyze this text and do not forget the requirements given:
    "{text}"
    """

        # Retry loop for robustness
        for attempt in range(self.max_retries):
            try:
                response = ollama.chat(
                    model=self.model,
                    messages=[{'role': 'user', 'content': prompt}],
                    options={"temperature": 0.3}
                )

                content = response["message"]["content"]

                # Extract JSON from response - find first [ and first ] after it
                start = content.find("[")
                if start == -1:
                    raise ValueError("No JSON array found in response")

                # Find the matching closing bracket
                end = content.find("]", start) + 1
                if end == 0:
                    raise ValueError("No closing bracket found in JSON response")

                json_str = content[start:end]

                # Clean up any extra whitespace or newlines within the JSON
                json_str = json_str.replace('\n', ' ').strip()

                json_data = json.loads(json_str)
                # print(json_data)

                # Convert to AspectSentiment objects
                results = []
                for item in json_data:
                    aspect = item.get('aspect', '').strip()
                    sentiment_raw = item.get('sentiment', 'neutral').lower()

                    # Clean sentiment: extract only 'positive', 'negative', or 'neutral'
                    if 'positive' in sentiment_raw:
                        sentiment = 'positive'
                    elif 'negative' in sentiment_raw:
                        sentiment = 'negative'
                    else:
                        sentiment = 'neutral'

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
                    print(f"⚠️ Error: {e}, retrying...")
                    time.sleep(1)
                else:
                    print(f"All {self.max_retries} attempts failed: {e}")
                    return []

        return []


if __name__ == "__main__":
    analyzer = LLMABSA()

    aspects = analyzer.analyze("Our agreed favorite is the orrechiete with sausage and chicken (usually the waiters are kind enough to split the dish in half so you get to sample both meats).")
    print(aspects)


    # Dataset source: Amazon reviews dataset from Kaggle
    # URL: https://www.kaggle.com/datasets/tarkkaanko/amazon
    # df = pd.read_csv('../data/amazon_reviews.csv')
    # test_texts = df['reviewText'].head(5)
    #
    # results = []
    #
    # for i, text in enumerate(test_texts):
    #     print(f"\nAnalyzing review {i}...")
    #     aspects = analyzer.analyze("Our agreed favorite is the orrechiete with sausage and chicken (usually the waiters are kind enough to split the dish in half so you get to sample both meats).")
    #     results.append({"review": text, "aspects": [a.__dict__ for a in aspects]})
    #
    # print(json.dumps(results, indent=2))
