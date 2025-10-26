
"""

Transformer-Based ABSA using HuggingFace Inference API.
Uses yangheng/deberta-v3-base-absa-v1.1 for sentiment classification.


Citation for the model used
@inproceedings{YangCL23PyABSA,
  author       = {Heng Yang and Chen Zhang and Ke Li},
  title        = {PyABSA: {A} Modularized Framework for Reproducible Aspect-based Sentiment Analysis},
  booktitle    = {Proceedings of the 32nd {ACM} International Conference on Information and Knowledge Management, {CIKM} 2023},
  pages        = {5117--5122},
  publisher    = {{ACM}},
  year         = {2023},
  doi          = {10.1145/3583780.3614752}
}

@inproceedings{YangL24LCF/LCA,
  author       = {Heng Yang and
                  Ke Li},
  editor       = {Yvette Graham and
                  Matthew Purver},
  title        = {Modeling Aspect Sentiment Coherency via Local Sentiment Aggregation},
  booktitle    = {Findings of the Association for Computational Linguistics: {EACL}
                  2024, St. Julian's, Malta, March 17-22, 2024},
  pages        = {182--195},
  publisher    = {Association for Computational Linguistics},
  year         = {2024},
  url          = {https://aclanthology.org/2024.findings-eacl.13},
  timestamp    = {Tue, 23 Jul 2024 08:21:59 +0200},
  biburl       = {https://dblp.org/rec/conf/eacl/YangL24.bib},
  bibsource    = {dblp computer science bibliography, https://dblp.org}
}
"""


import os
from huggingface_hub import InferenceClient
from dotenv import load_dotenv
import spacy
from typing import List
try:
    from src.base import ABSAAnalyzer, AspectSentiment
except ModuleNotFoundError:
    from base import ABSAAnalyzer, AspectSentiment

load_dotenv()


class TransformerABSA(ABSAAnalyzer):
    """Transformer-based ABSA using HuggingFace Inference API."""

    def __init__(self, model: str = "yangheng/deberta-v3-base-absa-v1.1"):
        """Initialize HuggingFace client and spaCy for aspect extraction."""
        self.client = InferenceClient(
            provider="hf-inference",
            api_key=os.environ.get("HUGGING_API")
        )
        self.model = model
        self.nlp = spacy.load("en_core_web_sm")
        print(f"TransformerABSA loaded with HuggingFace API")

    def analyze(self, text: str) -> List[AspectSentiment]:
        """Extract aspects and classify sentiment for each."""
        if not text or not text.strip():
            raise ValueError("Input text cannot be empty")

        # Extract aspects using spaCy (noun chunks)
        doc = self.nlp(text)

        # Filter out pronouns and non-meaningful aspects
        invalid_aspects = {'i', 'you', 'he', 'she', 'it', 'we', 'they', 'them', 'him', 'her',
                          'which', 'that', 'this', 'these', 'those', 'what', 'whatever',
                          'who', 'whom', 'whose', 'anyone', 'someone', 'everyone', 'nothing',
                          'something', 'anything', 'everything'}

        aspects = []
        for chunk in doc.noun_chunks:
            # Get the root word of the chunk
            chunk_text = chunk.text.strip()
            chunk_lower = chunk_text.lower()

            # Skip if it's a pronoun or invalid aspect
            if chunk_lower in invalid_aspects:
                continue

            # Skip single-word pronouns based on POS tag
            if len(chunk) == 1 and chunk[0].pos_ == "PRON":
                continue

            aspects.append(chunk_text)

        # Remove duplicates while preserving order
        aspects = list(dict.fromkeys(aspects))

        if not aspects:
            return []

        results = []
        for aspect in aspects:
            # Format input: "text [SEP] aspect" as expected by the model
            model_input = f"{text} [SEP] {aspect}"

            # Call HuggingFace API
            prediction = self.client.text_classification(
                model_input,
                model=self.model
            )

            # Extract prediction (returns a list, take first item)
            pred = prediction[0] if isinstance(prediction, list) else prediction

            # Map label to sentiment
            label = pred['label'].lower()
            if 'pos' in label:
                sentiment = 'positive'
            elif 'neg' in label:
                sentiment = 'negative'
            else:
                sentiment = 'neutral'

            # Find aspect position in text
            aspect_start = text.lower().find(aspect.lower())
            text_span = (aspect_start, aspect_start + len(aspect)) if aspect_start != -1 else None

            results.append(AspectSentiment(
                aspect=aspect,
                sentiment=sentiment,
                confidence=pred['score'],
                text_span=text_span,
                opinion_words=None
            ))

        return results


# simple test
if __name__ == "__main__":
    analyzer = TransformerABSA()

    test_texts = [
        "The car is nice, but the tires are loud",
        "The battery life is terrible but the camera is excellent.",
        "The pizza was delicious but the service was slow."
    ]

    for text in test_texts:
        print(f"\nText: {text}")
        results = analyzer.analyze(text)
        for r in results:
            print(f"  → {r.aspect}: {r.sentiment.upper()} ({r.confidence:.2%})")
