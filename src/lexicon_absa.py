"""
Lexicon-based Aspect-Based Sentiment Analysis (ABSA)
----------------------------------------------------

Implements a rule-based ABSA system using:
- spaCy for linguistic preprocessing (tokenization, POS tagging, dependency parsing)
- VADER sentiment lexicon for polarity scoring

Pipeline:
1. Parse the text with spaCy
2. Extract aspects (nouns/noun chunks)
3. Identify opinion words (adjectives or verbs) linked to aspects
4. Compute sentiment polarity using VADER
5. Handle negations (flip polarity if negated)
6. Return AspectSentiment objects for each aspect
"""

from typing import List, Optional
import spacy
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from src.base import ABSAAnalyzer, AspectSentiment


class LexiconABSA(ABSAAnalyzer):
    """Lexicon-based ABSA implementation."""

    def __init__(self, model_name: str = "en_core_web_sm"):
        """
        Initialize spaCy pipeline and sentiment analyzer.
        Args:
            model_name: Name of the spaCy model to load.
        """
        self.nlp = spacy.load(model_name)
        self.lexicon = SentimentIntensityAnalyzer()

    # ----------------------------------------------------------
    # === 1. HELPER FUNCTIONS ===
    # ----------------------------------------------------------

    def _is_negated(self, token) -> bool:
        """
        Check if a token (typically adjective/verb) is negated.
        Looks for dependency children like 'not', "n't".
        """
        for child in token.children:
            if child.dep_ == "neg":
                return True
        return False

    def _get_sentiment_score(self, word: str, negated: bool = False) -> float:
        """
        Compute sentiment score using VADER.
        If negated, flip the polarity.
        """
        score = self.lexicon.polarity_scores(word)["compound"]
        if negated:
            score *= -1
        return score

    def _score_to_label(self, score: float) -> str:
        """
        Map continuous sentiment score to discrete label.
        """
        if score > 0.05:
            return "positive"
        elif score < -0.05:
            return "negative"
        else:
            return "neutral"

    # ----------------------------------------------------------
    # === 2. MAIN ANALYSIS METHOD ===
    # ----------------------------------------------------------

    def analyze(self, text: str) -> List[AspectSentiment]:
        """
        Analyze text to extract aspect-sentiment pairs.
        """
        if not text or not text.strip():
            raise ValueError("Input text cannot be empty.")

        doc = self.nlp(text)
        results: List[AspectSentiment] = []

        # Step 1: Extract candidate aspects (noun chunks or standalone nouns)
        aspects = [chunk.root for chunk in doc.noun_chunks if chunk.root.pos_ == "NOUN"]
        if not aspects:
            aspects = [token for token in doc if token.pos_ == "NOUN"]

        # Step 2: For each aspect, find related opinion words
        for aspect in aspects:
            opinion_words = []
            opinion_scores = []

            # 2.1 Check adjectival modifiers (e.g., "delicious pizza")
            for child in aspect.children:
                if child.dep_ == "amod" and child.pos_ == "ADJ":
                    neg = self._is_negated(child)
                    score = self._get_sentiment_score(child.text, negated=neg)
                    opinion_words.append(child.text)
                    opinion_scores.append(score)

            # 2.2 Check verbs/adjectives governing the aspect (e.g., "pizza was amazing")
            if aspect.dep_ in ("nsubj", "dobj") and aspect.head.pos_ in ("ADJ", "VERB"):
                head = aspect.head
                neg = self._is_negated(head)
                score = self._get_sentiment_score(head.text, negated=neg)
                opinion_words.append(head.text)
                opinion_scores.append(score)

            # 2.3 Fallback: look nearby (±3 tokens) for adjectives if no opinions found
            if not opinion_words:
                for token in doc:
                    if token.pos_ == "ADJ" and abs(token.i - aspect.i) <= 3:
                        neg = self._is_negated(token)
                        score = self._get_sentiment_score(token.text, negated=neg)
                        opinion_words.append(token.text)
                        opinion_scores.append(score)

            # Step 3: Aggregate sentiment if multiple opinion words
            if opinion_scores:
                avg_score = sum(opinion_scores) / len(opinion_scores)
                label = self._score_to_label(avg_score)
                confidence = min(1.0, abs(avg_score))  # use |score| as proxy
            else:
                # If no opinion found, mark as neutral with low confidence
                label = "neutral"
                confidence = 0.2

            # Step 4: Create AspectSentiment object
            result = AspectSentiment(
                aspect=aspect.text,
                sentiment=label,
                confidence=confidence,
                text_span=(aspect.idx, aspect.idx + len(aspect.text)),
                opinion_words=opinion_words or None
            )
            results.append(result)

        return results

    # ----------------------------------------------------------
    # === 3. OPTIONAL: BATCH PROCESSING ===
    # ----------------------------------------------------------

    def analyze_batch(self, texts: List[str]) -> List[List[AspectSentiment]]:
        """
        Efficiently process multiple texts by reusing spaCy's nlp.pipe.
        """
        results = []
        for doc in self.nlp.pipe(texts):
            doc_results = []
            aspects = [chunk.root for chunk in doc.noun_chunks if chunk.root.pos_ == "NOUN"]
            if not aspects:
                aspects = [token for token in doc if token.pos_ == "NOUN"]
            for aspect in aspects:
                # Similar logic as in analyze()
                opinion_words = []
                opinion_scores = []
                for child in aspect.children:
                    if child.dep_ == "amod" and child.pos_ == "ADJ":
                        neg = self._is_negated(child)
                        score = self._get_sentiment_score(child.text, neg)
                        opinion_words.append(child.text)
                        opinion_scores.append(score)
                if aspect.dep_ in ("nsubj", "dobj") and aspect.head.pos_ in ("ADJ", "VERB"):
                    head = aspect.head
                    neg = self._is_negated(head)
                    score = self._get_sentiment_score(head.text, neg)
                    opinion_words.append(head.text)
                    opinion_scores.append(score)
                if not opinion_words:
                    for token in doc:
                        if token.pos_ == "ADJ" and abs(token.i - aspect.i) <= 3:
                            neg = self._is_negated(token)
                            score = self._get_sentiment_score(token.text, neg)
                            opinion_words.append(token.text)
                            opinion_scores.append(score)
                if opinion_scores:
                    avg_score = sum(opinion_scores) / len(opinion_scores)
                    label = self._score_to_label(avg_score)
                    confidence = min(1.0, abs(avg_score))
                else:
                    label = "neutral"
                    confidence = 0.2
                doc_results.append(
                    AspectSentiment(
                        aspect=aspect.text,
                        sentiment=label,
                        confidence=confidence,
                        text_span=(aspect.idx, aspect.idx + len(aspect.text)),
                        opinion_words=opinion_words or None
                    )
                )
            results.append(doc_results)
        return results
