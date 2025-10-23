
#  @dataclass: Automatically creates __init__, stores data cleanly
# ABC and @abstractmethod: Forces subclasses to implement analyze()
# AspectSentiment: Standard format for ALL implementations to return
# Validation in __post_init__: Catches errors early
"""
Base classes and interfaces for ABSA implementations.
All concrete implementations must inherit from ABSAAnalyzer.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Optional, Tuple


@dataclass
class AspectSentiment:
    """
    Data class representing an aspect-sentiment pair.

    Attributes:
        aspect (str): The aspect/feature mentioned in the text
        sentiment (str): Sentiment label - 'positive', 'negative', or 'neutral'
        confidence (float): Confidence score between 0.0 and 1.0
        text_span (Optional[Tuple[int, int]]): Start and end position in original text
        opinion_words (Optional[List[str]]): Words expressing the sentiment
    """
    aspect: str
    sentiment: str  # 'positive', 'negative', 'neutral'
    confidence: float  # 0.0 to 1.0
    text_span: Optional[Tuple[int, int]] = None
    opinion_words: Optional[List[str]] = None

    def __post_init__(self):
        """Validate the data after initialization."""
        # Normalize sentiment to lowercase
        self.sentiment = self.sentiment.lower()

        # Validate sentiment value
        valid_sentiments = {'positive', 'negative', 'neutral'}
        if self.sentiment not in valid_sentiments:
            raise ValueError(f"Sentiment must be one of {valid_sentiments}, got '{self.sentiment}'")

        # Validate confidence
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"Confidence must be between 0.0 and 1.0, got {self.confidence}")

    def __repr__(self):
        """String representation for debugging."""
        return f"AspectSentiment(aspect='{self.aspect}', sentiment='{self.sentiment}', confidence={self.confidence:.2f})"


class ABSAAnalyzer(ABC):
    """
    Abstract base class for all ABSA implementations.
    All concrete analyzers must inherit from this class and implement the analyze method.
    """

    @abstractmethod
    def analyze(self, text: str) -> List[AspectSentiment]:
        """
        Analyze text and extract aspect-sentiment pairs.

        Args:
            text (str): Input text to analyze

        Returns:
            List[AspectSentiment]: List of aspect-sentiment pairs found in the text

        Raises:
            ValueError: If text is empty or invalid
        """
        raise NotImplementedError("Subclasses must implement the analyze method")

    def analyze_batch(self, texts: List[str]) -> List[List[AspectSentiment]]:
        """
        Analyze multiple texts. Default implementation calls analyze() for each text.
        Subclasses can override for more efficient batch processing.

        Args:
            texts (List[str]): List of input texts to analyze

        Returns:
            List[List[AspectSentiment]]: List of results for each input text
        """
        return [self.analyze(text) for text in texts]

    def __repr__(self):
        """String representation."""
        return f"{self.__class__.__name__}()"


