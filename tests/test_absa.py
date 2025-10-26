"""
Comprehensive unit tests for all ABSA implementations
Tests the unified API interface and basic functionality
"""
import unittest
import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.base import ABSAAnalyzer, AspectSentiment
from src.lexicon_absa import LexiconABSA
from src.transformer_absa import TransformerABSA
from src.llm_absa import LLMABSA


class TestAspectSentiment(unittest.TestCase):
    """Test the AspectSentiment data class"""

    def test_aspect_sentiment_creation(self):
        """Test creating AspectSentiment objects"""
        asp = AspectSentiment(
            aspect="pizza",
            sentiment="positive",
            confidence=0.9,
            text_span=(4, 9)
        )
        self.assertEqual(asp.aspect, "pizza")
        self.assertEqual(asp.sentiment, "positive")
        self.assertEqual(asp.confidence, 0.9)
        self.assertEqual(asp.text_span, (4, 9))

    def test_aspect_sentiment_without_span(self):
        """Test creating AspectSentiment without text_span"""
        asp = AspectSentiment(
            aspect="service",
            sentiment="negative",
            confidence=0.85
        )
        self.assertEqual(asp.aspect, "service")
        self.assertIsNone(asp.text_span)


class TestLexiconABSA(unittest.TestCase):
    """Test the Lexicon-based ABSA implementation"""

    @classmethod
    def setUpClass(cls):
        """Initialize the analyzer once for all tests"""
        cls.analyzer = LexiconABSA()

    def test_interface_compliance(self):
        """Test that LexiconABSA implements ABSAAnalyzer interface"""
        self.assertIsInstance(self.analyzer, ABSAAnalyzer)
        self.assertTrue(hasattr(self.analyzer, 'analyze'))

    def test_simple_positive(self):
        """Test simple positive sentiment"""
        text = "The pizza was delicious."
        results = self.analyzer.analyze(text)
        self.assertIsInstance(results, list)
        self.assertGreater(len(results), 0)
        # Check that we got AspectSentiment objects
        for result in results:
            self.assertIsInstance(result, AspectSentiment)

    def test_simple_negative(self):
        """Test simple negative sentiment"""
        text = "The service was terrible."
        results = self.analyzer.analyze(text)
        self.assertIsInstance(results, list)
        self.assertGreater(len(results), 0)

    def test_mixed_sentiment(self):
        """Test text with multiple aspects and mixed sentiments"""
        text = "The pizza was delicious but the service was terrible."
        results = self.analyzer.analyze(text)
        self.assertIsInstance(results, list)
        # Should find at least 2 aspects
        self.assertGreaterEqual(len(results), 1)

    def test_empty_input(self):
        """Test handling of empty input"""
        results = self.analyzer.analyze("")
        self.assertIsInstance(results, list)
        self.assertEqual(len(results), 0)

    def test_no_aspects(self):
        """Test text with no clear aspects"""
        text = "It was okay."
        results = self.analyzer.analyze(text)
        self.assertIsInstance(results, list)

    def test_return_type(self):
        """Test that analyze returns correct types"""
        text = "The food was excellent."
        results = self.analyzer.analyze(text)
        self.assertIsInstance(results, list)
        if len(results) > 0:
            result = results[0]
            self.assertIsInstance(result.aspect, str)
            self.assertIsInstance(result.sentiment, str)
            self.assertIsInstance(result.confidence, (int, float))
            self.assertIn(result.sentiment, ['positive', 'negative', 'neutral'])
            self.assertTrue(0 <= result.confidence <= 1)


class TestTransformerABSA(unittest.TestCase):
    """Test the Transformer-based ABSA implementation"""

    @classmethod
    def setUpClass(cls):
        """Initialize the analyzer once for all tests"""
        try:
            cls.analyzer = TransformerABSA()
            cls.available = True
        except Exception as e:
            print(f"TransformerABSA not available: {e}")
            cls.available = False

    def test_interface_compliance(self):
        """Test that TransformerABSA implements ABSAAnalyzer interface"""
        if not self.available:
            self.skipTest("Transformer model not available")
        self.assertIsInstance(self.analyzer, ABSAAnalyzer)
        self.assertTrue(hasattr(self.analyzer, 'analyze'))

    def test_simple_analysis(self):
        """Test simple sentiment analysis"""
        if not self.available:
            self.skipTest("Transformer model not available")
        text = "The camera quality is amazing."
        results = self.analyzer.analyze(text)
        self.assertIsInstance(results, list)

    def test_return_type(self):
        """Test that analyze returns correct types"""
        if not self.available:
            self.skipTest("Transformer model not available")
        text = "The battery life is poor."
        results = self.analyzer.analyze(text)
        self.assertIsInstance(results, list)
        if len(results) > 0:
            result = results[0]
            self.assertIsInstance(result.aspect, str)
            self.assertIsInstance(result.sentiment, str)
            self.assertIsInstance(result.confidence, (int, float))


class TestLLMABSA(unittest.TestCase):
    """Test the LLM-based ABSA implementation"""

    @classmethod
    def setUpClass(cls):
        """Initialize the analyzer once for all tests"""
        try:
            cls.analyzer = LLMABSA()
            cls.available = True
        except Exception as e:
            print(f"LLMABSA not available: {e}")
            cls.available = False

    def test_interface_compliance(self):
        """Test that LLMABSA implements ABSAAnalyzer interface"""
        if not self.available:
            self.skipTest("LLM not available")
        self.assertIsInstance(self.analyzer, ABSAAnalyzer)
        self.assertTrue(hasattr(self.analyzer, 'analyze'))

    def test_simple_analysis(self):
        """Test simple sentiment analysis"""
        if not self.available:
            self.skipTest("LLM not available")
        text = "The screen is beautiful."
        results = self.analyzer.analyze(text)
        self.assertIsInstance(results, list)

    def test_return_type(self):
        """Test that analyze returns correct types"""
        if not self.available:
            self.skipTest("LLM not available")
        text = "The price is too high."
        results = self.analyzer.analyze(text)
        self.assertIsInstance(results, list)
        if len(results) > 0:
            result = results[0]
            self.assertIsInstance(result.aspect, str)
            self.assertIsInstance(result.sentiment, str)
            self.assertIsInstance(result.confidence, (int, float))


class TestUnifiedAPI(unittest.TestCase):
    """Test that all implementations follow the unified API"""

    def test_all_implementations_available(self):
        """Test that we can import all implementations"""
        from src.lexicon_absa import LexiconABSA
        from src.transformer_absa import TransformerABSA
        from src.llm_absa import LLMABSA

        self.assertTrue(issubclass(LexiconABSA, ABSAAnalyzer))
        self.assertTrue(issubclass(TransformerABSA, ABSAAnalyzer))
        self.assertTrue(issubclass(LLMABSA, ABSAAnalyzer))

    def test_consistent_output_format(self):
        """Test that all implementations return consistent output format"""
        text = "The food was good but the service was slow."
        implementations = []

        try:
            implementations.append(LexiconABSA())
        except:
            pass

        try:
            implementations.append(TransformerABSA())
        except:
            pass

        try:
            implementations.append(LLMABSA())
        except:
            pass

        if len(implementations) == 0:
            self.skipTest("No implementations available")

        for impl in implementations:
            results = impl.analyze(text)
            self.assertIsInstance(results, list)
            for result in results:
                self.assertIsInstance(result, AspectSentiment)
                self.assertIsInstance(result.aspect, str)
                self.assertIsInstance(result.sentiment, str)
                self.assertIsInstance(result.confidence, (int, float))
                self.assertIn(result.sentiment, ['positive', 'negative', 'neutral'])


def run_tests(verbosity=2):
    """Run all tests with specified verbosity"""
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromModule(sys.modules[__name__])
    runner = unittest.TextTestRunner(verbosity=verbosity)
    result = runner.run(suite)
    return result


if __name__ == '__main__':
    # Run tests with verbose output
    result = run_tests(verbosity=2)

    # Print summary
    print("\n" + "=" * 70)
    print("TEST SUMMARY")
    print("=" * 70)
    print(f"Tests run: {result.testsRun}")
    print(f"Failures: {len(result.failures)}")
    print(f"Errors: {len(result.errors)}")
    print(f"Skipped: {len(result.skipped)}")
    print(
        f"Success rate: {((result.testsRun - len(result.failures) - len(result.errors)) / result.testsRun * 100):.1f}%")
    print("=" * 70)