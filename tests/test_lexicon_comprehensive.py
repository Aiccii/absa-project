"""
Comprehensive test for Lexicon-based ABSA
Tests on various sample types and with test_samples.json
"""

import json
from pathlib import Path
from src.lexicon_absa import LexiconABSA


def print_separator(char="=", length=80):
    """Print a separator line"""
    print(char * length)


def print_result(result):
    """Pretty print a single AspectSentiment result"""
    emoji = "😊" if result.sentiment == "positive" else "😞" if result.sentiment == "negative" else "😐"
    print(f"  {emoji} Aspect: '{result.aspect}'")
    print(f"     Sentiment: {result.sentiment}")
    print(f"     Confidence: {result.confidence:.2f}")
    if result.text_span:
        print(f"     Position: {result.text_span}")


def test_basic_cases():
    """Test basic functionality with simple examples"""
    print_separator()
    print("TEST 1: BASIC CASES")
    print_separator()

    analyzer = LexiconABSA()

    test_cases = [
        "The pizza was delicious.",
        "The service was terrible.",
        "The atmosphere was pleasant.",
        "The screen is bright and clear.",
        "Battery life is disappointing.",
    ]

    for i, text in enumerate(test_cases, 1):
        print(f"\n{i}. Text: \"{text}\"")
        try:
            results = analyzer.analyze(text)
            if results:
                for result in results:
                    print_result(result)
            else:
                print("  ⚠️  No aspects found")
        except Exception as e:
            print(f"  ❌ ERROR: {e}")


def test_complex_cases():
    """Test more complex scenarios"""
    print("\n")
    print_separator()
    print("TEST 2: COMPLEX CASES (Multiple Aspects, Mixed Sentiment)")
    print_separator()

    analyzer = LexiconABSA()

    complex_texts = [
        "The pizza was delicious but the service was terrible.",
        "Great food and friendly staff, though the prices are high.",
        "The battery lasts forever but the screen is too dim.",
        "Fast service and delicious food, but the portions were tiny.",
    ]

    for i, text in enumerate(complex_texts, 1):
        print(f"\n{i}. Text: \"{text}\"")
        try:
            results = analyzer.analyze(text)
            print(f"  Found {len(results)} aspect(s):")
            for result in results:
                print_result(result)
        except Exception as e:
            print(f"  ❌ ERROR: {e}")


def test_edge_cases():
    """Test edge cases and challenging scenarios"""
    print("\n")
    print_separator()
    print("TEST 3: EDGE CASES (Negation, Neutral, Short Texts)")
    print_separator()

    analyzer = LexiconABSA()

    edge_cases = [
        "The battery is not bad.",  # Negation
        "The screen is okay.",  # Neutral
        "Not impressed with the camera.",  # Negation at start
        "The food was average.",  # Neutral
        "I love everything about it!",  # Implicit aspect
        "",  # Empty text
    ]

    for i, text in enumerate(edge_cases, 1):
        print(f"\n{i}. Text: \"{text if text else '(empty)'}\"")
        try:
            results = analyzer.analyze(text)
            if results:
                print(f"  Found {len(results)} aspect(s):")
                for result in results:
                    print_result(result)
            else:
                print("  ⚠️  No aspects found (expected for some cases)")
        except Exception as e:
            print(f"  ❌ ERROR: {e}")


def test_with_json_samples():
    """Test with actual test_samples.json data"""
    print("\n")
    print_separator()
    print("TEST 4: EVALUATION ON test_samples.json")
    print_separator()

    # Try to load test samples
    json_path = Path('data/test_samples.json')
    if not json_path.exists():
        print("⚠️  test_samples.json not found. Skipping this test.")
        return

    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
        samples = data.get('test_samples', [])

    if not samples:
        print("⚠️  No samples found in test_samples.json")
        return

    analyzer = LexiconABSA()

    total = 0
    correct_aspects = 0
    correct_sentiments = 0

    print(f"\nTesting on {len(samples)} samples...\n")

    # Test first 10 samples in detail
    for i, sample in enumerate(samples[:10], 1):
        text = sample['text']
        ground_truth = sample.get('ground_truth', [])

        print(f"{i}. Text: \"{text}\"")

        # Show ground truth
        print("   🎯 Ground Truth:")
        for gt in ground_truth:
            emoji = "😊" if gt['sentiment'] == "positive" else "😞" if gt['sentiment'] == "negative" else "😐"
            print(f"      {emoji} {gt['aspect']}: {gt['sentiment']}")

        # Get predictions
        try:
            predictions = analyzer.analyze(text)
            print("   🔮 Predictions:")
            if predictions:
                for pred in predictions:
                    print_result(pred)
            else:
                print("      ⚠️  No aspects found")

            # Compare with ground truth
            for gt in ground_truth:
                total += 1
                gt_aspect = gt['aspect'].lower()
                gt_sentiment = gt['sentiment'].lower()

                # Find matching prediction
                matched = False
                for pred in predictions:
                    if gt_aspect in pred.aspect.lower() or pred.aspect.lower() in gt_aspect:
                        correct_aspects += 1
                        matched = True
                        if pred.sentiment.lower() == gt_sentiment:
                            correct_sentiments += 1
                        break

                if not matched:
                    print(f"      ❌ Missed aspect: {gt_aspect}")

        except Exception as e:
            print(f"   ❌ ERROR: {e}")

        print()

    # Summary statistics
    print_separator("=")
    print("EVALUATION SUMMARY")
    print_separator("=")

    if total > 0:
        aspect_accuracy = (correct_aspects / total) * 100
        sentiment_accuracy = (correct_sentiments / total) * 100

        print(f"\n📊 Results on first 10 samples:")
        print(f"   Total ground truth aspects: {total}")
        print(f"   Correctly detected aspects: {correct_aspects} ({aspect_accuracy:.1f}%)")
        print(f"   Correct sentiment classifications: {correct_sentiments} ({sentiment_accuracy:.1f}%)")

        # Visual bar
        print(f"\n   Aspect Detection:     ", end="")
        print("█" * int(aspect_accuracy / 5) + "░" * (20 - int(aspect_accuracy / 5)), end="")
        print(f" {aspect_accuracy:.1f}%")

        print(f"   Sentiment Classification: ", end="")
        print("█" * int(sentiment_accuracy / 5) + "░" * (20 - int(sentiment_accuracy / 5)), end="")
        print(f" {sentiment_accuracy:.1f}%")
    else:
        print("⚠️  No ground truth data to evaluate against")


def test_performance():
    """Test speed performance"""
    print("\n")
    print_separator()
    print("TEST 5: PERFORMANCE (Speed Test)")
    print_separator()

    import time

    analyzer = LexiconABSA()

    test_texts = [
                     "The pizza was delicious but the service was terrible.",
                     "Great food and friendly staff.",
                     "The battery lasts forever but the screen is too dim.",
                 ] * 10  # 30 samples

    print(f"\nAnalyzing {len(test_texts)} samples...\n")

    start_time = time.time()
    results_count = 0

    for text in test_texts:
        results = analyzer.analyze(text)
        results_count += len(results)

    elapsed_time = time.time() - start_time
    avg_time = elapsed_time / len(test_texts)

    print(f"✅ Completed!")
    print(f"   Total time: {elapsed_time:.3f} seconds")
    print(f"   Average time per text: {avg_time * 1000:.2f} ms")
    print(f"   Throughput: {len(test_texts) / elapsed_time:.1f} texts/second")
    print(f"   Total aspects extracted: {results_count}")


def main():
    """Run all tests"""
    print("\n")
    print_separator("=")
    print(" " * 20 + "LEXICON ABSA - COMPREHENSIVE TEST")
    print_separator("=")

    try:
        # Run all test suites
        test_basic_cases()
        test_complex_cases()
        test_edge_cases()
        test_with_json_samples()
        test_performance()

        # Final summary
        print("\n")
        print_separator("=")
        print("✅ ALL TESTS COMPLETED!")
        print_separator("=")
        print("\nWhat to check:")
        print("  1. Are aspects correctly identified?")
        print("  2. Are sentiments accurate?")
        print("  3. Does negation handling work? (e.g., 'not bad' → positive)")
        print("  4. Is performance acceptable? (should be <50ms per text)")
        print("\n")

    except Exception as e:
        print(f"\n❌ TEST SUITE FAILED: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
