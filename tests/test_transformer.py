from src.transformer_absa import TransformerABSA

def run_tests():
    analyzer = TransformerABSA()

    test_cases = {
        "Simple cases": [
            "The phone is great.",
            "The food was bad.",
            "The service is okay."
        ],
        "Complex cases": [
            "The screen is bright but the battery drains fast.",
            "The pizza was tasty, yet the waiter was rude.",
            "The laptop runs smoothly, but the fan is noisy and the keyboard feels cheap."
        ],
        "Edge cases": [
            "Oh sure, the delivery was on time... for once.",
            "I expected the restaurant to be good, but it just exists.",
            "Nothing special about the hotel, though the price made it seem fancy."
        ]
    }

    for category, texts in test_cases.items():
        print(f"\n--- {category} ---")
        for text in texts:
            print(f"\nText: {text}")
            try:
                results = analyzer.analyze(text)
                if not results:
                    print("  No aspects detected.")
                for r in results:
                    print(f"{r.aspect}: {r.sentiment.upper()} ({r.confidence:.2%}) -- Position In Text: ({r.text_span})")
            except Exception as e:
                print(f"  Error: {e}")

if __name__ == "__main__":
    run_tests()
