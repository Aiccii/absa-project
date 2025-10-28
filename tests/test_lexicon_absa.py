from src.lexicon_absa import LexiconABSA

def run_tests():
    analyzer = LexiconABSA()

    test_cases = {
        "Simple cases": [
            "The pizza was tasty.",
            "The service was bad.",
            "The movie was fine."
        ],
        "Complex cases": [
            "The laptop runs well but the keyboard feels cheap.",
            "The restaurant had excellent food but slow service.",
            "The flight was comfortable, though the staff seemed tired."
        ],
        "Edge cases": [
            "Sure, the phone is great if you like waiting hours for it to charge.",
            "The price seemed fair, but I expected better quality.",
            "It was supposed to be amazing, but I felt nothing."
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
