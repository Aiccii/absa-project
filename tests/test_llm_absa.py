from src.llm_absa import LLMABSA

def run_tests():
    analyzer = LLMABSA()

    test_cases = {
        "Simple cases": [
            "The camera is excellent.",
            "The laptop is bad.",
            "The service was average."
        ],
        "Complex cases": [
            "The food was amazing but the waiter was unfriendly.",
            "The phone has a great display but poor battery life.",
            "The hotel was clean, comfortable, but very noisy at night."
        ],
        "Edge cases": [
            "Oh yes, the update definitely made it faster... not.",
            "I thought the coffee would be good, but it’s just coffee.",
            "The car looks nice, if you ignore the constant breakdowns."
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
