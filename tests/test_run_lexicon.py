from src.lexicon_absa import LexiconABSA

analyzer = LexiconABSA()

# Test
text = "The pizza was delicious but the service was terrible."
results = analyzer.analyze(text)

for r in results:
    print(f"Aspect: {r.aspect}")
    print(f"Sentiment: {r.sentiment}")
    print(f"Confidence: {r.confidence:.2f}")
    print(f"Text span: {r.text_span}")
    print()



