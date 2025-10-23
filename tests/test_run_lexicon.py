import json
from src.lexicon_absa import LexiconABSA

def load_samples(path="data/test_samples.json"):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data["test_samples"]

def evaluate_lexicon_absa():
    analyzer = LexiconABSA()
    samples = load_samples()

    total, correct = 0, 0

    for sample in samples:
        text = sample["text"]
        ground_truth = sample["ground_truth"]
        predicted = analyzer.analyze(text)

        print(f"\n📝 Text: {text}")
        print(f"  Ground truth: {ground_truth}")
        print(f"  Predicted: {[p.__dict__ for p in predicted]}")

        # Simple accuracy measure: count matching sentiment labels per aspect
        for gt in ground_truth:
            gt_aspect = gt["aspect"].lower()
            gt_sentiment = gt["sentiment"].lower()

            # Find best matching prediction for that aspect
            pred = next((p for p in predicted if gt_aspect in p.aspect.lower()), None)
            if pred:
                total += 1
                if pred.sentiment == gt_sentiment:
                    correct += 1

    acc = (correct / total * 100) if total > 0 else 0
    print(f"\n✅ Accuracy: {acc:.1f}% ({correct}/{total} correct)")

if __name__ == "__main__":
    evaluate_lexicon_absa()
