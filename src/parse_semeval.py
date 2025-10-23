"""
SemEval ABSA Dataset Parser
Converts SemEval-2014 Task 4 XML format to project JSON format

Usage:
    python parse_semeval.py Restaurants_Train.xml data/semeval_samples.json --max-samples 100
"""

import xml.etree.ElementTree as ET
import json
import argparse
from collections import Counter
from typing import List, Dict


def classify_difficulty(num_aspects: int, sentiments: List[str]) -> str:
    """
    Classify sample difficulty based on number of aspects and sentiment variety.

    Args:
        num_aspects: Number of aspects in the sample
        sentiments: List of sentiment labels

    Returns:
        Difficulty level: 'simple', 'medium', or 'complex'
    """
    if num_aspects == 1:
        return "simple"
    elif len(set(sentiments)) > 1:  # Mixed sentiments (e.g., positive and negative)
        return "complex"
    else:
        return "medium"


def parse_semeval_xml(xml_file: str, max_samples: int = None,
                      filter_difficulty: str = None) -> List[Dict]:
    """
    Parse SemEval XML file and convert to project JSON format.

    Args:
        xml_file: Path to SemEval XML file
        max_samples: Maximum number of samples to extract (None = all)
        filter_difficulty: Only include samples of this difficulty (None = all)

    Returns:
        List of sample dictionaries in project format
    """
    print(f"📖 Parsing {xml_file}...")

    tree = ET.parse(xml_file)
    root = tree.getroot()

    samples = []
    sample_id = 1
    skipped_no_aspects = 0
    skipped_conflict = 0

    for sentence in root.findall('.//sentence'):
        # Extract text
        text_elem = sentence.find('text')
        if text_elem is None or not text_elem.text:
            continue

        text = text_elem.text.strip()

        # Extract aspect terms
        aspect_terms = sentence.find('aspectTerms')

        # Skip sentences with no aspects
        if aspect_terms is None:
            skipped_no_aspects += 1
            continue

        ground_truth = []
        for aspect in aspect_terms.findall('aspectTerm'):
            term = aspect.get('term')
            polarity = aspect.get('polarity')
            from_pos = aspect.get('from')
            to_pos = aspect.get('to')

            # Skip 'conflict' polarity (ambiguous cases)
            if polarity == 'conflict':
                skipped_conflict += 1
                continue

            # Map SemEval polarity to project format
            if polarity in ['positive', 'negative', 'neutral']:
                ground_truth.append({
                    "aspect": term,
                    "sentiment": polarity,
                    "text_span": (int(from_pos), int(to_pos)) if from_pos and to_pos else None
                })

        # Only include samples with at least one valid aspect
        if not ground_truth:
            continue

        # Classify difficulty
        num_aspects = len(ground_truth)
        sentiments = [a['sentiment'] for a in ground_truth]
        difficulty = classify_difficulty(num_aspects, sentiments)

        # Apply difficulty filter if specified
        if filter_difficulty and difficulty != filter_difficulty:
            continue

        # Create sample
        sample = {
            "id": sample_id,
            "text": text,
            "domain": "restaurant",  # SemEval-2014 Task 4 is restaurants
            "difficulty": difficulty,
            "source": "SemEval-2014-Task4",
            "ground_truth": ground_truth
        }

        samples.append(sample)
        sample_id += 1

        # Check max samples limit
        if max_samples and len(samples) >= max_samples:
            break

    # Print statistics
    print(f"✅ Extracted {len(samples)} samples")
    print(f"⊘ Skipped {skipped_no_aspects} sentences without aspects")
    if skipped_conflict > 0:
        print(f"⊘ Skipped {skipped_conflict} conflict-polarity aspects")

    # Difficulty distribution
    difficulties = [s['difficulty'] for s in samples]
    print(f"\n📊 Difficulty Distribution:")
    for diff, count in Counter(difficulties).items():
        print(f"   {diff}: {count}")

    # Sentiment distribution
    all_sentiments = []
    for sample in samples:
        all_sentiments.extend([gt['sentiment'] for gt in sample['ground_truth']])
    print(f"\n💭 Sentiment Distribution:")
    for sent, count in Counter(all_sentiments).items():
        print(f"   {sent}: {count}")

    return samples


def save_to_json(samples: List[Dict], output_file: str):
    """
    Save samples to JSON file in project format.

    Args:
        samples: List of sample dictionaries
        output_file: Path to output JSON file
    """
    data = {"test_samples": samples}

    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    print(f"\n💾 Saved to {output_file}")


def main():
    parser = argparse.ArgumentParser(
        description='Parse SemEval ABSA XML to project JSON format'
    )
    parser.add_argument(
        'xml_file',
        help='Path to SemEval XML file (e.g., Restaurants_Train.xml)'
    )
    parser.add_argument(
        'output_file',
        help='Path to output JSON file (e.g., data/semeval_samples.json)'
    )
    parser.add_argument(
        '--max-samples',
        type=int,
        default=None,
        help='Maximum number of samples to extract (default: all)'
    )
    parser.add_argument(
        '--difficulty',
        choices=['simple', 'medium', 'complex'],
        default=None,
        help='Only extract samples of this difficulty'
    )

    args = parser.parse_args()

    # Parse XML
    samples = parse_semeval_xml(
        args.xml_file,
        max_samples=args.max_samples,
        filter_difficulty=args.difficulty
    )

    # Save to JSON
    save_to_json(samples, args.output_file)

    print(f"\n🎉 Done! You now have {len(samples)} samples ready to use.")


if __name__ == "__main__":
    main()