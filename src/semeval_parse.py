"""
SemEval ABSA Dataset Parser
Converts SemEval-2014 Task 4 XML format to test_samples.json format
"""

import xml.etree.ElementTree as ET
import json
from typing import List, Dict


def parse_semeval_xml(xml_file: str, max_samples: int = None) -> List[Dict]:
    """
    Parse SemEval XML file and convert to test_samples format

    Args:
        xml_file: Path to the XML file
        max_samples: Maximum number of samples to extract (None for all)

    Returns:
        List of samples in test_samples.json format
    """
    tree = ET.parse(xml_file)
    root = tree.getroot()

    samples = []

    for sentence in root.findall('sentence'):
        text = sentence.find('text').text

        # Skip if no text
        if not text:
            continue

        # Extract aspect terms and their sentiments
        ground_truth = []
        aspect_terms = sentence.find('aspectTerms')

        if aspect_terms is not None:
            for aspect_term in aspect_terms.findall('aspectTerm'):
                aspect = aspect_term.get('term')
                polarity = aspect_term.get('polarity')

                # Map polarity to our format
                if polarity == 'conflict':
                    sentiment = 'neutral'  # or skip these
                else:
                    sentiment = polarity  # positive, negative, neutral

                ground_truth.append({
                    'aspect': aspect,
                    'sentiment': sentiment
                })

        # Only include sentences that have aspect terms
        if ground_truth:
            samples.append({
                'text': text,
                'ground_truth': ground_truth
            })

        # Stop if we've reached max_samples
        if max_samples and len(samples) >= max_samples:
            break

    return samples


def create_test_samples_from_semeval(
        xml_file: str,
        output_file: str = 'test_samples_semeval.json',
        num_samples: int = 50
):
    """
    Create a test_samples.json file from SemEval XML

    Args:
        xml_file: Path to SemEval XML file
        output_file: Output JSON file path
        num_samples: Number of samples to include
    """
    print(f"📖 Parsing {xml_file}...")
    samples = parse_semeval_xml(xml_file, max_samples=num_samples)

    print(f"✓ Extracted {len(samples)} samples")

    # Create output in the same format as test_samples.json
    output_data = {
        'test_samples': samples,
        'metadata': {
            'source': 'SemEval-2014 Task 4',
            'domain': 'restaurants' if 'restaurant' in xml_file.lower() else 'laptops',
            'total_samples': len(samples)
        }
    }

    # Save to JSON
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)

    print(f"✓ Saved to {output_file}")

    # Show statistics
    print(f"\n📊 Statistics:")
    total_aspects = sum(len(s['ground_truth']) for s in samples)
    sentiments = [gt['sentiment'] for s in samples for gt in s['ground_truth']]

    print(f"  Total aspects: {total_aspects}")
    print(f"  Avg aspects per text: {total_aspects / len(samples):.2f}")
    print(f"  Sentiment distribution:")
    for sentiment in ['positive', 'negative', 'neutral']:
        count = sentiments.count(sentiment)
        print(f"    {sentiment}: {count} ({count / len(sentiments) * 100:.1f}%)")

    # Show first 3 examples
    print(f"\n📝 First 3 examples:")
    for i, sample in enumerate(samples[:3]):
        print(f"\n{i + 1}. \"{sample['text']}\"")
        for gt in sample['ground_truth']:
            print(f"   - {gt['aspect']}: {gt['sentiment']}")


if __name__ == '__main__':
    # Example usage
    import sys

    if len(sys.argv) > 1:
        xml_file = sys.argv[1]
        num_samples = int(sys.argv[2]) if len(sys.argv) > 2 else 50
        output_file = sys.argv[3] if len(sys.argv) > 3 else 'test_samples_semeval.json'
    else:
        # Default: use restaurants dataset
        xml_file = 'Restaurants_Train.xml'
        num_samples = 50
        output_file = 'test_samples_semeval.json'

    try:
        create_test_samples_from_semeval(xml_file, output_file, num_samples)
        print(f"\n✅ Done! You can now use '{output_file}' in your notebooks.")
        print(f"\n💡 To use in notebooks, update the file path:")
        print(f"   with open('../data/{output_file}', 'r') as f:")

    except FileNotFoundError:
        print(f"\n❌ Error: Could not find '{xml_file}'")
        print(f"Usage: python parse_semeval.py <xml_file> [num_samples] [output_file]")
        print(f"Example: python parse_semeval.py Restaurants_Train.xml 100 restaurant_test.json")
    except Exception as e:
        print(f"\n❌ Error: {e}")