# SemEval Dataset Setup Guide

## Quick Start (5 Minutes)

### Step 1: Download SemEval-2014 Data

**Option A: Direct from GitHub (Easiest)**

```bash
# Clone repository with pre-processed SemEval data
git clone https://github.com/howardhsu/ABSA-PyTorch.git
cd ABSA-PyTorch

# The XML files are in: datasets/semeval14/
# Key files:
# - Restaurants_Train.xml (training data - 3041 sentences)
# - Laptops_Train.xml (laptop reviews - 3045 sentences)
```

**Option B: Official SemEval Website**

1. Go to: http://alt.qcri.org/semeval2014/task4/
2. Click "Data and Tools"
3. Download: `Restaurants_Train_v2.xml` and `Laptops_Train_v2.xml`

---

### Step 2: Run Parser

```bash
# Extract 50 samples from Restaurant dataset
python parse_semeval.py \
    ABSA-PyTorch/datasets/semeval14/Restaurants_Train.xml \
    data/semeval_samples.json \
    --max-samples 50

# Or extract all samples
python parse_semeval.py \
    ABSA-PyTorch/datasets/semeval14/Restaurants_Train.xml \
    data/semeval_all.json

# Or filter by difficulty
python parse_semeval.py \
    ABSA-PyTorch/datasets/semeval14/Restaurants_Train.xml \
    data/semeval_complex.json \
    --difficulty complex
```

---

### Step 3: Verify Output

```bash
# Check the JSON file
python -c "
import json
with open('data/semeval_samples.json', 'r') as f:
    data = json.load(f)
    print(f'✅ Loaded {len(data[\"test_samples\"])} samples')
    print(f'First sample: {data[\"test_samples\"][0][\"text\"][:100]}...')
"
```

---

## Expected Output Format

Your `data/semeval_samples.json` will look like:

```json
{
  "test_samples": [
    {
      "id": 1,
      "text": "The pizza was delicious but the service was slow.",
      "domain": "restaurant",
      "difficulty": "complex",
      "source": "SemEval-2014-Task4",
      "ground_truth": [
        {
          "aspect": "pizza",
          "sentiment": "positive",
          "text_span": [4, 9]
        },
        {
          "aspect": "service",
          "sentiment": "negative",
          "text_span": [32, 39]
        }
      ]
    }
  ]
}
```

---

## Dataset Statistics

**SemEval-2014 Task 4 - Restaurants:**
- Total sentences: ~3,000
- Sentences with aspects: ~2,600
- Total aspect terms: ~3,600
- Domains: Restaurants

**Distribution:**
- Simple (1 aspect): ~60%
- Medium (2+ aspects, same sentiment): ~25%
- Complex (mixed sentiments): ~15%

**Sentiment Distribution:**
- Positive: ~70%
- Negative: ~20%
- Neutral: ~8%
- Conflict: ~2% (excluded by parser)

---

## Recommended Extraction Strategy

### For Development (Now)
```bash
# Extract 30 diverse samples
python parse_semeval.py Restaurants_Train.xml data/dev_set.json --max-samples 30
```

### For Evaluation (Week 3)
```bash
# Extract 100+ samples for comprehensive testing
python parse_semeval.py Restaurants_Train.xml data/eval_set.json --max-samples 100
```

### For Report Analysis
```bash
# Extract all samples for thorough evaluation
python parse_semeval.py Restaurants_Train.xml data/full_semeval.json
```

---

## Using Both Datasets

**Recommended project structure:**

```
data/
├── test_samples.json         ← 25 manual samples (for quick testing)
├── semeval_dev.json          ← 30 SemEval samples (for development)
├── semeval_eval.json         ← 100+ SemEval samples (for evaluation)
└── README.md                 ← Document data sources
```

**In your code:**

```python
import json

# Load manual test samples
with open('data/test_samples.json', 'r') as f:
    manual_data = json.load(f)

# Load SemEval samples
with open('data/semeval_eval.json', 'r') as f:
    semeval_data = json.load(f)

# Use manual for quick development testing
quick_test = manual_data['test_samples'][:5]

# Use SemEval for comprehensive evaluation
eval_set = semeval_data['test_samples']
```

---

## Troubleshooting

### Issue: "No such file or directory"
**Solution:** Make sure you downloaded the XML file and the path is correct.

```bash
# Check if file exists
ls -l ABSA-PyTorch/datasets/semeval14/Restaurants_Train.xml
```

### Issue: "No module named 'xml.etree'"
**Solution:** xml.etree.ElementTree is built into Python, but ensure you're using Python 3.6+

```bash
python --version  # Should be 3.8+
```

### Issue: Parser extracts 0 samples
**Solution:** Check XML structure - you might have the test file instead of train file

```bash
# The train files have more samples
# Train: Restaurants_Train.xml (~3000 samples)
# Test: Restaurants_Test.xml (~800 samples, no labels in some versions)
```

---

## Citation (For Your Report)

When using SemEval data in your report, cite:

```
Pontiki, M., Galanis, D., Pavlopoulos, J., Papageorgiou, H., Androutsopoulos, I., & Manandhar, S. (2014). 
SemEval-2014 Task 4: Aspect Based Sentiment Analysis. 
In Proceedings of the 8th International Workshop on Semantic Evaluation (SemEval 2014) (pp. 27-35).
```

BibTeX:
```bibtex
@inproceedings{pontiki2014semeval,
  title={SemEval-2014 Task 4: Aspect Based Sentiment Analysis},
  author={Pontiki, Maria and Galanis, Dimitrios and Pavlopoulos, John and Papageorgiou, Harris and Androutsopoulos, Ion and Manandhar, Suresh},
  booktitle={Proceedings of the 8th International Workshop on Semantic Evaluation (SemEval 2014)},
  pages={27--35},
  year={2014}
}
```

---

## Next Steps

1. ✅ Use manual `test_samples.json` to start coding NOW
2. ✅ Run parser tonight to get SemEval data
3. ✅ Use SemEval for thorough testing in Week 2-3
4. ✅ Report evaluation metrics on SemEval in your report

**You now have professional-quality test data! 🎉**