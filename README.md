# Aspect-Based Sentiment Analysis (ABSA) Project

A comprehensive comparison of three approaches to Aspect-Based Sentiment Analysis: (Lexicon), (Transformer), and Large Language Model (LLM).

---

## Authors

- Yassine Aichi
- Ionut Diaconu

**Course:** Applied Computer Science - Data & AI 6

---

## Project Overview

This project implements and compares three different methods for identifying aspects in text and determining sentiment toward each aspect:

1. **LexiconABSA** - Rule-based approach using spaCy and VADER sentiment lexicon
2. **TransformerABSA** - Deep learning approach using HuggingFace DeBERTa model via API
3. **LLMABSA** - Large language model approach using Ollama with mistral:7b

All three implementations share a unified API, making them easy to compare and swap.

**Example:**
```
Input: "The pizza was delicious but the service was terrible."

Output:
  - pizza → POSITIVE (confidence: 0.85)
  - service → NEGATIVE (confidence: 0.78)
```

---

## Setup Instructions

### 1. Install Dependencies

```bash
# Install all required packages
pip install -r requirements.txt

# Download spaCy language model (required for all implementations)
python -m spacy download en_core_web_sm
```

### 2. Set Up Environment Variables

Create a `.env` file in the project root:

```bash
# Required for TransformerABSA (HuggingFace API)
HUGGING_API=your_huggingface_api_key_here
```

**Note:** You only need the API key if you want to use TransformerABSA. Get one free at https://huggingface.co/settings/tokens

### 3. Install Ollama (for LLMABSA)

If you want to use the LLM-based approach:

```bash
# 1. Download and install Ollama from https://ollama.ai

# 2. Pull the mistral model
ollama pull mistral:7b

# 3. Start Ollama (run in background)
ollama serve
```

**Note:** You can use LexiconABSA and TransformerABSA without Ollama.

---

## Dependencies

**Core Libraries:**
- `spacy>=3.7.0` - Natural language processing
- `vaderSentiment>=3.3.2` - Sentiment lexicon for rule-based approach
- `huggingface-hub==0.36.0` - HuggingFace API access
- `ollama>=0.1.0` - Local LLM inference
- `python-dotenv==1.1.1` - Environment variable management

**Data & Testing:**
- `pandas>=2.0.0` - Data manipulation
- `numpy>=1.24.0` - Numerical operations
- `pytest>=7.4.0` - Testing framework
- `jupyter>=1.0.0` - Notebooks

**(for notebooks):**
- `matplotlib>=3.7.0` - Visualization
- `seaborn` - Statistical plots

See `requirements.txt` for complete list.

---

## Usage Examples

### Basic Usage - All Three Implementations

```python
from src.lexicon_absa import LexiconABSA
from src.transformer_absa import TransformerABSA
from src.llm_absa import LLMABSA

# Example text
text = "The food was amazing but the service was slow."

# 1. Lexicon-Based (Fast, Local)
lexicon = LexiconABSA()
results = lexicon.analyze(text)
print("Lexicon Results:")
for r in results:
    print(f"  {r.aspect}: {r.sentiment} (confidence: {r.confidence:.2f})")

# 2. Transformer-Based (Accurate, Needs API)
transformer = TransformerABSA()
results = transformer.analyze(text)
print("\nTransformer Results:")
for r in results:
    print(f"  {r.aspect}: {r.sentiment} (confidence: {r.confidence:.2f})")

# 3. LLM-Based (Flexible, Needs Ollama)
llm = LLMABSA()
results = llm.analyze(text)
print("\nLLM Results:")
for r in results:
    print(f"  {r.aspect}: {r.sentiment} (confidence: {r.confidence:.2f})")
```

### Example 1: Simple Aspect Detection

```python
from src.lexicon_absa import LexiconABSA

analyzer = LexiconABSA()
text = "The camera quality is excellent."
results = analyzer.analyze(text)

for result in results:
    print(f"Aspect: {result.aspect}")
    print(f"Sentiment: {result.sentiment}")
    print(f"Confidence: {result.confidence:.2f}")
```

**Output:**
```
Aspect: camera quality
Sentiment: positive
Confidence: 0.87
```

### Example 2: Multiple Aspects with Mixed Sentiment

```python
from src.transformer_absa import TransformerABSA

analyzer = TransformerABSA()
text = "Great battery life but terrible camera quality."
results = analyzer.analyze(text)

for result in results:
    print(f"{result.aspect} → {result.sentiment.upper()}")
```

**Output:**
```
battery life → POSITIVE
camera quality → NEGATIVE
```

### Example 3: Batch Processing

```python
from src.lexicon_absa import LexiconABSA

analyzer = LexiconABSA()

# Multiple texts
texts = [
    "The pizza was delicious.",
    "The service was terrible.",
    "Nice atmosphere and good prices."
]

# Process all at once
batch_results = analyzer.analyze_batch(texts)

for i, (text, results) in enumerate(zip(texts, batch_results)):
    print(f"\nText {i+1}: {text}")
    for r in results:
        print(f"  → {r.aspect}: {r.sentiment}")
```

### Example 4: Working with Test Data

```python
import json
from src.llm_absa import LLMABSA

# Load test samples
with open('data/test_samples_restaurants.json', 'r') as f:
    data = json.load(f)

analyzer = LLMABSA()

# Analyze first 3 samples
for sample in data['test_samples'][:3]:
    text = sample['text']
    results = analyzer.analyze(text)

    print(f"\nText: {text}")
    print("Predictions:")
    for r in results:
        print(f"  - {r.aspect}: {r.sentiment} ({r.confidence:.2f})")
```

### Example 5: Comparing All Three Approaches

```python
from src.lexicon_absa import LexiconABSA
from src.transformer_absa import TransformerABSA
from src.llm_absa import LLMABSA

text = "The battery is terrible but the screen is beautiful."

analyzers = {
    "Lexicon": LexiconABSA(),
    "Transformer": TransformerABSA(),
    "LLM": LLMABSA()
}

print(f"Analyzing: {text}\n")

for name, analyzer in analyzers.items():
    print(f"{name}:")
    results = analyzer.analyze(text)
    for r in results:
        print(f"  {r.aspect} → {r.sentiment} ({r.confidence:.2f})")
    print()
```

---

## API Documentation

All implementations follow the same unified API defined in `src/base.py`.

### Core Classes

#### `ABSAAnalyzer` (Abstract Base Class)

All analyzer implementations inherit from this class.

**Methods:**

```python
def analyze(text: str) -> List[AspectSentiment]:
    """
    Analyze text and extract aspect-sentiment pairs.

    Args:
        text (str): Input text to analyze

    Returns:
        List[AspectSentiment]: List of detected aspects with their sentiments

    Raises:
        ValueError: If text is empty or invalid
    """
```

```python
def analyze_batch(texts: List[str]) -> List[List[AspectSentiment]]:
    """
    Analyze multiple texts.

    Args:
        texts (List[str]): List of texts to analyze

    Returns:
        List[List[AspectSentiment]]: Results for each text
    """
```

#### `AspectSentiment` (Data Class)

Represents a single aspect-sentiment pair.

**Attributes:**

```python
@dataclass
class AspectSentiment:
    aspect: str                           # The identified aspect (e.g., "camera", "battery life")
    sentiment: str                        # 'positive', 'negative', or 'neutral'
    confidence: float                     # Confidence score between 0.0 and 1.0
    text_span: Optional[Tuple[int, int]]  # Character positions in text (start, end)
```

**Example:**
```python
AspectSentiment(
    aspect="camera",
    sentiment="positive",
    confidence=0.92,
    text_span=(4, 10),
)
```

### Implementation Classes

#### 1. `LexiconABSA`

**Constructor:**
```python
LexiconABSA(model_name: str = "en_core_web_sm")
```
**Requirements:**
- spaCy Installed


#### 2. `TransformerABSA`

**Constructor:**
```python
TransformerABSA(model: str = "yangheng/deberta-v3-base-absa-v1.1")
```

**Requirements:**
- `HUGGING_API` environment variable
- Internet connection


#### 3. `LLMABSA`

**Constructor:**
```python
LLMABSA(model: str = "mistral:7b", max_retries: int = 3)
```


**Requirements:**
- Ollama installed and running
- mistral:7b model pulled (`ollama pull mistral:7b`)


---


## Quick Start

**Minimal setup (Lexicon only):**
```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
python -c "from src.lexicon_absa import LexiconABSA; print(LexiconABSA().analyze('Great food!'))"
```

**Full setup (all three):**
```bash
# 1. Install dependencies
pip install -r requirements.txt
python -m spacy download en_core_web_sm

# 2. Create .env file with your HuggingFace API key
echo "HUGGING_API=your_key_here" > .env

# 3. Install and start Ollama
# Download from https://ollama.ai
ollama pull mistral:7b
ollama serve  # Run in background

# 4. Test all three
python -c "
from src.lexicon_absa import LexiconABSA
from src.transformer_absa import TransformerABSA
from src.llm_absa import LLMABSA

text = 'The camera is excellent but the battery is terrible.'

print('Lexicon:', LexiconABSA().analyze(text))
print('Transformer:', TransformerABSA().analyze(text))
print('LLM:', LLMABSA().analyze(text))
"
```

---


## License

This project is for educational purposes as part of the Data & AI 6 course.
