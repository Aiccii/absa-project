"""
transformer_absa.py

ML_ABSA: Transformer-based ABSA implementation using Hugging Face transformers.

Provides:
- AspectSentiment dataclass
- ABSAAnalyzer base class fallback (imports src.base if available)
- ML_ABSA(ABSAAnalyzer) class that loads a pre-trained ABSA model and predicts
  sentiment for given aspects or extracts candidate aspects using spaCy.

Usage example (at bottom): run as a script to execute a basic self-test.

Dependencies:
- transformers
- torch
- spacy (optional, for aspect proposal when aspects not provided)

Recommended model: 'yangheng/deberta-v3-base-absa-v1.1' (works with sequence
classification style: [sentence] [SEP] [aspect]) but the class is written to be
flexible to other similar models.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import List, Optional, Tuple

try:
    # Prefer unified base if present in project
    from src.base import ABSAAnalyzer  # type: ignore
except Exception:
    # Fallback minimal interface so this file can be used standalone
    class ABSAAnalyzer:
        def analyze(self, text: str) -> List["AspectSentiment"]:
            raise NotImplementedError

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# Try to import spaCy for aspect proposal when aspects are not provided
try:
    import spacy
    _HAS_SPACY = True
except Exception:
    _HAS_SPACY = False

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


@dataclass
class AspectSentiment:
    aspect: str
    sentiment: str  # 'positive' | 'negative' | 'neutral'
    confidence: float  # 0.0 - 1.0
    text_span: Optional[Tuple[int, int]] = None


class ML_ABSA(ABSAAnalyzer):
    """Transformer-based ABSA implementation.

    This implementation expects a transformer model that can perform aspect-level
    sentiment classification. Many such models are trained with inputs of the
    form: "<sentence> [SEP] <aspect>" and return a 3-way sentiment label.

    Behavior:
    - If `candidate_aspects` are provided to analyze(), the model will classify
      sentiment for those aspects.
    - If not provided, the class will attempt to propose candidate aspects via
      spaCy's noun_chunks (if spaCy is installed) or via a fallback noun token
      extractor.

    Parameters
    ----------
    model_name_or_path: str
        Hugging Face model identifier. Recommended: 'yangheng/deberta-v3-base-absa-v1.1'
    device: Optional[Union[str,int]]
        Device string for torch (e.g. 'cpu' or 'cuda:0'). If None, automatically
        chooses cuda if available.
    batch_size: int
        Batch size for model inference.
    label_mapping: Optional[dict]
        Map model label indices (or returned labels) to 'positive'/'negative'/'neutral'
    tokenizer_kwargs: dict
        Extra kwargs passed to the AutoTokenizer.from_pretrained call.
    """

    def __init__(
            self,
            model_name_or_path: str = "yangheng/deberta-v3-base-absa-v1.1",
            device: Optional[str] = None,
            batch_size: int = 16,
            label_mapping: Optional[dict] = None,
            tokenizer_kwargs: Optional[dict] = None,
    ) -> None:
        self.model_name = model_name_or_path
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.batch_size = batch_size
        self.tokenizer_kwargs = tokenizer_kwargs or {"truncation": True, "padding": True}

        # default mapping: some models use 0:negative,1:neutral,2:positive
        self.label_mapping = label_mapping or {0: "negative", 1: "neutral", 2: "positive"}

        logger.info(f"Loading tokenizer: {self.model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)

        logger.info(f"Loading model: {self.model_name} on device {self.device}")
        self.model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
        self.model.to(self.device)
        self.model.eval()

        # If spaCy is available, try to load en_core_web_sm but don't fail if missing
        self.nlp = None
        if _HAS_SPACY:
            try:
                self.nlp = spacy.load("en_core_web_sm")
            except Exception:
                try:
                    # lazy download attempt might fail in locked environments; ignore
                    self.nlp = spacy.load("en_core_web_sm")
                except Exception:
                    self.nlp = None

    def _propose_aspects(self, text: str, max_aspects: int = 6) -> List[Tuple[str, Tuple[int, int]]]:
        """Propose candidate aspects from text using spaCy noun_chunks or heuristics.

        Returns list of (aspect_text, (start_char, end_char)).
        """
        proposals: List[Tuple[str, Tuple[int, int]]] = []
        if self.nlp:
            doc = self.nlp(text)
            seen = set()
            for nc in doc.noun_chunks:
                tok = nc.text.strip().lower()
                if tok in seen:
                    continue
                seen.add(tok)
                proposals.append((nc.text.strip(), (nc.start_char, nc.end_char)))
                if len(proposals) >= max_aspects:
                    break
        else:
            # fallback: pick simple nouns (NN, NNS) by tokenizing with the tokenizer and
            # naive splitting. This is coarse but better than nothing.
            tokens = text.split()
            seen = set()
            for t in tokens:
                clean = t.strip(".,!?;:\"'()[]").lower()
                if not clean:
                    continue
                if len(clean) <= 2:
                    continue
                if clean in seen:
                    continue
                # heuristically consider tokens longer than 3 chars as candidate aspects
                if any(c.isalpha() for c in clean):
                    seen.add(clean)
                    # find first occurrence to approximate span
                    start = text.lower().find(clean)
                    if start >= 0:
                        proposals.append((clean, (start, start + len(clean))))
                if len(proposals) >= max_aspects:
                    break

        if not proposals:
            # final fallback: use the whole sentence as a single implicit aspect
            proposals.append(("general", (0, min(50, len(text)))))

        logger.debug(f"Proposed aspects: {proposals}")
        return proposals

    def _prepare_inputs(self, text: str, aspects: List[str]) -> dict:
        """Tokenize a list of (text, aspect) pairs for the model.

        Uses tokenizer on pairs: (text, aspect)
        """
        pairs = [(text, a) for a in aspects]
        enc = self.tokenizer.batch_encode_plus(
            pairs,
            return_tensors="pt",
            **self.tokenizer_kwargs,
        )
        return enc

    def _predict_batch(self, enc_batch: dict) -> List[Tuple[str, float]]:
        """Run the model on tokenized batch and return list of (label_str, confidence).

        Confidence is the softmax probability of the predicted label.
        """
        input_ids = enc_batch.get("input_ids").to(self.device)
        attention_mask = enc_batch.get("attention_mask").to(self.device)
        # Some tokenizers return token_type_ids; include if present
        token_type_ids = enc_batch.get("token_type_ids")
        if token_type_ids is not None:
            token_type_ids = token_type_ids.to(self.device)

        with torch.no_grad():
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
            )
            logits = outputs.logits
            probs = torch.softmax(logits, dim=-1)
            top_probs, preds = torch.max(probs, dim=-1)

        results: List[Tuple[str, float]] = []
        for pred_idx, conf in zip(preds.cpu().tolist(), top_probs.cpu().tolist()):
            label = self.label_mapping.get(pred_idx, str(pred_idx))
            results.append((label, float(conf)))
        return results

    def analyze(self, text: str, candidate_aspects: Optional[List[str]] = None, max_aspects: int = 6) -> List[AspectSentiment]:
        """Analyze text and return a list of AspectSentiment objects.

        Parameters
        ----------
        text: str
            Input text to analyze.
        candidate_aspects: Optional[List[str]]
            If provided, analyze these aspects. If None, propose aspects automatically.
        max_aspects: int
            Maximum number of proposed aspects when proposing automatically.
        """
        if not text or not text.strip():
            return []

        # Determine aspects and their spans
        if candidate_aspects:
            aspects_with_spans = [(a, None) for a in candidate_aspects]
        else:
            proposed = self._propose_aspects(text, max_aspects=max_aspects)
            aspects_with_spans = [(a, span) for a, span in proposed]

        aspects = [a for a, _ in aspects_with_spans]

        # Batch predict in chunks
        all_results: List[AspectSentiment] = []
        for i in range(0, len(aspects), self.batch_size):
            batch_aspects = aspects[i : i + self.batch_size]
            enc = self._prepare_inputs(text, batch_aspects)
            preds = self._predict_batch(enc)
            for (a, span), (label, conf) in zip(aspects_with_spans[i : i + self.batch_size], preds):
                as_obj = AspectSentiment(
                    aspect=a,
                    sentiment=label,
                    confidence=conf,
                    text_span=span,
                )
                all_results.append(as_obj)

        return all_results


# ---------------------- Basic self-test / example ---------------------------
if __name__ == "__main__":
    # Basic smoke test; when running locally ensure model download is possible.
    import argparse
    from pprint import pprint

    parser = argparse.ArgumentParser(description="Simple test for ML_ABSA")
    parser.add_argument("--model", default="yangheng/deberta-v3-base-absa-v1.1")
    parser.add_argument("--text", default='The pizza was delicious but the service was terrible.')
    parser.add_argument("--aspects", default=None, help="Comma-separated aspects to test; if omitted, aspects are proposed automatically.")
    args = parser.parse_args()

    m = ML_ABSA(model_name_or_path=args.model)
    if args.aspects:
        cand = [a.strip() for a in args.aspects.split(",") if a.strip()]
    else:
        cand = None

    results = m.analyze(args.text, candidate_aspects=cand)
    pprint([r.__dict__ for r in results])

    # Also run a minimal built-in unit test
    def _unit_test():
        s = "I love the camera but hate the battery life."
        # provide candidate aspects
        res = m.analyze(s, candidate_aspects=["camera", "battery life"])
        assert isinstance(res, list) and len(res) == 2
        labels = {r.aspect: r.sentiment for r in res}
        print("Unit test labels:", labels)

    _unit_test()
