from src.transformer_absa import TransformerABSA
from src.llm_absa import LLMABSA
from src.lexicon_absa import LexiconABSA


reviews = [
    "The pizza was delicious but the service was terrible.",
    "Great camera quality but battery life is disappointing.",
    "The hotel room was clean and spacious.",
]


def format_results(results):
    if not results:
        return "  No aspects found"
    output = []
    for r in results:
        output.append(f" {r.aspect}: {r.sentiment} (conf: {r.confidence:.2f})")
    return "\n".join(output)


def use_array(arr):
    analyzer_transformer = TransformerABSA()
    analyzer_llm = LLMABSA()
    analyzer_lexicon = LexiconABSA()

    for text_element in arr:
        print(text_element)
        print("Transformer : ")
        print(format_results(analyzer_transformer.analyze(text_element)))
        print("\nLLM : ")
        print(format_results(analyzer_llm.analyze(text_element)))
        print("\nLexicon : ")
        print(format_results(analyzer_lexicon.analyze(text_element)))
        print("=" * 80)



use_array(reviews)