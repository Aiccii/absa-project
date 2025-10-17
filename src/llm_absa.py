import ollama, json, time, pandas as pd

def ask_ollama(text):
    # this prompt returns it exactly in the format we want, makes value extraction easier
    prompt = f"""
    You are an Aspect-Based Sentiment Analysis assistant.
    You will be provided with a text and you need to output results based on the following requirements.
    Extract all aspects mentioned in the following text and determine
    whether each aspect is positive, negative, or neutral.
    For Each Text think about the meaning of the Aspect (what does this aspect talk about) and not the text itself.
    For each aspect, include a "confidence" value between 0 and 1 that reflects how certain you are of your answer.
    

    Return ONLY valid JSON:
    [
      {{"aspect": "<aspect_name>", "sentiment": "<positive|negative|neutral>", "confidence": "<confidence_score>"}}
    ]

    Example:
    Text: "The pizza was delicious but the service was terrible."
    Output:
    [
      {{"aspect": "pizza", "sentiment": "positive"}},
      {{"aspect": "service", "sentiment": "negative"}}
    ]

    Now analyze this text and do not forget the requirements given:
    "{text}"
    """

    # trying in case the ai gives an incorrect resutlts
    for i in range(3):
        try:
            response = ollama.chat(model="deepseek-r1:1.5b",
                messages=[{'role': 'user',
                           'content': prompt}],
                options={"temperature": 0})
            content = response["message"]["content"]
            print(content)
            start = content.find("[")
            end = content.rfind("]") + 1 # sets the end after the ]
            return json.loads(content[start:end])
        except Exception as e:
            print(f"⚠️ Error: {e}, retrying...")
            time.sleep(1)
    return []



if __name__ == "__main__":
    # Dataset source: Amazon reviews dataset from Kaggle
    # URL: https://www.kaggle.com/datasets/tarkkaanko/amazon
    df = pd.read_csv('../data/amazon_reviews.csv')
    # print(df['reviewText'].head())

    testText = df['reviewText'].head(5)
    print(testText)

    results = []

    for i, review in enumerate(testText):
        print(f"Analyzing review {i}...")
        absa_result = ask_ollama(review)
        results.append({"review": review, "aspects": absa_result})


    print(json.dumps(results, indent=2))


    # text = "The bed is comfy but it's not worth it for the price."
    # print(json.dumps(ask_ollama(text)))

