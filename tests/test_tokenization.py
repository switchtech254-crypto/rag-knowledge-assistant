
from src.preprocessing.tokenization import ApproximateTokenizer


def test_approximate_tokenizer():
    tokenizer = ApproximateTokenizer()

    text = "Machine learning is interesting!"

    spans = tokenizer.spans(text)

    print("\nOriginal text:")
    print(text)

    print("\nToken count:")
    print(tokenizer.count(text))

    print("\nIndividual tokens:")

    for index, span in enumerate(spans, start=1):
        token = text[span.start:span.end]

        print(
            f"{index:02d}. "
            f"{token!r} "
            f"(start={span.start}, end={span.end})"
        )


if __name__ == "__main__":
    test_approximate_tokenizer()
