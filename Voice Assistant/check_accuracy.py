from jiwer import wer
import re


def normalize_text(text):
    text = text.lower()
    text = re.sub(r"[^\w\s']", " ", text)

    text = text.replace("'", "")
    text = re.sub(r"\s+", " ", text).strip()

    return text


def remove_stopwords(text, stopwords):
    words = text.split()
    filtered = [w for w in words if w not in stopwords]
    return " ".join(filtered)


def read_txt(path):
    with open(path, "r", encoding="utf-8") as file:
        return file.read()


if __name__ == "__main__":
    ref = read_txt("public/reference3.txt")
    hyp = read_txt("public/hypothesis.txt")

    ref = normalize_text(ref)
    hyp = normalize_text(hyp)

    score = wer(ref, hyp)

    print(f"WER (Word Error Rate): {score:.3f}")
    print(f"Accuracy approx.: {100 * (1 - score):.1f}%")
