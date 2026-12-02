import re
import unicodedata


TOKEN_PATTERN = re.compile(
    r"[가-힣]+|[ㄱ-ㅎㅏ-ㅣ]+|[a-z]+|\d+(?:[.,]\d+)*|[^\w\s]"
)


def tokenize(text):
    normalized_text = unicodedata.normalize("NFC", text).lower()
    return TOKEN_PATTERN.findall(normalized_text)


if __name__ == "__main__":
    text = "10분이나 늦었어? 정말 잘했네! ㅋㅋ"

    print("원문:", text)
    print("공백 기준:", text.split())
    print("정규식 기준:", tokenize(text))