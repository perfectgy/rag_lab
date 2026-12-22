import re


def clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # 去掉行首行尾空白
    lines = [line.strip() for line in text.split("\n")]
    # 去掉孤立页码行，例如 "12" 或 "- 12 -"
    cleaned_lines = []
    for line in lines:
        if re.fullmatch(r"[-—\s]*\d{1,4}[-—\s]*", line):
            continue
        if re.fullmatch(r"\s*(\d{1,4})\1\s*", line):
            continue
        cleaned_lines.append(line)
    text = "\n".join(cleaned_lines)
    # 连续多个空行压成一个
    text = re.sub(r"\n{3,}", "\n\n", text)
    # 行内连续空格压缩
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()