"""key=value を読む。"""


def parse(line):
    """最初の = だけで割る。値に = が入っていてもよい。"""
    if "=" not in line:
        return None
    key, value = line.split("=", 1)
    return key.strip(), value.strip()
