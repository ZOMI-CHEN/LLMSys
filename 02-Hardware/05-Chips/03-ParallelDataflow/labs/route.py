"""Independent routing oracle. Python 3.9+, no external packages."""
from math import ceil


def evaluate(hot_percent, tokens=512, tile=64):
    hot = tokens * hot_percent // 100
    turns, extra = divmod(tokens - hot, 16)
    # One group of sixteen consecutive experts per regular token.
    counts = [turns + (group < extra) + hot * (group == 0)
              for group in range(16) for _ in range(16)]
    assert sum(counts) == tokens * 16
    rows = sum(ceil(count / tile) * tile for count in counts)
    contiguous = [sum(counts[i:i+16]) for i in range(0, 256, 16)]
    striped = [sum(counts[i::16]) for i in range(16)]
    return tokens * 16 / rows, max(contiguous) / tokens, max(striped) / tokens


if __name__ == '__main__':
    print("hot_pct,row_util,contiguous_ratio,striped_ratio")
    for hot in range(0, 101, 5):
        print(hot, *evaluate(hot), sep=',')
    assert evaluate(0) == (.5, 1, 1)
    assert evaluate(50) == (.4, 8.5, 1)
    assert evaluate(100) == (1, 16, 1)
