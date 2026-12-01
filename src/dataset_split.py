"""Published zero-based raw channel IDs and positional split (Load Data.ipynb)."""
EXCLUDE = {1: {8, 10, 12, 13, 22}, 2: {7, 8, 9, 15, 16}, 3: {37, 2, 23, 32, 42, 43}}
CONTINUE = dict(enumerate(zip([7, 8, 9, 15, 16], [662, 981, 1060, 208, 482])))


def cohort(sizes):
    rows = [(b, i) for b, n in enumerate(sizes, 1) for i in range(n) if i not in EXCLUDE[b]]
    if tuple(sizes) != (46, 48, 46) or len(rows) != 124:
        raise ValueError(f'Unexpected raw batch dimensions {sizes}')
    return [(b, i, 'secondary' if b == 3 else
             ('primary' if pos % 2 == 0 or pos == 83 else 'train'))
            for pos, (b, i) in enumerate(rows)]
