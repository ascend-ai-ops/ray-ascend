"""Plan a reversible four-vCPU probe from Linux guest topology, without changing affinity."""
import re


def _expand(text):
    if not isinstance(text, str) or not re.fullmatch(r"[0-9]+(?:-[0-9]+)?(?:,[0-9]+(?:-[0-9]+)?)*", text):
        raise ValueError("missing or malformed thread siblings")
    result = []
    for part in text.split(","):
        ends = part.split("-")
        start, stop = int(ends[0]), int(ends[-1])
        if not start <= stop <= start + 1:
            raise ValueError("probe requires two threads per group")
        result.extend(range(start, stop + 1))
    if len(result) != 2 or len(set(result)) != 2:
        raise ValueError("expected exactly two distinct threads")
    return tuple(sorted(result))


def contrast(visible, siblings):
    """Decline incomplete groups rather than guessing based on CPU numbering."""
    if (len(visible) != 4 or any(type(c) is not int or c < 0 for c in visible)
            or len(set(visible)) != 4 or set(siblings) != set(map(str, visible))):
        raise ValueError("need topology for exactly four visible CPUs")
    mapping = {c: _expand(siblings[str(c)]) for c in visible}
    if any(c not in pair or any(mapping.get(i) != pair for i in pair)
           for c, pair in mapping.items()):
        raise ValueError("asymmetric or partial sibling groups")
    first, second = sorted(set(mapping.values()))
    return {"compact": {"shared": list(first), "apart": list(second)},
            "striped": {"shared": [first[0], second[0]], "apart": sorted([first[1], second[1]])}}
