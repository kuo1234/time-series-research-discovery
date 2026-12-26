"""Count masked and original images from frozen coarse GAIN swaps only."""

_WINDOW = 60
_CHUNK = 10


def estimate(n: int, drop: list[int], take: list[int]) -> dict[str, int]:
    """Return image counts for zero-based swap positions in a series of length n."""
    if type(n) is not int or not isinstance(drop, list) or not isinstance(take, list):
        raise TypeError("expected an integer length and two lists")
    if n < 240 or len(drop) != len(take) or len(drop) > 4:
        raise ValueError("expected n >= 240 and 0 to 4 matched pairs")

    positions = drop + take
    if any(type(p) is not int for p in positions):
        raise TypeError("positions must be integers")
    if any(not 0 <= p < n for p in positions):
        raise ValueError("positions must be in [0, n)")

    def view_start(p: int) -> int:
        # Only the uncovered suffix uses the tail window, never its overlap.
        return min((p // _WINDOW) * _WINDOW, n - _WINDOW)

    centers = set(positions)
    queries = sorted({
        q
        for p in centers
        for q in range(max(0, p - 2), min(n, p + 3))
    })
    starts = [view_start(q) for q in queries]
    return {
        "queries": len(queries),
        "views": len(set(starts)),
        "chunk_views": sum(
            len(set(starts[i:i + _CHUNK])) for i in range(0, len(starts), _CHUNK)
        ),
        "center_queries": len(centers),
        "center_views": len({view_start(p) for p in centers}),
    }
