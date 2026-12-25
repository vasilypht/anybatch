"""What the presets for texts have in common: limits and groups by length."""

from anybatch.errors import InvalidInputError


def length_group(count: int) -> int:
    """Group texts of similar length into batches.

    A batch is padded to its longest text. On 4 CPU cores, with texts of 1 to
    256 tokens and 64 concurrent requests, grouping lengths by powers of two
    gave 3 times more embeddings per second, although batches got half as
    large.

    Parameters
    ----------
    count : int
        Tokens of a text.

    Returns
    -------
    int
        The power of two that the length reaches.

    Examples
    --------
    >>> length_group(16) == length_group(31), length_group(31) == length_group(32)
    (True, False)
    """
    return count.bit_length()


def check_length(count: int, limit: int | None) -> None:
    """Refuse a text that the model cannot read in full.

    Parameters
    ----------
    count : int
        Tokens of the text.
    limit : int | None
        Most tokens the model reads; ``None`` for no limit.

    Raises
    ------
    InvalidInputError
        If the text is over the limit.
    """
    if limit is not None and count > limit:
        raise InvalidInputError(
            f"The text has {count} tokens, but the model reads at most {limit}. "
            + "Split it, or pass truncate=true to drop the end."
        )
