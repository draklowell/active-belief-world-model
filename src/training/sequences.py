IGNORE_INDEX = -100


def build_completion_labels(
    input_ids: list[int],
    completion_ids: list[int],
    end_token_id: int,
    excluded_token_ids: set[int],
) -> list[int]:
    """Build causal language-modeling labels that supervise only the assistant completion.

    The completion must be the tokenized suffix of the full example. Prompt tokens, including
    system, user, and image tokens, are ignored. The completion is supervised up to and
    including its first end token, which teaches the model to stop, and template tokens after
    it are ignored. Examples without supervised text before the end token, without an end
    token, or with vision tokens in the completion fail instead of training silently.

    Args:
        input_ids: Token ids of the full prompt and completion.
        completion_ids: Token ids of the completion as a suffix of `input_ids`.
        end_token_id: Token that ends an assistant turn, such as `<|im_end|>`.
        excluded_token_ids: Tokens that must never be supervised, such as image placeholders.

    Returns:
        Labels aligned with `input_ids`, with ignored positions set to IGNORE_INDEX.
    """
    prompt_length = len(input_ids) - len(completion_ids)
    if prompt_length <= 0 or input_ids[prompt_length:] != completion_ids:
        raise ValueError("The completion tokens are not a suffix of the example tokens.")
    if end_token_id not in completion_ids:
        raise ValueError("The completion has no end-of-turn token.")
    supervised_length = completion_ids.index(end_token_id) + 1
    supervised = completion_ids[:supervised_length]
    if supervised_length == 1:
        raise ValueError("The completion has no supervised tokens before the end token.")
    if excluded_token_ids.intersection(supervised):
        raise ValueError("The completion contains tokens excluded from supervision.")
    ignored_suffix = len(completion_ids) - supervised_length
    return [IGNORE_INDEX] * prompt_length + supervised + [IGNORE_INDEX] * ignored_suffix


def pad_right(sequences: list[list[int]], value: int) -> list[list[int]]:
    """Pad sequences on the right to the length of the longest one.

    Args:
        sequences: Token id or label sequences of one batch.
        value: Padding value.

    Returns:
        Sequences of equal length.
    """
    length = max((len(sequence) for sequence in sequences), default=0)
    return [sequence + [value] * (length - len(sequence)) for sequence in sequences]
