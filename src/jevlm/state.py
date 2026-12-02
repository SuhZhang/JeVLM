"""Generated-token state for the transition from reasoning to a natural answer."""


class AnswerState:
    def __init__(self, closing_tokens: tuple[int, ...]):
        self.closing_tokens = closing_tokens
        self.started = False
        self.tail: list[int] = []

    def update(self, tokens: list[int]) -> None:
        if self.started:
            return
        joined = self.tail + tokens
        width = len(self.closing_tokens)
        self.started = any(
            tuple(joined[i : i + width]) == self.closing_tokens
            for i in range(len(joined) - width + 1)
        )
        self.tail = joined[-(width - 1) :] if width > 1 and not self.started else []
