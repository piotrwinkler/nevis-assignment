from typing import Protocol


class Summarizer(Protocol):
    model: str

    def summarize(self, title: str, content: str) -> str | None:
        """Return a summary, or None when a complete one could not be provided."""
        ...
