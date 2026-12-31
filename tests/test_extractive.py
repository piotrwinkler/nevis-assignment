from app.summaries.extractive import extractive_summary


def test_short_text_is_returned_unchanged():
    assert extractive_summary("Only one sentence.") == "Only one sentence."


def test_keeps_central_sentences_in_original_order():
    text = (
        "The pension fund pays a yearly pension. Lunch was pleasant. "
        "The pension fund grew this year. The weather held. "
        "Members may transfer the pension fund."
    )
    assert extractive_summary(text, max_sentences=2) == (
        "The pension fund pays a yearly pension. The pension fund grew this year."
    )


def test_amounts_and_abbreviated_decimals_do_not_split_sentences():
    assert extractive_summary("Rate is 4.1 percent. Fee is 2.5 percent.", max_sentences=1) in {
        "Rate is 4.1 percent.",
        "Fee is 2.5 percent.",
    }


def test_long_text_without_punctuation_is_shortened():
    summary = extractive_summary("word " * 1000, max_chars=100)
    assert len(summary) <= 100
    assert summary.endswith("…")


def test_text_without_words_does_not_fail():
    assert extractive_summary("12345 67890") == "12345 67890"
