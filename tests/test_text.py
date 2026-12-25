from claimcheck.claims import claim_spans, is_claim
from claimcheck.text import chunk_source, normalise, overlap, sentences


def test_sentences_keep_abbreviations_numbers_and_initials_together():
    text = "Dr. Tan met J. Smith at 3.30 p.m. on Monday. The U.S. team won 4.5 points! Really? Yes."
    assert sentences(text) == [
        "Dr. Tan met J. Smith at 3.30 p.m. on Monday.",
        "The U.S. team won 4.5 points!",
        "Really?",
        "Yes.",
    ]


def test_new_lines_end_sentences_and_list_numbers_do_not():
    assert sentences("1. Wash your hands\n2. Rest well. Drink water") == [
        "1. Wash your hands",
        "2. Rest well.",
        "Drink water",
    ]


def test_claims_skip_chatter_headings_questions_and_refusals():
    assert not is_claim("Here is a summary of the article in 100 words:")
    assert not is_claim("Unable to answer based on given passages.")
    assert not is_claim("What should you do next week?")
    assert not is_claim("Key points")
    assert is_claim("The clinic opened in 2019.")


def test_claim_offsets_leave_out_bullets():
    text = "Summary:\n- The clinic opened in 2019.\n- It treats 40 people a day."
    assert [text[a:b] for a, b in claim_spans(text)] == [
        "The clinic opened in 2019.",
        "It treats 40 people a day.",
    ]


def test_normalise_ignores_case_accents_and_punctuation():
    assert normalise("  Café—Olé!  ") == normalise("cafe ole")


def test_overlap():
    assert overlap("The clinic opened in 2019", "In 2019 a clinic opened") == 1.0
    assert overlap("The clinic opened in 2019", "Nothing relevant") == 0.0


def test_chunks_cover_everything_and_respect_the_limit():
    source = " ".join(f"Sentence number {i} is here." for i in range(200))
    chunks = chunk_source(source, 50)
    assert all(len(c.split()) <= 50 for c in chunks)
    assert all(any(f"number {i} is" in c for c in chunks) for i in range(200))


def test_one_giant_sentence_is_still_cut():
    chunks = chunk_source("word " * 500, 100)
    assert sum(len(c.split()) for c in chunks) >= 500
    assert all(len(c.split()) <= 100 for c in chunks)
