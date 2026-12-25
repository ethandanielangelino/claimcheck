from claimcheck import data
from claimcheck.schema import CONTRADICTED, NOT_FOUND, SUPPORTED, Example, Prediction


def make(source: str, i: int = 0) -> Example:
    return Example(id=str(i), dataset="x", doc_id="d", source=source, claim="c", label=SUPPORTED)


def test_marked_parts_become_sentence_labels():
    spans = [
        {"start": 10, "end": 20, "label_type": "Subtle Baseless Info"},
        {"start": 40, "end": 50, "label_type": "Evident Conflict"},
    ]
    assert data.label_span(spans, 0, 9) == SUPPORTED
    assert data.label_span(spans, 0, 30) == NOT_FOUND
    assert data.label_span(spans, 0, 60) == CONTRADICTED
    assert data.label_span(spans, 19, 30) == SUPPORTED  # one shared character is not a touch


def test_overlap_checker_finds_reformatted_copies():
    trained = " ".join(f"word{i}" for i in range(100))
    checker = data.OverlapChecker([make(trained)])
    copy = "PASSAGE 1: " + trained.upper().replace(" ", ",  ")
    fresh = " ".join(f"other{i}" for i in range(100))
    clean, leaked = data.OverlapChecker.split(checker, [make(copy, 1), make(fresh, 2)])
    assert [e.id for e in leaked] == ["1"] and [e.id for e in clean] == ["2"]


def test_fixed_order_does_not_depend_on_input_order():
    rows = [make("s", i) for i in range(50)]
    assert data.stable_order(rows) == data.stable_order(rows[::-1])


def test_prediction_labels():
    assert Prediction(0.6, 0.3).label(0.5) == SUPPORTED
    assert Prediction(0.2, 0.5).label(0.5) == CONTRADICTED
    assert Prediction(0.2, 0.1).label(0.5) == NOT_FOUND
