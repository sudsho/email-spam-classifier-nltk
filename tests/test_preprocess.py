"""Tests for src.preprocess."""
from src.preprocess import basic_clean, preprocess


def test_basic_clean_lowercases():
    assert basic_clean("HELLO WORLD") == "hello world"


def test_basic_clean_strips_url():
    out = basic_clean("visit http://foo.bar/x now")
    assert "http" not in out
    assert "foo" not in out


def test_basic_clean_drops_numbers():
    out = basic_clean("call 1234 today")
    assert "1234" not in out


def test_basic_clean_handles_none():
    assert basic_clean(None) == ""


def test_preprocess_returns_string():
    out = preprocess("Free entry to win 1000 pounds! Call now.")
    assert isinstance(out, str)
    assert len(out) > 0


def test_preprocess_drops_punct():
    out = preprocess("Hi!!!  How are you???")
    assert "!" not in out
    assert "?" not in out
