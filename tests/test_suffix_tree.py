import random
import string

import pytest

from algorithms.suffix_tree import SuffixTree


def test_contains_basic():
    st = SuffixTree("banana")
    assert st.contains("ban") is True
    assert st.contains("ana") is True
    assert st.contains("nana") is True
    assert st.contains("apple") is False
    assert st.contains("") is True


def test_leaf_count_equals_length_with_terminal():
    s = "banana"
    st = SuffixTree(s)
    # With terminal appended, the leaf count equals len(s) + 1
    assert st.leaf_count() == len(s) + 1


def test_random_substrings_match_naive():
    for s in ["mississippi", "abracadabra", "aaaaaa", "abcabxabcd", "xyz"]:
        st = SuffixTree(s)
        for _ in range(50):
            i = random.randint(0, len(s))
            j = random.randint(i, len(s))
            pattern = s[i:j]
            assert st.contains(pattern) is True
        # Negative tests: strings with an extra char not in s
        extra = next((c for c in string.ascii_lowercase if c not in s), None)
        if extra:
            assert st.contains(s + extra) is False


def test_terminal_not_allowed_in_query():
    s = "hello"
    st = SuffixTree(s, terminal="#")
    assert st.contains("he#") is False
