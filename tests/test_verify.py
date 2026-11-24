"""Deterministic (no-model) checks that dossier statements appear in the page."""
from __future__ import annotations

from library.verify import verify_quote, verify_fact

PAGE = ("Toy Story opened to $29.1 million over its three-day weekend, and grossed "
        "$373,554,033 worldwide. It holds a 100% score on Rotten Tomatoes based on 163 "
        "reviews, with an average of 9.4/10. Roger Ebert wrote that it “takes apart "
        "the universe of cinematic visuals and puts it back together again.” "
        "Richard Corliss of Time called it the year's most inventive comedy.")


# -- quotes ---------------------------------------------------------------

def test_exact_quote_passes():
    assert verify_quote("takes apart the universe of cinematic visuals", PAGE)

def test_quote_tolerates_whitespace_case_and_typographic_punctuation():
    assert verify_quote("Takes  apart the universe\nof cinematic visuals and puts it back together again.", PAGE)
    assert verify_quote("the year’s most inventive comedy", PAGE)

def test_invented_quote_fails():
    assert not verify_quote("the greatest animated film ever made", PAGE)

def test_quote_with_ellipsis_checks_each_part_in_order():
    assert verify_quote("takes apart the universe ... puts it back together again", PAGE)
    assert not verify_quote("puts it back together again ... takes apart the universe", PAGE)

def test_too_short_quote_fails():
    assert not verify_quote("the", PAGE)


# -- facts: every number and proper name must exist on the page -------------

def test_fact_with_supported_literals_passes():
    ok, why = verify_fact("Toy Story opened to $29.1 million in its three-day weekend.", PAGE)
    assert ok, why

def test_fact_with_wrong_number_fails():
    ok, why = verify_fact("Toy Story opened to $39.1 million.", PAGE)
    assert not ok and "39.1" in why

def test_thousands_separators_are_normalised():
    assert verify_fact("It grossed $373,554,033 worldwide.", PAGE)[0]
    assert verify_fact("It grossed 373554033 worldwide.", PAGE)[0]

def test_percent_and_ratio_numbers():
    assert verify_fact("It holds 100% on Rotten Tomatoes from 163 reviews, averaging 9.4/10.", PAGE)[0]
    assert not verify_fact("It holds 98% on Rotten Tomatoes.", PAGE)[0]

def test_unknown_proper_name_fails():
    ok, why = verify_fact("Gene Siskel praised the film.", PAGE)
    assert not ok and "Siskel" in why

def test_sentence_initial_word_is_not_treated_as_a_name():
    ok, why = verify_fact("Critics praised the animation.", "Reviewers praised the animation a lot.")
    assert ok, why

def test_fact_without_literals_passes_layer0():
    # Nothing checkable here; the CPU verifier (later layer) is what judges these.
    assert verify_fact("The film was well received.", PAGE)[0]

def test_year_must_match():
    assert not verify_fact("It was released in 1996.", PAGE)[0]


def test_rounded_scaled_figures_match_exact_page_figures():
    # model says "$373.6 million"; page has 373,554,033 -> same figure, rounded
    assert verify_fact("It grossed about $373.6 million worldwide.", PAGE)[0]
    assert not verify_fact("It grossed about $400 million worldwide.", PAGE)[0]


def test_possessive_names_match_the_base_name():
    assert verify_fact("It ranked eighth in TIME\u2019s list of 1995 films.", "Time ranked it eighth among 1995 films.")[0]
    assert verify_fact("It ranked eighth in TIME's list.", "Time ranked it eighth.")[0]
