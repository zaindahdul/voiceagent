"""The written-to-spoken normalizer: one rule per group of cases, and a speed budget."""

from __future__ import annotations

import time

import pytest

from receptionist.normalize import normalize, number_words, ordinal_words


def check(cases: list[tuple[str, str]]) -> None:
    for written, spoken in cases:
        assert normalize(written) == spoken, written


def test_large_numbers_are_spoken_in_full():
    check([
        ("We sent 1,250,000 reminders.", "We sent one million two hundred fifty thousand reminders."),
        ("12480 last month", "twelve thousand four hundred eighty last month"),
        ("3,402,118,950 overall", "three billion four hundred two million one hundred eighteen thousand nine hundred fifty overall"),
        ("About 3.5 million; 0.25 of them.", "About three point five million; zero point two five of them."),
        ("Room 12, 1st floor, the 22nd time, 103rd.", "Room twelve, first floor, the twenty-second time, one hundred third."),
        ("2+2=4", "two plus two equals four"),
    ])
    assert number_words(999_999_999_999_999) .startswith("nine hundred ninety-nine trillion")
    assert number_words(10**15) == "one zero zero zero zero zero zero zero zero zero zero zero zero zero zero zero"
    assert ordinal_words(30) == "thirtieth" and ordinal_words(101) == "one hundred first" and ordinal_words(12) == "twelfth"


def test_dates_are_spoken_as_month_ordinal_day_and_year():
    spoken = "November second, nineteen seventy-five"
    check([
        ("It's November 2, 1975.", f"It's {spoken}."),
        ("It's Nov 2, 1975.", f"It's {spoken}."),
        ("It's Nov. 2nd 1975.", f"It's {spoken}."),
        ("It's 11/2/1975.", f"It's {spoken}."),
        ("It's 11/02/75.", f"It's {spoken}."),
        ("It's 1975-11-02.", f"It's {spoken}."),
        ("the 2nd of November, 1975", "the second of November, nineteen seventy-five"),
        ("2 November 1975", "the second of November, nineteen seventy-five"),
        ("Can you do Dec 22nd, or Tue, Dec 29?", "Can you do December twenty-second, or Tuesday, December twenty-ninth?"),
        ("The visit is 12/22/26.", "The visit is December twenty-second, twenty twenty-six."),
        ("March 2027, or in 2001, or the year 2000.", "March twenty twenty-seven, or in two thousand one, or the year two thousand."),
        ("May I have your date of birth? May 5 works.", "May I have your date of birth? May fifth works."),
    ])


def test_times_and_ranges():
    check([
        ("Is 2:30 PM open, or 10:05 a.m.?", "Is two thirty PM open, or ten oh five AM?"),
        ("We open at 8 AM and close at 17:00.", "We open at eight AM and close at five PM."),
        ("Open 8-5 Monday\u2013Thursday, 10 AM-2 PM Friday.", "Open eight to five Monday to Thursday, ten AM to two PM Friday."),
        ("24/7 line, 1/2 price", "twenty-four seven line, one half price"),
    ])


def test_phone_numbers_are_read_digit_by_digit_in_groups():
    check([
        ("My number is 415-555-0158.", "My number is four one five, five five five, zero one five eight."),
        ("Call (415) 555-0142.", "Call four one five, five five five, zero one four two."),
        ("It's 4155550134.", "It's four one five, five five five, zero one three four."),
        ("The best number is 555-0147.", "The best number is five five five, zero one four seven."),
        ("1-800-555-0199", "one, eight zero zero, five five five, zero one nine nine"),
        ("Call 911.", "Call nine one one."),
        ("San Francisco, CA 94110", "San Francisco, CA nine four one one zero"),
        ("Your appointment A-5001", "Your appointment A five zero zero one"),
    ])


def test_emails_and_urls_are_said_the_way_people_say_them():
    check([
        ("Email front.desk@willowcreekdental.com for forms.", "Email front dot desk at willowcreekdental dot com for forms."),
        ("Mine is amara.okonkwo95@gmail.com.", "Mine is amara dot okonkwo nine five at gmail dot com."),
        ("Forms are at https://www.willowcreekdental.com/new-patients?ref=sms.", "Forms are at willowcreekdental dot com slash new dash patients."),
        ("See willowcreekdental.com/billing or www.example.org.", "See willowcreekdental dot com slash billing or example dot org."),
    ])


def test_unit_symbols_are_said_as_words_after_the_number():
    check([
        ("That's $129, or $39.50 a month.", "That's one hundred twenty-nine dollars, or thirty-nine dollars and fifty cents a month."),
        ("It comes to $129.", "It comes to one hundred twenty-nine dollars."),
        ("$1,250.75 or $5", "one thousand two hundred fifty dollars and seventy-five cents or five dollars"),
        ("$1 and 1%, $0.50, $0.01", "one dollar and one percent, fifty cents, one cent"),
        ("$3.5 million, or $20-$30 a visit", "three point five million dollars, or twenty to thirty dollars a visit"),
        ("40% off; what % is that?", "forty percent off; what percent is that?"),
        ("The fee is 50\u20ac or \u00a340, \u00a32.50.", "The fee is fifty euros or forty pounds, two pounds and fifty pence."),
        ("Humidity was 45% and it was 72\u00b0F in suite #3.", "Humidity was forty-five percent and it was seventy-two degrees Fahrenheit in suite number three."),
        ("1\u00b0 warmer, 20 \u00b0C", "one degree warmer, twenty degrees Celsius"),
        ("Take 500mg or 10 ml, about 5 kg, 1 mg, 16oz.", "Take five hundred milligrams or ten milliliters, about five kilograms, one milligram, sixteen ounces."),
    ])
    # The symbol itself is never left for the voice to read.
    for symbol in "$\u20ac\u00a3%\u00b0#":
        assert symbol not in normalize(f"a {symbol}5 b 5{symbol} c {symbol} d")


def test_markup_never_reaches_the_voice():
    check([
        ("**Great!** \U0001F600 <thinking>plan</thinking>Sure.", "Great! Sure."),
        ("It takes 3.5 hours \u2014 okay?", "It takes three point five hours, okay?"),
        ("Tom & Jerry [laughs] with Dr. Shah", "Tom and Jerry with Doctor Shah"),
        ("e.g. bring ID, etc.", "for example, bring ID, and so on"),
    ])


def test_plain_sentences_pass_through_untouched():
    plain = "Sure, I can help with that. Could you give me your date of birth?"
    assert normalize(plain) == plain
    assert normalize("  spaced   out \n text ") == "spaced out text"
    assert normalize("") == ""


def test_it_is_fast_enough_to_sit_in_front_of_every_sentence():
    heavy = "Amara Okonkwo, born 6/2/1995, phone 415-555-0199, owes $1,250.75; email a.o95@gmail.com or see https://example.com/pay by Dec 22nd at 2:30 PM."
    plain = "Sure, I can help with that. Could you give me your date of birth?"
    normalize(heavy)  # warm up
    rounds = 2000
    started = time.perf_counter()
    for _ in range(rounds):
        normalize(heavy)
    heavy_us = (time.perf_counter() - started) / rounds * 1e6
    started = time.perf_counter()
    for _ in range(rounds):
        normalize(plain)
    plain_us = (time.perf_counter() - started) / rounds * 1e6
    # Generous ceilings (a slow CI machine); typical figures are about 150 and 10 microseconds.
    assert heavy_us < 3000, f"{heavy_us:.0f} microseconds for a sentence with everything in it"
    assert plain_us < 300, f"{plain_us:.0f} microseconds for a sentence with nothing to rewrite"


@pytest.mark.parametrize("written", ["13/45", "v2.5", "x", "!!!", "(415)", "12:", "$", "Dr.", "@", "1,2,3", "0", "007"])
def test_odd_input_never_raises(written):
    assert isinstance(normalize(written), str)
