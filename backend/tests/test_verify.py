from app.verify import check_claim, decide, split_claims, verify_answer

EV = {1: "The complaint handler must send a final response within 15 business days of receipt."}


def test_supported_sentence():
    assert check_claim("The handler must send a final response within 15 business days [1].", EV).supported


def test_wrong_number_is_caught():
    r = check_claim("The handler must send a final response within 20 business days [1].", EV)
    assert not r.supported and r.missing_numbers == ["20"]


def test_missing_and_invalid_citations():
    assert check_claim("A final response is sent within 15 business days.", EV).reason == "no citation"
    assert check_claim("A final response is sent within 15 business days [7].", EV).reason == "citation points to no evidence"


def test_unrelated_words_fail_support():
    r = check_claim("Members receive a free toaster and a holiday voucher [1].", EV)
    assert not r.supported and r.word_support < 0.8


def test_marker_after_full_stop_stays_with_sentence():
    assert split_claims("First fact. [1] Second fact [2].") == ["First fact [1].", "Second fact [2]."]


def test_decide():
    good = verify_answer("A final response within 15 business days of receipt [1].", EV)
    bad = verify_answer("A final response within 20 business days [1].", EV)
    assert decide(good, 0, 2) == "pass"
    assert decide(bad, 0, 2) == "retry"
    assert decide(bad, 2, 2) == "fail"
    assert decide(good + bad, 2, 2) == "partial"
    assert decide([], 0, 2) == "fail"


def test_percent_spellings_match():
    ev = {1: "The pass mark for the assessment is 80%."}
    assert check_claim("The pass mark for the assessment is 80 percent [1].", ev).supported
    assert check_claim("The pass mark for the assessment is 80 per cent [1].", ev).supported


def test_header_words_count_as_support():
    ev = {1: "Staff Data Protection Training Policy. Passing the assessment. The pass mark for the assessment is 80%."}
    assert check_claim("The pass mark for the data protection assessment is 80% [1].", ev).supported
