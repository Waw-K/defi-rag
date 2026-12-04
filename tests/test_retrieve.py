from defi_rag.retrieve import passage, rrf


def test_rrf_rewards_documents_ranked_high_by_both_retrievers():
    # 2 is second in both lists, 1 and 3 are first in one list only and absent from the other
    assert rrf([[1, 2, 4], [3, 2, 5]])[0] == 2
    assert set(rrf([[1, 2], [3]])) == {1, 2, 3}


def test_rrf_keeps_order_of_a_single_ranking():
    assert rrf([[7, 3, 9]]) == [7, 3, 9]


def test_passage_prefixes_heading_path_without_repeating_title():
    chunk = {"title": "Fees", "section": "Fees > Protocol fee", "text": "Off by default."}
    assert passage(chunk) == "Fees > Protocol fee\nOff by default."
    assert passage({**chunk, "section": "Setup"}) == "Fees > Setup\nOff by default."
    assert passage({**chunk, "section": ""}) == "Fees\nOff by default."
