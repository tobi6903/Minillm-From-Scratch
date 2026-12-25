from minillm.evaluation.rubric import rubric, score


def test_rubric():
    ask = "Features: Dialogue\n\nWords: dog, ball\n\nSummary: a dog plays."
    good = rubric(ask, 'The dog saw two balls. "Fun!" he said.', True)
    bad = rubric(ask, "the cat the cat the cat the cat", False)
    assert good["words"] == 1.0 and good["dialogue"] == 1.0 and good["ended"] == 1.0
    assert score(good) > score(bad)
