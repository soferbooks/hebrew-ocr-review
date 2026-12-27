from hebrew_ocr_review.engines import batches


def test_long_lines_go_a_few_at_a_time():
    column, across = (900, 60), (2980, 50)
    b = batches([column] * 100 + [across] * 10)
    assert [k for p in b for k in p] == list(range(110))
    assert max(map(len, b)) == 64 and max(len(p) for p in b if p[-1] >= 100 and p[0] >= 100) <= 6
    assert batches([]) == [] and batches([(90000, 40)]) == [[0]]
