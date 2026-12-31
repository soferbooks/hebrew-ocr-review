from hebrew_ocr_review.engines import batches


def test_long_lines_go_a_few_at_a_time():
    column, across = (900, 60), (2980, 50)
    b = batches([column] * 100 + [across] * 10)
    assert [k for p in b for k in p] == list(range(110))
    assert max(map(len, b)) == 64 and max(len(p) for p in b if p[-1] >= 100 and p[0] >= 100) <= 6
    assert batches([]) == [] and batches([(90000, 40)]) == [[0]]


def test_a_sliver_is_passed_over(tmp_path, monkeypatch, capsys):
    """A line picture one dot high (a stray cut) reads as nothing, and no engine is given it."""
    import json
    import sys

    from PIL import Image

    from hebrew_ocr_review import engines
    Image.new('L', (2335, 1), 255).save(tmp_path / 'a.png')
    json.dump([['a', str(tmp_path / 'a.png')]], open(tmp_path / 'list.json', 'w'))
    monkeypatch.setattr(sys, 'argv', ['engines.py', 'tess:heb', str(tmp_path / 'list.json'), str(tmp_path / 'out.json'),
                                      json.dumps({'tessdata': str(tmp_path)})])
    engines.main()
    assert json.load(open(tmp_path / 'out.json', encoding='utf8')) == {'a': ''}
