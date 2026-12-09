from decode_ceiling import ceiling


def test_decode_ceiling_matches_chapter():
    # 14 GB against 3.35 TB/s is about 4 ms per token, ceiling near 240 tok/s; 140 is ~60 percent.
    ms, tps = ceiling(14e9, 3.35e12)
    assert 4.0 < ms < 4.3
    assert 235 < tps < 245
    assert 0.55 < 140 / tps < 0.62
