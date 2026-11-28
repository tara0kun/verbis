from trainbox import wire_recv, wire_send


def test_both_sides_agree():
    assert wire_send.CHUNK == wire_recv.CHUNK


def test_size_is_four_k():
    assert wire_send.CHUNK == 4096


def test_round_trip():
    n = wire_send.frames(10000)
    assert wire_recv.buffer_for(n) >= 10000
