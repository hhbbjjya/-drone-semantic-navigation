import time

import pytest

from dsn_protocol import timing


def test_ntp_symmetric_path_recovers_offset():
    # edge clock = 0, server clock = +250 ms, one-way delay 30 ms each way, server work 5 ms
    t1 = 1000
    t2 = t1 + 30 + 250
    t3 = t2 + 5
    t4 = (t3 - 250) + 30
    assert timing.ntp_offset_ms(t1, t2, t3, t4) == pytest.approx(250.0)
    assert timing.ntp_delay_ms(t1, t2, t3, t4) == pytest.approx(60.0)


def test_ntp_asymmetric_path_error_is_half_the_asymmetry():
    # uplink 80 ms, downlink 20 ms -> offset error = (80 - 20) / 2 = 30 ms
    t1 = 0
    t2 = t1 + 80 + 100  # true offset 100
    t3 = t2
    t4 = (t3 - 100) + 20
    est = timing.ntp_offset_ms(t1, t2, t3, t4)
    delay = timing.ntp_delay_ms(t1, t2, t3, t4)
    assert est - 100 == pytest.approx(30.0)
    assert abs(est - 100) <= delay / 2


def test_conversions_and_uplink_latency():
    off = 250.0
    assert timing.server_to_edge_ms(1250, off) == 1000
    assert timing.edge_to_server_ms(1000, off) == 1250
    assert timing.uplink_latency_ms(1000, 1330, off) == pytest.approx(80.0)


def test_clocks_behave():
    a = timing.mono_ns()
    time.sleep(0.01)
    assert timing.elapsed_ms(a) >= 9.0
    assert isinstance(timing.wall_ms(), int)
