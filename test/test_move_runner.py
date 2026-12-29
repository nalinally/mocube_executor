from mocube_executor.move_runner import (
    expected_receptions,
    Move,
    MoveRunner,
    Observation,
    OVERSHOOT_CELLS,
    Status,
)
import pytest

EDGE = 0.1131
# ID0 の +x 側の ID1 を +y へ 1 マス。支えは ID2
START = {0: (0, 0, 0), 1: (1, 0, 0), 2: (0, 1, 0)}
END = {0: (0, 0, 0), 1: (1, 1, 0), 2: (0, 1, 0)}
NEW_CONTACT = (2, 'f')


def move(before=START, after=END):
    return Move(1, dict(before), dict(after), [(0, 2, 100.0)], 1.0)


def runner(require_ir=True, fast_speed=100.0, fast_time=10.0, slow_speed=100.0,
           drive_timeout_ratio=3.0, commands=((0, 2, 100.0),), **kwargs):
    """既定では速さを落とさない (止め方のテスト用). 2 段の速さは fast_* と slow_speed で."""
    m = move(**kwargs)
    m.commands = list(commands)
    return MoveRunner(m, EDGE, 0.01, 1.0, 1.0, require_ir,
                      drive_timeout_ratio, fast_speed, fast_time, slow_speed)


def two_speed(**kwargs):
    return runner(fast_time=0.9, slow_speed=30.0, **kwargs)


def observe(positions, receptions=None, online=None):
    online = set(positions) if online is None else set(online)
    meters = {i: tuple(v * EDGE for v in c) for i, c in positions.items()}
    return Observation(online, meters, receptions or {})


def at(progress, base=START):
    return {**base, 1: (1, progress, 0)}


def test_expected_receptions_only_for_new_contacts():
    assert expected_receptions(START, END) == {(2, 'f', 1)}


def test_stops_when_ir_received_at_target_shape():
    r = runner()
    assert r.update(100.0, observe(START)) == [(0, 2, 100.0)]
    assert r.status == Status.DRIVING and r.started
    assert r.update(100.5, observe(at(0.5))) == []
    assert r.update(100.9, observe(at(0.9), {NEW_CONTACT: (1, 100.9)})) == [(0, 2, 0.0)]
    assert r.status == Status.VERIFYING
    assert r.update(101.0, observe(END, {NEW_CONTACT: (1, 101.0)})) == []
    assert r.status == Status.DONE


def test_keeps_driving_on_ir_when_shape_is_not_reached():
    r = runner()
    r.update(100.0, observe(START))
    assert r.update(100.2, observe(at(0.2), {NEW_CONTACT: (1, 100.2)})) == []
    assert r.status == Status.DRIVING


def test_ignores_ir_received_before_start():
    r = runner()
    r.update(100.0, observe(START))
    assert r.update(100.9, observe(at(0.9), {NEW_CONTACT: (1, 99.0)})) == []
    assert r.status == Status.DRIVING


def test_does_not_stop_at_one_cell_without_ir():
    r = runner()
    r.update(100.0, observe(START))
    assert r.update(101.0, observe(END)) == []
    assert r.status == Status.DRIVING


def test_returns_to_one_cell_after_overshoot_then_stops():
    r = runner()
    r.update(100.0, observe(START))
    assert r.update(101.4, observe(at(1.1))) == []
    assert r.update(101.5, observe(at(1.14))) == [(0, 2, -100.0)]
    assert r.status == Status.RETURNING
    assert r.active_commands == [(0, 2, -100.0)]
    assert r.update(101.7, observe(at(1.05))) == []
    assert r.update(102.0, observe(at(1.0))) == [(0, 2, 0.0)]
    assert r.status == Status.VERIFYING
    assert r.active_commands == []
    assert r.update(102.1, observe(END, {NEW_CONTACT: (1, 102.1)})) == []
    assert r.status == Status.DONE


def test_stops_on_ir_while_returning():
    r = runner()
    r.update(100.0, observe(START))
    r.update(101.5, observe(at(1.5)))
    assert r.update(101.6, observe(at(1.4), {NEW_CONTACT: (1, 101.6)})) == [(0, 2, 0.0)]
    assert r.status == Status.VERIFYING


def test_fails_when_ir_never_comes_after_returning():
    r = runner()
    r.update(100.0, observe(START))
    r.update(101.5, observe(at(1.5)))
    r.update(102.0, observe(at(1.0)))
    r.update(103.5, observe(at(1.0)))
    assert r.status == Status.FAILED
    assert '赤外線' in r.error


def test_stops_at_one_cell_without_returning_when_blocked_ahead():
    before = {**START, 3: (1, 2, 0)}
    after = {**END, 3: (1, 2, 0)}
    r = runner(before=before, after=after)
    r.update(100.0, observe(before))
    assert r.update(100.9, observe(at(0.9, before))) == []
    assert r.update(101.0, observe(at(1.0, before))) == [(0, 2, 0.0)]
    assert r.status == Status.VERIFYING


def test_blocked_ahead_looks_at_every_moving_module():
    # 先頭の ID1 の先は空いているが、同時に動く ID4 (離れた塊) の 2 マス先に ID3 がいる
    before = {**START, 4: (3, 0, 0), 3: (3, 2, 0)}
    after = {**END, 4: (3, 1, 0), 3: (3, 2, 0)}
    assert runner(before=before, after=after)._blocked_ahead
    # 一緒に動くモジュールが 2 マス先にいても、ふさがっているとはみなさない
    before = {**START, 4: (1, 2, 0)}
    after = {**END, 4: (1, 3, 0)}
    assert not runner(before=before, after=after)._blocked_ahead


def test_stops_at_one_cell_when_ir_is_not_required():
    r = runner(require_ir=False)
    r.update(100.0, observe(START))
    assert r.update(100.5, observe(at(0.5))) == []
    assert r.update(101.0, observe(END)) == [(0, 2, 0.0)]
    r.update(101.1, observe(END))
    assert r.status == Status.DONE


def test_stops_servos_when_position_never_advances():
    r = runner()
    r.update(100.0, observe(START))
    assert r.update(102.9, observe(START)) == []
    assert r.update(103.1, observe(START)) == [(0, 2, 0.0)]
    assert r.status == Status.FAILED
    assert '時間内' in r.error


def test_stops_servos_when_module_goes_offline():
    r = runner()
    r.update(100.0, observe(START))
    assert r.update(100.5, observe(START, online=(1, 2))) == [(0, 2, 0.0)]
    assert r.status == Status.FAILED


def test_refuses_to_start_when_shape_differs_from_before():
    r = runner()
    assert r.update(100.0, observe({**START, 2: (0, 2, 0)})) == []
    assert r.status == Status.FAILED
    assert not r.started
    assert '手の前' in r.error


def test_fails_when_modules_never_appear():
    r = runner()
    r.update(100.0, Observation())
    assert r.status == Status.WAITING
    r.update(102.0, Observation())
    assert r.status == Status.FAILED
    assert not r.started


def test_slows_down_after_fast_time_and_stops_on_ir():
    r = two_speed()
    assert r.update(100.0, observe(START)) == [(0, 2, 100.0)]
    assert r.update(100.5, observe(at(0.5))) == []
    assert r.status == Status.DRIVING
    assert r.update(100.9, observe(at(0.9))) == [(0, 2, 30.0)]
    assert r.status == Status.SLOW
    assert r.active_commands == [(0, 2, 30.0)]
    assert r.update(101.1, observe(at(0.96))) == []
    assert r.update(101.2, observe(at(0.99), {NEW_CONTACT: (1, 101.2)})) == [(0, 2, 0.0)]
    assert r.status == Status.VERIFYING


def test_stops_on_ir_before_slowing_down():
    r = two_speed()
    r.update(100.0, observe(START))
    assert r.update(100.8, observe(at(0.8), {NEW_CONTACT: (1, 100.8)})) == [(0, 2, 0.0)]
    assert r.status == Status.VERIFYING


def test_returns_slowly_after_overshoot_in_slow_phase():
    r = two_speed()
    r.update(100.0, observe(START))
    r.update(100.9, observe(at(0.9)))
    assert r.update(102.9, observe(at(1.5))) == [(0, 2, -30.0)]
    assert r.status == Status.RETURNING


def test_starts_slow_when_fast_time_is_zero():
    r = runner(fast_time=0.0, slow_speed=30.0)
    assert r.update(100.0, observe(START)) == [(0, 2, 30.0)]
    assert r.status == Status.SLOW


def test_deadline_allows_for_slow_phase():
    r = two_speed(drive_timeout_ratio=1.0)
    # 1 マスの見込み: 0.9 秒 + 0.1 マス / 0.3 倍 = 約 1.23 秒
    r.update(100.0, observe(START))
    r.update(100.9, observe(at(0.9)))
    assert r.update(101.2, observe(at(0.95))) == []
    assert r.update(101.3, observe(at(0.95))) == [(0, 2, 0.0)]
    assert '時間内' in r.error


def test_slow_speed_is_a_constant_shared_by_all_servos():
    r = two_speed(commands=[(0, 2, 200.0), (1, 4, -100.0)])
    r.update(100.0, observe(START))
    assert r.update(100.9, observe(at(0.9))) == [(0, 2, 30.0), (1, 4, -15.0)]


def test_does_not_speed_up_when_slow_speed_is_larger():
    r = runner(fast_time=0.5, slow_speed=300.0)
    r.update(100.0, observe(START))
    assert r.update(100.5, observe(at(0.5))) == [(0, 2, 100.0)]
    assert r.status == Status.SLOW


def test_rejects_bad_slow_speed():
    with pytest.raises(ValueError):
        runner(slow_speed=0.0)


def test_rejects_bad_fast_speed_and_time():
    with pytest.raises(ValueError):
        runner(fast_speed=0.0)
    with pytest.raises(ValueError):
        runner(fast_time=-1.0)


def test_defaults_drive_at_10_for_3_5_seconds_then_at_3():
    m = move()
    r = MoveRunner(m, EDGE, 0.01, 1.0, 1.0)
    assert r.update(100.0, observe(START)) == [(0, 2, 10.0)]
    assert r.status == Status.DRIVING
    assert r.update(103.4, observe(at(0.3))) == []
    assert r.update(103.5, observe(at(0.35))) == [(0, 2, 3.0)]
    assert r.status == Status.SLOW
    assert r.update(104.0, observe(at(0.4))) == []
    assert r.update(110.0, observe(at(0.9), {NEW_CONTACT: (1, 110.0)})) == [(0, 2, 0.0)]
    assert r.status == Status.VERIFYING


def test_fast_speed_is_a_constant_shared_by_all_servos():
    r = runner(fast_speed=10.0, fast_time=1.0, commands=[(0, 2, 200.0), (1, 4, -100.0)])
    assert r.update(100.0, observe(START)) == [(0, 2, 10.0), (1, 4, -5.0)]


def test_deadline_uses_fast_and_slow_speeds():
    # 指令 100 で 1 マス 1 秒。速さ 10 で 2 秒 = 0.2 マス、残り 0.8 マスを速さ 5 で 16 秒、計 18 秒
    r = runner(fast_speed=10.0, fast_time=2.0, slow_speed=5.0, drive_timeout_ratio=1.0)
    assert r.expected_drive_s() == pytest.approx(18.0)
    # 速い区間だけで 1 マス進むなら、その速さで 1 マスの時間
    r = runner(fast_speed=50.0, fast_time=5.0, slow_speed=5.0)
    assert r.expected_drive_s() == pytest.approx(2.0)


def test_overshoot_is_50_over_44_cells():
    assert OVERSHOOT_CELLS == pytest.approx((10 * 3.5 + 3 * 5) / (10 * 3.5 + 3 * 3))


def test_defaults_return_at_3_all_the_way_back():
    r = MoveRunner(move(), EDGE, 0.01, 1.0, 1.0)
    r.update(100.0, observe(START))
    r.update(103.5, observe(at(0.8)))
    assert r.update(106.0, observe(at(1.14))) == [(0, 2, -3.0)]
    assert r.status == Status.RETURNING
    assert r.update(106.5, observe(at(1.1))) == []
    assert r.active_commands == [(0, 2, -3.0)]
    assert r.update(107.5, observe(at(1.0))) == [(0, 2, 0.0)]
    assert r.status == Status.VERIFYING


def vertical(step, **kwargs):
    """ID1 を step (+1 か -1) だけ上下に動かす手. 速さ 10 -> 3、上向きの速さは指令の 0.8 倍."""
    before = {0: (0, 0, 0), 1: (1, 0, 0), 2: (0, 0, step)}
    after = {**before, 1: (1, 0, step)}
    m = Move(1, before, after, [(0, 2, -10.0 * step)], 4.4)
    return before, MoveRunner(m, EDGE, 0.01, 1.0, 1.0, True, 4.0, 10.0, 3.5, 3.0,
                              up_speed_ratio=0.8, **kwargs)


def test_up_commands_are_raised_but_not_when_returning_down():
    before, r = vertical(1)
    assert r.update(100.0, observe(before)) == [(0, 2, pytest.approx(-12.5))]
    assert r.update(103.5, observe({**before, 1: (1, 0, 0.8)})) == [(0, 2, pytest.approx(-3.75))]
    assert r.update(108.5, observe({**before, 1: (1, 0, 1.2)})) == [(0, 2, pytest.approx(3.0))]
    assert r.status == Status.RETURNING


def test_down_commands_are_raised_only_when_returning_up():
    before, r = vertical(-1)
    assert r.update(100.0, observe(before)) == [(0, 2, pytest.approx(10.0))]
    assert r.update(103.5, observe({**before, 1: (1, 0, -0.8)})) == [(0, 2, pytest.approx(3.0))]
    assert r.update(108.5, observe({**before, 1: (1, 0, -1.2)})) == [(0, 2, pytest.approx(-3.75))]


def test_down_commands_are_raised_when_the_other_side_is_rising():
    # 床に 2 台。ID1 の座標が下がるのは、ID0 が上がるということ
    before = {0: (0, 0, 0), 1: (1, 0, 0)}
    m = Move(1, before, {**before, 1: (1, 0, -1)}, [(0, 2, 10.0)], 4.4)
    r = MoveRunner(m, EDGE, 0.01, 1.0, 1.0, up_speed_ratio=0.8)
    assert r.update(100.0, observe(before)) == [(0, 2, pytest.approx(12.5))]


def test_horizontal_commands_are_not_raised():
    m = move()
    r = MoveRunner(m, EDGE, 0.01, 1.0, 1.0, fast_speed=100.0, up_speed_ratio=0.8)
    assert r.update(100.0, observe(START)) == [(0, 2, 100.0)]


@pytest.mark.parametrize('ratio', [0.0, -1.0, 1.1])
def test_rejects_bad_up_speed_ratio(ratio):
    with pytest.raises(ValueError):
        MoveRunner(move(), EDGE, 0.01, 1.0, 1.0, up_speed_ratio=ratio)
