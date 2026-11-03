from mocube_executor.move_runner import (
    expected_receptions,
    Move,
    MoveRunner,
    Observation,
    Status,
)

EDGE = 0.1131
# ID0 の +y 側の ID1 を +x へ 1 マス。支えは ID2
START = {0: (0, 0, 0), 1: (0, 1, 0), 2: (1, 0, 0)}
END = {0: (0, 0, 0), 1: (1, 1, 0), 2: (1, 0, 0)}
NEW_CONTACT = (2, 'f')


def move(before=START, after=END):
    return Move(1, dict(before), dict(after), [(0, 2, 100.0)], 1.0)


def runner(require_ir=True, **kwargs):
    return MoveRunner(move(**kwargs), EDGE, 0.01, 1.0, 1.0, require_ir)


def observe(positions, receptions=None, online=None):
    online = set(positions) if online is None else set(online)
    meters = {i: tuple(v * EDGE for v in c) for i, c in positions.items()}
    return Observation(online, meters, receptions or {})


def at(progress, base=START):
    return {**base, 1: (progress, 1, 0)}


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


def test_returns_half_cell_after_overshoot_then_stops():
    r = runner()
    r.update(100.0, observe(START))
    assert r.update(101.4, observe(at(1.4))) == []
    assert r.update(101.5, observe(at(1.5))) == [(0, 2, -100.0)]
    assert r.status == Status.RETURNING
    assert r.active_commands == [(0, 2, -100.0)]
    assert r.update(101.7, observe(at(1.3))) == []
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
    before = {**START, 3: (2, 1, 0)}
    after = {**END, 3: (2, 1, 0)}
    r = runner(before=before, after=after)
    r.update(100.0, observe(before))
    assert r.update(100.9, observe(at(0.9, before))) == []
    assert r.update(101.0, observe(at(1.0, before))) == [(0, 2, 0.0)]
    assert r.status == Status.VERIFYING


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
    assert r.update(100.0, observe({**START, 2: (2, 0, 0)})) == []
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
