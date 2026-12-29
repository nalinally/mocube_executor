"""カメラで位置を確かめられているときの止め方. 本当の位置を指令で動かして確かめる."""

from mocube_executor.move_runner import Move, MoveRunner, Observation, Status
import pytest

EDGE = 0.1131
GAIN = 0.0025705
CONTACT = (2, 'f')


class Bench:
    """ID1 を ID0 の横で動かす台. 測定は本当の位置そのまま、指令は delay 秒遅れて効く."""

    def __init__(self, axis=1, sign=1, after_extra=(), ratio=1.0, delay=0.15, jam=None,
                 ir=lambda offset: True, visible=lambda t: True, **kwargs):
        cell = [1, 0, 0]
        cell[axis] = sign
        before = {0: (0, 0, 0), 1: (1, 0, 0), 2: (0, sign, 0), **dict(after_extra)}
        move = Move(1, before, {**before, 1: tuple(cell)}, [(0, 2, 100.0)], EDGE / GAIN / 100)
        self.runner = MoveRunner(move, EDGE, 0.01, 3.0, 5.0, **kwargs)
        self.runner._expected = {(2, 'f', 1)}
        self.axis, self.sign, self.ratio, self.jam = axis, sign, ratio, jam
        self.ir, self.visible, self.delay = ir, visible, delay
        self.x, self.t, self.seen, self.received = 0.0, 100.0, 0.0, 0.0
        self.queue, self.angle, self.log = [], 0.0, []

    def run(self, limit=60.0):
        while not self.runner.finished:
            assert self.t < 100.0 + limit
            place = [EDGE, 0.0, 0.0]
            place[self.axis] = self.sign * self.x
            positions = {i: tuple(v * EDGE for v in c) for i, c in self.runner.move.before.items()}
            positions[1] = tuple(place)
            if self.visible(self.t - 100.0):
                self.seen = self.t
            if abs(self.x - EDGE) < 0.011 and self.ir(self.x - EDGE):
                self.received = self.t
            commands = self.runner.update(self.t, Observation(
                set(positions), positions, {CONTACT: (1, self.received)}, {1: (self.seen,) * 3}))
            self.queue += [(self.t + self.delay, a) for _, _, a in commands]
            self.log += [(self.t, a) for _, _, a in commands]
            while self.queue and self.queue[0][0] <= self.t:
                self.angle = self.queue.pop(0)[1]
            x = self.x + self.angle * GAIN * self.ratio * 0.02
            if self.jam is None or x < self.jam * EDGE:
                self.x = x
            self.t += 0.02
        return self.runner.status

    @property
    def error_mm(self):
        return (self.x - EDGE) * 1000


@pytest.mark.parametrize('ratio', [1.0, 0.85, 0.6])
def test_stops_at_the_same_place_whatever_the_speed(ratio):
    bench = Bench(ratio=ratio)
    assert bench.run() == Status.DONE
    assert abs(bench.error_mm) < 2.0
    assert bench.runner.warning == ''


def test_slows_down_by_distance_not_by_time():
    bench = Bench(ratio=0.5)
    bench.run()
    assert [round(a, 3) for _, a in bench.log[:2]] == [10.0, 3.0]
    expected = 0.9 * EDGE / (10 * GAIN * 0.5)
    assert bench.log[1][0] - bench.log[0][0] == pytest.approx(expected, abs=0.3)


def test_does_not_stop_on_early_ir():
    bench = Bench(ir=lambda offset: True)  # 11 mm 手前から受かる
    bench.run()
    assert abs(bench.error_mm) < 2.0


def test_up_commands_are_not_raised_while_the_camera_sees():
    bench = Bench(axis=2, up_speed_ratio=0.7)
    assert bench.run() == Status.DONE
    assert bench.log[0][1] == pytest.approx(10.0)


def test_adjusts_after_a_large_overshoot():
    bench = Bench(delay=0.4)
    assert bench.run() == Status.DONE
    assert abs(bench.error_mm) <= 2.0
    assert min(a for _, a in bench.log) < 0


def test_finds_ir_by_moving_a_little_and_comes_back():
    bench = Bench(ir=lambda offset: offset > 0.0025)
    assert bench.run() == Status.DONE
    assert bench.runner.warning == '' and abs(bench.error_mm) <= 2.0


def test_succeeds_with_a_warning_when_ir_never_comes():
    bench = Bench(ir=lambda offset: False)
    assert bench.run() == Status.DONE
    assert "(2, 'f', 1)" in bench.runner.warning and abs(bench.error_mm) <= 2.0


def test_does_not_go_past_the_target_when_blocked_or_going_down():
    for kwargs in ({'after_extra': {3: (1, 2, 0)}},
                   {'axis': 2, 'sign': -1, 'after_extra': {3: (0, 0, -1)}}):
        bench = Bench(ir=lambda offset: False, delay=0.0, **kwargs)
        highest = []
        update = bench.runner.update
        bench.runner.update = lambda *a: highest.append(bench.error_mm) or update(*a)
        assert bench.run() == Status.DONE
        assert max(highest) < 1.0 and min(e for e in highest[-200:]) < -2.5


def test_stops_soon_when_jammed():
    bench = Bench(jam=0.84)
    assert bench.run() == Status.FAILED
    assert '引っかかった' in bench.runner.error
    assert bench.t - 100.0 < 0.84 * EDGE / (10 * GAIN) + 1.5
    assert bench.log[-1][1] == 0.0


def test_accepts_a_contact_just_before_the_target():
    bench = Bench(jam=0.985)
    assert bench.run() == Status.DONE


def test_continues_through_a_short_loss_of_the_camera():
    bench = Bench(visible=lambda t: not 1.0 < t < 1.8)
    assert bench.run() == Status.DONE
    assert bench.runner.warning == '' and bench.log[1][0] > 103.0


def test_falls_back_to_ir_after_a_long_loss():
    bench = Bench(visible=lambda t: t < 1.0)
    assert bench.run() == Status.DONE
    assert bench.log[1][0] == pytest.approx(102.0, abs=0.1)  # 1 秒待ってから、ゆっくりに落とす
    assert bench.log[1][1] == pytest.approx(3.0)
    assert bench.error_mm < -8.0  # 赤外線が受かった手前で止まる


def test_loss_without_ir_fails_as_before():
    bench = Bench(visible=lambda t: t < 1.0, ir=lambda offset: False)
    assert bench.run() == Status.FAILED


def test_can_be_turned_off():
    bench = Bench(use_vision=False)
    assert bench.run() == Status.DONE
    assert bench.error_mm < -8.0
