"""
1 手の実行の中身: サーボを回し、赤外線と位置を見て止めて、確かめる.

ROS に依存しないので単体テストできる。ノードは move_server.py。
手をまたぐ状態は持たない。ID はすべて実機の ID。

止め方:
  1. 指令の大きさを fast_speed [deg] にして fast_time [s] 回し、そのあと slow_speed [deg] に
     落としてゆっくり回す (行き過ぎないように。scripts/straddle_move_test.py と同じ考え)。
     上向き (+z) に動かすときは荷重で遅くなるので、指令を 1 / up_speed_ratio 倍にして補う
  2. 新しい接触の赤外線をすべて受け、全モジュールが目的の格子点に最も近ければ止める (速い間も、ゆっくりの間も)
  3. 赤外線を受けないまま OVERSHOOT_CELLS (約 1.14) マス進んだら、ゆっくりの速さ (slow_speed) のまま
     逆に回し、1 マスの位置まで戻して止める
     (戻っている間も 2 で止める)。2 マス先にモジュールがいる手は正面に突き当たって進めないので、
     戻らずに 1 マスの位置で止める
止めたあと、位置のずれと赤外線を確かめる。どちらかが取れなければ失敗にする。
"""

from dataclasses import dataclass, field
from enum import Enum

from mocube_estimator.geometry import contacts, FACES, POSITIVE_FACE
import numpy as np

STOP_ANGLE = 0.0  # 回転モードでは 0 で停止
# 手の向きにこれだけ進んだら戻り始める [マス]。速さ 10 で 3.5 秒 + 速さ 3 で 5 秒 (50 deg·s) 進んだ位置。
# 1 マスは速さ 10 で 3.5 秒 + 速さ 3 で 3 秒 (44 deg·s) (speed_gain_mm をそう決めた)
OVERSHOOT_CELLS = 50.0 / 44.0
RETURN_CELLS = 1.0     # 戻るときに止める位置 [マス]


class Status(Enum):
    WAITING = 'waiting'    # 全モジュールの位置が揃うのを待っている
    DRIVING = 'driving'    # サーボを速い指令 (fast_speed) で回している
    SLOW = 'slow'          # 指令を落としてゆっくり回し、赤外線を待っている
    RETURNING = 'returning'  # 行き過ぎたので逆に回している
    VERIFYING = 'verifying'  # 止めて、位置と赤外線の確認を待っている
    DONE = 'done'
    FAILED = 'failed'


@dataclass
class Observation:
    """ある時刻のモジュールの様子."""

    online: set = field(default_factory=set)
    positions: dict = field(default_factory=dict)  # ID -> 位置 [m] (位置が決まったものだけ)
    receptions: dict = field(default_factory=dict)  # (ID, 面) -> (送信元 ID, 受信時刻)


@dataclass
class Move:
    """1 手. commands は [(ID, サーボ, 回転指令), ...]、before と after は {ID: 格子座標}."""

    module: int
    before: dict
    after: dict
    commands: list
    duration_s: float


def expected_receptions(before, after):
    """手で新しくできる接触について、赤外線を受けるはずの (受信側 ID, 面, 送信元 ID) を返す."""
    return {
        (lower, FACES[POSITIVE_FACE[axis]], upper)
        for lower, upper, axis in contacts(after) - contacts(before)
    }


class MoveRunner:
    """
    1 手を進める.

    update() を周期的に呼ぶと、今送るべきサーボ指令 [(ID, サーボ, 回転指令), ...] を返す。
    時刻は赤外線の受信時刻と同じ UNIX time [s]。
    """

    def __init__(self, move, edge_length, position_tolerance, verify_timeout,
                 start_timeout, require_ir=True, drive_timeout_ratio=4.0,
                 fast_speed=10.0, fast_time=3.5, slow_speed=3.0, up_speed_ratio=1.0):
        """
        パラメータ.

        move: 実行する手 (Move)
        edge_length: モジュールの一辺 [m]
        position_tolerance: 手の前後の位置のずれの許容 [m]
        verify_timeout: 止めたあと、確認が取れるまで待つ時間 [s]
        start_timeout: 開始時に全モジュールの位置が揃うまで待つ時間 [s]
        require_ir: 新しくできる接触の赤外線の受信も確認するか。
          False なら赤外線を見ず、1 マス進んだ位置で止める
        drive_timeout_ratio: サーボを回し続けてよい時間 (速い区間とゆっくりの区間で 1 マス進む
          見込みの時間に対する倍率)。位置の推定が進まないときに回り続けないための上限
        fast_speed: 初めの速い回転指令の大きさ [deg]
        fast_time: fast_speed で回す時間 [s]。0 なら初めからゆっくり
        slow_speed: そのあとのゆっくりな回転指令の大きさ [deg]
          fast_speed と slow_speed は、手の指令が複数のサーボなら、いちばん大きい指令がこの大きさに
          なるよう、どれも同じ比で変える (動きの向きを変えないため)。手の指令より大きければ落とさない
        up_speed_ratio: 上向きに動かすときの、本当の速さ / 指令どおりの速さ (0 より大きく 1 以下)。
          上向きの指令をこれで割る。位置の推定も同じ値で補正しておくこと (state_estimator の up_speed_ratio)
        """
        if fast_speed <= 0.0 or slow_speed <= 0.0:
            raise ValueError(
                f'fast_speed と slow_speed は 0 より大きくしてください: {fast_speed}, {slow_speed}')
        if fast_time < 0.0:
            raise ValueError(f'fast_time は 0 以上にしてください: {fast_time}')
        if not 0.0 < up_speed_ratio <= 1.0:
            raise ValueError(
                f'up_speed_ratio は 0 より大きく 1 以下にしてください: {up_speed_ratio}')
        self.move = move
        self.edge_length = edge_length
        self.position_tolerance = position_tolerance
        self.verify_timeout = verify_timeout
        self.start_timeout = start_timeout
        self.require_ir = require_ir
        self.drive_timeout_ratio = drive_timeout_ratio
        self.fast_speed = fast_speed
        self.fast_time = fast_time
        self.slow_speed = slow_speed
        self.up_speed_ratio = up_speed_ratio
        largest = max((abs(angle) for _, _, angle in move.commands), default=0.0)
        self._fast_scale = min(1.0, fast_speed / largest) if largest > 0.0 else 1.0
        self._slow_scale = min(1.0, slow_speed / largest) if largest > 0.0 else 1.0
        self.status = Status.WAITING
        self.error = ''
        self.started = False  # サーボを回し始めたか
        self._deadline = None
        self._driving = []  # 今回している指令 [(ID, サーボ, 回転指令), ...]
        self._expected = expected_receptions(move.before, move.after)
        self._source = np.array(move.before[move.module], dtype=float)
        self._direction = np.subtract(move.after[move.module], move.before[move.module])
        # 動くモジュールのどれかの 2 マス先に、動かないモジュールがいるか (離れた塊を同時に動かす手もある)
        moving = {i for i, cell in move.before.items() if move.after.get(i) != cell}
        still = {cell for i, cell in move.before.items() if i not in moving}
        self._blocked_ahead = any(
            tuple(int(v) for v in np.add(move.before[i], 2 * self._direction)) in still
            for i in moving)
        self._start = 0.0
        self._slow_at = 0.0  # ゆっくりに落とす時刻

    @property
    def finished(self):
        return self.status in (Status.DONE, Status.FAILED)

    @property
    def active_commands(self):
        """今回している指令. ウォッチドッグを更新するために送り直す."""
        return list(self._driving)

    def update(self, now, observation):
        if self.status == Status.WAITING:
            return self._update_waiting(now, observation)
        if self.status in (Status.DRIVING, Status.SLOW):
            return self._update_driving(now, observation)
        if self.status == Status.RETURNING:
            return self._update_returning(now, observation)
        if self.status == Status.VERIFYING:
            return self._update_verifying(now, observation)
        return []

    def stop(self):
        """回しているサーボを止める指令を返す (中断用)."""
        commands = [(module, servo, STOP_ANGLE) for module, servo, _ in self._driving]
        self._driving = []
        return commands

    def fail(self, message):
        """失敗にして、回しているサーボを止める指令を返す."""
        self.status = Status.FAILED
        self.error = message
        return self.stop()

    def expected_drive_s(self):
        """速い区間とゆっくりの区間で 1 マス進む見込みの時間 [s]. duration_s は手の指令の速さでの時間."""
        fast_cells = self.fast_time * self._fast_scale / self.move.duration_s
        if fast_cells >= 1.0:
            return self.move.duration_s / self._fast_scale
        return self.fast_time + (1.0 - fast_cells) * self.move.duration_s / self._slow_scale

    def _scaled_commands(self, scale, sign=1.0):
        if sign * self._direction[2] > 0:  # 上向き (下向きの手で戻るときも)
            scale = scale / self.up_speed_ratio
        return [(m, s, sign * angle * scale) for m, s, angle in self.move.commands]

    def _slow_commands(self, sign=1.0):
        return self._scaled_commands(self._slow_scale, sign)

    def progress(self, observation):
        """動くモジュールが手の向きに何マス進んだか. 位置が分からなければ 0."""
        position = observation.positions.get(self.move.module)
        if position is None:
            return 0.0
        offset = np.asarray(position) - self._source * self.edge_length
        return float(np.dot(offset, self._direction)
                     / (np.dot(self._direction, self._direction) * self.edge_length))

    def _update_waiting(self, now, observation):
        if self._deadline is None:
            self._deadline = now + self.start_timeout
        ids = set(self.move.before)
        known = set(observation.positions) & observation.online
        if not ids <= known:
            if now > self._deadline:
                return self.fail(f'位置とオンラインが揃いません: 足りない ID {sorted(ids - known)}')
            return []
        wrong = self._wrong_positions(self.move.before, observation)
        if wrong:
            return self.fail(f'手の前の形と違います: 位置のずれ [m] {wrong}')
        self._start = now
        self._slow_at = now + self.fast_time
        self._deadline = now + self.expected_drive_s() * self.drive_timeout_ratio
        self._driving = self._scaled_commands(self._fast_scale)
        self.started = True
        self.status = Status.DRIVING
        if now >= self._slow_at:  # fast_time が 0 なら初めからゆっくり
            return self._begin_slow()
        return self.active_commands

    def _begin_slow(self):
        self.status = Status.SLOW
        self._driving = self._slow_commands()
        return self.active_commands

    def _update_driving(self, now, observation):
        problem = self._check_driving(now, observation)
        if problem:
            return self.fail(problem)
        if self._arrived(observation):
            return self._begin_verifying(now)
        progress = self.progress(observation)
        if self._blocked_ahead and progress >= RETURN_CELLS:
            return self._begin_verifying(now)
        if progress >= OVERSHOOT_CELLS:
            self.status = Status.RETURNING
            self._driving = self._slow_commands(-1.0)
            return self.active_commands
        if self.status == Status.DRIVING and now >= self._slow_at:
            return self._begin_slow()
        return []

    def _update_returning(self, now, observation):
        problem = self._check_driving(now, observation)
        if problem:
            return self.fail(problem)
        if self._arrived(observation) or self.progress(observation) <= RETURN_CELLS:
            return self._begin_verifying(now)
        return []

    def _check_driving(self, now, observation):
        """回し続けられないなら理由を返す."""
        missing = {module for module, _, _ in self._driving} - observation.online
        if missing:
            return f'オフラインになりました: {sorted(missing)}'
        if now > self._deadline:
            return f'時間内に止まれませんでした: 進み {self.progress(observation):.2f} マス'
        return ''

    def _begin_verifying(self, now):
        self.status = Status.VERIFYING
        self._deadline = now + self.verify_timeout
        return self.stop()

    def _arrived(self, observation):
        """止めてよいか. 推定は赤外線より不確かなので、位置は最も近い格子点だけを見る."""
        if not self.require_ir:
            return self.progress(observation) >= RETURN_CELLS
        if self._missing_receptions(observation):
            return False
        for module, cell in self.move.after.items():
            position = observation.positions.get(module)
            if position is None:
                return False
            if tuple(np.rint(np.asarray(position) / self.edge_length).astype(int)) != tuple(cell):
                return False
        return True

    def _wrong_positions(self, cells, observation):
        wrong = {}
        for module, cell in cells.items():
            position = observation.positions.get(module)
            if position is None:
                wrong[module] = None
                continue
            error = np.linalg.norm(np.asarray(position) - np.array(cell) * self.edge_length)
            if error > self.position_tolerance:
                wrong[module] = float(error)
        return wrong

    def _missing_receptions(self, observation):
        if not self.require_ir:
            return set()
        missing = set()
        for module, face, sender in self._expected:
            reception = observation.receptions.get((module, face))
            if reception is None or reception[0] != sender or reception[1] < self._start:
                missing.add((module, face, sender))
        return missing

    def _update_verifying(self, now, observation):
        wrong = self._wrong_positions(self.move.after, observation)
        missing = self._missing_receptions(observation)
        if not wrong and not missing:
            self.status = Status.DONE
            return []
        if now > self._deadline:
            return self.fail(
                f'確認が取れません: 位置のずれ [m] {wrong}, '
                f'受信できていない赤外線 (受信側, 面, 送信元) {sorted(missing)}')
        return []
