"""
1 手の実行の中身: サーボを回し、赤外線と位置を見て止めて、確かめる.

ROS に依存しないので単体テストできる。ノードは move_server.py。
手をまたぐ状態は持たない。ID はすべて実機の ID。

カメラで位置を確かめられている間 (Observation.measured) は、位置で動かす:
  1. 残りが slow_distance マスになるまで速く、そこからゆっくり回し、1 マスの位置で止める。
     赤外線では止めない (手前でも受かるため)。遅くても同じ位置で止まるので、上向きの補正もしない
  2. 止まるのを待って測り直し、vision_tolerance より外れていれば、ゆっくり寄せる
  3. 新しい接触の赤外線を受けていなければ、前後に search_range だけ動かして探す。それでも受からなければ、
     位置は確かなので warning を残して成功にする
     正面に突き当たる手は、相手を押さないよう少し手前で止める
  4. stall_time の間ほとんど進まなければ、引っかかったとみなして止め、失敗にする
カメラで確かめられなくなったら、ゆっくりの速さに落として下の止め方に切り替える。

カメラが無いときの止め方:
  1. 指令の大きさを fast_speed [deg] にして fast_time [s] 回し、そのあと slow_speed [deg] に
     落としてゆっくり回す (行き過ぎないように。scripts/straddle_move_test.py と同じ考え)。
     床に対して上がる手では荷重で遅くなるので、指令を 1 / up_speed_ratio 倍にして補う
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
from mocube_estimator.ground import stays
import numpy as np

STOP_ANGLE = 0.0  # 回転モードでは 0 で停止
# 手の向きにこれだけ進んだら戻り始める [マス]。速さ 10 で 3.5 秒 + 速さ 3 で 5 秒 (50 deg·s) 進んだ位置。
# 1 マスは速さ 10 で 3.5 秒 + 速さ 3 で 3 秒 (44 deg·s) (speed_gain_mm をそう決めた)
OVERSHOOT_CELLS = 50.0 / 44.0
STALL_ADVANCE = 0.001  # stall_time の間にこれ [m] 以上進まなければ、引っかかったとみなす
NEAR_STALL_TIME = 0.3  # 目標の近く (vision_accept 以内) で、突き当たったとみなすまでの時間 [s]
BLOCKED_LEAD = 0.75    # 正面に突き当たる手は、vision_tolerance のこの割合だけ手前で止める (相手を押さない)
MAX_ADJUSTS = 3        # 止めたあとに寄せ直す回数
ADJUST_TIMEOUT = 5.0   # 寄せ直し・探索で 1 回に回し続けてよい時間 [s]
RETURN_CELLS = 1.0     # 戻るときに止める位置 [マス]


class Status(Enum):
    WAITING = 'waiting'    # 全モジュールの位置が揃うのを待っている
    DRIVING = 'driving'    # サーボを速い指令 (fast_speed) で回している
    SLOW = 'slow'          # 指令を落としてゆっくり回し、赤外線を待っている
    RETURNING = 'returning'  # 行き過ぎたので逆に回している
    ADJUSTING = 'adjusting'  # 位置のずれをゆっくり寄せている (カメラあり)
    SEARCHING = 'searching'  # 前後に少し動かして赤外線を探している (カメラあり)
    VERIFYING = 'verifying'  # 止めて、位置と赤外線の確認を待っている
    DONE = 'done'
    FAILED = 'failed'


@dataclass
class Observation:
    """ある時刻のモジュールの様子."""

    online: set = field(default_factory=set)
    positions: dict = field(default_factory=dict)  # ID -> 位置 [m] (位置が決まったものだけ)
    receptions: dict = field(default_factory=dict)  # (ID, 面) -> (送信元 ID, 受信時刻)
    measured: dict = field(default_factory=dict)  # ID -> カメラで確かめた時刻 (x, y, z の向きごと)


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
    時刻は Observation の時刻と同じ時計で渡す [s]。UNIX 時刻は飛ぶことがあるので、move_server は飛ばない時計を使う。
    """

    def __init__(self, move, edge_length, position_tolerance, verify_timeout,
                 start_timeout, require_ir=True, drive_timeout_ratio=4.0,
                 fast_speed=10.0, fast_time=3.5, slow_speed=3.0, up_speed_ratio=1.0,
                 use_vision=True, slow_distance=0.1, vision_tolerance=0.002,
                 vision_accept=0.003, search_range=0.003, stall_time=1.0,
                 vision_timeout=1.0, settle_time=0.5, ir_wait=1.0, stop_lead=0.0):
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
          カメラで確かめられている間は使わない
        use_vision: カメラで確かめた位置があれば、位置で止めるか
        slow_distance: 残りがこれ [マス] になったら、ゆっくりにする
        vision_tolerance: 止まった位置のずれがこれ [m] を超えたら寄せ直す
        vision_accept: 寄せ直しても残るずれの許容 [m]
        search_range: 赤外線を探すときに前後に動かす量 [m]
        stall_time: この時間 [s] ほとんど進まなければ、引っかかったとみなす
        vision_timeout: 最後に確かめてからこの時間 [s] は、推定の予測で続ける
        settle_time: 止める指令を出してから、位置を測り直すまでの時間 [s]
        ir_wait: 測り直したあと、赤外線を探し始めるまでに待つ時間 [s]
        stop_lead: 1 マスのこれ [m] だけ手前で止める指令を出す (止まるまでの遅れの分)
        """
        if fast_speed <= 0.0 or slow_speed <= 0.0:
            raise ValueError(
                f'fast_speed と slow_speed は 0 より大きくしてください: {fast_speed}, {slow_speed}')
        if fast_time < 0.0:
            raise ValueError(f'fast_time は 0 以上にしてください: {fast_time}')
        if not 0.0 < up_speed_ratio <= 1.0:
            raise ValueError(
                f'up_speed_ratio は 0 より大きく 1 以下にしてください: {up_speed_ratio}')
        self.use_vision = use_vision
        self.slow_distance = slow_distance
        self.vision_tolerance = vision_tolerance
        self.vision_accept = vision_accept
        self.search_range = search_range
        self.stall_time = stall_time
        self.vision_timeout = vision_timeout
        self.settle_time = settle_time
        self.ir_wait = ir_wait
        self.stop_lead = stop_lead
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
        self.warning = ''  # 成功でも知らせること
        self.notes = []    # 記録に残すこと (止めた位置など)。読んだ側が空にする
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
        # 床に対して上がる向き (1: 手の向きに進むと上がる、-1: 下がる、0: 横)。原点のモジュールが上がる手では、
        # ほかの座標が下がる
        rises = 1.0 if moving - stays(move.before, moving, self._direction) else -1.0
        self._rise = rises * float(np.sign(self._direction[2]))
        self._start = 0.0
        self._length = float(np.linalg.norm(self._direction)) * edge_length  # 手の長さ [m]
        self._by_vision = False    # カメラの位置で動かしているか
        self._stall = (0.0, 0.0)   # (進んだと最後にみなした位置 [m], その時刻)
        self._stopped = None       # (止める指令を出した時刻, そのときのずれ [m], 動かしていた向き)
        self._coast = 0.0          # 止める指令のあとに進んだ量 [m]
        self._target = (0.0, 1.0)  # 寄せる先のずれ [m] と、動かす向き
        self._adjusts = 0
        self._searches = None      # 探す位置のずれ [m] の残り。None ならまだ探していない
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
        if self.status in (Status.ADJUSTING, Status.SEARCHING):
            return self._update_adjusting(now, observation)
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
        if sign * self._rise > 0 and not self._by_vision:  # 上向き (下向きの手で戻るときも)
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
        self._by_vision = self._seeing(now, observation)
        self._stall = (self._offset(observation), now)
        self._driving = self._scaled_commands(self._fast_scale)
        self.started = True
        self.status = Status.DRIVING
        if now >= self._slow_at and not (self._by_vision and self.fast_time > 0.0):
            # fast_time が 0 なら初めからゆっくり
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
        if self._seeing(now, observation):
            return self._drive_by_vision(now, observation)
        if self._by_vision:
            self._by_vision = False
            self.notes.append('カメラで位置を確かめられないので、赤外線で止める動かし方に切り替えます')
            return self._begin_slow()
        if self._arrived(observation):
            return self._begin_verifying(now, observation)
        progress = self.progress(observation)
        if self._blocked_ahead and progress >= RETURN_CELLS:
            return self._begin_verifying(now, observation)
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
            return self._begin_verifying(now, observation, -1.0)
        return []

    def _check_driving(self, now, observation):
        """回し続けられないなら理由を返す."""
        missing = {module for module, _, _ in self._driving} - observation.online
        if missing:
            return f'オフラインになりました: {sorted(missing)}'
        if now > self._deadline:
            return f'時間内に止まれませんでした: 進み {self.progress(observation):.2f} マス'
        return ''

    def _begin_verifying(self, now, observation, sign=1.0):
        self.status = Status.VERIFYING
        self._stopped = (now, self._offset(observation), sign)
        self._deadline = now + self.verify_timeout
        return self.stop()

    # ------------------------------------------------------------
    # カメラで位置を確かめられているとき
    # ------------------------------------------------------------

    def _seeing(self, now, observation):
        """動くモジュールの、手の向きの位置を最近カメラで確かめたか."""
        return self.use_vision and now - self._measured_at(observation) <= self.vision_timeout

    def _measured_at(self, observation):
        stamps = observation.measured.get(self.move.module, (0.0, 0.0, 0.0))
        return min(stamps[axis] for axis in np.flatnonzero(self._direction))

    def _offset(self, observation):
        """1 マスの位置から、手の向きに行き過ぎた量 [m] (手前なら負)."""
        return (self.progress(observation) - 1.0) * self._length

    def _blocked_lead(self):
        return BLOCKED_LEAD * self.vision_tolerance if self._blocked_ahead else 0.0

    def _stalled(self, now, offset, sign=1.0):
        if sign * (offset - self._stall[0]) > STALL_ADVANCE:
            self._stall = (offset, now)
        near = abs(offset) <= self.vision_accept
        limit = min(self.stall_time, NEAR_STALL_TIME) if near else self.stall_time
        return now - self._stall[1] > limit

    def _drive_by_vision(self, now, observation):
        offset = self._offset(observation)
        if not self._by_vision:  # 途中から見えた
            self._by_vision = True
            self._stall = (offset, now)
            self._driving = self._scaled_commands(
                self._fast_scale if self.status == Status.DRIVING else self._slow_scale)
            return self.active_commands
        if offset >= -max(self.stop_lead, self._blocked_lead()):
            return self._begin_verifying(now, observation)
        if self._stalled(now, offset):
            if abs(offset) <= self.vision_accept:  # 突き当たっている
                return self._begin_verifying(now, observation)
            return self.fail(
                f'引っかかったため止めました: 進み {self.progress(observation):.2f} マス '
                f'({self.stall_time:g} 秒間ほとんど進んでいません)')
        if self.status == Status.DRIVING and offset >= -self.slow_distance * self._length:
            return self._begin_slow()
        return []

    def _verify_by_vision(self, now, observation):
        self._by_vision = True
        stopped_at, stopped_offset, sign = self._stopped
        # 止まったあとに撮った画像で確かめる
        if (now < stopped_at + self.settle_time
                or self._measured_at(observation) < stopped_at + self.settle_time / 2):
            return []
        offset = self._offset(observation)
        missing = self._missing_receptions(observation)
        if self._searches:  # 探した先で少し待ってから、次へ
            if missing:
                return self._begin_adjusting(
                    now, observation, self._searches.pop(0), Status.SEARCHING)
            self._searches = []
        if stopped_offset is not None:
            self._coast = max(0.0, sign * (offset - stopped_offset))
            self.notes.append(
                f'止まった位置: 目標から {offset * 1000:+.1f} mm '
                f'(止める指令のあとに {self._coast * 1000:.1f} mm 進みました)')
            self._stopped = (stopped_at, None, sign)
        if abs(offset) > self.vision_tolerance and self._adjusts < MAX_ADJUSTS:
            self._adjusts += 1
            target = -self._blocked_lead() if offset < 0 else 0.0
            return self._begin_adjusting(now, observation, target, Status.ADJUSTING)
        if abs(offset) > self.vision_accept:
            return self.fail(f'位置を合わせられません: 目標から {offset * 1000:+.1f} mm')
        wrong = self._wrong_positions(self.move.after, observation)
        if wrong:
            if now > self._deadline:
                return self.fail(f'ほかのモジュールの位置がずれています [m]: {wrong}')
            return []
        if missing:
            if self._searches is None:
                if now < stopped_at + self.settle_time + self.ir_wait:
                    return []
                # 正面に突き当たる手と下向きの手 (床がある) は、行き過ぎる側には動かさない
                ahead = not self._blocked_ahead and self._rise >= 0
                self._searches = [self.search_range] * ahead + [-self.search_range]
                self._adjusts = 0
                return self._begin_adjusting(
                    now, observation, self._searches.pop(0), Status.SEARCHING)
            self.warning = (
                '位置は合っていますが、赤外線を受信できませんでした (受信側, 面, 送信元): '
                f'{sorted(missing)}')
        self.status = Status.DONE
        return []

    def _begin_adjusting(self, now, observation, target, status):
        offset = self._offset(observation)
        sign = 1.0 if target > offset else -1.0
        self._target = (target, sign)
        self._stall = (offset, now)
        self._deadline = now + ADJUST_TIMEOUT
        self.status = status
        self._driving = self._slow_commands(sign)
        return self.active_commands

    def _update_adjusting(self, now, observation):
        missing = {module for module, _, _ in self._driving} - observation.online
        if missing:
            return self.fail(f'オフラインになりました: {sorted(missing)}')
        target, sign = self._target
        offset = self._offset(observation)
        if (not self._seeing(now, observation)
                or sign * (offset - target) >= -self._coast
                or self._stalled(now, offset, sign) or now > self._deadline
                or (self.status == Status.SEARCHING
                    and not self._missing_receptions(observation))):
            return self._begin_verifying(now, observation, sign)
        return []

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
        if self._seeing(now, observation):
            return self._verify_by_vision(now, observation)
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
