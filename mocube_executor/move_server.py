"""
move_server ノード: 1 手を実行する action サーバ (execute_move).

/modules の赤外線と /module_states の位置を見てサーボを止める (止め方は move_runner.py)。
同時に実行するのは 1 手だけで、実行中の新しいゴールは断る。

カメラで確かめられた位置 (/vision/used) があれば、赤外線ではなく位置で止める。

実行中のコールバックが購読を止めないよう、MultiThreadedExecutor と
ReentrantCallbackGroup で動かす。

サーボが回り続けないための仕組み:
  - 回している指令を watchdog 付きで送り直す。このノードが落ちるとファームが止める
  - action クライアントが消えたら止める

require_recording が true なら、録画の準備 (/recording/ready が true) ができるまで手を始めない。
動き出す前の止まっている映像を残すため。始めた手は、録画が途中で止まっても続ける。
"""

import signal
import threading
import time

from mocube_estimator.steady import SteadyReceptions
from mocube_executor.move_runner import Move, MoveRunner, Observation, Status
from mocube_msgs.action import ExecuteMove
from mocube_msgs.msg import MeasuredStates, Modules, ModuleStates, ServoCommand, ServoCommands
import rclpy
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from std_msgs.msg import Bool

ACTION_NAME = 'execute_move'
# rclpy の action クライアントはこのトピックを購読する
FEEDBACK_TOPIC = f'{ACTION_NAME}/_action/feedback'
SAME_VALUE_TOLERANCE = 1e-6
RECORDING_TIMEOUT = 2.0  # /recording/ready がこの時間 [s] 来なければ、録画していないとみなす


def to_move(goal):
    """ゴールを Move にする."""
    return Move(
        module=goal.module,
        before={p.id: (p.x, p.y, p.z) for p in goal.before},
        after={p.id: (p.x, p.y, p.z) for p in goal.after},
        commands=[(c.module_id, c.servo, c.angle) for c in goal.commands],
        duration_s=goal.duration_s)


class MoveServer(Node):

    def __init__(self):
        super().__init__('move_server')

        self._edge_length_mm = self.declare_parameter('edge_length_mm', 113.1).value
        self._speed_gain_mm = self.declare_parameter('speed_gain_mm', 2.5705).value
        self._tolerance_mm = self.declare_parameter('position_tolerance_mm', 10.0).value
        self._verify_timeout = self.declare_parameter('verify_timeout', 3.0).value
        self._start_timeout = self.declare_parameter('start_timeout', 30.0).value
        self._require_ir = self.declare_parameter('require_ir', True).value
        self._drive_timeout_ratio = self.declare_parameter('drive_timeout_ratio', 4.0).value
        self._fast_speed = self.declare_parameter('fast_speed_deg', 10.0).value
        self._fast_time = self.declare_parameter('fast_time', 3.5).value
        self._slow_speed = self.declare_parameter('slow_speed_deg', 3.0).value
        # 上向きに動かすときの、本当の速さ / 指令どおりの速さ。state_estimator と揃える
        self._up_speed_ratio = self.declare_parameter('up_speed_ratio', 0.855).value
        # カメラで位置を確かめられているときの止め方 (move_runner.py)
        self._vision = {
            'use_vision': self.declare_parameter('use_vision', True).value,
            'slow_distance': self.declare_parameter('slow_distance_cells', 0.1).value,
            'vision_tolerance': self.declare_parameter('vision_tolerance_mm', 2.0).value / 1000.0,
            'vision_accept': self.declare_parameter('vision_accept_mm', 3.0).value / 1000.0,
            'search_range': self.declare_parameter('search_range_mm', 3.0).value / 1000.0,
            'stall_time': self.declare_parameter('stall_time', 1.0).value,
            'vision_timeout': self.declare_parameter('vision_timeout', 1.0).value,
            'settle_time': self.declare_parameter('settle_time', 0.5).value,
            'ir_wait': self.declare_parameter('ir_wait', 1.0).value,
            'stop_lead': self.declare_parameter('stop_lead_mm', 0.0).value / 1000.0,
        }
        self._update_period = self.declare_parameter('update_period', 0.02).value
        self._keepalive_period = self.declare_parameter('keepalive_period', 0.2).value
        self._feedback_period = self.declare_parameter('feedback_period', 0.2).value
        self._client_lost_timeout = self.declare_parameter('client_lost_timeout', 0.5).value
        # device_manager と state_estimator
        self._min_subscribers = self.declare_parameter('min_servo_subscribers', 2).value

        self._require_recording = self.declare_parameter('require_recording', False).value

        self._recording_seen = None  # 最後に /recording/ready の true を受けた時刻
        self._receptions = SteadyReceptions()
        self._observation = Observation()
        self._final_states = []
        self._lock = threading.Lock()
        self._busy = False
        self._closing = False
        self._runner = None

        group = ReentrantCallbackGroup()
        self._publisher = self.create_publisher(ServoCommands, 'servo_commands', 10)
        self._modules_subscription = self.create_subscription(
            Modules, 'modules', self._on_modules, 10, callback_group=group)
        self._states_subscription = self.create_subscription(
            ModuleStates, 'module_states', self._on_module_states, 10, callback_group=group)
        self._measured_subscription = self.create_subscription(
            MeasuredStates, 'vision/used', self._on_measured, 10, callback_group=group)
        if self._require_recording:
            self._recording_subscription = self.create_subscription(
                Bool, '/recording/ready', self._on_recording, 1, callback_group=group)
        self._action_server = ActionServer(
            self, ExecuteMove, ACTION_NAME,
            execute_callback=self._execute,
            goal_callback=self._on_goal,
            cancel_callback=lambda _: CancelResponse.ACCEPT,
            callback_group=group)

    def _on_modules(self, msg):
        self._observation.online = {m.id for m in msg.modules if m.online}
        self._observation.receptions = self._receptions.update({
            (m.id, r.face): (r.address, r.t) for m in msg.modules for r in m.receivers})

    def _on_module_states(self, msg):
        self._observation.positions = {
            s.id: (s.position.x, s.position.y, s.position.z)
            for s in msg.modules if s.localized}
        self._final_states = list(msg.modules)

    def _on_measured(self, msg):
        # msg.t と同じ時計なので、差は時計が飛んでも正しい
        now = time.monotonic()
        self._observation.measured = {
            m.id: tuple(now - (msg.t - t) if t > 0.0 else 0.0 for t in m.t) for m in msg.modules}

    def _on_recording(self, msg):
        self._recording_seen = time.monotonic() if msg.data else None

    def _recording_ready(self):
        if not self._require_recording:
            return True
        seen = self._recording_seen
        return seen is not None and time.monotonic() - seen < RECORDING_TIMEOUT

    def _on_goal(self, goal):
        with self._lock:
            if self._busy or self._closing:
                self.get_logger().warning('実行中なので、新しい手を断りました')
                return GoalResponse.REJECT
            self._busy = True
        return GoalResponse.ACCEPT

    def _settings_mismatch(self, goal):
        for name, expected, actual in (
                ('edge_length_mm', self._edge_length_mm, goal.edge_length_mm),
                ('speed_gain_mm', self._speed_gain_mm, goal.speed_gain_mm)):
            if abs(expected - actual) > SAME_VALUE_TOLERANCE:
                return f'{name} が計画 ({actual}) と move_server ({expected}) で違います'
        return ''

    def _execute(self, goal_handle):
        try:
            return self._run(goal_handle)
        finally:
            self._send(self._runner.stop() if self._runner else [])
            self._runner = None
            with self._lock:
                self._busy = False

    def _run(self, goal_handle):
        goal = goal_handle.request
        mismatch = self._settings_mismatch(goal)
        if mismatch:
            return self._finish(goal_handle, ExecuteMove.Result.PRECONDITION_FAILED, mismatch)

        runner = MoveRunner(
            to_move(goal), self._edge_length_mm / 1000.0, self._tolerance_mm / 1000.0,
            self._verify_timeout, self._start_timeout, self._require_ir,
            self._drive_timeout_ratio, self._fast_speed, self._fast_time, self._slow_speed,
            self._up_speed_ratio, **self._vision)
        self._runner = runner
        last_keepalive = last_feedback = time.monotonic()
        client_seen = time.monotonic()
        if not self._recording_ready():
            self.get_logger().info('録画の準備を待っています')

        while not runner.finished:
            if self._closing:
                return self._finish(goal_handle, ExecuteMove.Result.CANCELED, 'ノードを終了します')
            if goal_handle.is_cancel_requested:
                return self._finish(goal_handle, ExecuteMove.Result.CANCELED, 'キャンセルされました')

            monotonic = time.monotonic()
            if self.count_subscribers(FEEDBACK_TOPIC) > 0:
                client_seen = monotonic
            elif monotonic - client_seen > self._client_lost_timeout:
                return self._finish(
                    goal_handle, ExecuteMove.Result.CLIENT_LOST,
                    'action クライアントが消えたので止めました')

            ready = self._publisher.get_subscription_count() >= self._min_subscribers
            # 位置を渡さなければ、runner は手を始めずに待つ
            recording = runner.started or self._recording_ready()
            observation = self._observation if ready and recording else Observation()
            self._send(runner.update(time.monotonic(), observation))
            while runner.notes:
                self.get_logger().info(runner.notes.pop(0))

            if monotonic - last_keepalive >= self._keepalive_period:
                last_keepalive = monotonic
                self._send(runner.active_commands)
            if monotonic - last_feedback >= self._feedback_period:
                last_feedback = monotonic
                feedback = ExecuteMove.Feedback(
                    status=runner.status.value, progress_cells=runner.progress(observation))
                goal_handle.publish_feedback(feedback)
            time.sleep(self._update_period)

        if runner.status == Status.DONE:
            return self._finish(goal_handle, ExecuteMove.Result.SUCCEEDED, runner.warning)
        outcome = (ExecuteMove.Result.FAILED if runner.started
                   else ExecuteMove.Result.PRECONDITION_FAILED)
        error = runner.error
        if not runner.started and not self._recording_ready():
            error = ('録画の準備ができていないため、始めませんでした。カメラを確かめてください '
                     '(録画なしで動かすときは real.launch.py に video:=false)')
        return self._finish(goal_handle, outcome, error)

    def _finish(self, goal_handle, outcome, message):
        result = ExecuteMove.Result(
            outcome=outcome, message=message, final_states=self._final_states)
        # 結果を返す前に止める。受け取った側が次の手を送っても重ならない
        self._send(self._runner.stop() if self._runner else [])
        if outcome == ExecuteMove.Result.SUCCEEDED:
            goal_handle.succeed()
        elif outcome == ExecuteMove.Result.CANCELED and goal_handle.is_cancel_requested:
            goal_handle.canceled()
        else:
            goal_handle.abort()
        if message:
            self.get_logger().warning(message)
        return result

    def _send(self, commands):
        if not commands:
            return
        msg = ServoCommands()
        for module, servo, angle in commands:
            msg.commands.append(ServoCommand(
                module_id=module, servo=servo, mode=ServoCommand.POSITION,
                angle=float(angle), watchdog=angle != 0.0))
        self._publisher.publish(msg)

    def close(self, timeout=1.0):
        """実行中の手を止めて終わるのを待つ."""
        self._closing = True
        deadline = time.monotonic() + timeout
        while self._busy and time.monotonic() < deadline:
            time.sleep(0.01)


def _raise_keyboard_interrupt(_signum, _frame):
    raise KeyboardInterrupt


def main(args=None):
    # rclpy のハンドラは context を先に壊すので、止める指令を送れなくなる。自分で受ける
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    signal.signal(signal.SIGINT, _raise_keyboard_interrupt)
    signal.signal(signal.SIGTERM, _raise_keyboard_interrupt)

    move_server = MoveServer()
    executor = MultiThreadedExecutor()
    executor.add_node(move_server)
    spinner = threading.Thread(target=executor.spin, daemon=True)
    spinner.start()
    try:
        while spinner.is_alive():
            spinner.join(0.1)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        # 実行スレッドが止める指令を送り終えるまで、executor と context を残す
        move_server.close()
        executor.shutdown(timeout_sec=1.0)
        move_server.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
