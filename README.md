# mocube_executor

mocube の変形の **1 手** を実行する ROS 2 パッケージです。
`move_server` ノードが action `execute_move` (`mocube_msgs/action/ExecuteMove`) のサーバになります。
手順を決めて順に頼むのは `mocube_planner` の `plan_executor` です。

| ファイル | 役割 |
|---|---|
| `move_runner.py` | 1 手の実行の中身 (ROS に依存しない) |
| `move_server.py` | action サーバのノード |

```bash
ros2 run mocube_executor move_server
```

## 1 手の止め方

1. 指令の大きさを `fast_speed_deg` (既定 10) にして `fast_time` 秒 (既定 3.5) 回し、
   そのあと `slow_speed_deg` (既定 3) に落としてゆっくり回します。行き過ぎないためです
   (`scripts/straddle_move_test.py` と同じ考え)
2. 新しくできる接触の赤外線をすべて受け、全モジュールが目的の格子点に最も近ければ止めます (速い間も、ゆっくりの間も)
3. 赤外線を受けないまま手の向きに 50/44 マス (約 1.14 マス。速さ 10 で 3.5 秒 + 速さ 3 で 5 秒の位置) 進んだら、ゆっくりの速さ (`slow_speed_deg`) のまま逆に回し、1 マスの位置で止めます (戻っている間も 2 で止めます)。
   2 マス先にモジュールがいる手は正面に突き当たるので、戻らずに 1 マスの位置で止めます
4. 止めたあと、位置のずれと赤外線の受信を確かめます

サーバは手をまたぐ状態を持ちません。必要なものはすべてゴールに載っています。
回す前に、実機の形がゴールの手の前の形と同じか確かめます。

## 結果

| `outcome` | 意味 | サーボ |
|---|---|---|
| `SUCCEEDED` | 実行して確かめました | 止まっています |
| `PRECONDITION_FAILED` | 形や設定が違う、揃わないので断りました | 回していません |
| `FAILED` | 回しましたが確認が取れません (時間切れ、オフラインを含む) | 止まっています |
| `CANCELED` | キャンセルされました、またはノードを終了します | 止まっています |
| `CLIENT_LOST` | action クライアントが消えました | 止まっています |

結果の `final_states` に、終了時の全モジュールの推定位置が入ります。実行中の新しいゴールは断ります。

`/servo_commands` を直接出すもの (`servo_teleop`) は止められないので、実行中は使わないでください。

## サーボが回り続けないための仕組み

| 起きること | 動き |
|---|---|
| クライアントが消える | 検知してサーボを止めます |
| Ctrl-C / SIGTERM | 止める指令を送ってから終わります |
| `move_server` が異常終了する、Wi-Fi が切れる | 回している指令を `keepalive_period` ごとに `watchdog` 付きで送り直しているので、1 秒途絶えるとファームが止めます |

`kill -9` のような異常終了を短時間で検知するには、`config/fastdds_wsl_mirrored.xml` のリース設定が必要です。

## パラメータ

| パラメータ | 既定値 | 内容 |
|---|---|---|
| `edge_length_mm` / `speed_gain_mm` | 113.1 / 2.5705 | 計画と違えば実行しません。`state_estimator` と揃えます |
| `position_tolerance_mm` | 10.0 | 手の前後の位置のずれの許容 |
| `verify_timeout` | 3.0 | 止めたあと、確認を待つ時間 [s] |
| `start_timeout` | 30.0 | 開始の条件が揃うのを待つ時間 [s] |
| `fast_speed_deg` | 10.0 | 初めの速い回転指令の大きさ [deg] |
| `fast_time` | 3.5 | `fast_speed_deg` で回す時間 [s]。0 なら初めからゆっくり |
| `slow_speed_deg` | 3.0 | そのあとのゆっくりな回転指令の大きさ [deg] |
| `drive_timeout_ratio` | 4.0 | 回し続けてよい時間。速い区間とゆっくりの区間で 1 マス進む見込みの時間 (`duration_s` は手の指令の速さでの時間なので、速さの比で伸ばして見積もる) に対する倍率 |
| `require_ir` | true | 赤外線を使うか。false なら 1 マス進んだ位置で止めます |
| `min_servo_subscribers` | 2 | 開始に必要な `/servo_commands` の購読者数 |
| `update_period` | 0.02 | 判定の周期 [s] |
| `keepalive_period` | 0.2 | 回している指令を送り直す周期 [s] |
| `feedback_period` | 0.2 | フィードバックの周期 [s] |
| `client_lost_timeout` | 0.5 | クライアントが見えなくなってから、消えたと判断するまでの時間 [s] |

`fast_speed_deg` と `slow_speed_deg` は、複数のサーボを回す手では、いちばん大きい指令がこの大きさになるよう同じ比で変えます (動きの向きを変えないため)。手の指令より大きければ落としません。

## 制限

- 行き過ぎの判定と戻す量は推定位置 (`speed_gain_mm` の仮の値での積算) を見ています
- 赤外線が格子点の手前で受かると、その場で止まります。受かる範囲は実機で測っていません
- 実機では未実行です。ファームの `setPosWd` は書き込みが必要です。古いファームは `setPosWd` を無視するのでサーボが回らず、時間切れで失敗します
