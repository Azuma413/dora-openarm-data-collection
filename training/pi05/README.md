# pi0.5 方策（bbox 条件付け＋Proprio メモリー）

湿布貼りタスク用の方策です。LeRobot 0.7.0 の `lerobot/pi05_base` を全パラメータで fine-tune します。

| 項目 | 内容 |
| --- | --- |
| ベースモデル | pi0.5（PaliGemma 3B ＋ action expert 300M）、`lerobot/pi05_base` |
| 入力カメラ | `head_left`（bbox を描画）、`wrist_right`。どちらもアスペクト比を保って 224 px に縮小し、224×224 に letterbox |
| 言語指示 | `Apply the compress patch at the location marked by the green box.` |
| 状態 | 16 次元の関節角。pi0.5 標準どおり、256 段階に離散化してプロンプトに入れる |
| 追加トークン | Proprio メモリー 4 トークン、bbox 1 トークン（プレフィックスの末尾） |
| 行動 | 30 ステップ（30 Hz で 1 秒）× 16 次元の絶対関節角。q01/q99 で [-1, 1] に正規化してクリップ |

## データの扱い

- **静止区間の切り詰め**（`common.trimmed_keep_mask`）
  - 方策の入力と同じ実測関節角（`observation.state`）で判定します。両腕の全 14 関節が、区間の最初のフレームから 0.01 rad 以内に収まっている区間を「静止」とします。
  - 指令値では判定しません。湿布を押さえている間、腕も画像もほとんど動かないのに、指令値だけは押し込み方向に少しずつ動き続けるためです。
  - 10 フレーム（0.33 秒）を超える静止は、先頭と末尾を残して 10 フレームに詰めます。
    - 10 フレームは、実機で推論 1 回あたりに実行されるステップ数（`EXECUTE_STEPS`）です。
    - 上限を 1 チャンク（30 フレーム）にすると、止まった入力から「次の 10 ステップも止まったまま」というチャンクが教師に残ります。方策がそれを学ぶと、推論し直しても同じチャンクが出続けて止まります。

    | 上限 | 「次の 10 ステップで入力が変わらない」教師（全体） | 同（右手で押さえた後の待ち） | 同（左手を当ててから右手が動き出すまで） |
    | --- | --- | --- | --- |
    | 30 フレーム | 6.6% | 35% | 33% |
    | 10 フレーム | 1.0% | 2% | 7% |

  - 効果：
    - 69 エピソードで 5,874 フレーム（8.4%、315 区間）を削除しました。
    - 詰めた箇所での指令値の変化は、中央値 0.007 rad、最大 0.073 rad です。記録された指令値の 1 フレーム分の変化（中央値 0.010 rad、最大 0.102 rad）の範囲に収まっています。実測関節角の変化は最大 0.011 rad です。
    - 1 回の静止で止まっている時間は、学習データ上で最大 0.33 秒になります。
  - 学習サンプルとチャンクの教師データは、切り詰め後の時系列から取ります。Proprio 履歴だけは、切り詰める前の実際の記録から取ります。
- **マスク**（小規模 flow と同じ）
  - エピソードの終端を越えるチャンクのステップは、損失から除きます。
  - bbox の目標が切り替わった後のステップも、損失から除きます（`target_bbox_segments.csv`）。
- **augmentation**：±7 px の平行移動、RGB 各チャンネル ±10% の明るさ。bbox は平行移動の前に描くので、画像と一緒に動きます。bbox トークンの座標も同じだけずらします。

## Proprio メモリー（AIRoA-0 の公式実装を移植）

[AIRoA-0](https://github.com/airoa-org/AIRoA-0)（Apache-2.0、コミット `ab9c7ec`）の post-training の実装を PyTorch に移植しました。移植元は次のとおりです。

| 移植元（AIRoA-0） | 移植先 |
| --- | --- |
| `vendor/openpi/src/openpi/shared/proprio_frequency.py` | `common.py` |
| `vendor/openpi/src/openpi/models/pi0.py`（`TemporalMemoryCompressor` など） | `model.py` |
| `src/post_training/configuration.py` の設定値 | 同じ値を使用 |

- **履歴のサンプリング**（`sample_history_schedule`、`resampling_plan`）
  - サンプルごとに、次の 2 つを (episode, frame) のハッシュで決めます（seed 42）。
    - 間隔：5/8/10/12/15 Hz のどれか
    - 埋めるスロットの数：1〜10。25% の確率で 0（履歴なし）
  - 各スロットには、狙った時刻「以前」で最新の実測値を使います。補間はしません。
  - 経過時間には、実際に測った時刻からの真の値を入れます。
  - 履歴は、切り詰める前の記録そのものから取ります。切り詰めで決めているのは、どのフレームを学習サンプルとチャンクの教師にするかだけです。
- **トークン化**
  - 各スロット：`Linear(状態) + time_encoding(経過秒)`。周期は 0.1〜100 秒の等比列で、無効なスロットは 0 にします。
  - コンテキスト：`Linear(プロンプト埋め込みの平均) + Linear(現在の状態)`
- **圧縮**
  - スロット埋め込み 4 個 ＋ `Linear(コンテキスト)` をクエリにします。
  - single-head の attention 1 回で圧縮し、`out_proj` で 2048 次元に戻します。隠れ次元は 256 です。
  - 有効な履歴がないサンプルでは、4 トークンをプレフィックスからマスクします。
- **出力（AIRoA-0 から変えた点）**：圧縮したメモリーを RMS で正規化し、学習できる倍率を掛けます。倍率の初期値は言語トークンの RMS の 0.1 倍で、bbox トークンと同じ形です。
  - AIRoA-0 の `tanh(memory) * tanh(gate) * 0.1`（gate の初期値 0）は、最初の学習（`runs/pi05_bbox_mem`）で一度も開きませんでした。
    - gate は 20,000 ステップ後も 0.0036 のままでした。gate の勾配の符号は、バッチごとに入れ替わります。
    - メモリー本体の勾配は 1e-8 前後で、Adam の eps と同程度でした。query/key 側は 1e-16 です。
    - トークンは Gemma の RMSNorm の eps を下回っていて、正規化後も言語トークンの 0.26 倍でした。
    - 履歴を隠しても、予測は変わりませんでした。
  - pi0.5 base に新しく足した場合、ゲートが 0 だとメモリー本体の勾配はちょうど 0 になります。新しい形では、初期状態から 1e-3〜6e-3 の勾配が流れます。
- **入力（AIRoA-0 から変えたもう 1 つの点）**：各スロットは `[過去の状態, (現在 − 過去) × 10]` です。AIRoA-0 の `temporal_proprio_use_delta` にあたり、AIRoA-0 の設定では無効になっています。
  - 画像を使わない MLP で、このデータの行動チャンクを予測して比べました。

    | 入力 | 評価用エピソードの予測誤差 | 右腕が停止から動き出す場面の誤差 |
    | --- | --- | --- |
    | 現在の状態だけ | 0.107 | 0.138 |
    | ＋10 Hz の履歴（差分） | 0.036 | 0.060 |
    | ＋10 Hz の履歴（そのまま） | 0.101 | 0.137 |

  - 正規化した関節角では、0.1〜1 秒の動きは数百分の一しかありません。そのままの値で入れると、動きの情報が埋もれてしまいます。
  - 最初の学習の checkpoint は、ゲートとそのままの値の形で読み込めます。`policy.py` が自動で判別します。
- **プレフィックスでの位置**：画像 → メモリー → bbox トークン → 言語（AIRoA-0 と同じく、メモリーを言語より前に置く）
- **評価・推論**：10 Hz で 10 スロットすべてを要求します。
- **テスト**：`test_memory.py` に、AIRoA-0 のテストと同じ不変条件を入れました。
  - 経過時間を変えると出力が変わる
  - 無効なスロットの値は出力に影響しない
  - 出力の大きさと、初期状態から全部に勾配が流れること（旧ゲート方式の不変条件も残しています）
  - 実機のバッファと学習時のサンプラーが一致する

## 小規模 flow から引き継いだ学習の工夫

| 工夫 | 設定 |
| --- | --- |
| bbox の与え方 | 画像への描画と bbox トークン（cx, cy, w, h を Fourier 特徴にして MLP に通す）の両方 |
| ビジョンエンコーダーの学習率 | 0.1 倍 |
| 新規モジュールの学習率 | 1e-4 |
| 本体の学習率 | 2.5e-5。warmup 1000 ステップの後、cosine で 0.1 倍まで下げる |
| 評価・保存に使う重み | EMA（0.999） |
| 勾配クリップ | 1.0 |
| 安全策 | loss か勾配が NaN/Inf のステップは飛ばす（50 回を超えたら停止） |
| 評価 | 固定した評価用サブセット（エピソード 0, 5, 27, 30 の 8 フレームおき）で、ノイズも固定 |
| 精度 | fp32 のマスター重み ＋ bf16 autocast |
| 使わない重み | 勾配が流れない重み 8 個（lm_head、VLM 最終層の出力側）は凍結 |

## 手順

```bash
cd training/pi05
uv venv --python 3.12 .venv && VIRTUAL_ENV=.venv uv pip install "lerobot[pi,dataset]==0.7.0" av opencv-python-headless

# 画像キャッシュ（約 1 分、12.5GB）
.venv/bin/python build_cache.py ~/openarm-datasets/molmoact2/webxr-pedestal-zed-lerobot-curated-molmoact2 ~/openarm-datasets/pi05-cache

# 学習（H200 2 枚、DDP、勾配通信は bf16）
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,5 .venv/bin/torchrun --standalone --nproc-per-node=2 \
  train.py --out runs/pi05_bbox_mem --steps 20000 --batch 32
```

**速度（実測）**

| 構成 | 1 ステップあたり | メモリ |
| --- | --- | --- |
| H200 2 枚、batch 32 | 1.37 秒（ほかのジョブと共有している状態では 1.75 秒） | 76GB/GPU |
| H200 1 枚、batch 32 | 2.7 秒 | 83GB |
| RTX PRO 6000 2 枚、batch 32 | 2.0〜2.4 秒 | 76GB/GPU |

20,000 ステップを H200 2 枚で回すと、空いていれば約 7.5 時間、共有していれば約 10 時間かかります。

**ログ**：`runs/<run>/log.jsonl` に出ます。評価は 2,000 ステップごとです。

| 項目 | 意味 |
| --- | --- |
| `val_chunk_mse` | 評価用エピソードでの予測誤差（正規化した単位） |
| `val_chunk_mse_nomem` | 同じ評価を、履歴を隠して行った値。`val_chunk_mse` との差が、メモリーの効果 |
| `motion_ratio` | 予測したチャンクの移動量 ÷ 正解の移動量。小さいと「止まりがち」 |
| `restart_motion_ratio` | 直前 0.5 秒は静止していて、その後に動き出す場面に限った `motion_ratio`。停止の再発を見る指標 |
| `right_restart_ratio` / `_nomem` | 右腕が 0.5 秒止まった後に動き出す場面（押さえの後など）での右腕の移動量比。履歴あり / なし |
| `mem_effect` | 履歴を隠したときに予測がどれだけ変わるか（正規化した単位）。0 ならメモリーは使われていない |
| `memory_scale` | メモリートークンの倍率（平均） |
| `bbox_resp_far` / `bbox_resp_near` | bbox を別のフレームのものに差し替えたときに、行動がどれだけ変わるか |

## 実機推論（`policy.py`）

`runs/<run>/stepN/` のフォルダだけで推論できます。中身は次のとおりです。
- `model.safetensors`：bf16 の EMA 重み、約 8.3GB
- `config.json`
- `policy_config.json`：正規化の統計量と言語指示
- `tokenizer/`

実機では `nodes/dora-openarm-policy` の `POLICY=pi05` から使います（このディレクトリのコードをパス指定で読み込みます）。checkpoint のフォルダを実機 PC の同じパスにコピーしてください。LeRobot 0.7.0 の環境は `scripts/policy-setup` が作ります。

```python
from policy import OpenArmPI05
pol = OpenArmPI05.load("runs/pi05_bbox_mem/step20000")
pol.reset()                                   # エピソードの開始時
pol.observe_state(t, joint_state)             # 実測値が来るたびに（30 Hz 以上）
chunk = pol.predict(t, head_left_rgb, wrist_right_rgb, joint_state, bbox_xyxy_1280)  # (30, 16)
```

- 画像は RGB の uint8 で渡します。ZED の BGRA は `cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)` で変換してください。
- bbox は `head_left` の 1280×720 px 座標で渡します。描画はラッパーが行います。
- 履歴は、既定で 10 Hz 間隔で取ります。`load(..., history_rate_hz=...)` で 5〜15 Hz の範囲で変えられます。
  - スロットの埋め方は、学習時と同じ `resampling_plan` です（狙った時刻以前で最新の実測値と、その真の経過時間）。
  - `t` 以降に測った状態は使いません。
- 時刻 `t` には、単調増加する秒単位の時計を使います。
- 推論の精度は `load(..., precision=...)` で選べます。

  | precision | GPU メモリ（ピーク） | 推論 1 回（H200、flow 10 ステップ） | 学習時の評価との差 |
  | --- | --- | --- | --- |
  | `"bf16"`（既定） | 9.1GB | 177 ms | 最大 0.005 rad |
  | `"fp32"` | 20.1GB | 174 ms | 0（一致を確認） |

  - bf16 の差 0.005 rad は、ノイズを変えたときの出力のばらつき（0.5〜1.2 rad）より 2 桁小さい値です。
  - 読み込みにかかる時間は、bf16 で約 12 秒、fp32 で約 5 秒です（ランダム初期化を省略）。
  - RoPE の周波数は、どちらの精度でも fp32 のままにしています。
- 入力画像の縦横比が記録時と違う場合（例：ステレオの左右連結画像）はエラーにします。

## ファイル一覧

| ファイル | 役割 |
| --- | --- |
| `common.py` | 前処理（縮小、letterbox、bbox の描画、正規化、静止区間の切り詰め、履歴のサンプリング）。学習と推論で共通 |
| `build_cache.py` | 画像キャッシュの作成 |
| `data.py` | 学習サンプルの生成（切り詰め後の時系列、マスク、プロンプト） |
| `model.py` | pi0.5 へのメモリートークンと bbox トークンの追加 |
| `train.py` | 学習ループ |
| `policy.py` | 実機推論のラッパー（`predict`、VLS 誘導付きの `predict_steered`） |
| `test_memory.py` | Proprio メモリーと履歴サンプラーのテスト（CPU） |
