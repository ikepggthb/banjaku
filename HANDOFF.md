# banjaku（GPU 評価関数 `LineTableNet`）引き継ぎメモ

> **最終目標**: GPU ニューラルネット評価関数 ＋ 木探索で **20 コアの Deft Reversi に勝つ**（まず 1 コア 1 分に勝つ）

## 1. リポジトリ・主要ファイル構成

作業ディレクトリ: `/home/azure/dev/banjaku`（GitHub: `https://github.com/ikepggthb/banjaku`、`deft-reversi` とは別リポジトリ管理）
研究ノート: `local/notes/`（共有リポジトリ `deft-reversi-notes`、`/home/azure/dev/deft-reversi/local/notes` へのシンボリックリンク）

- **最新ベストモデル**: `local/models/linetable_c192_b6_all60_fast200k.ltn2`（`C_emb=32, C=192, Blocks=6`, 63.58M パラメータ, 累計約 1.30 epoch 学習済み）
  - 学習ログ: `local/logs/train_all60_fast200k.log`（200k step × `B=2048` = 4.096 億サンプル、8 時間 22 分、13.8〜13.9k pos/s）
  - Iter 2 全 4.99M テスト局面精度:
    - 全 60 フェーズ MAE: **`2.7667`**（best ckpt `2.7410` @ 190k）、RMSE `3.8461`、左右対称差 `1.052`
    - `e=31..40`: **`2.8002`**（CPU M3 `3.066`, `-0.266`）
    - `e=21..30`: **`3.1696`**（CPU M3 `3.458`, `-0.289`）
    - `e=11..20`: **`3.5050`**（CPU M3 `3.840`, `-0.335`）
    - `e=1..10`: **`2.3368`**
- **HIP カーネル / 学習・探索コード**:
  - `linetable.hip`（BF16 中間テンソル＋4 盤面 LDS 空間畳み込み＋融合 backward 済み。学習 13.8k pos/s・推論 `B=256` 53.1k eval/s、`--grad-check` 全 36 項目 PASS）
  - `src/main.rs`（非同期バッチ先読み付き学習器）
  - `src/bin/ubfm_ai.rs`（UBFM + `deft-reversi` 終盤ハイブリッド、`endgame_reserve=8000ms` 調整済み）
  - `docs/linetablenet-architecture.svg` / `docs/linetablenet_architecture_diagram.md` / `docs/gpu_eval_roadmap.md`
- **1 コア 1 分 vs Deft Reversi 対局結果（最新モデル）**:
  - ログ: `local/logs/bench_vs_deft_1t_60s_fast200k.log` / 棋譜: `local/logs/bench_deft_1t_60s_fast200k_games.tsv`
  - XOT 5 ペア 10 局: **Pair `0-0-5 (0.0%)` / Game `0-3-7 (15.0%)` / 平均石差 `-1.80`**（全 10 局が `0`〜`-4` 石差、40,684 eval/move）
  - Deft L26（20 コア）解析: `local/logs/review_deft_1t_60s_fast200k_L26.txt`
    - GPU AI 損失 `2.10 石/局`（`e52..41`: 0.60, **`e40..31`: 1.30**, `e30..27`: 0.20, `e26..1`: 0.00）、最大単手ミス 2 石
    - Deft 1T 損失 `0.10 石/局`（10 局合計で 1 石のみ）

## 2. 外部データセット・対戦相手パス

- 学習用 `.rd` データセット: `/home/azure/dev/deft-reversi/local/datasets/2026-12-13_selfplay-v24-iter2-w03`
- 対戦相手 Deft CLI / 最強モデル:
  - `/home/azure/flipsight/deft-reversi/target/release/deft-reversi-cli`
  - `/home/azure/flipsight/deft-eval-v24-iter2-ft-m1e2-ex28.dpr2`
- 高精度ファインチューニング用データ生成（`deft-reversi-eval` 側）:
  - `/home/azure/dev/deft-reversi-eval/deft-reversi-train/src/datagen.rs` に `--mid-depth` と `--pure-random-perturb` を追加済み（未コミットで残置）。Policy ヘッドは不要（Value のみ）。
  - ランダム区間（`ply < K`）を探索せずスキップして `K` 手目から本気読みにする案が未着手。

## 3. 今後のロードマップ（合意済み方針）

詳細は `docs/gpu_eval_roadmap.md` を参照。

- **10 マス（`edge+2X`）表引きは不採用**（現行 38 パターンを維持し、幅・層数・Attention で表現力を拡張）。
- **Phase 1 残り**:
  1. 高精度データ（L16〜L20 相当、約 2,000 万局面）でのファインチューニング検証
  2. 探索側の置換表 / D4 対称評価キャッシュ導入（中盤の重複 GPU 評価削減）
- **Phase 2（DL 将棋規模 ＋ Attention ハイブリッド `LineTableNet v2`）**:
  - 本体幅拡大（`C=256〜320`）＋ 64 マス Self-Attention 導入（LineMixer ＋大局 Attention のハイブリッド）、不要パーツ整理
- **Phase 3（超大型・最先端モデル別路線）**:
  - 純粋 Transformer / Looped Transformer で 1 局面あたりの評価精度を極限まで高める実験
- **軽微な掃除メモ**:
  - `linetable.hip` の未使用関数 `k_wmma_128x128x32_tn` 削除
  - `src/bin/ubfm_ai.rs` の未使用変数警告 2 件（`max_ms`, `t_search`）解消
