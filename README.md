# banjaku

ROCm / HIP による GPU ニューラルネットワーク評価関数（`LineTableNet`）と木探索（UBFM）を組み合わせたリバーシ AI エンジン。

> **目標**: GPU ニューラルネット評価関数 ＋ 木探索で、CPU 強豪エンジン（20 コアの `deft-reversi` 等）に勝つ。

## 構成

- `linetable.hip` — ROCm/HIP カスタムカーネル（38 ライン表引き埋め込み・BF16 中間テンソル・4 盤面 LDS 空間畳み込み・融合 backward・rocBLAS GEMM）
- `src/main.rs` — 非同期バッチ先読み付きの高速学習器
- `src/bin/ubfm_ai.rs` — UBFM ＋ 終盤ハイブリッド探索・ベンチマーク・対局ハーネス
- `docs/` — モデル構造図（[linetablenet-architecture.svg](docs/linetablenet-architecture.svg)）と今後のロードマップ（[gpu_eval_roadmap.md](docs/gpu_eval_roadmap.md)）
- `HANDOFF.md` — 現状の到達点・計測ログ・次の一手の引き継ぎドキュメント

## ビルド

ROCm 環境（既定 `ROCM_PATH=/opt/rocm`, `HIP_ARCH=gfx1201`）で：

```bash
cargo build --release
```

生成されるバイナリ：
- `target/release/banjaku`（学習器）
- `target/release/ubfm_ai`（探索・対局・ベンチマーク）

## ローカル資産（`.gitignore` 対象）

- `local/models/` — 学習済み `.ltn2` モデル重み
- `local/logs/` — 学習ログ・対局ログ・解析結果
- `local/notes/` — 共有の研究ノートリポジトリ（`deft-reversi-notes`）
