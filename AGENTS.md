# banjaku

`banjaku` は GPU ニューラルネットワーク評価関数（ROCm/HIP）＋ 木探索のリバーシ AI プロジェクトです。CPU エンジン `deft-reversi` とは独立したリポジトリとして管理します。

## ビルド

```bash
cargo build --release
```

- `build.rs` が `hipcc` で `linetable.hip` をコンパイルし `liblinetable.so` をリンクします（環境変数 `ROCM_PATH` / `HIP_ARCH` で変更可能、既定は `/opt/rocm` / `gfx1201`）。
- バイナリは `target/release/banjaku`（学習器）と `target/release/ubfm_ai`（探索・ベンチマーク）。

## ローカルファイルと研究ノート

- `local/` は `.gitignore` 対象のため、モデル重み（`local/models/*.ltn2`）や実験ログ（`local/logs/`）は本体リポジトリにコミットしないでください。
- `local/notes/` は共有の研究ノートリポジトリ（`deft-reversi-notes`、実体 `/home/azure/dev/deft-reversi/local/notes` へのシンボリックリンク）です。実験結果や考察はここに Markdown で記録し、コミットはノート側のリポジトリで行います。

## 引き継ぎ情報

現在の到達点・最新モデル・対局結果・ロードマップは [HANDOFF.md](HANDOFF.md) と [docs/gpu_eval_roadmap.md](docs/gpu_eval_roadmap.md) を参照してください。
