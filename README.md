# sg_detect

蛍光顕微鏡画像からストレス顆粒候補を検出するための画像解析プロジェクトです。Cellpose で細胞領域を分割し、細胞ごとの輝度むらを補正したうえで、点状の高輝度構造を LoG（Laplacian of Gaussian）で検出します。

## 目的

ストレス顆粒のような小さな輝点は、細胞全体の明るさ、細胞内の局所的な輝度むら、背景の傾き、細胞境界のエッジの影響を受けやすく、単純なしきい値処理では誤検出が増えます。

このリポジトリでは、以下の流れで「細胞内のむら」と「局所的に明るい点」を分けて扱います。

1. Cellpose による細胞マスク作成
2. White top-hat 変換による広い背景成分の抑制
3. 細胞ごとの局所 z-score 化による輝度むらの補正
4. LoG による点状構造の候補検出
5. 局所コントラスト、背景エッジ、直線配列による候補の絞り込み

## 主なファイル

- `sg.py`  
  現在のメイン解析スクリプトです。画像とマスクを読み込み、輝点候補を検出して結果画像を保存します。

- `run_cellpose.py` / `run_cellpose.bat`  
  `SGsamples/` の画像に対して Cellpose を実行し、`SGmasks/` にラベルマスクを保存します。

- `run_detect.bat`  
  Windows で `sg.py` を起動するための簡易バッチファイルです。

- `check_cellpose.py`  
  Cellpose が現在の Python 環境で動作するか確認するための診断スクリプトです。

- `legacy/`  
  以前の検出スクリプトを保管しています。現在の本流は `sg.py` です。

## ディレクトリ構成

```text
sg_detect/
├─ sg.py
├─ run_cellpose.py
├─ run_detect.bat
├─ check_cellpose.py
├─ examples/
│  └─ sample1/
├─ legacy/
│  └─ scripts/
├─ SGsamples/   # 入力画像。Git 管理対象外
├─ SGmasks/     # Cellpose マスク。Git 管理対象外
└─ results/     # 検出結果画像。Git 管理対象外
```

入力画像、マスク、結果画像は容量が大きくなりやすいため Git には含めていません。必要に応じてローカルに `SGsamples/`, `SGmasks/`, `results/` を作成して使用します。

## デモデータ

`examples/sample1/` に、動作確認用の小さなデモ一式を含めています。

- `sample1.tif`：入力画像
- `sample1_mask.tif`：Cellpose による細胞マスク
- `sample1_result.png`：検出結果の例

GitHub 上では `sample1_result.png` を見ると、細胞マスクと検出された輝点の位置を確認できます。

## 実行環境

主要な依存ライブラリは以下です。

- Python 3.10 以降
- numpy
- scipy
- scikit-image
- tifffile
- matplotlib
- Cellpose（マスク作成時のみ）

Cellpose 関連の共通コードは、手元の `shared-tools/cellpose` から参照する構成にしています。そのため、`run_cellpose.py` を使う場合は環境に合わせて `SHARED_CELLPOSE_ROOT` を調整します。検出済みマスクがある場合は `sg.py` だけで解析できます。

## 使い方

1. `SGsamples/` に解析対象の TIFF 画像を置きます。
2. Cellpose でマスクを作成します。

```powershell
python run_cellpose.py --all
```

3. 検出処理を実行します。

```powershell
python sg.py
```

4. 表示された番号から解析対象を選びます。すべて解析する場合は `all` を入力します。
5. `results/` に確認用の PNG 画像が保存されます。

デモデータだけを試す場合は、`examples/sample1/sample1.tif` を `SGsamples/` に、`examples/sample1/sample1_mask.tif` を `SGmasks/` にコピーしてから `python sg.py` を実行します。

## 検出処理の概要

`sg.py` では、まず入力画像を縮小して Cellpose マスクと解像度を合わせます。次に White top-hat 変換で広い背景成分を取り除きます。

その後、細胞ごとに局所背景と局所ノイズ量を推定し、各画素を z-score に近いスコアへ変換します。LoG 検出はこのスコア画像に対して行うため、細胞内のゆっくりした明暗差よりも、周囲から局所的に突出した輝点を拾いやすくしています。

最後に、候補点の中心だけでなく周辺リングとのコントラストを見て、背景エッジ上の点や直線状に並ぶ点を除外します。

## 現在の注意点

- 検出しきい値はサンプル画像に合わせて調整した経験的な値です。
- `SGsamples/`, `SGmasks/`, `results/` は Git 管理対象外です。
- Cellpose 実行部分はローカルの共通ツールに依存しています。
