# BasicVSR BI×4 Colab adapter

Train the official BasicSR BasicVSR architecture on the complete 64,612-clip
Vimeo90K training split, using existing RRN-format HR LMDB shards and one paired
MATLAB-compatible bicubic LR LMDB. RRN models, Gaussian degradation, padding,
losses and training schedules are not used.

## Version and experiment contract

- BasicSR commit: `8d56e3a045f9fb3e1d8872f92ee4a4f07f886b0a`.
- 64 features, 30 blocks, HR crop 256, LR crop 64, seven frames mirrored to 14.
- Effective batch 8; microbatch defaults to 1 with eight backward passes/update.
- Adam 2e-4, betas (0.9, 0.99), cosine over 300,000 optimizer updates to 1e-7.
- SPyNet pretrained initialization, flow multiplier 0.125, `fix_flow=5000`.
  Match BasicSR's exact boundary: unfreeze at update 5000.
- FP32 reference; no automatic AMP, patch reduction or GPU upgrade.
- EMA 0.999 is saved. **Official `VideoRecurrentModel.test()` uses raw `net_g`,
  so periodic Vid4 and the default evaluator use `params`, not EMA.** EMA
  evaluations must be explicitly labeled separately.
- Shard-order then within-shard shuffling differs from global random sampling;
  retain this documented adaptation in future comparisons. No training subset.
- Adapter checkpoints are full custom `.pt` states, not BasicSR `.state` files.

## Storage

Code and notebooks belong in GitHub; data and results belong in Drive:

```
MyDrive/train_ai/datasets/vimeo90k/vimeo90k_shards/
MyDrive/train_ai/datasets/vimeo90k/vimeo90k_train_LRx4.lmdb/
MyDrive/train_ai/datasets/Vid4/
MyDrive/train_ai/projects/BasicVSR/
```

The current LR Drive folder contains the full `data.mdb`, `preparation.json`,
`meta_info.txt`, `status.json`, and `execution.json`. Vid4 contains the `GT` and
`BIx4` directories. `stage_assets.py` resumes copying the 6,710,886,400-byte LR
LMDB locally and verifies its whole SHA-256, then verifies all 342 Vid4 PNGs
against `configs/assets.json`. HR shards stay unchanged. Legacy chunked transport
is also supported, but is not needed for the current user-uploaded assets.

## Notebook workflow

Use the version-pinned notebook in `notebooks/`. CPU preparation and GPU testing
are separate. Finish uploads and local checks before allocating a GPU. For the
initial Colab test select **T4**, never silently upgrade to L4.

1. Clone this adapter at the notebook's exact revision. Rebuild the working
   conda environment's core versions in a Linux Python 3.10.19 venv under
   `/content/tmp/`, using `requirements-linux-py310.txt`. Colab's notebook
   kernel stays unchanged; all training subprocesses use the isolated Python.
   The tested Linux environment, its Python runtime and the editable BasicSR
   source are archived under `projects/BasicVSR/environment_cache` on Drive.
   Later sessions restore and SHA-256-check the archive instead of reinstalling.
   The cache key includes dependency/installer hashes, machine and libc version;
   import and dependency checks run after every restore.
2. Install the pinned BasicSR checkout. The only source compatibility patch
   redirects torchvision's removed `functional_tensor` grayscale import.
3. Mount Drive and verify the asset inventory before expensive staging.
4. Reconstruct local LR and Vid4, download official SPyNet and evaluation weights.
5. Run a short, isolated T4 test, save and resume it, then inspect outputs.
6. Only after tests pass, start the formal output directory. Its first 300
   updates use the final 300,000-update LR schedule and can be continued.

DataLoader augmentation is deterministic by occurrence, independently of worker
prefetch. The data cursor is committed only after an entire effective batch.
Samples at shard boundaries are carried through the same update, not dropped.
Changing microbatch affects floating-point summation and is recorded.

Staging resumes partial copies, retries I/O errors, prefetches one future HR
shard and evicts only completed, unprotected cache directories when necessary.
Checkpoints include raw/EMA weights, optimizer, update-derived LR state, data
cursor, RNG states, data identity and code/environment versions. Saving retains
the previous state and checks the written file's SHA-256. SIGINT/SIGTERM stop
at an update boundary; a hard runtime deletion can only recover saved updates.

Vid4 uses full sequences, Y PSNR/SSIM, border 0 and sequence-equal averaging.
Do not silently switch to chunks that reset temporal propagation. Report the
fixed final checkpoint as the primary result; label Vid4-selected checkpoints.

## Local validation

`tests/test_pipeline.py` tests crop/pair alignment, mirror sequence, deterministic
resume, gradient accumulation, cache continuation/protection, chunk integrity,
checkpoint rotation and LR endpoint. `tests/full_model_smoke.py` runs the full
official 64-feature/30-block model forward/backward on CPU using a local pinned
BasicSR source supplied via `--basicsr-root`; it does not use Colab GPU credits.

Temporary source checkouts, test results, upload chunks, file-generation helpers
and local verification reports belong under the workspace `tmp/` directory,
outside this repository. They are not committed as training data.

Upstream BasicSR is Apache-2.0; this repository references its pinned source
rather than copying its model implementation.
# Training monitoring and comparison

## AMP 加速實驗

`configs/baseline.json` 仍保留 FP32 基準；`configs/amp_t4.json` 用於獨立 AMP 分支。
兩者使用相同模型、資料、HR256、14 幀、effective batch8 和學習率排程。
AMP 將主幹卷積改為混合精度，SPyNet 和 Charbonnier loss 保留 FP32。
可用 `--cudnn-benchmark` 讓 cuDNN 選擇較快的卷積演算法；實際設定記錄在環境檔案。

新分支使用 `--initialize-from <FP32 last.pt>`，會保留模型、EMA、Adam、步數、
資料游標及 RNG，且檢查除了精度之外的設定和資料都相同。
輸出使用另一個 run 目錄，原始 checkpoint 另存為 `checkpoints/source_state.pt`。
之後該分支用 `--resume` 接續；完整 checkpoint 包含 `amp_scaler`。
若梯度溢位，GradScaler 會降低 scale 並重試同一批資料，不增加成功 update 數。

`profile_training.py --compare-amp --vid4 <local Vid4>` 比較同一 checkpoint、
相同八個 clips 與相同步數的 FP32 / AMP 短訓練。兩者均以 FP32、完整 Vid4 評估。
暫定門檻是 PSNR 差異不低於 -0.1 dB、SSIM 不低於 -0.002，並檢查 SPyNet 解凍的梯度和顯存。
這是短期檢查，不代表完整訓練的最終畫質保證；長期仍以定期驗證和 best checkpoints 追蹤。

2026-12-02 第 600 步 checkpoint 的短測結果：FP32 microbatch4 約 4.561 秒 / update，
AMP microbatch8 約 2.274 秒 / update；每個候選暖機一步、計時兩步。
同樣完成三次更新後，以相同 FP32 Vid4 評估：AMP 相對 FP32 的 PSNR 差異
為 -0.000304 dB，SSIM 為 -0.00000248。
AMP 峰值顯存 11.46 GiB；SPyNet 解凍檢查為 2.489 秒 / update、10.35 GiB。
這是短期 A/B 結果，不是完整 300,000 步訓練後的品質差異。

## 日常操作與存檔位置

沿用現有 Notebook，不需要重新建立資料管線。

後續環境決策：下一次環境調整改用 Colab 現成的 Python / PyTorch。
目前 session 先保留已驗證環境，只更換訓練面板，避免重新安裝或重跑。

1. 掛載 Drive，還原已保存的 Python / PyTorch / BasicSR 環境。
2. 檢查本機快取，只補齊 LR 和第一個要讀取的 HR shard。
3. 開始或從 `last.pt` 續訓。訓練目前 shard 時，背景預取後面兩份。
4. 固定面板顯示本段進度、ETA、最近一次 Vid4 PSNR / SSIM、各自最佳值及存檔步數。

`uv` 只用於首次建立 Python 環境；`gdown` 只用於首次取得官方權重。
Drive 資料搬移使用一般檔案讀寫，不靠這兩個工具。訓練程序不需要重新下載已驗證的資料或權重。

Drive 中的輸出目錄：

`train_ai/projects/BasicVSR/runs/basicvsr_vimeo90k_bix4/`

| 檔案 | 用途 |
| --- | --- |
| `checkpoints/last.pt` | 最近一次完整訓練狀態，用來接續訓練 |
| `checkpoints/best_psnr.pt` | Vid4 PSNR 最佳時的完整訓練狀態 |
| `checkpoints/best_ssim.pt` | Vid4 SSIM 最佳時的完整訓練狀態 |
| `metrics.jsonl` | 每步 loss、LR、時間與定期驗證分數 |
| `tensorboard/` | TensorBoard 圖表紀錄 |
| `train.csv` / `validation.csv` | 本段完成後匯出的數據 |
| `training_curves.png` | 本段完成後匯出的曲線圖 |

完整 `.pt` 包含模型、EMA、Adam optimizer、步數、資料位置、隨機狀態、
設定、環境版本、累積訓練秒數，以及最佳驗證指標。
學習率由保存的設定與步數還原；目前使用 FP32，沒有 AMP scaler。
最佳檔案在驗證後才會產生；兩個指標各自追蹤，因此可能來自不同步數。
舊版 `last.pt` 仍可續訓，新增的 SSIM 歷史會從已保存的驗證結果恢復。

完整基準設定為 300,000 次 optimizer updates；Notebook 每段先執行 300 步。
兩種 ETA 都會標明，避免把一段的進度當成全部訓練。
已通過的整合測試預設不重跑，避免每次都多花 GPU 時間。

## T4 效能設定

2026-12-02 使用第 300 步 checkpoint、相同八個 clips、FP32 與相同 Adam 狀態比較：

| Microbatch × 累積次數 | 平均秒 / update | 顯存峰值 GiB |
| --- | --- | --- |
| 1 × 8 | 7.004 | 2.450 |
| 2 × 4 | 4.480 | 4.775 |
| 4 × 2 | 4.332 | 9.445 |

採用 `--microbatch 4`；effective batch 仍為 8，patch、序列長度、精度與學習率排程不變。
SPyNet 解凍階段也已測量：4.778 秒 / update，9.795 GiB。
每個候選一個暖機步、兩個計時步，因此這是短程結果；長跑速度仍以正式 log 為準。
同批 loss 差異小於 1e-8；不同累積方式不保證浮點運算逐位元一致。
原設定耗時約 98% 在 GPU forward/backward，資料預取不是目前主要瓶頸。
測速程式為 `src/profile_training.py`，報告保存在 `/content/tmp/`，不寫入正式訓練的 metrics。

The tqdm bar reports optimizer updates and ETA for the current session segment.
The formal notebook uses the existing RRN buffering settings: two shards ahead,
unlimited background copy bandwidth, DataLoader prefetch factor 4, persistent
workers, and `max(2, min(6, cpu_count - 2))` workers. The initial HR staging
waits for one shard; subsequent shards copy concurrently with GPU training.
Vid4 stages in a separate background process and is checked before evaluation.
Operational checkpoints save at update 1, every 100 updates, and segment end.
`metrics.jsonl` records every update's loss, learning rate, update duration,
peak GPU memory, cumulative training seconds, and estimated remaining seconds
for both this segment and the full 300,000-update schedule. Estimates exclude
future validation and checkpoint overhead; early estimates include staging and
warmup and should be treated as provisional. Cumulative training seconds resume
with the checkpoint (older checkpoints start this counter at zero).

Vid4 validation runs every 5,000 updates, or at a segment boundary with
`--validate-at-end`. Each validation appends PSNR/SSIM and all four sequence
results at the exact optimizer update, using raw `params`, Y-channel metrics,
border zero, and equal sequence averaging. TensorBoard events are under
`runs/<name>/tensorboard`; training and validation metrics use separate tags.
PSNR/SSIM are measured during validation, not estimated between validations.

Run `python src/export_metrics.py --run <run-directory>` to produce `train.csv`,
`validation.csv` (once validation exists), and `training_curves.png`.
Plot export uses Colab's host Python with matplotlib; it does not need CUDA or
changes to the cached training environment.
For baseline comparisons retain the run configuration, pinned source versions,
GPU, microbatch, precision, dataset identity, and metric protocol with each run.
Compare quality at equal optimizer updates; compare speed on the same hardware.

