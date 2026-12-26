# CircleSight

只看畫面打 osu!lazer 的 AI，可以再聽音樂節拍。它會找出物件、預測點擊時機、規劃平滑的游標軌跡，並操作滑鼠與鍵盤。

實驗只使用隔離、未登入的 osu!lazer（`%USERPROFILE%\osu-ai-lab\lazer`），不上傳成績。用它連線遊玩違反 osu! 的規則，帳號可能被停權。本專案不是官方作品，與 osu! 及 ppy 無關。

## 運作方式

```text
Windows 擷取視窗 → 288×224 畫面 → CNN 找物件 → 追蹤縮圈、推算時機 → 排出接下來 60 毫秒的游標與按鍵 → Windows 照表操作
        └ 遊戲聲音 → 鼓點 → 節拍 ─────────────────┘ 微調時機（可關閉）
```

模型與測試結果見 [docs/detector.md](docs/detector.md)。

## 安裝

需要 WSL 與 [uv](https://docs.astral.sh/uv/getting-started/installation/)，Windows 端的 `uv.exe` 放在 `osu-ai-lab\tools` 或 PATH。在 WSL 執行一次，Linux 與 Windows 兩邊的套件就都裝好；重複執行不會改變任何東西：

```bash
make install
```

## 使用

所有功能都是同一個入口的子指令，不加參數會列出全部：

```bash
.venv/bin/python scripts/osu_lab.py
```

### 做成一個資料夾，點兩下就能用

不需要 WSL，也不需要另外安裝 Python。先把兩個模型轉成 Windows 能跑的檔案：

```bash
.venv/bin/python scripts/osu_lab.py export
```

再於 Windows PowerShell 打包，不會下載任何東西：

```powershell
$repo = wsl.exe --cd ~ wslpath -w Downloads/CircleSight
& "$env:USERPROFILE\osu-ai-lab\.venv\Scripts\python.exe" "$repo\scripts\osu_lab.py" pack "$env:USERPROFILE\osu-ai-lab\CircleSight" --zip
```

打開資料夾裡的 `start.cmd`，在遊戲裡按 `F7` 開始。用法見 [docs/tool.md](docs/tool.md)，資料夾裡也有一份。

### 從這個專案直接打

判斷在 WSL 用顯卡算，另外會留下紀錄，適合做實驗。

1. 在隔離版的設定裡關閉「高精度滑鼠」，並使用預設按鍵 `Z`、`X`。
2. 於 Windows PowerShell 執行：

```powershell
$repo = wsl.exe --cd ~ wslpath -w Downloads/CircleSight
& "$env:USERPROFILE\osu-ai-lab\.venv\Scripts\python.exe" "$repo\scripts\osu_lab.py" play --seconds 240
```

3. 30 秒內切回遊戲，開始要打的譜面。

按 `Esc`、切換視窗或時間到就會停止。開 FL 模組時加上 `--flashlight`。結果在 `artifacts/runs/<時間>/`。

### 只觀察


在隔離版選好譜面，按 `F1` 開啟模組選單並選 Autoplay，按 `Enter` 開始。畫面上方要出現「Watching Autoplay」。再於 Windows PowerShell 執行：

```powershell
$repo = wsl.exe --cd ~ wslpath -w Downloads/CircleSight
& "$env:USERPROFILE\osu-ai-lab\.venv\Scripts\python.exe" "$repo\scripts\osu_lab.py" shadow --transport direct --seconds 20
```

加上 `--no-sound` 就只看畫面。遊戲要在前景；預設等待 30 秒。視窗失去焦點、移動或改變大小就會停止。結果在 `artifacts/runs/<時間>/`。加上 `--record` 會把原始畫面存到 `data/captured/<時間>/`。

### 訓練

第一次要先下載真實譜面（約 1,900 張的文字檔，不含歌曲）：

```bash
.venv/bin/python scripts/osu_lab.py charts
```

再開始訓練：

```bash
.venv/bin/python scripts/osu_lab.py train --output artifacts/models/<名稱>.pt
```

**中途可以隨時關機。** 進度每分鐘存一次，並保留前一份。再執行同一行指令就會接著練，結果和沒中斷一樣。訓練完會自動校準讀數，然後刪掉進度檔。RTX 2060 練完整一次約 105 分鐘。加上 `--from <模型>` 可以從現有模型接著改進，不必從頭練。

第二個模型專門讀縮圈，疊在一起的圓圈才分得開。用一樣的資料，一樣可以隨時關機再續：

```bash
.venv/bin/python scripts/osu_lab.py train-rings --output artifacts/models/<名稱>.pt
```

真實譜面列在 `src/osu_vision/datasets/library.json`：1,746 張拿來訓練，包括 OWC 2020～2025 的圖池、tech 圖、經典滑條圖、轉盤很多的圖和長連擊的圖。考卷用的 42 張和 OWC 2026 圖池從不訓練，而且不和訓練譜面共用任何一首歌。

練習譜由程式產生，涵蓋跳躍、連打、技術、疊圖、滑條、極端滑條與混合。新的 Auto 錄影要先標記：

```bash
.venv/bin/python scripts/osu_lab.py label <錄影名稱>
```

### 評估

```bash
.venv/bin/python scripts/osu_lab.py evaluate exam --seed 7            # 模擬考：各類譜面與模組
.venv/bin/python scripts/osu_lab.py evaluate exam --rhythm sound      # 加上聲音
.venv/bin/python scripts/osu_lab.py evaluate exam --paper library     # 模擬考：42 張沒練過的真實譜面
.venv/bin/python scripts/osu_lab.py evaluate exam --paper world-cup   # 模擬考：OWC 2026 的 125 張圖
.venv/bin/python scripts/osu_lab.py evaluate recordings               # 真實錄影
.venv/bin/python scripts/osu_lab.py evaluate exam --no-rings          # 不用讀圈器，拿來比較
```

模擬考會真的「玩」一場模擬遊戲：沒打到的圓圈會留在畫面上，按錯也會影響下一顆。預設一律用 OD10、HP10 判定，可用 `--od` 與 `--hp` 放寬。**它不是遊玩成績。**

## 開發

```bash
make                        # 列出所有指令
make check                  # 檢查目前的檔案，平行執行
make check LANES="lint tests"
make ci-dev                 # 在容器裡檢查最後一個 commit
make format
```

`make ci-dev` 只需要 Docker 與 Git。第一次會把所有鎖定的套件包成一個約 1.5 GB 的映像檔，之後套件沒變就直接使用，所以每台電腦的檢查結果都一樣。

| 文件 | 內容 |
|---|---|
| [docs/layout.md](docs/layout.md) | 目錄用途，新檔案放哪裡 |
| [STYLE.md](STYLE.md) | 寫法與每項檢查 |
| [SECURITY.md](SECURITY.md) | 帳號、個人資料與外部檔案的規則 |
| [docs/tool.md](docs/tool.md) | 打包後的工具怎麼用 |
| [docs/detector.md](docs/detector.md) | 現行模型、結果與限制 |
| [docs/measurements/](docs/measurements/) | 有日期的效能量測 |
