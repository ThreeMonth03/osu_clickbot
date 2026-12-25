# 目錄規範

目錄表達領域，檔名表達責任，不重複上層名稱。做法參考 [depositarAI](https://github.com/ThreeMonth03/depositarAI) 的目錄規範。

```text
osu_clickbot/
├── scripts/
│   ├── osu_lab.py          唯一的指令入口
│   ├── install.sh          安裝兩邊的套件（make install）
│   ├── ci/                 所有檢查，以及在容器裡執行（make ci-dev）
│   └── windows/            PowerShell 工具
├── src/osu_vision/
│   ├── capture/            Windows：找視窗、擷取畫面與遊戲聲音、量測（唯讀）
│   ├── transport/          Windows 與 WSL 之間的協定、接收端、錄製
│   ├── perception/         像素 → 物件 → 預測點擊時間，可用音樂節拍微調
│   ├── control/            預測 → 平滑軌跡與按鍵排程（只輸出資料）
│   ├── play/               照排程操作滑鼠與鍵盤；唯一會送出輸入的地方
│   ├── datasets/           離線：譜面、練習譜產生器、模組、合成畫面、錄影標記
│   ├── training/           離線：訓練與可續訓的存檔
│   ├── evaluation/         離線：模擬遊戲、模擬考、錄影評分
│   ├── commands/           每個子指令的參數與輸出
│   └── frame.py modes.py paths.py stats.py workers.py   共用的畫面規格、執行模式、路徑、統計、子程序
├── tests/                  對應 src/osu_vision 的領域
├── dependencies/           所有套件的鎖定版本，以及檢查用的映像檔
├── docs/
├── data/                   不進 Git：beatmaps、calibration、captured、charts、goal、labeled
└── artifacts/              不進 Git：models、checkpoints、reports、previews、runs、archive
```

## 新檔案放哪裡

| 內容 | 位置 |
|---|---|
| 新的子指令 | `commands/`，並在 `commands/cli.py` 登記；不在 `scripts/` 加檔案 |
| 即時判斷會用到的程式 | `perception/` 或 `control/` |
| 會讀譜面的程式 | `datasets/`、`training/` 或 `evaluation/` |
| Windows API | 唯讀的放 `capture/windows.py`、`capture/nvidia.py` 或 `capture/sound.py`；送出輸入的只有 `play/keys.py` |
| 新的真實譜面 | `datasets/library.json`；同一首歌只能出現在一個用途 |
| 新的譜面類型 | `datasets/patterns.py`，並在 `evaluation/exam.py` 加考題 |
| 訓練進度 | `artifacts/checkpoints`；訓練程式自己管理 |
| 新的套件 | `dependencies/pyproject.toml` 裡用得到它的那一組 |
| 路徑 | `paths.py`，不在別處拼字串 |
| 模型、報告、預覽圖 | `artifacts/models`、`reports`、`previews` |
| 有日期的量測 | `docs/measurements/<日期>-<主題>.md`，之後不改寫數字 |

## 分層

`make check` 的 `layers` 會擋下違規的 import，規則在 `pyproject.toml`：

1. **只看像素**：擷取、傳輸、感知、控制不得 import 譜面、標記或訓練程式。
2. **純決策**：感知與控制不知道視窗與網路。
3. **由上往下**：`commands` → `training`／`evaluation` → `datasets` → `play` → 其他即時模組 → 共用規格。
