# FPS 後續排查（2026-09-12，台灣時間）

> 當時的紀錄，數字與結論沒有改寫；指令與檔案路徑已更新成現在的位置。

原先約 35 FPS 不是 35 Hz 螢幕設定，也不需要靠搬移整個 repo 才能改善。本輪確認了 Discord 傳統覆蓋層與顯示模式的交互影響；關閉後遊戲全螢幕繪圖可回到約 288 FPS，但完整擷取與模型流程仍有 GPU 回讀等待、重複畫面與長尾，尚未穩定達到 120 張不同畫面／秒。

本輪只觀察隔離版 Guest 的自製 `Vision Calibration 01` 內建 Auto，沒有 AI 滑鼠或鍵盤執行器。Auto 的分數不屬於模型。實際 skin 沿用原版選取項目的資源匯出。所有延遲使用 Windows QPC，未相減 Windows 與 Linux 的 monotonic 時鐘。

## 硬體與執行位置

| 項目 | 查到的狀態 |
|---|---|
| 高刷新率螢幕 | ASUS VG259QR，Intel UHD 770 輸出，1920×1080，實際 144 Hz |
| 4K 螢幕 | ASUS PA279CRV，RTX 2060 輸出，3840×2160，60 Hz |
| 遊戲、擷取 | 已經是 Windows 原生程序 |
| 訓練／可選推論端 | WSL Ubuntu；另已有 Windows ONNX CPU 推論 |
| repo 檔案 | 仍在 WSL，Windows Python 透過 UNC 讀取 |

VG259QR 的產品規格最高 165 Hz，PA279CRV 最高 60 Hz。165 Hz 能否在目前接線與模式下使用仍未驗證，本次沒有改螢幕刷新率或接線。[VG259QR 規格](https://www.asus.com/ca-en/displays-desktops/monitors/tuf-gaming/tuf-gaming-vg259qr/techspec/)、[PA279CRV 規格](https://www.asus.com/us/displays-desktops/monitors/proart/proart-display-pa279crv/techspec/)。

144 Hz 每次刷新間隔約 6.94 ms，60 Hz 約 16.67 ms，35 FPS 每張約 28.57 ms。遊戲繪製 288 FPS 不代表螢幕刷新到 288 Hz，也不代表模型收到 288 張不同畫面。

## 覆蓋層開關對照

檔案均位於 `artifacts/diagnostics/`。下表相同 RTX 遊戲程序 PID 23588、Intel 144 Hz 螢幕、Direct3D 11、Limit2x；每項量測 12 秒，要求 DXcam 輪詢 240 FPS。不同測次取同一圖譜的遊玩區段，非逐幀同步的重播基準。

| 模式與 osu! 個別傳統覆蓋層 | 處理 FPS | 相鄰畫面有像素變化／秒 | 檔案 |
|---|---:|---:|---|
| 1280×720 視窗，關閉 | 91.91 | 91.91 | `rtx_intel144_window720_discord_off.json` |
| 同尺寸視窗，開啟 | 92.16 | 91.99 | `rtx_intel144_window720_discord_on.json` |
| 1920×1080 全螢幕，開啟 | 51.41 | 51.41 | `rtx_intel144_fullscreen_discord_on_steady.json` |
| 同全螢幕，再關閉 | 112.58 | 112.08 | `rtx_intel144_fullscreen_discord_off_verified.json` |

重新啟用傳統覆蓋層後，程序載入了 `DiscordHook64.dll`，Discord UI 也回報正在使用傳統覆蓋層。再次停用後，遊戲全螢幕繪圖顯示恢復約 288 FPS，擷取恢復如上。這支持覆蓋層與此全螢幕路徑有交互影響；小視窗的開關對照沒有明顯差異，不能聲稱 Discord 在所有模式一律造成 35 FPS。

較早把遊戲強制改用 Intel 渲染時，開啟覆蓋層的全螢幕完整擷取為 42.17 processed FPS／35.75 次像素變化每秒。停用後初測為 101.50／74.58，後者含開頭轉場，僅作初步線索；後續穩定 Auto 的 late-release 實驗為 90.74／77.74。沒有證據支持「選 Intel 一定更快」或「GPU 算力吃滿」的概括。

Discord 全域的兩種覆蓋層開關保留原本開啟狀態；只停用 osu! 個別項目。此項目由 Discord 按遊戲辨識，可能同時適用原版 osu!，不應宣稱只影響隔離 exe。[Discord 官方亦建議遇到遊戲延遲時以個別遊戲停用覆蓋層排查](https://support.discord.com/hc/en-us/articles/217659737-Game-Overlay-101)。

## 完整擷取與模型流程

最後一組從選曲重新開始 Auto，先跑 Windows 本機 12 秒，再跑 WSL 直連 12 秒。第二組結束立即確認仍在第 48 顆圓圈的遊玩畫面，未包含結算頁。相同 1280×720 視窗、768×576 完整遊玩區縮成 256×192 BGR、RTX 繪圖、Intel 144 Hz 顯示、覆蓋層停用、240 FPS 擷取請求。沒有錄製像素；輸出均為 `action_applied = false`。

| 指標 | Windows ONNX CPU | WSL CUDA 直連 |
|---|---:|---:|
| 處理 FPS | 100.58 | 97.06 |
| 相鄰畫面有像素變化／秒 | 89.50 | 85.98 |
| 處理張數／其中相同像素張數 | 1207／133 | 1165／133 |
| 已備妥像素至回覆 P50／P99 | 2.15／3.10 ms | 4.20／7.74 ms |
| DXGI 更新至回覆 P50／P99 | 9.50／27.49 ms | 12.45／29.42 ms |
| DXGI 更新至回覆最大值 | 33.47 ms | 40.88 ms |

原始結果：`artifacts/runs/20260911T212151.374405Z/` 與 `artifacts/runs/20260911T212205.579077Z/`。像素變化指下採樣 BGR 與上一張不完全相同，仍可能包含游標或動畫，不等於 Present 次數或實體掃描次數。

先前同尺寸 Windows 本機測到 93.26 processed FPS／93.13 次像素變化每秒，結果在 `20260911T211242.495897Z/`。目前看到約 86–93 次／秒的完整模型視覺更新，不能只挑 100 processed FPS 宣稱已達 100 張新畫面。

同全螢幕、覆蓋層關閉的純擷取不同測次仍有 77.33 至 112.08 次像素變化每秒。GPU→CPU Map 中位數也從 6.30 ms 到 2.77 ms 波動。降低視窗尺寸在初次比較把縮圖中位數從 3.61 ms 降到 1.00 ms，但不能保證小視窗在每次測試都比全螢幕快。

## 已排查但未解決的部分

- NVIDIA 公開 NVAPI 設定只讀查詢未找到明確的前景／背景 FPS 上限或 VSync 覆寫；這不代表已排除所有驅動內部設定。`scripts/inspect_nvidia_settings.py` 只載入查詢函式，未載入設定寫入 API；結果為 `nvidia_settings.json`。
- PresentMon 2.5.1 為官方簽署執行檔，但 ETW 開啟失敗，作業系統回報權限不足。沒有提升權限或修改使用者群組，故尚無 Present／DWM／驅動排程的完整拆解。[官方 CLI 權限說明](https://github.com/GameTechDev/PresentMon/blob/main/README-ConsoleApplication.md)。
- Intel 路徑 WinRT 嘗試出現擷取執行緒停止逾時，未產生有效 benchmark，不採用這條替代路徑。
- late-release 沒有改善；縮短 Python thread switch interval 到 1 ms 的單次測試也未改善，沒有加入正式推論路徑。
- `rtx_intel144_fullscreen_discord_on.json`、`rtx_intel144_fullscreen_discord_off_repeat.json` 混入圖譜末段／轉場，`rtx_intel144_fullscreen_discord_off_steady.json` 實際停在結算／通知面板，均排除。檔名不能取代場景核對。
- `artifacts/runs/20260911T212039.965576Z/` 為結算頁，排除；`20260911T211311.803912Z/` 的結束場景未即時核對，不作最終穩定遊玩比較。

剩下最值得做的是測試高刷新率螢幕直接接 RTX，讓渲染、顯示與擷取盡量在同一張 GPU；這需要實際接線對照，尚非已證明的修復。軟體下一步則是量測 GPU 縮圖後再回讀，減少 CPU Map 與全尺寸回讀成本。若要確認底層等待來源，仍需要有權限的 ETW tracing。

Windows 本機 ONNX 的像素至回覆較短，可作低延遲基準；WSL 仍適合訓練，直連推論也已跟上本次擷取。搬 repo 檔案不會消除這些呈現或 GPU 回讀等待。AR11／OD11 的實戰穩定性尚未驗證，且現有模型只預測可見圓圈位置，沒有點擊時機能力。

## 保留設定與重跑

隔離 client：`WindowedSize = 1280x720`、`WindowMode = Windowed`、`LastDisplayDevice = First`、`FrameSync = Limit2x`、`Renderer = Automatic`。強制 Intel 的 Windows 個別 GPU 偏好已移除，恢復原本不存在的狀態，日誌確認使用 RTX 2060。osu! 個別 Discord 覆蓋層停用。螢幕仍為原本 144／60 Hz。

在 Windows PowerShell、專案目錄中執行以下任一命令；先於隔離版開始 Auto，再保持遊戲在前景：

```powershell
& "$env:USERPROFILE\osu-ai-lab\.venv\Scripts\python.exe" scripts/osu_lab.py shadow --backend windows-onnx --fps 240 --seconds 20
& "$env:USERPROFILE\osu-ai-lab\.venv\Scripts\python.exe" scripts/osu_lab.py shadow --backend wsl-cuda --transport direct --fps 240 --seconds 20
```

240 是擷取請求頻率，不是保證得到 240 張新畫面。兩條命令應分別量測，避免競爭擷取資源。診斷程式與正式擷取／推論路徑分離；本輪新增的 NVIDIA 查詢工具通過 Ruff 格式與 E9,F 檢查、Windows 編譯檢查，且已在 Windows 實際只讀執行成功。

收尾已停止 Auto、關閉隔離遊戲並保存設定，還原 `ConfineMouseMode = Never`；Windows 與 WSL 的擷取、接收、benchmark 程序均未繼續執行。最後的設定副本為 `artifacts/diagnostics/framework_final.ini`。
