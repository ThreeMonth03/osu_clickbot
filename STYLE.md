# 程式與文件寫法

規則來自 depositarAI 的 [STYLE.md](https://github.com/ThreeMonth03/depositarAI/blob/main/STYLE.md) 與 issue 855、894、913、1019、1206，只留下適合這個專案的部分。能自動檢查的都在 `make check`；這裡寫工具看不出來的。

## 檢查

| 項目 | 工具 | 會失敗的情況 |
|---|---|---|
| `lint` | Ruff | 規則違反、排版不同、一行超過 79 字元、McCabe 複雜度超過 10、參數超過 7 個 |
| `types` | basedpyright | 任何型別錯誤（standard 模式） |
| `layers` | Import Linter | 違反 [分層](docs/layout.md#分層) |
| `unused` | Vulture | 用不到的程式 |
| `complexity` | complexipy | 認知複雜度超過 15，或檔案超過 1,000 行 |
| `secrets` | detect-secrets | 疑似密碼或金鑰，或個人資料夾路徑 |
| `packages` | pip-audit | 鎖定的套件有已知漏洞（需要網路） |
| `tests` | pytest | 測試失敗，或出現警告 |

- 所有套件的版本只寫在 `dependencies/pyproject.toml`，四組各自獨立：`linux`、`windows`、`container`、`checks`。改完執行 `uv lock --project dependencies`，再執行 `make install`。
- `make check` 檢查目前的檔案；`make ci-dev` 在乾淨的容器裡檢查最後一個 commit，開 PR 前要通過。pre-commit 也呼叫同一支腳本。
- 先修原因，再考慮例外。例外寫在那一行並說明理由，不用整份忽略。
- 要在 commit 前自動檢查：`uvx pre-commit install`。

## 程式

- 執行入口只處理參數與輸出；判斷、驗證、狀態變化放在可以單獨測試的函式。
- 必須一起改的規則只寫一份。只是長得像的，就分開。
- 名稱帶單位：`_ms`、`_ns`、`_px`、`_osu_px`。不同時鐘的時間不相減。
- 註解寫原因、限制與單位，不重述程式，也不寫修改歷史。程式與註解用英文，文件用中文。
- 測試驗證行為與邊界，資料夾對應被測的領域。

## 結果

- 合成畫面、真實錄影、觀察推論、實際遊玩分開寫，不混用數字。
- 用來找問題的片段不能當成績；報告要用沒看過的片段。
- 模型檔不覆寫。新模型用新檔名，報告放在旁邊。
