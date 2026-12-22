# AirPointer

用一台網路攝影機取代滑鼠：一隻手指向，另一隻手點擊。設計說明請看 [DESIGN.md](DESIGN.md)。

## 安裝

需要 Python 3（已在 Windows 11、Python 3.14 測試）。

```powershell
python -m venv .venv
```

```powershell
.\.venv\Scripts\python -m pip install -r requirements.txt
```

手部偵測模型放在 `airpointer/models/hand_landmarker.task`（7.8 MB）。如果缺少，請下載：

```powershell
Invoke-WebRequest https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task -OutFile airpointer\models\hand_landmarker.task
```

## 執行

```powershell
.\.venv\Scripts\python -m airpointer
```

| 選項 | 用途 |
|---|---|
| `--demo` | 用模擬的雙手展示，不開攝影機，也不控制滑鼠 |
| `--dry-flower` | 使用攝影機，但不控制滑鼠。第一次試用建議先加這個 |
| `--data-dir 資料夾` | 設定、校正與實驗結果的位置，預設是 `data` |

macOS 需要在「系統設定 → 隱私權與安全性」允許攝影機與輔助使用。

## 使用

1. 按「開啟攝影機」，確認兩隻手都在畫面裡。
2. 按「校正並開始」，用食指依序指向亮起的點，每點停住約 1 秒。
3. 按 Enter 開始控制游標。

| 副手手勢 | 功能 |
|---|---|
| 拇指＋食指捏合 | 左鍵，快速兩次是雙擊 |
| 拇指＋食指捏住不放 | 拖曳 |
| 拇指＋中指捏合 | 右鍵 |
| 食指中指併攏，上下移動 | 滾動 |
| 握拳 | 鎖定游標 |
| 自訂手勢 | 快捷鍵，在「自訂手勢」分頁錄製 |

**隨時停止：** 按 Ctrl+Alt+A，或直接移動實體滑鼠。位置跑掉時按 Ctrl+Alt+C 快速重新校正。

## 實驗

在「評估」分頁填寫受測者編號，再進行指向測試、SUS 問卷與情境任務。結果存在 `data/results/`：

| 檔案 | 內容 |
|---|---|
| `fitts.csv` | 每次點擊的目標、落點、時間與是否命中 |
| `sus.csv` | 每份問卷的答案與分數 |
| `scenarios.csv` | 情境任務的時間、結果與意見 |

## 測試

```powershell
.\.venv\Scripts\python -m pip install -r requirements-dev.txt
```

```powershell
.\.venv\Scripts\python -m pytest
```
