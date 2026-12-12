# 個人化 Diffuse Field 目標曲線與 EQ 生成器 (`earproject`)

本專案透過個人聽覺閾值測量（[`recalculate.py`](recalculate.py)），以 **B&K 5128 Diffuse Field (DF)** 為基準，推敲出專屬於你耳道與耳廓特徵的個人化補償曲線，並分別輸出 **Over-Ear（耳罩式）** 與 **IEM（入耳式）** 的 Target 曲線與 127 段 GraphicEQ 設定檔。

---

## ⚠️ 重要前提：先確認人工耳資料庫，切勿跨用不同人工耳

1. **確認資料庫人工耳型號**
   本程式內建的 `T_DF_STD` 基準曲線是針對 **B&K 5128** 人工耳的 Diffuse Field 響應（1 kHz 歸一化為 `0.0 dB`）。
   在開始測聽前，請先到採用 **B&K 5128** 量測的耳機資料庫（例如 Squiglink / hangout.audio / AutoEQ 的 5128 資料庫），將你用來測聽的耳機（例如耳罩式 Moondrop Para）**先拉平至 B&K 5128 Diffuse Field（`0 dB/Oct` 無傾斜）**。
2. **禁止跨用不同人工耳（Rig）**
   - **B&K 5128** 與 **GRAS 43AG-4 / IEC 711（KEMAR 等）** 在 2–6 kHz 耳廓增益與 8–10 kHz 耦合器共振峰的物理特性完全不同。
   - **測聽時用哪一顆人工耳的 DF 基準，最後匯出的 Target 就必須回到同一種人工耳（B&K 5128）的資料庫進行 AutoEQ。** 不可將 5128 產出的 Target 直接套用在 GRAS 43AG-4 量測的耳機曲線資料庫上。

---

## 環境安裝

需求：**Python >= 3.12**（對應 `requirements.txt` 中的 `numpy==2.5.5` 與 `scipy==1.18.1`）。

```bash
python --version   # 確認 >= 3.12
pip install -r requirements.txt
```

主要依賴套件：`numpy`、`scipy`、`sounddevice`。

---

## 使用流程

### 步驟 1：準備測聽環境
- 在電腦端（如 Equalizer APO）**只開啟**「你的耳機 → B&K 5128 DF（無傾斜）」的 AutoEQ。
- **請勿**同時開啟任何 `-0.8 dB/Oct` 傾斜或舊的 `*_profile_eq_final.txt`，以免重複計算補償。

### 步驟 2：執行聽覺閾值測量
```bash
python recalculate.py
```
- 選擇 `[2]` 進入測聽模式（若已有數據可直接選 `[1]` 匯出）。
- 在安靜環境下，依序將每個頻率調整到「**剛剛好隱約聽見**」：
  - `↑ / ↓`：微調 `±1.0 dB`
  - `← / →`：快調 `±4.0 dB`
  - `Enter`：確認並進入下一頻率
  - `Q`：中止測量
- 測完後終端機會印出你的 `personal_delta` 陣列，可將其貼回 `recalculate.py` 的 `SAVED_PERSONAL_DELTA` 保存。

> ⚠️ **聽力安全**：開始前請先將系統音量調到最低，再緩慢提高到「剛剛好隱約聽見」即可；若感到任何不適、耳鳴或疼痛，請立即按 `Q` 中止並休息。播放內容為 **12 個關鍵頻率（500 Hz – 12 kHz）的立體聲 warble tone（顫音，左右耳同訊號）**，匯出的個人補償量亦會夾限在 **±3.5 dB** 以內，以避免過度補償。

### 步驟 3：檢視輸出結果（個人化 DF 補償曲線）
程式會同時產出以下檔案：

1. **Squiglink / AutoEQ 專用 Target 曲線（250 點純數值，無表頭）**
   - `overear_df_target_final.txt`：耳罩式用（B&K 5128 DF + 個人補償 + `-0.8 dB/Oct` 自然聽感傾斜）。
   - `iem_df_target_final.txt`：入耳式用（額外加入 `3 kHz -2.0 dB` Pinna Offset 與 `IEM_BASS_SHELF_DB = 4.5 dB` 低頻體感補償，避免入耳式因缺少頭骨震動體感而顯得單薄）。
2. **127 段 GraphicEQ（支援 Wavelet / Equalizer APO）**
   - `overear_profile_eq_final.txt` / `iem_profile_eq_final.txt`（僅包含個人補償與聽感修正，不含 DF 基準）。

> ⚠️ **Target 曲線與 GraphicEQ 二選一，請勿同時套用**
> `*_df_target_final.txt`（給 Squiglink / AutoEQ 的 Custom Target）與 `*_profile_eq_final.txt`（直接套用的 127 段 GraphicEQ）是**互斥的兩種套用方式**：前者還需經 AutoEQ 產生最終 EQ，後者則是成品。若兩者同時開啟，`-0.8 dB/Oct` 自然聽感傾斜與 IEM 低頻 shelf 會被**重複計算**，造成過度補償。

> 🔧 **Equalizer APO 前級餘裕（Preamp）**：`iem_profile_eq_final.txt` 在 20 Hz 附近的最大提升約 **+9 dB**。使用 Equalizer APO 時，請在設定最前方加上 `Preamp: -9 dB`（或將整體增益下修約 9 dB），以免數位削波（clipping）；Wavelet 會自行處理前級餘裕，無需手動設定。

> 如需微調入耳式的低頻厚度，可修改 `recalculate.py` 中的 `IEM_BASS_SHELF_DB`（預設 `4.5` dB）與 `IEM_BASS_CORNER_HZ`（預設 `140.0` Hz）後重新執行選項 `[1]` 匯出。

### 步驟 4：回到同一人工耳資料庫進行 AutoEQ（最終套用）
取得個人化 DF Target 後，請**回到 B&K 5128 的耳機資料庫**（例如 Squiglink / AutoEQ）：
1. 上傳 `overear_df_target_final.txt`（給耳罩耳機）或 `iem_df_target_final.txt`（給入耳式耳機）作為 **Custom Target**。
2. 選取你的耳機型號，執行 **AutoEQ** 產生該耳機專屬的最終 EQ 檔。
3. **套用這組最終 EQ 時，請務必關閉步驟 1 用來「拉平至 5128 DF」的舊 EQ**，避免重複套用。
