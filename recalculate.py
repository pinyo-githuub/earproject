"""個人化 Diffuse Field 目標曲線與 EQ 生成器。

核心 DSP 計算與 CLI 匯出邏輯。測聽用的 ``sounddevice`` 採延遲載入，
因此即使環境沒有 PortAudio，選項 ``[1]`` 的匯出與單元測試仍可正常執行。
"""

import os
import sys
import threading
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator

# ================= 核心聲學參數 =================
FS = 48000
BASE_DBFS = -55.0
TILT_DB_PER_OCT = -0.8   # 自然聽感傾斜度
IEM_PINNA_OFFSET = -2.0  # 入耳式繞過外耳廓的 3kHz 物理差異修正 (dB)
IEM_BASS_SHELF_DB = 4.5  # 入耳式缺少體感震動(Tactile Bass)的低頻補償量 (dB)
IEM_BASS_CORNER_HZ = 140.0  # IEM 低頻補償轉折頻率 (Hz)

FREQS = np.array([
    20, 60, 100, 250, 500, 800, 1000, 1500, 2000, 2700,
    3300, 4000, 5000, 7000, 8500, 10000, 12000, 16000, 20000
])

T_DF_STD = np.array([
    -1.5, -1.5, -1.5, -1.5, -1.5, -0.7, 0.0, 3.8,
    7.8, 13.0, 13.5, 11.0, 7.5, 6.5, 9.0, 8.5, 3.5, -2.0, -5.0
])

L_THRESH_STD = np.array([
    51.0, 37.5, 26.5, 11.5, 3.5, 1.2, 0.0, -2.5,
    -4.5, -8.0, -7.5, -6.0, -2.0, 4.0, 5.5, 10.0, 13.5, 17.0, 20.0
])

SAVED_PERSONAL_DELTA = np.array([
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.2,
    -0.5, -1.0, +1.0, +0.5, 0.0, -0.5, 0.0, -0.5, -0.5, -0.5, -0.5
])

# Wavelet / AutoEQ 嚴格要求的 127 個標準頻點
WAVELET_127_FREQS = np.array([
    20, 21, 22, 23, 24, 26, 27, 29, 30, 32, 34, 36, 38, 40, 43, 45, 48, 50, 53, 56,
    59, 63, 66, 70, 74, 78, 83, 87, 92, 97, 103, 109, 115, 121, 128, 136, 143, 151,
    160, 169, 178, 188, 199, 210, 222, 235, 248, 262, 277, 292, 309, 326, 345, 364,
    385, 406, 429, 453, 479, 506, 534, 565, 596, 630, 665, 703, 743, 784, 829, 875,
    924, 977, 1032, 1090, 1151, 1216, 1284, 1357, 1433, 1514, 1599, 1689, 1784, 1885,
    1991, 2103, 2221, 2347, 2479, 2618, 2766, 2921, 3086, 3260, 3443, 3637, 3842,
    4058, 4287, 4528, 4783, 5052, 5337, 5637, 5955, 6290, 6644, 7018, 7414, 7831,
    8272, 8738, 9230, 9749, 10298, 10878, 11490, 12137, 12821, 13543, 14305, 15110,
    15961, 16860, 17809, 18812, 19871
], dtype=np.float64)

TEST_ORDER = [1000, 500, 1500, 2000, 2700, 3300, 4000, 5000, 7000, 8500, 10000, 12000]

# ================= 播放 / 安全性常數 =================
PULSE_PERIOD_S = 0.70
PULSE_ACTIVE_S = 0.45
PULSE_FADE_S = 0.03

WARBLE_RATE_HZ = 6.0
WARBLE_DEPTH_RATIO = 0.05

DB_OFFSET_MIN = -40.0
DB_OFFSET_MAX = 50.0
PERSONAL_DELTA_CLIP_DB = 3.5
START_OFFSET_MARGIN_DB = 12.0

_ESCAPE_SEQUENCES = {"[A": "UP", "[B": "DOWN", "[D": "LEFT", "[C": "RIGHT"}


def validate_tables() -> None:
    """驗證頻率 / 閾值表的一致性，import 時自動執行。"""
    lengths = {
        "FREQS": len(FREQS),
        "T_DF_STD": len(T_DF_STD),
        "L_THRESH_STD": len(L_THRESH_STD),
        "SAVED_PERSONAL_DELTA": len(SAVED_PERSONAL_DELTA),
    }
    if len(set(lengths.values())) != 1:
        raise ValueError(f"頻率與閾值表長度不一致: {lengths}")
    if not np.all(np.diff(FREQS) > 0):
        raise ValueError("FREQS 必須嚴格遞增")
    if not np.all(np.diff(WAVELET_127_FREQS) > 0):
        raise ValueError("WAVELET_127_FREQS 必須嚴格遞增")
    if len(WAVELET_127_FREQS) != 127:
        raise ValueError(
            f"WAVELET_127_FREQS 必須為 127 個頻點，實際為 {len(WAVELET_127_FREQS)}"
        )
    if not set(TEST_ORDER).issubset(set(FREQS)):
        raise ValueError(f"TEST_ORDER 含未知頻率: {sorted(set(TEST_ORDER) - set(FREQS))}")


class ThresholdEngine:
    """產生warble tone 的即時音訊引擎，並保存目前頻率與音量偏移。"""

    def __init__(self):
        self.lock = threading.Lock()
        self.freq = 1000.0
        self.db_offset = 0.0
        self.sample_idx = 0
        self.prev_amp = 10 ** (BASE_DBFS / 20.0)
        self.last_status = None

    def set_tone(self, freq: float, db_offset: float) -> float:
        """設定頻率與音量偏移（夾在安全範圍內），回傳實際偏移。"""
        with self.lock:
            self.freq = float(freq)
            self.db_offset = float(np.clip(db_offset, DB_OFFSET_MIN, DB_OFFSET_MAX))
            return self.db_offset

    def adjust_db(self, delta_db: float) -> float:
        """以 delta_db 調整音量偏移（夾在安全範圍內），回傳實際偏移。"""
        with self.lock:
            self.db_offset = float(
                np.clip(self.db_offset + delta_db, DB_OFFSET_MIN, DB_OFFSET_MAX)
            )
            return self.db_offset

    def get_db(self) -> float:
        """回傳目前音量偏移。"""
        with self.lock:
            return self.db_offset

    def callback(self, outdata, frames, time_info, status):
        with self.lock:
            freq = self.freq
            db = self.db_offset
            start_idx = self.sample_idx
            self.sample_idx += frames

        if status:
            self.last_status = status

        t = (np.arange(frames, dtype=np.float64) + start_idx) / FS
        pos = t % PULSE_PERIOD_S
        gate = np.zeros_like(t)
        active = pos < PULSE_ACTIVE_S
        if np.any(active):
            local_t = pos[active]
            env = np.ones_like(local_t)
            fi = local_t < PULSE_FADE_S
            fo = local_t > (PULSE_ACTIVE_S - PULSE_FADE_S)
            env[fi] = 0.5 * (1.0 - np.cos(np.pi * local_t[fi] / PULSE_FADE_S))
            env[fo] = 0.5 * (
                1.0 - np.cos(np.pi * (PULSE_ACTIVE_S - local_t[fo]) / PULSE_FADE_S)
            )
            gate[active] = env

        dev = WARBLE_DEPTH_RATIO * freq
        phase = 2 * np.pi * freq * t + (dev / WARBLE_RATE_HZ) * np.sin(
            2 * np.pi * WARBLE_RATE_HZ * t
        )
        wave = np.sin(phase) * gate

        target_amp = 10 ** ((BASE_DBFS + db) / 20.0)
        amp_ramp = np.linspace(self.prev_amp, target_amp, frames)
        self.prev_amp = target_amp
        mono = np.clip(wave * amp_ramp, -1.0, 1.0).astype(np.float32)

        if outdata.ndim == 1:
            outdata[:] = mono
        else:
            for ch in range(outdata.shape[1]):
                outdata[:, ch] = mono


def get_key(esc_timeout: float = 0.05) -> str:
    """讀取單一按鍵；POSIX 下以 raw mode 處理方向鍵與裸 ESC。"""
    if os.name == "nt":
        import msvcrt

        ch = msvcrt.getch()
        if ch in (b"\x00", b"\xe0"):
            ch2 = msvcrt.getch()
            return {b"H": "UP", b"P": "DOWN", b"K": "LEFT", b"M": "RIGHT"}.get(ch2, "")
        return ch.decode("utf-8", errors="ignore")

    import select
    import termios
    import tty

    if not sys.stdin.isatty():
        ch = sys.stdin.read(1)
        if ch == "\x03":
            raise KeyboardInterrupt
        return ch

    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setraw(fd)
        ch = os.read(fd, 1).decode("utf-8", errors="ignore")
        if ch == "\x03":
            raise KeyboardInterrupt

        if ch == "\x1b":
            seq = ""
            if select.select([sys.stdin], [], [], esc_timeout)[0]:
                seq = os.read(fd, 1).decode("utf-8", errors="ignore")
                if seq == "[" and select.select([sys.stdin], [], [], esc_timeout)[0]:
                    seq += os.read(fd, 1).decode("utf-8", errors="ignore")
            return _ESCAPE_SEQUENCES.get(seq, "")

        return ch
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


def compute_personal_delta(recorded: dict[int, float]) -> tuple[np.ndarray, list[int]]:
    """由測聽結果計算 19 點個人補償，並回傳觸及音量邊界的頻率清單。"""
    std_map = dict(zip(FREQS, L_THRESH_STD))
    true_base_1k = 0.5 * (
        (recorded[500] - std_map[500]) + (recorded[2000] - std_map[2000])
    )

    personal_delta = np.zeros_like(FREQS, dtype=np.float64)
    for i, f in enumerate(FREQS):
        if f >= 1500 and f in recorded:
            raw_diff = (recorded[f] - true_base_1k) - std_map[f]
            personal_delta[i] = np.clip(
                raw_diff, -PERSONAL_DELTA_CLIP_DB, PERSONAL_DELTA_CLIP_DB
            )

    idx_12k = int(np.where(FREQS == 12000)[0][0])
    personal_delta[-2:] = personal_delta[idx_12k]

    rail_hits = [
        int(f)
        for f in FREQS
        if f in recorded and (recorded[f] <= DB_OFFSET_MIN or recorded[f] >= DB_OFFSET_MAX)
    ]
    return personal_delta, rail_hits


def run_measurement():
    import sounddevice as sd

    engine = ThresholdEngine()
    print("\n--- 開始個人聽覺閾值測量 ---")
    print("操作：[↑/↓] 微調 ±1dB | [←/→] 快調 ±4dB | [Enter] 確認下一題 | [Q] 中止\n")

    recorded: dict[int, float] = {}
    std_map = dict(zip(FREQS, L_THRESH_STD))

    try:
        with sd.OutputStream(
            samplerate=FS, channels=2, dtype="float32", callback=engine.callback
        ):
            for idx, f in enumerate(TEST_ORDER):
                start_offset = 0.0 if f == 1000 else recorded[1000] + std_map[f]
                engine.set_tone(float(f), start_offset + START_OFFSET_MARGIN_DB)

                while True:
                    cur_db = engine.get_db()
                    sys.stdout.write(
                        f"\r[{idx+1:2d}/{len(TEST_ORDER)}] 頻率: {f:5d} Hz | "
                        f"音量: {cur_db:+5.1f} dB（調至剛剛好隱約聽見）"
                    )
                    sys.stdout.flush()

                    key = get_key()
                    if key in ("UP", "+", "="):
                        engine.adjust_db(1.0)
                    elif key in ("DOWN", "-", "_"):
                        engine.adjust_db(-1.0)
                    elif key in ("RIGHT", "]"):
                        engine.adjust_db(4.0)
                    elif key in ("LEFT", "["):
                        engine.adjust_db(-4.0)
                    elif key in ("\r", "\n", "y", "Y"):
                        recorded[f] = engine.get_db()
                        print()
                        break
                    elif key.lower() == "q":
                        print("\n已中止測量。")
                        return None
    except KeyboardInterrupt:
        print("\n已中止測量。")
        return None

    personal_delta, rail_hits = compute_personal_delta(recorded)
    if rail_hits:
        print(
            "\n[警告] 以下頻率已達可調範圍邊界"
            f"（{DB_OFFSET_MIN:+.1f} ~ {DB_OFFSET_MAX:+.1f} dB），結果可能不準確："
        )
        print("  " + ", ".join(f"{f} Hz" for f in rail_hits))

    formatted = ", ".join(f"{v:+.2f}" for v in personal_delta)
    print(f"\n測得個人補償數值 (可更新至 SAVED_PERSONAL_DELTA):\n[{formatted}]")
    return personal_delta


def _calc_curves(freqs_arr, personal_delta):
    interp_delta = PchipInterpolator(FREQS, personal_delta)(freqs_arr)
    tilt_curve = TILT_DB_PER_OCT * np.log2(freqs_arr / 1000.0)
    pinna_diff = IEM_PINNA_OFFSET * np.exp(
        -0.5 * ((np.log2(freqs_arr / 3000.0)) / 0.55) ** 2
    )
    iem_bass_shelf = IEM_BASS_SHELF_DB / (1.0 + (freqs_arr / IEM_BASS_CORNER_HZ) ** 2)

    overear_eq = interp_delta + tilt_curve
    iem_eq = interp_delta + tilt_curve + pinna_diff + iem_bass_shelf

    interp_df_base = PchipInterpolator(FREQS, T_DF_STD)(freqs_arr)
    overear_target = interp_df_base + overear_eq
    iem_target = interp_df_base + iem_eq
    return overear_eq, iem_eq, overear_target, iem_target


def _write_graphic_eq(path: Path, freqs: np.ndarray, gains: np.ndarray) -> None:
    pairs = "; ".join(f"{int(fv)} {dbv:.1f}" for fv, dbv in zip(freqs, gains))
    Path(path).write_text(f"GraphicEQ: {pairs}\n", encoding="utf-8", newline="\n")


def _write_target_curve(path: Path, freqs: np.ndarray, gains: np.ndarray) -> None:
    lines = "".join(f"{fv:.2f}\t{dbv:.2f}\n" for fv, dbv in zip(freqs, gains))
    Path(path).write_text(lines, encoding="utf-8", newline="\n")


def export_profiles(personal_delta, output_dir: str | os.PathLike = ".") -> dict[str, Path]:
    """匯出 127 段 GraphicEQ 與 250 點 Target，回傳名稱到路徑的對照表。"""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. 匯出 127 頻點標準 GraphicEQ（同時支援手機 Wavelet 與電腦 Equalizer APO）
    oe_eq_127, iem_eq_127, _, _ = _calc_curves(WAVELET_127_FREQS, personal_delta)

    outputs = {
        "overear_profile_eq_final": out_dir / "overear_profile_eq_final.txt",
        "iem_profile_eq_final": out_dir / "iem_profile_eq_final.txt",
    }
    _write_graphic_eq(outputs["overear_profile_eq_final"], WAVELET_127_FREQS, oe_eq_127)
    _write_graphic_eq(outputs["iem_profile_eq_final"], WAVELET_127_FREQS, iem_eq_127)

    # 2. 匯出純兩欄數值 Target（無文字表頭，完美支援 Squiglink / graph.hangout.audio）
    dense_freqs = np.geomspace(20, 20000, 250)
    _, _, oe_target, iem_target = _calc_curves(dense_freqs, personal_delta)

    outputs["overear_df_target_final"] = out_dir / "overear_df_target_final.txt"
    outputs["iem_df_target_final"] = out_dir / "iem_df_target_final.txt"
    _write_target_curve(outputs["overear_df_target_final"], dense_freqs, oe_target)
    _write_target_curve(outputs["iem_df_target_final"], dense_freqs, iem_target)

    peak_gain = float(max(oe_eq_127.max(), iem_eq_127.max()))
    print("\n=== 已匯出標準相容格式 (Final) ===")
    print("1. overear_profile_eq_final.txt  -> 127段 GraphicEQ (支援 Wavelet / Equalizer APO)")
    print("2. iem_profile_eq_final.txt      -> 127段 GraphicEQ (支援 Wavelet / Equalizer APO)")
    print("3. overear_df_target_final.txt   -> 純數值 Target (支援 Squiglink / hangout.audio)")
    print("4. iem_df_target_final.txt       -> 純數值 Target (支援 Squiglink / hangout.audio)")
    print(f"\n[Headroom] 127 段最大正增益: {peak_gain:+.1f} dB")
    if peak_gain > 0:
        print(
            f"[Headroom] Equalizer APO 建議 Preamp: {-peak_gain:.1f} dB"
            "（Wavelet 會自動處理 headroom）"
        )
    return outputs


def main() -> None:
    print("=== 個人化 Diffuse Field Sound Profile 生成器 (Final) ===")
    print("[1] 直接使用已測得的個人耳道特徵匯出所有 Final 檔案")
    print("[2] 重新進行聽覺閾值測量並匯出")

    while True:
        try:
            choice = input("請選擇 (1 或 2): ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n已取消。")
            return

        if choice == "1":
            export_profiles(SAVED_PERSONAL_DELTA)
            return
        if choice == "2":
            delta = run_measurement()
            if delta is not None:
                export_profiles(delta)
            return
        print("無效的選項，請重新輸入 1 或 2。")


validate_tables()

if __name__ == "__main__":
    main()
