import os
import sys
import threading
import numpy as np
import sounddevice as sd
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


class ThresholdEngine:
    def __init__(self):
        self.lock = threading.Lock()
        self.freq = 1000.0
        self.db_offset = 0.0
        self.sample_idx = 0
        self.prev_amp = 10 ** (BASE_DBFS / 20.0)

    def callback(self, outdata, frames, time_info, status):
        with self.lock:
            freq = self.freq
            db = self.db_offset
            start_idx = self.sample_idx
            self.sample_idx += frames

        t = (np.arange(frames, dtype=np.float64) + start_idx) / FS
        pos = t % 0.70
        gate = np.zeros_like(t)
        active = pos < 0.45
        if np.any(active):
            local_t = pos[active]
            fade = 0.03
            env = np.ones_like(local_t)
            fi = local_t < fade
            fo = local_t > (0.45 - fade)
            env[fi] = 0.5 * (1.0 - np.cos(np.pi * local_t[fi] / fade))
            env[fo] = 0.5 * (1.0 - np.cos(np.pi * (0.45 - local_t[fo]) / fade))
            gate[active] = env

        fm = 6.0
        dev = 0.05 * freq
        phase = 2 * np.pi * freq * t + (dev / fm) * np.sin(2 * np.pi * fm * t)
        wave = np.sin(phase) * gate

        target_amp = 10 ** ((BASE_DBFS + db) / 20.0)
        amp_ramp = np.linspace(self.prev_amp, target_amp, frames)
        self.prev_amp = target_amp
        outdata[:, 0] = (wave * amp_ramp).astype(np.float32)


def get_key():
    if os.name == "nt":
        import msvcrt
        ch = msvcrt.getch()
        if ch in (b"\x00", b"\xe0"):
            ch2 = msvcrt.getch()
            return {b"H": "UP", b"P": "DOWN", b"K": "LEFT", b"M": "RIGHT"}.get(ch2, "")
        return ch.decode("utf-8", errors="ignore")
    else:
        import tty
        import termios
        fd = sys.stdin.fileno()
        old = termios.tcgetattr(fd)
        try:
            tty.setraw(fd)
            ch = sys.stdin.read(1)
            if ch == "\x1b":
                seq = sys.stdin.read(2)
                return {"[A": "UP", "[B": "DOWN", "[D": "LEFT", "[C": "RIGHT"}.get(seq, "")
            return ch
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old)


def run_measurement():
    engine = ThresholdEngine()
    print("\n--- 開始個人聽覺閾值測量 ---")
    print("操作：[↑/↓] 微調 ±1dB | [←/→] 快調 ±4dB | [Enter] 確認下一題 | [Q] 中止\n")

    recorded = {}
    std_map = dict(zip(FREQS, L_THRESH_STD))

    with sd.OutputStream(samplerate=FS, channels=1, dtype="float32", callback=engine.callback):
        for idx, f in enumerate(TEST_ORDER):
            start_offset = (0.0 if f == 1000 else recorded[1000] + std_map[f]) + 12.0
            with engine.lock:
                engine.freq = float(f)
                engine.db_offset = float(np.clip(start_offset, -40.0, 50.0))

            while True:
                with engine.lock:
                    cur_db = engine.db_offset
                sys.stdout.write(
                    f"\r[{idx+1:2d}/{len(TEST_ORDER)}] 頻率: {f:5d} Hz | 音量: {cur_db:+5.1f} dB（調至剛剛好隱約聽見）"
                )
                sys.stdout.flush()

                key = get_key()
                if key in ("UP", "+", "="):
                    with engine.lock:
                        engine.db_offset = float(np.clip(engine.db_offset + 1.0, -40.0, 50.0))
                elif key in ("DOWN", "-", "_"):
                    with engine.lock:
                        engine.db_offset = float(np.clip(engine.db_offset - 1.0, -40.0, 50.0))
                elif key in ("RIGHT", "]"):
                    with engine.lock:
                        engine.db_offset = float(np.clip(engine.db_offset + 4.0, -40.0, 50.0))
                elif key in ("LEFT", "["):
                    with engine.lock:
                        engine.db_offset = float(np.clip(engine.db_offset - 4.0, -40.0, 50.0))
                elif key in ("\r", "\n", "y", "Y"):
                    with engine.lock:
                        recorded[f] = engine.db_offset
                    print()
                    break
                elif key.lower() == "q":
                    print("\n已中止測量。")
                    return None

    true_base_1k = 0.5 * ((recorded[500] - std_map[500]) + (recorded[2000] - std_map[2000]))
    personal_delta = np.zeros_like(FREQS, dtype=np.float64)
    for i, f in enumerate(FREQS):
        if f >= 1500 and f in recorded:
            raw_diff = (recorded[f] - true_base_1k) - std_map[f]
            personal_delta[i] = np.clip(raw_diff, -3.5, 3.5)

    idx_12k = np.where(FREQS == 12000)[0][0]
    personal_delta[-2:] = personal_delta[idx_12k]
    formatted = ", ".join(f"{v:+.2f}" for v in personal_delta)
    print(f"\n測得個人補償數值 (可更新至 SAVED_PERSONAL_DELTA):\n[{formatted}]")
    return personal_delta


def _calc_curves(freqs_arr, personal_delta):
    interp_delta = PchipInterpolator(FREQS, personal_delta)(freqs_arr)
    tilt_curve = TILT_DB_PER_OCT * np.log2(freqs_arr / 1000.0)
    pinna_diff = IEM_PINNA_OFFSET * np.exp(-0.5 * ((np.log2(freqs_arr / 3000.0)) / 0.55) ** 2)
    iem_bass_shelf = IEM_BASS_SHELF_DB / (1.0 + (freqs_arr / IEM_BASS_CORNER_HZ) ** 2)

    overear_eq = interp_delta + tilt_curve
    iem_eq = interp_delta + tilt_curve + pinna_diff + iem_bass_shelf

    interp_df_base = PchipInterpolator(FREQS, T_DF_STD)(freqs_arr)
    overear_target = interp_df_base + overear_eq
    iem_target = interp_df_base + iem_eq
    return overear_eq, iem_eq, overear_target, iem_target


def export_profiles(personal_delta):
    # 1. 匯出 127 頻點標準 GraphicEQ（同時支援手機 Wavelet 與電腦 Equalizer APO）
    oe_eq_127, iem_eq_127, _, _ = _calc_curves(WAVELET_127_FREQS, personal_delta)

    with open("overear_profile_eq_final.txt", "w", encoding="utf-8", newline="\n") as fp:
        pairs = "; ".join([f"{int(fv)} {dbv:.1f}" for fv, dbv in zip(WAVELET_127_FREQS, oe_eq_127)])
        fp.write(f"GraphicEQ: {pairs}\n")

    with open("iem_profile_eq_final.txt", "w", encoding="utf-8", newline="\n") as fp:
        pairs = "; ".join([f"{int(fv)} {dbv:.1f}" for fv, dbv in zip(WAVELET_127_FREQS, iem_eq_127)])
        fp.write(f"GraphicEQ: {pairs}\n")

    # 2. 匯出純兩欄數值 Target（無文字表頭，完美支援 Squiglink / graph.hangout.audio）
    dense_freqs = np.geomspace(20, 20000, 250)
    _, _, oe_target, iem_target = _calc_curves(dense_freqs, personal_delta)

    with open("overear_df_target_final.txt", "w", encoding="utf-8", newline="\n") as fp:
        for fv, dbv in zip(dense_freqs, oe_target):
            fp.write(f"{fv:.2f}\t{dbv:.2f}\n")

    with open("iem_df_target_final.txt", "w", encoding="utf-8", newline="\n") as fp:
        for fv, dbv in zip(dense_freqs, iem_target):
            fp.write(f"{fv:.2f}\t{dbv:.2f}\n")

    print("\n=== 已匯出標準相容格式 (Final) ===")
    print("1. overear_profile_eq_final.txt  -> 127段 GraphicEQ (支援 Wavelet / Equalizer APO)")
    print("2. iem_profile_eq_final.txt      -> 127段 GraphicEQ (支援 Wavelet / Equalizer APO)")
    print("3. overear_df_target_final.txt   -> 純數值 Target (支援 Squiglink / hangout.audio)")
    print("4. iem_df_target_final.txt       -> 純數值 Target (支援 Squiglink / hangout.audio)")


def main():
    print("=== 個人化 Diffuse Field Sound Profile 生成器 (Final) ===")
    print("[1] 直接使用已測得的個人耳道特徵匯出所有 Final 檔案")
    print("[2] 重新進行聽覺閾值測量並匯出")
    choice = input("請選擇 (1 或 2): ").strip()

    if choice == "2":
        delta = run_measurement()
        if delta is not None:
            export_profiles(delta)
    else:
        export_profiles(SAVED_PERSONAL_DELTA)


if __name__ == "__main__":
    main()