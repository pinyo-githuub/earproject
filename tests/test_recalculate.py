"""Seam-level tests for recalculate.py.

These tests exercise the public module contract (tables, DSP curves,
playback engine, key handling, export formats, measurement loop and menu)
without requiring PortAudio or real audio hardware.
"""

import builtins
import io
import os
import sys
import types
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import recalculate as r


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def standard_recorded() -> dict[int, float]:
    """Measurements that exactly match the standard threshold table.

    Only frequencies in ``TEST_ORDER`` are actually recorded by the
    measurement loop, so out-of-menu entries (20 Hz, 16 kHz, 20 kHz) are
    intentionally absent here.
    """
    return {
        int(f): float(v)
        for f, v in zip(r.FREQS, r.L_THRESH_STD)
        if f in r.TEST_ORDER
    }


def run_callback(engine, frames=480, channels=2, status=None):
    out = np.zeros((frames, channels), dtype=np.float32)
    engine.callback(out, frames, None, status)
    return out


class FakeOutputStream:
    """Minimal stand-in for sounddevice.OutputStream (context manager)."""

    instances: list["FakeOutputStream"] = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        FakeOutputStream.instances.append(self)

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False


def install_fake_sounddevice(monkeypatch):
    FakeOutputStream.instances = []
    fake_sd = types.SimpleNamespace(OutputStream=FakeOutputStream)
    monkeypatch.setitem(sys.modules, "sounddevice", fake_sd)
    return fake_sd


# --------------------------------------------------------------------------- #
# 1. Module constants and validate_tables()
# --------------------------------------------------------------------------- #
def test_legacy_constants_are_preserved():
    assert r.FS == 48000
    assert r.BASE_DBFS == -55.0
    assert r.TILT_DB_PER_OCT == -0.8
    assert r.IEM_PINNA_OFFSET == -2.0
    assert r.IEM_BASS_SHELF_DB == 4.5
    assert r.IEM_BASS_CORNER_HZ == 140.0
    assert len(r.FREQS) == 19
    assert len(r.T_DF_STD) == 19
    assert len(r.L_THRESH_STD) == 19
    assert len(r.SAVED_PERSONAL_DELTA) == 19
    assert len(r.WAVELET_127_FREQS) == 127
    assert len(r.TEST_ORDER) == 12
    assert r.TEST_ORDER[0] == 1000


def test_named_dsp_and_safety_constants():
    assert r.PULSE_PERIOD_S == 0.70
    assert r.PULSE_ACTIVE_S == 0.45
    assert r.PULSE_FADE_S == 0.03
    assert r.WARBLE_RATE_HZ == 6.0
    assert r.WARBLE_DEPTH_RATIO == 0.05
    assert r.DB_OFFSET_MIN == -40.0
    assert r.DB_OFFSET_MAX == 50.0
    assert r.PERSONAL_DELTA_CLIP_DB == 3.5
    assert r.START_OFFSET_MARGIN_DB == 12.0


def test_validate_tables_accepts_module_tables():
    assert r.validate_tables() is None


def test_validate_tables_rejects_length_mismatch(monkeypatch):
    monkeypatch.setattr(r, "SAVED_PERSONAL_DELTA", np.zeros(5))
    with pytest.raises(ValueError, match="長度"):
        r.validate_tables()


def test_validate_tables_rejects_non_monotonic_freqs(monkeypatch):
    freqs = r.FREQS.copy()
    freqs[0], freqs[1] = freqs[1], freqs[0]
    monkeypatch.setattr(r, "FREQS", freqs)
    with pytest.raises(ValueError, match="FREQS"):
        r.validate_tables()


def test_validate_tables_rejects_non_monotonic_wavelet_freqs(monkeypatch):
    freqs = r.WAVELET_127_FREQS.copy()
    freqs[0], freqs[1] = freqs[1], freqs[0]
    monkeypatch.setattr(r, "WAVELET_127_FREQS", freqs)
    with pytest.raises(ValueError, match="WAVELET_127_FREQS"):
        r.validate_tables()


def test_validate_tables_rejects_wrong_wavelet_count(monkeypatch):
    monkeypatch.setattr(r, "WAVELET_127_FREQS", r.WAVELET_127_FREQS[:-1])
    with pytest.raises(ValueError, match="127"):
        r.validate_tables()


def test_validate_tables_rejects_unknown_test_order(monkeypatch):
    monkeypatch.setattr(r, "TEST_ORDER", [1000, 12345])
    with pytest.raises(ValueError, match="TEST_ORDER"):
        r.validate_tables()


# --------------------------------------------------------------------------- #
# 2. compute_personal_delta()
# --------------------------------------------------------------------------- #
def test_compute_personal_delta_standard_thresholds_are_zero():
    delta, rail_hits = r.compute_personal_delta(standard_recorded())
    assert delta.shape == r.FREQS.shape
    assert np.allclose(delta, 0.0, atol=1e-12)
    assert rail_hits == []


def test_compute_personal_delta_clamps_to_safety_limit():
    recorded = standard_recorded()
    recorded[4000] += 20.0
    recorded[5000] -= 20.0

    delta, rail_hits = r.compute_personal_delta(recorded)

    idx_4k = int(np.where(r.FREQS == 4000)[0][0])
    idx_5k = int(np.where(r.FREQS == 5000)[0][0])
    assert delta[idx_4k] == pytest.approx(r.PERSONAL_DELTA_CLIP_DB)
    assert delta[idx_5k] == pytest.approx(-r.PERSONAL_DELTA_CLIP_DB)
    assert np.max(np.abs(delta)) <= r.PERSONAL_DELTA_CLIP_DB + 1e-12
    assert rail_hits == []


def test_compute_personal_delta_copies_12k_to_16k_and_20k():
    recorded = standard_recorded()
    recorded[12000] += 2.0
    # Deliberately misleading high-frequency values must be overridden.
    recorded[16000] = 30.0
    recorded[20000] = -30.0

    delta, _ = r.compute_personal_delta(recorded)

    idx_12k = int(np.where(r.FREQS == 12000)[0][0])
    assert delta[idx_12k] == pytest.approx(2.0, abs=1e-12)
    assert delta[-2] == pytest.approx(delta[idx_12k])
    assert delta[-1] == pytest.approx(delta[idx_12k])


def test_compute_personal_delta_ignores_frequencies_below_1500():
    recorded = standard_recorded()
    recorded[100] = 40.0
    recorded[250] = -30.0

    delta, _ = r.compute_personal_delta(recorded)

    idx_100 = int(np.where(r.FREQS == 100)[0][0])
    idx_250 = int(np.where(r.FREQS == 250)[0][0])
    assert delta[idx_100] == 0.0
    assert delta[idx_250] == 0.0


def test_compute_personal_delta_reports_rail_hits():
    recorded = standard_recorded()
    recorded[4000] = r.DB_OFFSET_MAX
    recorded[7000] = r.DB_OFFSET_MIN

    delta, rail_hits = r.compute_personal_delta(recorded)

    assert rail_hits == [4000, 7000]
    idx_4k = int(np.where(r.FREQS == 4000)[0][0])
    idx_7k = int(np.where(r.FREQS == 7000)[0][0])
    assert delta[idx_4k] == pytest.approx(r.PERSONAL_DELTA_CLIP_DB)
    assert delta[idx_7k] == pytest.approx(-r.PERSONAL_DELTA_CLIP_DB)


# --------------------------------------------------------------------------- #
# 3. _calc_curves() numerical fidelity and shape
# --------------------------------------------------------------------------- #
def test_golden_127_band_overear_eq():
    oe_eq, _, _, _ = r._calc_curves(r.WAVELET_127_FREQS, r.SAVED_PERSONAL_DELTA)
    assert oe_eq[0] == pytest.approx(4.5151, abs=1e-4)
    assert oe_eq[60] == pytest.approx(0.7241, abs=1e-4)
    assert oe_eq[-1] == pytest.approx(-3.9501, abs=1e-4)


def test_golden_127_band_iem_eq_peak():
    _, iem_eq, _, _ = r._calc_curves(r.WAVELET_127_FREQS, r.SAVED_PERSONAL_DELTA)
    peak_idx = int(np.argmax(iem_eq))
    assert iem_eq[peak_idx] == pytest.approx(8.9251, abs=1e-4)
    assert r.WAVELET_127_FREQS[peak_idx] == pytest.approx(20.0)


def test_golden_250_point_overear_target():
    dense_freqs = np.geomspace(20, 20000, 250)
    _, _, oe_target, _ = r._calc_curves(dense_freqs, r.SAVED_PERSONAL_DELTA)
    assert oe_target[0] == pytest.approx(3.0151, abs=1e-4)
    assert oe_target[125] == pytest.approx(-0.7296, abs=1e-4)
    assert oe_target[-1] == pytest.approx(-8.9575, abs=1e-4)


def test_golden_250_point_iem_target():
    dense_freqs = np.geomspace(20, 20000, 250)
    _, _, _, iem_target = r._calc_curves(dense_freqs, r.SAVED_PERSONAL_DELTA)
    assert iem_target[0] == pytest.approx(7.4251, abs=1e-4)
    assert iem_target[125] == pytest.approx(-0.5254, abs=1e-4)
    assert iem_target[-1] == pytest.approx(-8.9573, abs=1e-4)


@pytest.mark.parametrize(
    "grid",
    [np.array([20.0, 1000.0, 20000.0]), np.geomspace(20, 20000, 250)],
)
def test_calc_curves_outputs_are_finite(grid):
    outputs = r._calc_curves(grid, r.SAVED_PERSONAL_DELTA)
    assert len(outputs) == 4
    for curve in outputs:
        assert curve.shape == grid.shape
        assert np.all(np.isfinite(curve))


def test_calc_curves_tilt_is_zero_at_1khz():
    oe_eq, _, _, _ = r._calc_curves(
        np.array([1000.0]), np.zeros_like(r.FREQS, dtype=np.float64)
    )
    assert oe_eq[0] == pytest.approx(0.0, abs=1e-12)


def test_calc_curves_passes_through_interpolation_knots():
    oe_eq, _, _, _ = r._calc_curves(r.FREQS.astype(np.float64), r.SAVED_PERSONAL_DELTA)
    tilt = r.TILT_DB_PER_OCT * np.log2(r.FREQS / 1000.0)
    assert np.allclose(oe_eq, r.SAVED_PERSONAL_DELTA + tilt, atol=1e-12)


def test_iem_has_bass_boost_over_overear_at_20hz():
    oe_eq, iem_eq, _, _ = r._calc_curves(
        np.array([20.0]), np.zeros_like(r.FREQS, dtype=np.float64)
    )
    assert iem_eq[0] - oe_eq[0] > 4.0


def test_iem_has_pinna_dip_at_3khz():
    oe_eq, iem_eq, _, _ = r._calc_curves(
        np.array([3000.0]), np.zeros_like(r.FREQS, dtype=np.float64)
    )
    pinna = r.IEM_PINNA_OFFSET
    shelf = r.IEM_BASS_SHELF_DB / (1.0 + (3000.0 / r.IEM_BASS_CORNER_HZ) ** 2)
    assert iem_eq[0] - oe_eq[0] == pytest.approx(pinna + shelf, abs=1e-9)
    assert iem_eq[0] - oe_eq[0] < -1.9


# --------------------------------------------------------------------------- #
# 4. ThresholdEngine
# --------------------------------------------------------------------------- #
def test_threshold_engine_set_tone_clamps():
    engine = r.ThresholdEngine()
    assert engine.set_tone(1000, 100.0) == pytest.approx(r.DB_OFFSET_MAX)
    assert engine.get_db() == pytest.approx(r.DB_OFFSET_MAX)
    assert engine.set_tone(500, -100.0) == pytest.approx(r.DB_OFFSET_MIN)
    assert engine.get_db() == pytest.approx(r.DB_OFFSET_MIN)


def test_threshold_engine_adjust_db_clamps_and_returns_value():
    engine = r.ThresholdEngine()
    engine.set_tone(1000, 49.0)
    assert engine.adjust_db(4.0) == pytest.approx(r.DB_OFFSET_MAX)
    assert engine.adjust_db(-100.0) == pytest.approx(r.DB_OFFSET_MIN)
    assert engine.get_db() == pytest.approx(r.DB_OFFSET_MIN)


def test_threshold_engine_callback_is_diotic_stereo():
    engine = r.ThresholdEngine()
    engine.set_tone(1000, 0.0)

    out = run_callback(engine, frames=4800, channels=2)

    assert out.dtype == np.float32
    assert np.array_equal(out[:, 0], out[:, 1])
    assert np.any(out != 0.0)
    assert np.all(np.isfinite(out))


def test_threshold_engine_callback_supports_mono_buffer():
    engine = r.ThresholdEngine()
    engine.set_tone(1000, 0.0)

    out = run_callback(engine, frames=480, channels=1)

    assert out.shape == (480, 1)
    assert np.all(np.isfinite(out))


def test_threshold_engine_callback_clips_output():
    engine = r.ThresholdEngine()
    engine.prev_amp = 10.0
    engine.set_tone(1000, r.DB_OFFSET_MAX)

    out = run_callback(engine, frames=4800)

    assert np.max(out) <= 1.0
    assert np.min(out) >= -1.0
    assert np.isclose(np.max(out), 1.0)


def test_threshold_engine_callback_smooth_amplitude_ramp():
    engine = r.ThresholdEngine()
    engine.set_tone(1000, 0.0)
    target_amp = 10 ** ((r.BASE_DBFS + engine.get_db()) / 20.0)

    engine.prev_amp = 0.0
    ramp_block = run_callback(engine, frames=4800)
    steady_block = run_callback(engine, frames=4800)

    rms_ramp = float(np.sqrt(np.mean(ramp_block[:, 0].astype(np.float64) ** 2)))
    rms_steady = float(np.sqrt(np.mean(steady_block[:, 0].astype(np.float64) ** 2)))

    assert rms_steady > 1.4 * rms_ramp
    assert rms_steady < target_amp


def test_threshold_engine_callback_tracks_status():
    engine = r.ThresholdEngine()
    engine.set_tone(1000, 0.0)

    assert engine.last_status is None
    sentinel = object()
    run_callback(engine, status=sentinel)
    assert engine.last_status is sentinel

    # Falsy status must not overwrite the last reported status.
    run_callback(engine, status=None)
    assert engine.last_status is sentinel


def test_threshold_engine_callback_advances_sample_counter():
    engine = r.ThresholdEngine()
    engine.set_tone(1000, 0.0)

    run_callback(engine, frames=256)
    assert engine.sample_idx == 256
    run_callback(engine, frames=128)
    assert engine.sample_idx == 384


# --------------------------------------------------------------------------- #
# 5. get_key() POSIX paths
# --------------------------------------------------------------------------- #
def test_get_key_non_tty_reads_single_char(monkeypatch):
    monkeypatch.setattr(sys, "stdin", io.StringIO("q"))
    assert r.get_key() == "q"


def test_get_key_non_tty_bare_escape_does_not_block(monkeypatch):
    monkeypatch.setattr(sys, "stdin", io.StringIO("\x1b"))
    assert r.get_key() == "\x1b"


def test_get_key_non_tty_control_c_raises(monkeypatch):
    monkeypatch.setattr(sys, "stdin", io.StringIO("\x03"))
    with pytest.raises(KeyboardInterrupt):
        r.get_key()


@pytest.mark.skipif(os.name == "nt", reason="POSIX key handling only")
def test_get_key_tty_arrows_bare_escape_and_restore(monkeypatch):
    import termios
    import tty

    read_fd, write_fd = os.pipe()

    class FakeTTY:
        def isatty(self):
            return True

        def fileno(self):
            return read_fd

    saved_attrs = ["cooked-settings"]
    restored = []

    monkeypatch.setattr(sys, "stdin", FakeTTY())
    monkeypatch.setattr(termios, "tcgetattr", lambda fd: saved_attrs)
    monkeypatch.setattr(
        termios,
        "tcsetattr",
        lambda fd, when, attrs: restored.append((fd, when, attrs)),
    )
    monkeypatch.setattr(tty, "setraw", lambda fd: None)

    try:
        os.write(write_fd, b"\x1b[A")
        assert r.get_key() == "UP"
        assert restored == [(read_fd, termios.TCSADRAIN, saved_attrs)]

        os.write(write_fd, b"\x1b")
        assert r.get_key() == ""
        assert len(restored) == 2

        os.write(write_fd, b"\r")
        assert r.get_key() == "\r"
        assert len(restored) == 3

        os.write(write_fd, b"\x03")
        with pytest.raises(KeyboardInterrupt):
            r.get_key()
        assert len(restored) == 4
    finally:
        os.close(read_fd)
        os.close(write_fd)


# --------------------------------------------------------------------------- #
# 6. export_profiles()
# --------------------------------------------------------------------------- #
EXPECTED_OUTPUTS = {
    "overear_profile_eq_final",
    "iem_profile_eq_final",
    "overear_df_target_final",
    "iem_df_target_final",
}


def test_export_profiles_writes_all_files(tmp_path):
    outputs = r.export_profiles(r.SAVED_PERSONAL_DELTA, output_dir=tmp_path)

    assert set(outputs) == EXPECTED_OUTPUTS
    for name, path in outputs.items():
        assert isinstance(path, Path)
        assert path.exists()
        assert path.parent == tmp_path
        assert path.read_text(encoding="utf-8").strip()


def test_export_profiles_graphic_eq_format(tmp_path):
    outputs = r.export_profiles(r.SAVED_PERSONAL_DELTA, output_dir=tmp_path)
    text = outputs["overear_profile_eq_final"].read_text(encoding="utf-8")

    assert text.startswith("GraphicEQ: ")
    assert text.endswith("\n")
    assert "\r" not in text

    entries = text[len("GraphicEQ: "):].strip().split("; ")
    assert len(entries) == 127

    parsed = [tuple(map(float, entry.split())) for entry in entries]
    assert [p[0] for p in parsed] == [float(f) for f in r.WAVELET_127_FREQS]

    oe_eq, _, _, _ = r._calc_curves(r.WAVELET_127_FREQS, r.SAVED_PERSONAL_DELTA)
    gains = np.array([p[1] for p in parsed])
    assert np.allclose(gains, oe_eq, atol=0.051)
    assert gains[0] == pytest.approx(4.5, abs=0.06)


def test_export_profiles_target_curve_format(tmp_path):
    outputs = r.export_profiles(r.SAVED_PERSONAL_DELTA, output_dir=tmp_path)
    lines = outputs["iem_df_target_final"].read_text(encoding="utf-8").splitlines()

    assert len(lines) == 250
    for line in lines:
        assert len(line.split("\t")) == 2

    dense_freqs = np.geomspace(20, 20000, 250)
    freqs = np.array([float(line.split("\t")[0]) for line in lines])
    gains = np.array([float(line.split("\t")[1]) for line in lines])

    assert np.allclose(freqs, dense_freqs, atol=0.005)
    _, _, _, iem_target = r._calc_curves(dense_freqs, r.SAVED_PERSONAL_DELTA)
    assert np.allclose(gains, iem_target, atol=0.0051)
    assert gains[0] == pytest.approx(7.4251, abs=0.01)


def test_export_profiles_accepts_string_output_dir(tmp_path):
    target = tmp_path / "nested"
    outputs = r.export_profiles(r.SAVED_PERSONAL_DELTA, output_dir=str(target))
    assert all(path.exists() for path in outputs.values())


# --------------------------------------------------------------------------- #
# 7. run_measurement() seam (lazy sounddevice, diotic stereo)
# --------------------------------------------------------------------------- #
def test_run_measurement_opens_diotic_stereo_stream(monkeypatch):
    install_fake_sounddevice(monkeypatch)
    monkeypatch.setattr(r, "get_key", lambda *args, **kwargs: "\n")

    delta = r.run_measurement()

    stream = FakeOutputStream.instances[0]
    assert stream.kwargs["samplerate"] == r.FS
    assert stream.kwargs["channels"] == 2
    assert stream.kwargs["dtype"] == "float32"
    assert delta is not None
    assert delta.shape == r.FREQS.shape
    assert np.all(np.isfinite(delta))
    assert np.max(np.abs(delta)) <= r.PERSONAL_DELTA_CLIP_DB + 1e-12


def test_run_measurement_warns_on_rail_hits(monkeypatch, capsys):
    install_fake_sounddevice(monkeypatch)
    # Hold "]" (fast +4 dB) to drive the 1 kHz tone into the upper rail,
    # then accept the remaining tones.
    adjustments = {"remaining": 10}

    def fake_key(*args, **kwargs):
        if adjustments["remaining"] > 0:
            adjustments["remaining"] -= 1
            return "]"
        return "\n"

    monkeypatch.setattr(r, "get_key", fake_key)

    r.run_measurement()

    captured = capsys.readouterr().out
    assert "警告" in captured
    assert "1000 Hz" in captured


def test_run_measurement_handles_keyboard_interrupt(monkeypatch, capsys):
    install_fake_sounddevice(monkeypatch)

    def raise_interrupt(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(r, "get_key", raise_interrupt)

    assert r.run_measurement() is None
    assert "已中止測量" in capsys.readouterr().out


# --------------------------------------------------------------------------- #
# 8. import / main() menu handling
# --------------------------------------------------------------------------- #
def test_sounddevice_is_not_imported_at_module_level():
    assert "sd" not in vars(r)
    assert not hasattr(r, "sd")


def test_main_exports_saved_delta_on_choice_1(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(builtins, "input", lambda *args: "1")

    r.main()

    for name in EXPECTED_OUTPUTS:
        assert (tmp_path / f"{name}.txt").exists()


def test_main_reprompts_on_invalid_choice(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    answers = iter(["bogus", "1"])
    monkeypatch.setattr(builtins, "input", lambda *args: next(answers))

    calls = []
    real_export = r.export_profiles

    def spy(personal_delta, output_dir="."):
        calls.append(np.array(personal_delta, copy=True))
        return real_export(personal_delta, output_dir)

    monkeypatch.setattr(r, "export_profiles", spy)

    r.main()

    assert len(calls) == 1
    assert np.allclose(calls[0], r.SAVED_PERSONAL_DELTA)
    assert (tmp_path / "overear_profile_eq_final.txt").exists()


@pytest.mark.parametrize("exc", [EOFError, KeyboardInterrupt])
def test_main_exits_cleanly_on_input_interruption(monkeypatch, tmp_path, exc, capsys):
    monkeypatch.chdir(tmp_path)

    def raise_exc(*args):
        raise exc()

    monkeypatch.setattr(builtins, "input", raise_exc)

    r.main()

    assert "已取消" in capsys.readouterr().out
    assert list(tmp_path.iterdir()) == []


def test_main_choice_2_does_not_export_when_measurement_aborted(monkeypatch):
    monkeypatch.setattr(builtins, "input", lambda *args: "2")
    monkeypatch.setattr(r, "run_measurement", lambda: None)

    exported = []
    monkeypatch.setattr(r, "export_profiles", lambda *a, **k: exported.append(a))

    r.main()

    assert exported == []


def test_main_choice_2_exports_measured_delta(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(builtins, "input", lambda *args: "2")
    measured = np.linspace(-1.0, 1.0, len(r.FREQS))
    monkeypatch.setattr(r, "run_measurement", lambda: measured)

    exported = []
    real_export = r.export_profiles

    def spy(personal_delta, output_dir="."):
        exported.append(np.array(personal_delta, copy=True))
        return real_export(personal_delta, output_dir)

    monkeypatch.setattr(r, "export_profiles", spy)

    r.main()

    assert len(exported) == 1
    assert np.allclose(exported[0], measured)
    assert (tmp_path / "iem_df_target_final.txt").exists()
