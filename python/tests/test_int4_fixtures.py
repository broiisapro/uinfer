"""Reference and reproducibility tests for the committed int4 fixtures."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from uinfer_validate import int4_fixtures

FIXTURES = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "int4"


def test_fixtures_regenerate_byte_identically(tmp_path):
    int4_fixtures.generate(tmp_path / "int4")
    assert int4_fixtures.compare_directories(FIXTURES, tmp_path / "int4") == []


def test_check_notices_a_changed_file(tmp_path, capsys):
    int4_fixtures.generate(tmp_path)
    assert int4_fixtures.main(["--out", str(tmp_path), "--check"]) == 0
    path = tmp_path / "nibbles_g32.q4.bin"
    path.write_bytes(path.read_bytes()[::-1])
    assert int4_fixtures.main(["--out", str(tmp_path), "--check"]) == 1
    assert "nibbles_g32.q4.bin" in capsys.readouterr().out


def test_even_column_is_in_the_low_half():
    # Codes -8 and 7 are the halves 0 and 15; 0 and 1 are 8 and 9.
    packed = int4_fixtures.pack(np.array([[-8, 7, 0, 1]], dtype=np.int8))
    assert packed.tolist() == [[0xF0, 0x98]]


def test_pack_refuses_codes_out_of_range():
    for codes in ([[8, 0]], [[-9, 0]], [[1, 2, 3]]):
        with pytest.raises(ValueError):
            int4_fixtures.pack(np.array(codes, dtype=np.int8))


def test_round_half_away_just_below_a_half():
    below = np.nextafter(np.float32(0.5), np.float32(0.0))
    values = np.array([0.5, -0.5, 1.5, 2.5, below, -below], dtype=np.float32)
    assert int4_fixtures.round_half_away(values).tolist() == [1, -1, 2, 3, 0, 0]


def test_special_groups_of_the_mixed_case():
    weights, group = int4_fixtures.cases()["mixed_g32"]
    codes, scale = int4_fixtures.reference_q4(weights, group)
    assert scale.shape == (5, 3)
    assert scale[0, 1] == 0 and not codes[0, 32:64].any()
    assert scale[1, 0] == 0 and not codes[1, 0:32].any()
    assert 0 < scale[2, 1] < np.finfo(np.float16).smallest_normal
    assert scale[3, 2] == 1
    assert codes[3, 64:72].tolist() == [7, 1, 2, 3, -1, -2, -3, -7]


def test_a_scale_past_float16_is_refused():
    weights = np.zeros((1, 32), dtype=np.float32)
    weights[0, 0] = 65520.0 * 7
    with pytest.raises(ValueError, match="float16"):
        int4_fixtures.reference_q4(weights, 32)
