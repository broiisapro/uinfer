"""The ``uinfer-gptq`` command exists before the quantizer does."""

from __future__ import annotations

from uinfer_validate import gptq


def test_gptq_says_it_is_not_implemented(capsys):
    assert gptq.main([]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "not implemented" in captured.err
