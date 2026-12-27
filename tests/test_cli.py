import sys

import h5py
import pytest

from main import main


def test_refine_and_replot(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, 'argv', ['main.py', '--refine', '2', '--method', 'folded', '--skip-plot'])
    main()
    path = tmp_path / 'output/q4_80_folded/data/q4_80_folded.h5'
    with h5py.File(path) as f:
        assert f['flux'].shape == (80, 80)
        assert f.attrs['directions'] == 40
        assert f.attrs['residual'] < f.attrs['tolerance']
    stamp = path.stat().st_mtime_ns
    monkeypatch.setattr(sys, 'argv', ['main.py', '--output', str(path), '--skip-calc', '--config', 'missing'])
    main()
    assert path.with_suffix('.png').is_file() and path.stat().st_mtime_ns == stamp


def test_bad_mesh(monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['main.py', '--refine', '0'])
    with pytest.raises(SystemExit, match='2'):
        main()
