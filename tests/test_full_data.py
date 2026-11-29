import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from cd_project.full_data import FullSceneDataset


def test_native_scene_keeps_resolution_and_corner_labels(tmp_path, monkeypatch):
    monkeypatch.setitem(FullSceneDataset.EXPECTED, 'train', 1)
    rgb = np.zeros((1024, 1024, 3), dtype=np.uint8)
    target = np.zeros((1024, 1024), dtype=np.uint8)
    target[0, 0] = target[-1, -1] = 255
    for name, array in [('A', rgb), ('B', rgb), ('label', target)]:
        Image.fromarray(array).save(tmp_path / f'{name}.png')
    with zipfile.ZipFile(tmp_path / 'train.zip', 'w') as archive:
        for name in ('A', 'B', 'label'):
            archive.write(tmp_path / f'{name}.png', f'{name}/example.png')
    dataset = FullSceneDataset(tmp_path, 'train')
    a, b, labels, name = dataset[0]
    assert a.shape == b.shape == (3, 1024, 1024)
    assert labels.shape == (1024, 1024)
    assert labels[0, 0] == labels[-1, -1] == 1
    assert labels.sum() == 2
    assert dataset.__getstate__()['_archive'] is None
