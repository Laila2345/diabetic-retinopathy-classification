import numpy as np
import pytest

from retina.data import class_index, class_weights, find_dataset_root, list_images, split_dataset


def test_folder_names_map_to_grades():
    assert class_index("No_DR") == 0 and class_index("healthy") == 0
    assert class_index("Mild") == 1 and class_index("moderate") == 2
    assert class_index("SEVERE") == 3 and class_index("Proliferative_DR") == 4
    assert class_index("export") is None


def test_find_root_and_skip_corrupted_images(dataset):
    root = find_dataset_root(dataset.parent)
    assert root == dataset
    paths, labels, skipped = list_images(root)
    assert len(paths) == 50 and skipped == 1
    assert np.bincount(labels).tolist() == [10] * 5


def test_missing_dataset_is_reported(tmp_path):
    with pytest.raises(FileNotFoundError):
        find_dataset_root(tmp_path)


def test_stratified_split_70_20_10(dataset):
    paths, labels, _ = list_images(dataset)
    splits = split_dataset(paths, labels)
    sizes = {k: len(v[0]) for k, v in splits.items()}
    assert sizes == {"train": 35, "val": 10, "test": 5}
    assert np.bincount(splits["test"][1]).tolist() == [1] * 5
    all_paths = [p for v in splits.values() for p in v[0]]
    assert len(set(all_paths)) == 50  # no image in two splits


def test_class_weights_favour_rare_grades():
    weights = class_weights(np.array([0] * 80 + [1] * 10 + [2] * 5 + [3] * 3 + [4] * 2))
    assert weights[4] > weights[1] > weights[0]
