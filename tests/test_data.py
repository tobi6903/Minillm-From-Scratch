import torch

from minillm import data
from minillm.data import TokenData, iter_documents


def test_documents_split_across_read_blocks(tmp_path):
    path = tmp_path / "d.txt"
    path.write_text("first story\n<|endoftext|>\nsecond one\n<|endoftext|>\nthird")
    for block in (3, 7, 1000):
        assert list(iter_documents(path, block=block)) == ["first story", "second one", "third"]


def test_batches_are_deterministic_and_shifted(tmp_path):
    import numpy as np

    np.arange(1000, dtype=np.uint16).tofile(tmp_path / "x.bin")
    d = TokenData(tmp_path / "x.bin", seq_len=8, batch_size=3)
    x, y = d.batch(5)
    assert torch.equal(x, d.batch(5)[0]) and not torch.equal(x, d.batch(6)[0])
    assert torch.equal(y, x + 1)


def test_labels_cover_only_the_response():
    x, y = data.pad_batch([([1, 2, 3], [4, 5]), ([1], [6, 7, 8, 9, 10])], pad_id=0, seq_len=16)
    assert y[0].tolist() == [-100, -100, 4, 5, -100]
    assert y[1].tolist() == [6, 7, 8, 9, 10]
    assert x[0].tolist() == [1, 2, 3, 4, 0]
