from minillm.tokenizer import BPETokenizer

TEXT = "Once upon a time, there was a little dog. The dog liked to play!  \n\n'It's 42 days,' she said. café 😀 _x_ x² ½"


def test_tokenizer_roundtrip(tmp_path):
    tok = BPETokenizer.train([TEXT] * 3, vocab_size=320)
    assert tok.decode(tok.encode(TEXT)) == TEXT
    unseen = "Zebras quietly juxtapose 7 vexing façades… 中文"
    assert tok.decode(tok.encode(unseen)) == unseen
    assert len(tok.encode(TEXT)) < len(TEXT.encode())
    assert tok.eot_id not in tok.encode("<|endoftext|>")
    assert tok.encode("<|endoftext|>", allow_special=True) == [tok.eot_id]
    tok.save(tmp_path / "t.json")
    assert BPETokenizer.load(tmp_path / "t.json").encode(TEXT) == tok.encode(TEXT)
