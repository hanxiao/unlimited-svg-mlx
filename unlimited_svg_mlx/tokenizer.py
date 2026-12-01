"""Tokenizer wrapper: the checkpoint ships a Hugging Face fast tokenizer JSON."""

from pathlib import Path

from tokenizers import Tokenizer

EOS_ID = 1
BOS_ID = 0


class SVFTokenizer:
    def __init__(self, path):
        self.tok = Tokenizer.from_file(str(Path(path) / "tokenizer.json"))

    def encode(self, text):
        return self.tok.encode(text, add_special_tokens=False).ids

    def decode(self, ids):
        return self.tok.decode(ids, skip_special_tokens=False)

    @property
    def eos_id(self):
        return EOS_ID
