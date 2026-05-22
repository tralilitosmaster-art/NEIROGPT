
import json
from collections import Counter

class BPETokenizer:

    def __init__(self):

        self.special_tokens = {
            "<PAD>": 0,
            "<UNK>": 1,
            "<BOS>": 2,
            "<EOS>": 3
        }

        self.word2id = dict(self.special_tokens)

        self.id2word = {
            v: k for k, v in self.word2id.items()
        }

    def build_vocab(self, texts, vocab_size=1000):

        counter = Counter()

        for text in texts:
            counter.update(text.lower().split())

        for word, _ in counter.most_common(vocab_size):

            if word not in self.word2id:

                idx = len(self.word2id)

                self.word2id[word] = idx
                self.id2word[idx] = word

    def encode(self, text):

        tokens = ["<BOS>"]

        tokens.extend(text.lower().split())

        tokens.append("<EOS>")

        return [
            self.word2id.get(
                token,
                self.word2id["<UNK>"]
            )
            for token in tokens
        ]

    def decode(self, ids):

        words = []

        for idx in ids:

            token = self.id2word.get(idx, "<UNK>")

            if token not in ["<BOS>", "<EOS>", "<PAD>"]:
                words.append(token)

        return " ".join(words)

    def save(self, path):

        with open(path, "w", encoding="utf-8") as f:
            json.dump(
                self.word2id,
                f,
                ensure_ascii=False,
                indent=4
            )

    def load(self, path):

        with open(path, "r", encoding="utf-8") as f:
            self.word2id = json.load(f)

        self.id2word = {
            int(v): k for k, v in self.word2id.items()
        }
