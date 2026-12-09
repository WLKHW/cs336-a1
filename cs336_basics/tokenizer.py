from __future__ import annotations

import collections
import json
import os
import re
from typing import Iterable

import regex as re

PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""


def train_bpe(
    input_path: str | os.PathLike,
    vocab_size: int,
    special_tokens: list[str],
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    with open(input_path, encoding="utf-8") as f:
        text = f.read()


    if special_tokens:
        pattern = "|".join(re.escape(t) for t in special_tokens)
        chunks = re.split(pattern, text)
    else:
        chunks = [text]


    word_freq: collections.Counter[bytes] = collections.Counter()
    for chunk in chunks:
        for m in re.finditer(PAT, chunk):
            word_freq[m.group().encode("utf-8")] += 1


    vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
    for i, st in enumerate(special_tokens):
        vocab[256 + i] = st.encode("utf-8")


    word_info: dict[tuple[bytes, ...], int] = {
        tuple(bytes([b]) for b in word): c for word, c in word_freq.items()
    }

    num_merges = vocab_size - 256 - len(special_tokens)
    merges: list[tuple[bytes, bytes]] = []


    pair_freq: collections.Counter[tuple[bytes, bytes]] = collections.Counter()
    pair_words: dict[tuple[bytes, bytes], set[tuple[bytes, ...]]] = collections.defaultdict(set)

    def add_word(w: tuple[bytes, ...], c: int) -> None:
        word_info[w] = c
        for i in range(len(w) - 1):
            p = (w[i], w[i + 1])
            pair_freq[p] += c
            pair_words[p].add(w)

    def remove_word(w: tuple[bytes, ...]) -> int:
        c = word_info.pop(w)
        for i in range(len(w) - 1):
            p = (w[i], w[i + 1])
            pair_freq[p] -= c
            pair_words[p].discard(w)
            if not pair_words[p]:
                del pair_words[p]
                pair_freq.pop(p, None)
        return c

    for w, c in word_info.items():
        for i in range(len(w) - 1):
            p = (w[i], w[i + 1])
            pair_freq[p] += c
            pair_words[p].add(w)


    for step in range(num_merges):
        if not pair_freq:
            break
            
        best_pair, _ = max(pair_freq.items(), key=lambda kv: (kv[1], kv[0]))
        merges.append(best_pair)
        new_token = best_pair[0] + best_pair[1]
        vocab[256 + len(special_tokens) + step] = new_token

        a, b = best_pair
        for w in list(pair_words[best_pair]):
            c = remove_word(w)
            tokens = list(w)
            new_tokens: list[bytes] = []
            i = 0
            n = len(tokens)
            while i < n:
                if i < n - 1 and tokens[i] == a and tokens[i + 1] == b:
                    new_tokens.append(new_token)
                    i += 2
                else:
                    new_tokens.append(tokens[i])
                    i += 1
            add_word(tuple(new_tokens), c)

    return vocab, merges


class Tokenizer:
    def __init__(
        self,
        vocab: dict[int, bytes],
        merges: list[tuple[bytes, bytes]],
        special_tokens: list[str] | None = None,
    ):
        self.vocab = dict(vocab)
        self.merges = list(merges)
        self.special_tokens = list(special_tokens) if special_tokens else []

        self.token_to_id: dict[bytes, int] = {v: k for k, v in self.vocab.items()}

        self.merge_ranks: dict[tuple[bytes, bytes], int] = {
            pair: i for i, pair in enumerate(self.merges)
        }

        self.special_sorted = sorted(self.special_tokens, key=len, reverse=True)

        for st in self.special_tokens:
            b = st.encode("utf-8")
            if b not in self.token_to_id:
                new_id = max(self.vocab.keys()) + 1
                self.vocab[new_id] = b
                self.token_to_id[b] = new_id


    def _encode_pretoken(self, token_bytes: bytes) -> list[int]:
        tokens = [bytes([b]) for b in token_bytes]
        
        while len(tokens) > 1:
            min_rank = float('inf')
            best_pair = None
            
            for i in range(len(tokens) - 1):
                pair = (tokens[i], tokens[i + 1])
                if pair in self.merge_ranks:
                    rank = self.merge_ranks[pair]
                    if rank < min_rank:
                        min_rank = rank
                        best_pair = pair
            
            if best_pair is None:
                break
                
            a, b = best_pair
            merged = a + b
            new_tokens: list[bytes] = []
            i = 0
            n = len(tokens)
            while i < n:
                if i < n - 1 and tokens[i] == a and tokens[i + 1] == b:
                    new_tokens.append(merged)
                    i += 2
                else:
                    new_tokens.append(tokens[i])
                    i += 1
            tokens = new_tokens

        return [self.token_to_id[t] for t in tokens]



    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        if self.special_sorted:
            pattern = "|".join(re.escape(st) for st in self.special_sorted)
            parts = re.split(f"({pattern})", text)
        else:
            parts = [text]

        for part in parts:
            if not part:
                continue
            if part in self.special_tokens:
                ids.append(self.token_to_id[part.encode("utf-8")])
                continue
            for m in re.finditer(PAT, part):
                ids.extend(self._encode_pretoken(m.group().encode("utf-8")))
        return ids

    def encode_iterable(self, iterable: Iterable[str]) -> Iterable[int]:
        buffer = ""
        max_special_len = max((len(st) for st in self.special_sorted), default=0)
        for chunk in iterable:
            buffer += chunk
            
            keep = 0
            if max_special_len:
                tail = buffer[-max_special_len:]
                for st in self.special_sorted:
                    for i in range(len(tail)):
                        if st.startswith(tail[i:]):
                            keep = max(keep, len(tail) - i)
                            break
            if keep:
                process, buffer = buffer[:-keep], buffer[-keep:]
            else:
                process, buffer = buffer, ""
            yield from self.encode(process)
        if buffer:
            yield from self.encode(buffer)

    def decode(self, ids: list[int]) -> str:
        byte_seq = b"".join(self.vocab[i] for i in ids)
        return byte_seq.decode("utf-8", errors="replace")

    @classmethod
    def from_files(
        cls,
        vocab_filepath: str,
        merges_filepath: str,
        special_tokens: list[str] | None = None,
    ) -> "Tokenizer":
        with open(vocab_filepath) as f:
            vocab = {int(k): bytes(v) for k, v in json.load(f).items()}
        merges: list[tuple[bytes, bytes]] = []
        with open(merges_filepath) as f:
            for line in f:
                line = line.rstrip()
                if line:
                    a, b = line.split(" ")
                    merges.append((a.encode("utf-8"), b.encode("utf-8")))
        return cls(vocab, merges, special_tokens)