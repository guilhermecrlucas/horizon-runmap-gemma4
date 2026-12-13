"""Gemma 4 text-only BPE and the model's embedded Jinja template."""

import codecs
import heapq
import re

from gguf import GGUFReader
from jinja2.sandbox import ImmutableSandboxedEnvironment

EOG = (1, 50, 106)


class Tokenizer:
    def __init__(self, model):
        fields = GGUFReader(str(model)).fields
        self.tokens = fields["tokenizer.ggml.tokens"].contents()
        self.ids = {token: i for i, token in enumerate(self.tokens)}
        self.ranks = {}
        for i, pair in enumerate(fields["tokenizer.ggml.merges"].contents()):
            self.ranks.setdefault(tuple(pair.split(" ", 1)), i)
        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
        self.template = env.from_string(fields["tokenizer.chat_template"].contents())
        self.special = re.compile(r"(<bos>|<\|turn>|<turn\|>|<\|channel>|<channel\|>|\n+)")

    def _segment(self, text):
        # Merge by rank, breaking ties by the original position. Discard stale pairs.
        symbols = list(text.replace(" ", "▁"))
        prev = list(range(-1, len(symbols) - 1))
        following = list(range(1, len(symbols) + 1))
        queue = []

        def offer(i):
            if i < 0 or following[i] == len(symbols):
                return
            j = following[i]
            rank = self.ranks.get((symbols[i], symbols[j]))
            if rank is not None:
                heapq.heappush(queue, (rank, i, j, symbols[i], symbols[j]))

        for i in range(len(symbols)):
            offer(i)
        while queue:
            _, i, j, left, right = heapq.heappop(queue)
            if symbols[i] != left or symbols[j] != right:
                continue
            symbols[i] += right
            symbols[j] = ""
            following[i] = following[j]
            if following[i] < len(symbols):
                prev[following[i]] = i
            offer(prev[i])
            offer(i)
        for symbol in symbols:
            if symbol and symbol in self.ids:
                yield self.ids[symbol]
            elif symbol:
                for b in symbol.encode():
                    yield self.ids[f"<0x{b:02X}>"]

    def encode(self, text):
        ids = []
        for index, part in enumerate(self.special.split(text)):
            if index % 2:
                if part in self.ids:
                    ids.append(self.ids[part])
                else:
                    ids.extend([self.ids["\n"]] * len(part))
            elif part:
                ids.extend(self._segment(part))
        return ids

    def chat(self, prompt):
        rendered = self.template.render(
            messages=[dict(role="user", content=prompt)],
            bos_token=self.tokens[2],
            eos_token=self.tokens[106],
            add_generation_prompt=True,
            enable_thinking=False,
        )
        return self.encode(rendered)

    def stream(self):
        decoder = codecs.getincrementaldecoder("utf8")(errors="replace")

        def decode(ids, final=False):
            data = bytearray()
            for token in ids:
                piece = self.tokens[token]
                if re.fullmatch(r"<0x[0-9a-fA-F]{2}>", piece):
                    data.append(int(piece[3:5], 16))
                elif token not in EOG:
                    data.extend(piece.replace("▁", " ").encode())
            return decoder.decode(bytes(data), final)

        return decode
