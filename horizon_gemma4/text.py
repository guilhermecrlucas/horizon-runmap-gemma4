"""Gemma 4 text-only BPE and the model's embedded Jinja template."""

import codecs
import heapq
import re

from jinja2.sandbox import ImmutableSandboxedEnvironment

from .source import vocabulary

EOG = (1, 50, 106)

# Strings the encoder below turns into control IDs wherever they appear in the
# rendered prompt. Client text must not inject them; the template strips the two
# channel markers from assistant turns by itself.
CONTROL = ("<bos>", "<|turn>", "<turn|>", "<|channel>", "<channel|>")
ROLES = ("system", "developer", "user", "assistant")


class TemplateError(ValueError):
    """A conversation the GGUF template cannot render faithfully."""

    def __init__(self, message, param="messages"):
        super().__init__(message)
        self.param = param


def _unicode(text, where):
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        raise TemplateError("Content is not valid Unicode text.", where) from None


def _text(content, where):
    """One string per message: a string as sent, or its text parts joined in order.

    The GGUF template trims every part on its own (and appends a space to each system part),
    so parts are joined here, byte for byte and without added or removed separators, and the
    template always receives the same string a client would have sent whole.
    """
    if isinstance(content, str):
        _unicode(content, where)
        return content
    if not isinstance(content, list) or not content:
        raise TemplateError("Content must be a string or a nonempty list of text parts.", where)
    texts = []
    for j, part in enumerate(content):
        if not isinstance(part, dict) or part.get("type") != "text":
            raise TemplateError(
                "Only text content parts are supported. Images, audio, video and files are not.",
                f"{where}[{j}]",
            )
        if set(part) != {"type", "text"} or not isinstance(part["text"], str):
            raise TemplateError("A text part has exactly 'type' and a string 'text'.", f"{where}[{j}]")
        _unicode(part["text"], f"{where}[{j}]")
        texts.append(part["text"])
    return "".join(texts)


def validate_messages(messages):
    """Accept only conversations the embedded template renders without loss.

    Returns plain role/content dictionaries for rendering, each content one string (text parts
    joined in order). Raises TemplateError.
    """
    if not isinstance(messages, list) or not messages:
        raise TemplateError("messages must be a nonempty list.")
    out = []
    for i, message in enumerate(messages):
        where = f"messages[{i}]"
        if not isinstance(message, dict) or "role" not in message or "content" not in message:
            raise TemplateError("Each message needs 'role' and 'content'.", where)
        role = message["role"]
        if role not in ROLES:
            raise TemplateError(
                f"Unsupported role {str(role)[:32]!r}. Use system, developer, user or assistant.",
                where + ".role",
            )
        if role in ("system", "developer") and i:
            raise TemplateError(
                "The model template accepts a system or developer message only first.", where + ".role"
            )
        text = _text(message["content"], where + ".content")
        # Checked on the whole message, so a marker split across parts is caught too.
        banned = CONTROL[:3] if role == "assistant" else CONTROL
        hit = next((c for c in banned if c in text), None)
        if hit:
            raise TemplateError(f"Content contains the reserved control sequence {hit!r}.", where + ".content")
        out.append(dict(role=role, content=text))
    if out[-1]["role"] != "user":
        raise TemplateError("The last message must have the user role.", f"messages[{len(out) - 1}].role")
    return out


class Tokenizer:
    def __init__(self, model):
        self._setup(*vocabulary(model))

    def _setup(self, tokens, ranks, template):
        self.tokens, self.ranks = tokens, ranks
        self.ids = {token: i for i, token in enumerate(self.tokens)}
        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
        self.template = env.from_string(template)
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

    def render(self, messages):
        """The GGUF's own template, thinking off, with a generation prompt."""
        return self.template.render(
            messages=messages,
            bos_token=self.tokens[2],
            eos_token=self.tokens[106],
            add_generation_prompt=True,
            enable_thinking=False,
        )

    def chat(self, prompt):
        # The RC CLI path. Unchanged rendering and IDs for one user message.
        return self.encode(self.render([dict(role="user", content=prompt)]))

    def chat_messages(self, messages):
        """Full client history. Validated, rendered by the template, encoded once."""
        return self.encode(self.render(validate_messages(messages)))

    def stream(self):
        # Decoding only needs the vocabulary. The CLI can retire the BPE
        # dictionaries and Jinja environment before allocating the bank.
        tokens = self.tokens
        decoder = codecs.getincrementaldecoder("utf8")(errors="replace")

        def decode(ids, final=False):
            data = bytearray()
            for token in ids:
                piece = tokens[token]
                if re.fullmatch(r"<0x[0-9a-fA-F]{2}>", piece):
                    data.append(int(piece[3:5], 16))
                elif token not in EOG:
                    data.extend(piece.replace("▁", " ").encode())
            return decoder.decode(bytes(data), final)

        return decode
