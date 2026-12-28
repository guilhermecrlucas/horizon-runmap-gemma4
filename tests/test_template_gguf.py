"""CPU check of the GGUF's own template and vocabulary. Reads only the authenticated header.

Skipped unless HORIZON_GGUF names the pinned file. No weights, no CUDA.
"""

import os
import unittest
from pathlib import Path

from jinja2 import Environment

GGUF = Path(os.environ.get("HORIZON_GGUF", "missing"))


@unittest.skipUnless(GGUF.is_file(), "HORIZON_GGUF is not set to the pinned GGUF")
class TemplateFromGGUF(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from horizon_gemma4.text import Tokenizer

        cls.t = Tokenizer(GGUF)

    def test_the_22_reference_conversations_keep_their_ids(self):
        from horizon_gemma4.corpus import read

        rows = read("chat")
        self.assertEqual(len(rows), 22)
        for row in rows:
            self.assertEqual(self.t.chat(row["prompt"]), row["ids"], row["id"])
            self.assertEqual(self.t.chat_messages([{"role": "user", "content": row["prompt"]}]), row["ids"])

    def test_template_matches_an_independent_gguf_reader(self):
        from gguf import GGUFReader

        from horizon_gemma4.source import vocabulary

        field = GGUFReader(GGUF).fields["tokenizer.chat_template"]
        independent = bytes(field.parts[field.data[0]]).decode("utf8")
        self.assertEqual(vocabulary(GGUF)[2], independent)

    def test_history_rendering_and_ids(self):
        conv = [
            {"role": "system", "content": "  Responda em português.  "},
            {"role": "user", "content": "Meu projeto se chama Horizonte."},
            {"role": "assistant", "content": "Entendido.<|channel>rascunho<channel|>"},
            {"role": "user", "content": "Qual é o nome?"},
        ]
        rendered = self.t.render(conv)
        self.assertEqual(
            rendered,
            "<bos><|turn>system\nResponda em português.<turn|>\n"
            "<|turn>user\nMeu projeto se chama Horizonte.<turn|>\n"
            "<|turn>model\nEntendido.<turn|>\n"
            "<|turn>user\nQual é o nome?<turn|>\n"
            "<|turn>model\n<|channel>thought\n<channel|>")
        # The sandbox and an unsandboxed Jinja environment agree.
        plain = Environment(trim_blocks=True, lstrip_blocks=True).from_string(self._source())
        self.assertEqual(plain.render(messages=conv, bos_token="<bos>", eos_token="<turn|>",
                                      add_generation_prompt=True, enable_thinking=False), rendered)
        ids = self.t.chat_messages(conv)
        self.assertEqual(ids[0], 2)
        self.assertEqual(ids[-9:], [106, 107, 105, 4368, 107, 100, 45518, 107, 101])
        self.assertEqual(ids.count(105), 5)  # system, user, model, user, generation prompt
        self.assertEqual(ids.count(106), 4)
        self.assertEqual(self.t.stream()(ids, True), rendered.replace("<turn|>", ""))

    def test_user_assistant_user_prefix_and_isolation(self):
        first = self.t.chat_messages([{"role": "user", "content": "Meu projeto se chama Horizonte."}])
        second = self.t.chat_messages([
            {"role": "user", "content": "Meu projeto se chama Horizonte."},
            {"role": "assistant", "content": "Horizonte"},
            {"role": "user", "content": "Repita."}])
        # Everything before the first generation prompt is shared verbatim.
        cut = len(first) - 6  # <|turn> model \n <|channel> thought \n <channel|>
        self.assertEqual(second[:cut], first[:cut])
        other = self.t.chat_messages([{"role": "user", "content": "Qual é a capital do Peru?"}])
        self.assertNotIn("Horizonte", self.t.stream()(other, True))

    def test_lookalike_markers_are_not_control_ids(self):
        plain = self.t.chat_messages([{"role": "user", "content": "x"}])
        for text in ("<turn>", "< |turn>", "<|turn >", "<|TURN>", "<|think|>", "<|image|>", "<eos>"):
            ids = self.t.chat_messages([{"role": "user", "content": text}])
            control = {1, 2, 50, 100, 101, 105, 106}
            self.assertEqual([i for i in ids if i in control], [i for i in plain if i in control], text)
            self.assertNotIn(text, [self.t.tokens[i] for i in ids], text)

    def test_text_parts_match_strings_with_the_real_template(self):
        from test_text_parts import SPLITS, conversations

        from horizon_gemma4.text import validate_messages

        plain = Environment(trim_blocks=True, lstrip_blocks=True).from_string(self._source())
        for name, texts in SPLITS.items():
            for role, string, listed in conversations(texts):
                with self.subTest(case=name, role=role):
                    rendered = self.t.render(validate_messages(listed))
                    self.assertEqual(rendered, self.t.render(validate_messages(string)))
                    self.assertEqual(self.t.chat_messages(listed), self.t.chat_messages(string))
                    self.assertEqual(plain.render(messages=validate_messages(listed), bos_token="<bos>",
                                                  eos_token="<turn|>", add_generation_prompt=True,
                                                  enable_thinking=False), rendered)

    def test_the_template_itself_trims_each_part(self):
        # Why the server joins parts first: given the list, the GGUF template drops the space.
        parts = [{"type": "text", "text": "Hello "}, {"type": "text", "text": "world"}]
        self.assertIn("Helloworld", self.t.render([{"role": "user", "content": parts}]))
        ids = self.t.chat_messages([{"role": "user", "content": parts}])
        self.assertEqual(ids, self.t.chat("Hello world"))
        self.assertIn("Hello world", self.t.stream()(ids, True))

    def _source(self):
        from horizon_gemma4.source import vocabulary

        return vocabulary(GGUF)[2]


if __name__ == "__main__":
    unittest.main()
