"""E0: a list of text parts renders and tokenizes exactly like the equivalent string.

The tiny-vocabulary template trims each part on its own, as the GGUF template does, so these
checks fail if parts reach the template separately. tests/test_template_gguf.py repeats them
with the real template and vocabulary.
"""

import unittest

import fakes

from horizon_gemma4.text import TemplateError, validate_messages

# Text that loses something if a part is trimmed, joined with a separator, or reordered.
SPLITS = {
    "trailing space": ["Hello ", "world"],
    "leading space": ["Hello", " world"],
    "double spaces": ["a  ", "  b", "  "],
    "word split": ["Horiz", "onte"],
    "newlines": ["linha 1\n", "\nlinha 2\n\n", "fim"],
    "python indentation": ["def f(x):\n", "    if x:\n", "        return x\n", "    return 0\n"],
    "unicode": ["ação, 東京, ", "combinação e\u0301 ", "Ω"],
    "emoji": ["🚀", " ", "👩\u200d💻", "!"],
    "empty parts": ["", "a", "", " b", ""],
    "only empty": ["", ""],
    "tabs and CRLF": ["\tcol1\t", "col2\r\n", "x"],
}


def parts(texts):
    return [{"type": "text", "text": t} for t in texts]


def conversations(texts):
    """(role, string conversation, list conversation) for user, assistant history and system starts."""
    whole = "".join(texts)
    yield "user", [{"role": "user", "content": whole}], [{"role": "user", "content": parts(texts)}]
    yield ("assistant", [{"role": "user", "content": "a"}, {"role": "assistant", "content": whole},
                         {"role": "user", "content": "b"}],
           [{"role": "user", "content": "a"}, {"role": "assistant", "content": parts(texts)},
            {"role": "user", "content": "b"}])
    for start in ("system", "developer"):
        yield (start, [{"role": start, "content": whole}, {"role": "user", "content": "x"}],
               [{"role": start, "content": parts(texts)}, {"role": "user", "content": "x"}])


class EquivalenceTests(unittest.TestCase):
    def setUp(self):
        self.t = fakes.tokenizer()

    def test_lists_render_and_tokenize_like_strings(self):
        for name, texts in SPLITS.items():
            for role, string, listed in conversations(texts):
                with self.subTest(case=name, role=role):
                    self.assertEqual(validate_messages(listed), validate_messages(string))
                    self.assertEqual(self.t.render(validate_messages(listed)), self.t.render(validate_messages(string)))
                    self.assertEqual(self.t.chat_messages(listed), self.t.chat_messages(string))

    def test_parts_are_joined_byte_for_byte(self):
        for name, texts in SPLITS.items():
            with self.subTest(case=name):
                out = validate_messages([{"role": "user", "content": parts(texts)}])
                self.assertEqual(out, [{"role": "user", "content": "".join(texts)}])

    def test_hello_world_keeps_its_space(self):
        ids = self.t.chat_messages([{"role": "user", "content": parts(["Hello ", "world"])}])
        self.assertIn("Hello world", fakes.decode_prompt(ids))
        self.assertNotIn("Helloworld", fakes.decode_prompt(ids))

    def test_single_string_message_is_unchanged(self):
        for text in ("Olá", "  espaços  ", "🚀\n\nfim"):
            self.assertEqual(self.t.chat_messages([{"role": "user", "content": text}]), self.t.chat(text))
            self.assertEqual(self.t.chat_messages([{"role": "user", "content": parts([text])}]), self.t.chat(text))


class ValidationTests(unittest.TestCase):
    def rejected(self, messages, where):
        with self.assertRaises(TemplateError) as cm:
            validate_messages(messages)
        self.assertEqual(cm.exception.param, where)
        return cm.exception

    def test_invalid_parts(self):
        def u(content):
            return [{"role": "user", "content": content}]

        self.rejected(u([]), "messages[0].content")
        self.rejected(u([{"type": "text", "text": "a"}, {"type": "image_url", "image_url": {"url": "x"}}]),
                      "messages[0].content[1]")
        self.rejected(u([{"type": "text", "text": 3}]), "messages[0].content[0]")
        self.rejected(u([{"type": "text", "text": "a", "extra": 1}]), "messages[0].content[0]")
        self.rejected(u([{"type": "text"}]), "messages[0].content[0]")
        self.rejected(u(["plain"]), "messages[0].content[0]")
        self.rejected(u([{"type": "text", "text": "ok"}, {"type": "text", "text": "\ud83d"}]), "messages[0].content[1]")
        self.rejected(u("\udc00"), "messages[0].content")

    def test_markers_formed_by_the_join_are_rejected(self):
        for left, right in (("<|tu", "rn>"), ("<tu", "rn|>"), ("<b", "os>"), ("<|chan", "nel>"), ("<chan", "nel|>")):
            with self.subTest(marker=left + right):
                err = self.rejected([{"role": "user", "content": parts(["a ", left, right, " b"])}], "messages[0].content")
                self.assertIn(left + right, str(err))
                self.rejected([{"role": "system", "content": parts([left, right])}, {"role": "user", "content": "x"}],
                              "messages[0].content")
        for left, right in (("<|tu", "rn>"), ("<tu", "rn|>"), ("<b", "os>")):
            self.rejected([{"role": "user", "content": "a"}, {"role": "assistant", "content": parts([left, right])},
                           {"role": "user", "content": "b"}], "messages[1].content")

    def test_assistant_thinking_channels_stay_allowed(self):
        # The template strips them from earlier assistant turns; joined or whole, the rule is the same.
        for content in (parts(["<|chan", "nel>rascunho<chan", "nel|>Resposta"]), "<|channel>rascunho<channel|>Resposta"):
            validate_messages([{"role": "user", "content": "a"}, {"role": "assistant", "content": content},
                               {"role": "user", "content": "b"}])
        t = fakes.tokenizer()
        listed = [{"role": "user", "content": "a"},
                  {"role": "assistant", "content": parts(["<|chan", "nel>x<chan", "nel|>ok"])},
                  {"role": "user", "content": "b"}]
        string = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "<|channel>x<channel|>ok"},
                  {"role": "user", "content": "b"}]
        self.assertEqual(t.chat_messages(listed), t.chat_messages(string))


class HTTPEquivalenceTests(unittest.TestCase):
    def test_list_and_string_get_the_same_answer_and_usage(self):
        from test_server import call, chat_body, running

        with running(variant="B") as (svc, engines):
            self.assertTrue(svc.wait_ready(10))
            answers = []
            for content in ("Meu projeto se chama Horizonte. Responda apenas com o nome do projeto.",
                            parts(["Meu projeto se chama ", "Horizonte. ", "Responda apenas com o nome do projeto."])):
                status, _, body = call(svc.port, "POST", "/v1/chat/completions",
                                       chat_body(messages=[{"role": "user", "content": content}]))
                self.assertEqual(status, 200)
                answers.append((body["choices"][0]["message"]["content"], body["choices"][0]["finish_reason"],
                                body["usage"]))
            self.assertEqual(answers[0], answers[1])
            self.assertEqual(answers[0][0], "Horizonte")
            inputs = engines[0].clock.inputs
            self.assertEqual(inputs[0], inputs[1])


if __name__ == "__main__":
    unittest.main()
