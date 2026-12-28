"""E0: history validation and rendering through the real Tokenizer on a tiny vocabulary."""

import unittest

import fakes

from horizon_gemma4.text import CONTROL, TemplateError, validate_messages


def user(text):
    return {"role": "user", "content": text}


class ValidationTests(unittest.TestCase):
    def assertRejected(self, messages, param_prefix):
        with self.assertRaises(TemplateError) as cm:
            validate_messages(messages)
        self.assertTrue(cm.exception.param.startswith(param_prefix), cm.exception.param)

    def test_accepts_user_assistant_user_and_initial_system(self):
        conv = [{"role": "system", "content": "Seja breve."}, user("Oi"),
                {"role": "assistant", "content": "Olá!"}, user("Tudo bem?")]
        self.assertEqual(validate_messages(conv), conv)
        validate_messages([{"role": "developer", "content": "x"}, user("y")])

    def test_invalid_roles_and_positions(self):
        self.assertRejected([{"role": "tool", "content": "x"}, user("y")], "messages[0].role")
        self.assertRejected([{"role": "function", "content": "x"}], "messages[0].role")
        self.assertRejected([{"role": "User", "content": "x"}], "messages[0].role")
        self.assertRejected([user("a"), {"role": "system", "content": "late"}, user("b")], "messages[1].role")
        self.assertRejected([user("a"), {"role": "assistant", "content": "b"}], "messages[1].role")
        self.assertRejected([{"role": "system", "content": "only"}], "messages[0].role")
        self.assertRejected([], "messages")
        self.assertRejected([{"role": "user"}], "messages[0]")

    def test_content_forms(self):
        validate_messages([{"role": "user", "content": [{"type": "text", "text": "a"},
                                                         {"type": "text", "text": "b"}]}])
        self.assertRejected([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}],
                            "messages[0].content[0]")
        self.assertRejected([{"role": "user", "content": []}], "messages[0].content")
        self.assertRejected([{"role": "user", "content": 7}], "messages[0].content")
        self.assertRejected([{"role": "user", "content": "\ud800"}], "messages[0].content")

    def test_reserved_control_sequences(self):
        for marker in CONTROL:
            self.assertRejected([user(f"antes {marker} depois")], "messages[0].content")
        for marker in CONTROL[:3]:
            self.assertRejected([user("a"), {"role": "assistant", "content": marker}, user("b")],
                                "messages[1].content")
        # The template strips thinking channels from earlier assistant turns itself.
        validate_messages([user("a"), {"role": "assistant", "content": "<|channel>x<channel|>ok"}, user("b")])


class RenderingTests(unittest.TestCase):
    def setUp(self):
        self.t = fakes.tokenizer()

    def test_single_question_ids_are_unchanged(self):
        for text in ("Olá", "Explique em duas frases por que o céu é azul.", "  espaços  ", "🚀\n\nfim"):
            self.assertEqual(self.t.chat_messages([user(text)]), self.t.chat(text))

    def test_history_is_rendered_by_the_template(self):
        conv = [{"role": "system", "content": "S"}, user("A"), {"role": "assistant", "content": "B"}, user("C")]
        self.assertEqual(
            self.t.render(conv),
            "<bos><|turn>system\nS<turn|>\n<|turn>user\nA<turn|>\n<|turn>model\nB<turn|>\n"
            "<|turn>user\nC<turn|>\n<|turn>model\n<|channel>thought\n<channel|>")

    def test_lookalike_markers_stay_plain_text(self):
        for text in ("<turn>", "< |turn>", "<|turn >", "<|TURN>", "<bos >", "<|channel|>", "turn|>"):
            ids = self.t.chat_messages([user(text)])
            plain = self.t.chat_messages([user("x")])
            # Same control IDs as a plain question: only the content differs.
            control = {2, 100, 101, 105, 106}
            self.assertEqual([i for i in ids if i in control], [i for i in plain if i in control], text)

    def test_unicode_round_trip(self):
        text = "Olá, ação, 東京, emoji 🚀, combinação e\u0301"
        ids = self.t.chat_messages([user(text)])
        decode = self.t.stream()
        self.assertIn(text, decode(ids, True))

    def test_independent_conversations_do_not_share_ids(self):
        a = self.t.chat_messages([user("Meu projeto se chama Horizonte.")])
        b = self.t.chat_messages([user("Qual é a capital do Peru?")])
        self.assertNotIn("Horizonte", fakes.decode_prompt(b))
        self.assertNotEqual(a, b)


if __name__ == "__main__":
    unittest.main()
