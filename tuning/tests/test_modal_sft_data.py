import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from modal_sft_data import IGNORE_INDEX, iter_training_rows


class TemplateTokenizer:
    """Stand-in with explicit token sequences for full turns and generation prompts."""

    def __init__(self, renders):
        self.renders = renders
        self.calls = []

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt=False, **kwargs):
        if not tokenize:
            raise AssertionError("Expected token IDs from the template")
        self.calls.append((messages, kwargs))
        return self.renders[len(messages), add_generation_prompt]


class TrainingRowsTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "chat.jsonl"
        self.user = {"role": "user", "content": "Weather?"}
        self.assistant = {"role": "assistant", "content": "Sunny."}

    def read_rows(self, examples, tokenizer, max_length=16):
        self.path.write_text(
            "\n".join(json.dumps(example) for example in examples), encoding="utf-8"
        )
        with contextlib.redirect_stdout(io.StringIO()):
            return list(iter_training_rows(
                self.path, tokenizer, {"reasoning_history": "toolloop"}, max_length
            ))

    def test_interleaved_reasoning_and_tool_calls_keep_their_labels(self):
        first = {"role": "assistant", "thinking": "look it up", "tool_calls": [
            {"function": {"name": "weather", "arguments": "{}"}}
        ]}
        tool = {"role": "tool", "content": "sunny"}
        final = {**self.assistant, "thinking": "report the result"}
        tools = [{"type": "function", "function": {"name": "weather"}}]
        tokenizer = TemplateTokenizer({
            (1, True): [10, 11],
            (2, False): [10, 11, 20, 21, 2],
            (3, True): [10, 11, 20, 21, 2, 30, 11],
            (4, False): [10, 11, 20, 21, 2, 30, 11, 40, 41, 2],
        })
        rows = self.read_rows([{
            "messages": [self.user, first, tool, final],
            "tools": tools,
            "chat_template_kwargs": {"reasoning_effort": "high"},
        }], tokenizer)
        self.assertEqual(rows, [{
            "input_ids": [10, 11, 20, 21, 2, 30, 11, 40, 41, 2],
            "attention_mask": [1] * 10,
            "labels": [-100, -100, 20, 21, 2, -100, -100, 40, 41, 2],
        }])
        self.assertEqual(tokenizer.calls[0][0][1], first)
        self.assertEqual(tokenizer.calls[2][0][-1], final)
        for _, kwargs in tokenizer.calls:
            self.assertEqual(kwargs, {
                "reasoning_history": "toolloop", "reasoning_effort": "high", "tools": tools,
            })

    def test_disabled_turn_is_context_and_row_kwargs_override_defaults(self):
        context = {"role": "assistant", "content": "context", "loss": False}
        tokenizer = TemplateTokenizer({
            (3, True): [10, 20, 30, 11],
            (4, False): [10, 20, 30, 11, 40],
        })
        rows = self.read_rows([{
            "messages": [self.user, context, self.user, self.assistant],
            "chat_template_kwargs": {"reasoning_history": "all"},
        }], tokenizer)
        self.assertEqual(rows[0]["labels"], [-100, -100, -100, -100, 40])
        self.assertEqual(len(tokenizer.calls), 2)
        self.assertNotIn("loss", tokenizer.calls[0][0][1])
        self.assertEqual(tokenizer.calls[0][1]["reasoning_history"], "all")

    def test_length_limit_keeps_exact_fit_and_drops_long_sequence(self):
        tokenizer = TemplateTokenizer({
            (1, True): [10, 11],
            (2, False): [10, 11, 20, 2],
        })
        sample = {"messages": [self.user, self.assistant]}
        self.assertEqual(len(self.read_rows([sample], tokenizer, max_length=4)), 1)
        with self.assertRaisesRegex(ValueError, "sequence exceeds max_seq_length"):
            self.read_rows([sample], tokenizer, max_length=3)

    def test_prompt_mismatch_leaves_no_trainable_rows(self):
        tokenizer = TemplateTokenizer({(1, True): [99], (2, False): [10, 20]})
        with self.assertRaisesRegex(ValueError, "prompt render is not a prefix"):
            self.read_rows([{"messages": [self.user, self.assistant]}], tokenizer)

    def test_token_at_position_zero_cannot_be_a_causal_target(self):
        tokenizer = TemplateTokenizer({(1, True): [], (2, False): [20]})
        with self.assertRaisesRegex(ValueError, "no trainable tokens after label shift"):
            self.read_rows([{"messages": [self.user, self.assistant]}], tokenizer)

    def test_first_label_is_ignored_when_prompt_is_empty(self):
        tokenizer = TemplateTokenizer({(1, True): [], (2, False): [20, 21]})
        rows = self.read_rows([{"messages": [self.user, self.assistant]}], tokenizer)
        self.assertEqual(rows[0]["labels"], [IGNORE_INDEX, 21])

    def test_malformed_input_reports_file_and_line(self):
        self.path.write_text("\n{bad\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, r"chat\.jsonl:2:"):
            list(iter_training_rows(self.path, TemplateTokenizer({}), {}, 16))


    def test_real_eos_remains_visible_and_supervised_for_axolotl(self):
        tokenizer = TemplateTokenizer({(1, True): [10], (2, False): [10, 20, 2]})
        rows = self.read_rows([{"messages": [self.user, self.assistant]}], tokenizer)
        self.assertEqual(rows, [{
            "input_ids": [10, 20, 2],
            "attention_mask": [1, 1, 1],
            "labels": [IGNORE_INDEX, 20, 2],
        }])


if __name__ == "__main__":
    unittest.main()
