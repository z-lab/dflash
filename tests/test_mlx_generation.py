import unittest
from importlib.util import find_spec
from unittest.mock import Mock


@unittest.skipUnless(find_spec("mlx_lm"), "requires mlx-lm")
class TargetReuseTest(unittest.TestCase):
    def setUp(self):
        import mlx.core as mx
        from mlx_lm.models.qwen3 import Model, ModelArgs
        from mlx_lm.tokenizer_utils import TokenizerWrapper

        mx.random.seed(42)
        self.dims = {
            "hidden_size": 64, "intermediate_size": 128, "vocab_size": 128,
            "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
            "rms_norm_eps": 1e-6, "max_position_embeddings": 512, "rope_theta": 10000,
        }
        self.model = Model(ModelArgs(
            **self.dims, model_type="qwen3", num_hidden_layers=4, tie_word_embeddings=True,
        ))
        self.tokenizer = Mock(spec=TokenizerWrapper, eos_token_ids=set())

    def stream(self, layer_ids):
        from dflash.model_mlx import DFlashConfig, DFlashDraftModel, stream_generate

        draft = DFlashDraftModel(DFlashConfig(
            **self.dims, num_hidden_layers=1, block_size=3,
            num_target_layers=4, target_layer_ids=layer_ids,
        ))
        return stream_generate(self.model, draft, self.tokenizer, [1, 2, 3], max_tokens=5)

    def test_switch_drafts_on_the_same_target(self):
        def generate(layer_ids):
            return [t for response in self.stream(layer_ids) for t in response.tokens]

        self.assertEqual(generate((0, 2)), generate((1, 2, 3)))

    def test_closing_stream_restores_target_layers(self):
        original = list(self.model.layers)
        stream = self.stream((0, 2))
        next(stream)
        stream.close()
        for before, after in zip(original, self.model.layers):
            self.assertIs(before, after)
