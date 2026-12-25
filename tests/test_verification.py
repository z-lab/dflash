import unittest

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from dflash.model import DFlash2DraftModel, DFlashDraftModel, dflash_generate


def make_models(draft_cls):
    torch.manual_seed(42)
    common = dict(
        vocab_size=32, hidden_size=32, intermediate_size=64, head_dim=8,
        num_attention_heads=4, num_key_value_heads=2, attn_implementation="sdpa",
    )
    target = Qwen3ForCausalLM(Qwen3Config(**common, num_hidden_layers=3))
    config = Qwen3Config(**common, num_hidden_layers=1)
    config.num_target_layers = 3
    config.dflash_config = dict(
        block_size=8, mask_token_id=31, target_layer_ids=[1],
        conv_kernel_size=3, conv_group_size=8, selector_rank=4, selector_top_k=6,
    )
    draft = draft_cls(config)
    # Convolution kernels normally come from the DFlash 2 checkpoint.
    for name, param in draft.named_parameters():
        if name.endswith("base_kernel"):
            torch.nn.init.normal_(param, std=0.015)
    return draft.eval(), target.eval()


class VerificationTest(unittest.TestCase):
    def test_verify_prefix(self):
        prompt = torch.tensor([[5, 1, 11, 7]])
        for cls in (DFlashDraftModel, DFlash2DraftModel):
            with self.subTest(model=cls.__name__):
                draft, target = make_models(cls)
                expected = dflash_generate(draft, target, prompt, 13, None, block_size=1)
                draft_sizes, target_sizes = [], []
                draft.register_forward_pre_hook(
                    lambda m, a, kw: draft_sizes.append(kw["noise_embedding"].size(1)),
                    with_kwargs=True,
                )
                target.register_forward_pre_hook(lambda m, a: target_sizes.append(a[0].size(1)))
                actual = dflash_generate(draft, target, prompt, 13, None, max_draft_tokens=2)
                self.assertTrue(torch.equal(actual, expected))
                self.assertEqual(draft_sizes[0], 8)
                self.assertEqual(target_sizes[1:], [min(size, 3) for size in draft_sizes])
                sampled = dflash_generate(
                    draft, target, prompt, 13, None, temperature=0.7, max_draft_tokens=2
                )
                self.assertEqual(sampled.shape, expected.shape)
                stop = expected[0, prompt.size(1) + 1].item()
                stopped = draft.spec_generate(
                    target, prompt, 13, [stop], temperature=0.7, top_k=1, max_draft_tokens=2
                )
                end = expected[0, prompt.size(1):].tolist().index(stop) + 1
                self.assertTrue(torch.equal(stopped, expected[:, :prompt.size(1) + end]))

    def test_accept_entire_prefix(self):
        draft, target = make_models(DFlashDraftModel)
        with torch.no_grad():
            target.lm_head.weight.zero_()
        prompt = torch.tensor([[1, 2]])
        sizes = []
        target.register_forward_pre_hook(lambda m, a: sizes.append(a[0].size(1)))
        out = dflash_generate(draft, target, prompt, 12, None, max_draft_tokens=3)
        self.assertEqual(sizes, [2, 4, 4, 4])
        self.assertEqual(out[0, 2:].tolist(), [0] * 12)
        with self.assertRaises(ValueError):
            dflash_generate(draft, target, prompt, 12, None, max_draft_tokens=0)
