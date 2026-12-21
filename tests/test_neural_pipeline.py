"""Unit tests for v2-neural SFT/DPO dataset builder, span verification, and PyTorch DPO loss."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from neural.dataset_builder import (
    best_fit_pack_lengths,
    build_sft_and_dpo_records,
    dialog_needs_llm,
    parse_llm_json_output,
    snap_prediction_to_buyer_text,
)
from neural.train_lora_dpo import compute_dpo_loss, sequence_logprobs
from synth_services_gigachat import extract_json_block, verify_item_deterministic


class TestNeuralPipeline(unittest.TestCase):
    def test_resilient_gigachat_json_quote_repair(self) -> None:
        broken = '''[
          {
            "messages": [
              {"side": false, "text": "Здравствуйте! Нужен ремонт "под ключ" за 50 тыс"},
              {"side": true, "text": "Сделаем"}
            ],
            "target": "50 тыс"
          }
        ]'''
        parsed = extract_json_block(broken)
        self.assertEqual(len(parsed), 1)
        self.assertEqual(parsed[0]["target"], "50 тыс")
    def test_snap_nbsp_and_exact_span(self) -> None:
        msgs = [
            {"side": False, "text": "Здравствуйте! За 4\u00a0500 руб сделаете?"},
            {"side": True, "text": "Минимум 6000"},
        ]
        snapped = snap_prediction_to_buyer_text("4 500 руб", msgs, ["4\u00a0500 руб", "4\u00a0500"])
        self.assertEqual(snapped, "4\u00a0500 руб")
        self.assertEqual(snap_prediction_to_buyer_text("6000", msgs, ["4\u00a0500 руб"]), "NONE")

    def test_parse_llm_json_output(self) -> None:
        self.assertEqual(parse_llm_json_output('{"target_price": "40 тыс рублей"}'), "40 тыс рублей")
        self.assertEqual(parse_llm_json_output('```json\n{"target_price": "NONE"}\n```'), "NONE")

    def test_best_fit_packing_reduces_waste(self) -> None:
        lengths = [180, 210, 320, 490, 150, 290, 410, 500] * 20
        stats = best_fit_pack_lengths(lengths, max_seq_len=1024)
        self.assertGreater(stats["best_fit_efficiency_pct"], stats["naive_efficiency_pct"] + 40.0)
        self.assertGreater(stats["speedup_ratio"], 2.5)

    def test_deterministic_synth_verifier(self) -> None:
        good_pos = {
            "messages": [
                {"side": False, "text": "Нужна уборка 42 м², бюджет до 4500"},
                {"side": True, "text": "Договорились, приедем"},
            ],
            "target": "4500",
        }
        ok, reason = verify_item_deterministic(good_pos, "POS")
        self.assertTrue(ok, reason)

        bad_pos_seller_only = {
            "messages": [
                {"side": False, "text": "Сколько стоит уборка?"},
                {"side": True, "text": "4500 рублей"},
            ],
            "target": "4500",
        }
        ok2, _ = verify_item_deterministic(bad_pos_seller_only, "POS")
        self.assertFalse(ok2)

        trivial_neg = {
            "messages": [
                {"side": False, "text": "Здравствуйте, актуально?"},
                {"side": True, "text": "Да"},
            ],
            "target": "NONE",
        }
        ok3, reason3 = verify_item_deterministic(trivial_neg, "NONE")
        self.assertFalse(ok3)
        self.assertEqual(reason3, "trivial_negative_no_candidates")

    def test_dpo_loss_and_sequence_logprobs(self) -> None:
        logits = torch.randn(2, 5, 16, requires_grad=True)
        labels = torch.tensor([[-100, -100, 3, 7, 2], [-100, 4, 5, 1, -100]])
        lp = sequence_logprobs(logits, labels)
        self.assertEqual(lp.shape, (2,))

        pi_c = torch.tensor([-1.2, -0.8], requires_grad=True)
        pi_r = torch.tensor([-2.5, -2.1], requires_grad=True)
        ref_c = torch.tensor([-1.5, -1.0])
        ref_r = torch.tensor([-1.6, -1.1])
        loss, margin, acc = compute_dpo_loss(pi_c, pi_r, ref_c, ref_r, beta=0.12)
        loss.backward()
        self.assertGreater(margin.item(), 0.0)
        self.assertEqual(acc.item(), 1.0)
        self.assertIsNotNone(pi_c.grad)


if __name__ == "__main__":
    unittest.main()
