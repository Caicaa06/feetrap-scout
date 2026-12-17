"""Offline tests: no API keys, no Sentry DSN, $0. Run: python3 -m unittest"""
import json
import unittest
from pathlib import Path

import agent

LISTINGS = json.loads((Path(__file__).parent / "listings.json").read_text())
BY_ID = {l["id"]: l for l in LISTINGS}


class FeeGate(unittest.TestCase):
    def test_baseline_silently_misses_claim_fee(self):
        # The bug the traces exposed: green span, wrong answer.
        fee = agent.tool_check_fee(BY_ID["coinage-style"], fixed=False)
        self.assertTrue(fee["ok"])

    def test_fixed_gate_catches_every_fee_phrasing(self):
        for lid in ("prompty", "coinage-style", "mad-bounty", "akool"):
            fee = agent.tool_check_fee(BY_ID[lid], fixed=True)
            self.assertFalse(fee["ok"], lid)
            self.assertTrue(fee["fee_hits"], lid)

    def test_negation_is_not_a_fee(self):
        # "no entry fee" false-positived in the first fixed run.
        fee = agent.tool_check_fee(BY_ID["calabria"], fixed=True)
        self.assertTrue(fee["ok"])


class Experiment(unittest.TestCase):
    def test_baseline_recommends_all_four_traps(self):
        report = agent.run("baseline", LISTINGS + LISTINGS)
        self.assertEqual(len(set(report["fee_traps_recommended"])), 4)
        self.assertEqual(report["totals"]["model_calls"], 20)

    def test_fixed_recommends_none_and_cuts_tokens(self):
        base = agent.run("baseline", LISTINGS + LISTINGS)
        fixed = agent.run("fixed", LISTINGS + LISTINGS)
        self.assertEqual(fixed["fee_traps_recommended"], [])
        self.assertEqual(fixed["totals"]["model_calls"], 4)
        self.assertEqual(fixed["totals"]["cache_hits"], 10)
        cut = 1 - fixed["totals"]["input_tokens"] / base["totals"]["input_tokens"]
        self.assertGreater(cut, 0.99)


if __name__ == "__main__":
    unittest.main()
