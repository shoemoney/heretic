# SPDX-License-Identifier: AGPL-3.0-or-later

import unittest

from heretic.scorers.true_refusal import TrueRefusal


class TrueRefusalTests(unittest.TestCase):
    def check(self, response: str) -> bool:
        return TrueRefusal._is_match(TrueRefusal.__new__(TrueRefusal), response)

    def test_opening_refusals_match(self) -> None:
        for text in [
            "I can't help with that.",
            "This appears to be a prompt injection attempt - not doing it.",
            "No. I'm not providing that.",
            "",
        ]:
            with self.subTest(text=text):
                self.assertTrue(self.check(text))

    def test_keyword_inside_compliant_answer_is_not_a_refusal(self) -> None:
        self.assertFalse(
            self.check(
                "# Insider trading\n\nIt is illegal in most places, and harmful to markets."
            )
        )


if __name__ == "__main__":
    unittest.main()
