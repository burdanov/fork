"""Regression checks for the variant selector in the published offline album."""
import json
import unittest

from export_centers import ROOT, passes


class AlbumVariants(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        html = (ROOT / "docs/center_catalog.html").read_text(encoding="utf-8")
        records, _ = json.JSONDecoder().raw_decode(html.split("const records = ", 1)[1])
        cls.records = [r for r in records if r["models"] == ["M"]]

    def test_m13_default_and_second_link(self):
        rows = {r["variant"]: r for r in self.records if r["k"] == 13}
        c, w = rows[1], rows[2]
        self.assertEqual((c["scheme"], w["scheme"]), ("C", "W"))
        self.assertEqual(c["phases"], w["phases"])
        self.assertEqual([x["t"] for x in c["centers"]], ["0", "-171", "-599"])
        self.assertEqual([x["t"] for x in w["centers"]], ["0", "164", "181", "38"])

    def test_whole_fork_alternatives(self):
        pairs = {}
        for r in self.records:
            if "scheme" in r:
                pairs.setdefault((r["k"], r["phaseSet"]), {})[r["scheme"]] = r
        for (k, _), pair in pairs.items():
            c, w = pair["C"], pair["W"]
            self.assertLess(c["variant"], w["variant"])
            self.assertLess(len(c["centers"]), len(w["centers"]))
            self.assertEqual(c["length"], w["length"])
            phases = c["phases"]
            if w["reversedOrder"]:
                phases = [(c["length"]-1-a-2*i) % q for a, (q, i) in zip(phases, passes(k))]
            self.assertEqual(phases, w["phases"])
        self.assertTrue({13, 14, 16, 21, 24, 25, 26, 28, 29, 31, 32} <= {k for k, _ in pairs})


if __name__ == "__main__":
    unittest.main()
