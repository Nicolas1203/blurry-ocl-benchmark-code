import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class MethodProvenanceCommentTests(unittest.TestCase):
    def test_registered_methods_link_their_official_code_reference(self):
        expected_urls = {
            "derpp": "https://github.com/aimagelab/mammoth",
            "er": "https://github.com/facebookresearch/agem",
            "gdumb": "https://github.com/drimpossible/GDumb",
            "mkd": "https://github.com/Nicolas1203/mkd_ocl",
            "pdfk": "https://github.com/colaudiolab/PDFK",
            "rainbow": "https://github.com/clovaai/rainbow-memory",
            "tfcl": "https://github.com/kkelchte/task_free_continual_learning",
            "wptp": "https://github.com/k-gyuhak/WPTP",
        }
        for method, url in expected_urls.items():
            with self.subTest(method=method):
                source = (ROOT / "models" / f"{method}.py").read_text(
                    encoding="utf-8"
                )
                module_header = "\n".join(source.splitlines()[:16])
                self.assertIn(url, module_header)

    def test_headers_distinguish_adaptations_from_method_references(self):
        for method in ("mkd",):
            with self.subTest(method=method):
                source = (ROOT / "models" / f"{method}.py").read_text(
                    encoding="utf-8"
                )
                self.assertIn("Adapted from", "\n".join(source.splitlines()[:16]))

        for method in ("derpp", "er", "gdumb", "pdfk", "rainbow", "tfcl", "wptp"):
            with self.subTest(method=method):
                source = (ROOT / "models" / f"{method}.py").read_text(
                    encoding="utf-8"
                )
                self.assertIn(
                    "Method and official-code reference (local implementation)",
                    "\n".join(source.splitlines()[:16]),
                )


if __name__ == "__main__":
    unittest.main()
