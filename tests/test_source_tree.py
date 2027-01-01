import unittest
from scripts.check_source_tree import check_content


class SourceGateTests(unittest.TestCase):
    def test_redacted_signatures_and_binary(self):
        for data in (b"\x00model", b"\xff", b"a"*(256*1024+1),
                     b"-----BEGIN RSA " + b"PRIVATE KEY-----",
                     b"gh" + b"p_" + b"x"*36,
                     b"hf" + b"_" + b"x"*35,
                     b"API_KEY" + b"='" + b"x"*30 + b"'"):
            self.assertFalse(check_content(data))
        self.assertTrue(check_content(b"public source code; no credential"))
