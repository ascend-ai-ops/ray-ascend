import unittest

from ray_ascend.cpu_pools import contrast


class PoolTest(unittest.TestCase):
    def test_numbering(self):
        for groups in (("0-1", "0,1", "2-3", "2-3"), ("0,2", "1,3", "0,2", "1,3")):
            mapping = dict(zip("0123", groups))
            p = contrast([3, 2, 0, 1], mapping)
            self.assertEqual(p["compact"]["shared"], [0, 1 if groups[0]=="0-1" else 2])
            self.assertEqual(p["striped"]["shared"], [0, 2 if groups[0]=="0-1" else 1])
            for layout in p.values():
                self.assertEqual(sorted(layout["shared"] + layout["apart"]), list(range(4)))

    def test_sparse(self):
        self.assertEqual(contrast([3, 6, 9, 12], {"3":"3,12", "6":"6,9", "9":"6,9", "12":"3,12"})
                         ["striped"], {"shared":[3, 6], "apart":[9, 12]})

    def test_decline_incomplete(self):
        base = {"0":"0-1", "1":"0-1", "2":"2,3", "3":"2,3"}
        for bad in ("", None, "0-2", "0", "0,0", "0,4", "1,2", "0,3", "0-123456789", "1-0"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                contrast(range(4), dict(base, **{"0":bad}))
        for ids in ([0,1,2], [0,1,1,3], [False,1,2,3], [1,2,3,4]):
            with self.assertRaises(ValueError):
                contrast(ids, base)
