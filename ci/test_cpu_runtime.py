from unittest import TestCase

from cpu_runtime import FIELDS, WIDTHS, delta, verify


def snap(n):
    return [n] + [n]*7 + [n+1]


class Runtime(TestCase):
    def test_regression(self):
        a, b = snap(8), snap(10)
        self.assertEqual(delta(a, b)["thread_wait_ns"], 2)
        b[4] = 0
        with self.assertRaises(ValueError):
            delta(a, b)

    def test_clocks_are_local(self):
        rows = []
        quota = "100000 100000"
        for width in WIDTHS:
            first = len(rows)*100+10
            for i in range(width):
                n = len(rows)
                a, b, c = first+5*i, first+50+5*i, 100000+10*n
                reply = dict(actor="a", node="r", serial=n, workload="w", quota=quota,
                             before=snap(c), begin=c+2, end=c+3, after=snap(c+4))
                rows.append(dict(start=a+2, sent=a+3, received=b, before=snap(a),
                                 after=snap(b+1), response=reply))
        report = dict(driver="d", columns=list(FIELDS), quota=quota, samples=rows)
        args = (dict(node="d"), dict(node="r", actor="a"), dict(producer="a", workload="w"))
        self.assertEqual(verify(report, *args)["requests"], 832)
        rows[-1]["response"]["serial"] = 0
        with self.assertRaisesRegex(ValueError, "reply"):
            verify(report, *args)
