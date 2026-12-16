import unittest
from ready import ClockCheck


class TestClock(unittest.TestCase):
    def test_single_message(self):
        self.assertFalse(ClockCheck().update(120))

    def test_frozen(self):
        c = ClockCheck()
        self.assertEqual([c.update(t) for t in (0,0,0)], [False]*3)

    def test_reset(self):
        c = ClockCheck()
        self.assertEqual([c.update(t) for t in (105,25,25,26)], [False,False,False,True])
