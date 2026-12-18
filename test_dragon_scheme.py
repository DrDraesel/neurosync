"""Tests for the imported NeuroREC DragonEEG scheme (channel number -> electrode)."""
import unittest

import devices
import dragon_scheme


class DragonSchemeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scheme = dragon_scheme.load_scheme()

    def test_twenty_four_numbered_channels(self):
        chans = self.scheme['channels']
        self.assertEqual(len(chans), 24)
        self.assertEqual([c['number'] for c in chans], list(range(24)))
        self.assertEqual(len({c['label'] for c in chans}), 24)

    def test_vendor_hardware_order(self):
        order = self.scheme['hardware_order']
        self.assertEqual(order[:8], ['O1', 'P3', 'C3', 'F3', 'Fp1', 'T5', 'T3', 'F7'])
        self.assertEqual(order[16:19], ['D1', 'D2', 'D3'])
        self.assertEqual(order[19:], ['Oz', 'Pz', 'Cz', 'Fz', 'Fpz'])

    def test_scalp_set_matches_app_documented_channels(self):
        self.assertEqual(set(self.scheme['scalp_order']),
                         set(devices.DRAGON_DOCUMENTED_EEG_CHANNELS))
        self.assertEqual(len(self.scheme['scalp_order']), 21)

    def test_aux_and_resist_channels(self):
        self.assertEqual(self.scheme['aux_order'], ['D1', 'D2', 'D3'])
        resist = {r['label'] for r in self.scheme['resist_channels']}
        self.assertTrue({'O1', 'Pz', 'D1', 'A1', 'A2', 'Ref', 'Bias'} <= resist)

    def test_positions_cover_scalp(self):
        points = self.scheme['positions']['points']
        for label in self.scheme['scalp_order']:
            self.assertIn(label, points)
        for label in ('O1', 'Fp1', 'T6'):
            self.assertGreaterEqual(points[label]['left'], 0)
            self.assertGreaterEqual(points[label]['top'], 0)


if __name__ == '__main__':
    unittest.main()
