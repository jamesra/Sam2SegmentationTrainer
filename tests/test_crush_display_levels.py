"""Coarse levels of a crushed tileset with their own quantization (``CrushLevelRule="1"``, nornir b3084aa)."""

import unittest
from xml.etree import ElementTree

import numpy as np

from prompt_encoders import crush_display

# A level-1 step of 100 counts from 1000; level 16 has its own step of 25 counts from 4850.
TILESET = """<Tileset name="TEM.Quantized" CrushVersion="1" CrushStep="100" CrushOffset="1000" CrushBits="8"
  CrushDisplayMin="20" CrushDisplayMax="200" {rule}>
  <Level Downsample="1" GridDimX="4" GridDimY="4" />
  <Level Downsample="4" GridDimX="1" GridDimY="1" />
  <Level Downsample="16" GridDimX="1" GridDimY="1" CrushStep="25" CrushOffset="4850" />
</Tileset>"""


def _info(rule: bool) -> crush_display.CrushInfo:
    element = ElementTree.fromstring(TILESET.format(rule='CrushLevelRule="1"' if rule else ""))
    info = crush_display.CrushInfo.from_element(element)
    assert info is not None
    return info


class LevelRules(unittest.TestCase):
    def test_the_rule_attribute_is_required(self):
        level = ElementTree.fromstring('<Level Downsample="4" CrushStep="25" CrushOffset="4850" />')
        self.assertEqual(crush_display.level_rules({}, [level]), ())
        self.assertEqual(crush_display.level_rules({"CrushLevelRule": "1"}, [level]), ((4.0, 25.0, 4850.0),))

    def test_levels_without_their_own_step_and_level_one_are_left_out(self):
        self.assertEqual(_info(rule=True).levels, ((16.0, 25.0, 4850.0),))


class DisplayLut(unittest.TestCase):
    def test_the_same_counts_show_as_the_same_gray_at_a_coarse_level(self):
        info = _info(rule=True)
        level_one = crush_display.display_lut(info)
        coarse = crush_display.display_lut(info, downsample=16)
        # Level-16 code c holds counts (c + 0.5) * 25 + 4850; level 1 stores the same counts as code (counts - 1000) / 100 - 0.5.
        for code16 in range(0, 256, 4):
            counts = (code16 + 0.5) * 25 + 4850
            code1 = int(round((counts - 1000) / 100 - 0.5))
            self.assertLessEqual(abs(int(coarse[code16]) - int(level_one[code1])), 2, (code16, code1))

    def test_a_level_without_its_own_step_uses_the_level_one_table(self):
        info = _info(rule=True)
        np.testing.assert_array_equal(crush_display.display_lut(info, downsample=4), crush_display.display_lut(info))

    def test_an_old_tileset_without_the_rule_decodes_as_before(self):
        info = _info(rule=False)
        self.assertEqual(info.levels, ())
        np.testing.assert_array_equal(crush_display.display_lut(info, downsample=16), crush_display.display_lut(info))


if __name__ == "__main__":
    unittest.main()
