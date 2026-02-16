import unittest

from karaoke import KaraokeSystem, LyricLine


class KaraokeSystemTests(unittest.TestCase):
    def test_parse_synced_lyrics(self):
        synced = """[00:05.20]Hello world
[00:20.00]Second line
"""
        lines = KaraokeSystem.parse_synced_lyrics(synced)
        self.assertEqual(len(lines), 2)
        self.assertAlmostEqual(lines[0].time_seconds, 5.2, places=2)
        self.assertEqual(lines[1].text, "Second line")

    def test_infer_skip_regions_with_instrumental_gap(self):
        lyric_lines = [
            LyricLine(10.0, "a"),
            LyricLine(20.0, "b"),
            LyricLine(40.5, "c"),
            LyricLine(50.0, "d"),
        ]
        regions = KaraokeSystem.infer_skip_regions(lyric_lines, audio_duration_s=70.0)
        self.assertEqual(regions["intro"], (0.0, 9.0))
        self.assertEqual(regions["outro"], (51.0, 70.0))
        self.assertEqual(regions["instrumentals"], [(21.0, 39.5)])

    def test_build_keep_intervals(self):
        keep = KaraokeSystem._build_keep_intervals(
            duration_s=30.0,
            skip_regions=[(0.0, 4.0), (10.0, 12.0), (11.0, 14.0), (28.0, 30.0)],
        )
        self.assertEqual(keep, [(4.0, 10.0), (14.0, 28.0)])


if __name__ == "__main__":
    unittest.main()
