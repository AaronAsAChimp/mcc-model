import math
import unittest

import torch
from shared_core.data import MccIslandStats


def make_stats(**overrides):
    island = {
        "lastupdate": "2026-12-20T00:00:00+00:00",
        "trophies_skill": 120,
        "battlebox": {
            "battle_box_total_score_earned": 900,
            "battle_box_rounds_played": 100,
            "battle_box_team_rounds_won": 60,
            "battle_box_wool_placed": 30,
            "battle_box_enemy_wool_broken": 20,
        },
        "skybattle": {
            "sky_battle_players_killed": 50,
            "sky_battle_games_played": 25,
            "sky_battle_total_score_earned": 500,
        },
        "tgttos": {
            "tgttos_top_three": 10,
            "tgttos_top_eight": 40,
            "tgttos_games_played": 50,
            "tgttos_total_score_earned": 400,
        },
        "holeinthewall": {
            "hole_in_the_wall_walls_dodged": 300,
            "hole_in_the_wall_games_played": 60,
            "hole_in_the_wall_top_three": 12,
        },
        "parkourwarrior": {"pw_solo_total_medals_banked": 99},
    }
    island.update(overrides)

    return MccIslandStats.model_validate(island)


class TestMccIslandFeatures(unittest.TestCase):
    def test_writes_all_game_rates(self):
        # Arrange
        island = make_stats()
        tensor = torch.zeros(MccIslandStats.FEATURES)

        # Act
        island.to_tensor(tensor)

        # Assert
        expected = [
            math.log1p(120),
            9.0,
            0.6,
            0.5,
            2.0,
            20.0,
            0.2,
            0.8,
            8.0,
            5.0,
            0.2,
            math.log1p(99),
        ]
        self.assertEqual(len(tensor), len(expected))
        for actual, value in zip(tensor.tolist(), expected):
            self.assertAlmostEqual(actual, value, places=4)

    def test_missing_game_leaves_fixed_zero_slots(self):
        # Arrange: only TGTTOS stats are present.
        island = make_stats(
            trophies_skill=None,
            battlebox=None,
            skybattle=None,
            holeinthewall=None,
            parkourwarrior=None,
        )
        tensor = torch.ones(MccIslandStats.FEATURES)

        # Act
        island.to_tensor(tensor)

        # Assert: TGTTOS owns slots 6-8; every other slot is zero rather than shifted.
        self.assertEqual(tensor[0:6].tolist(), [0.0] * 6)
        self.assertAlmostEqual(tensor[6].item(), 0.2)
        self.assertAlmostEqual(tensor[7].item(), 0.8)
        self.assertAlmostEqual(tensor[8].item(), 8.0)
        self.assertEqual(tensor[9:12].tolist(), [0.0] * 3)

    def test_zero_denominator_writes_zero_instead_of_raising(self):
        # Arrange
        island = make_stats(
            battlebox={
                "battle_box_total_score_earned": 5,
                "battle_box_rounds_played": 0,
                "battle_box_team_rounds_won": 490,
            }
        )
        tensor = torch.ones(MccIslandStats.FEATURES)

        # Act
        island.to_tensor(tensor)

        # Assert
        self.assertEqual(tensor[1:4].tolist(), [0.0, 0.0, 0.0])


if __name__ == "__main__":
    unittest.main()
