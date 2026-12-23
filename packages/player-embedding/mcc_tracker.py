from dataclasses import dataclass
from datetime import date, datetime
import math
from typing import Any, Optional

from shared_core.data import CompetitionStats, MccIslandStats, PandoraPlayerData, PlayerData, PlayerMapping
import torch


COINS_SCALE = 35_000
FIRST_MCC_DATE = date.fromisoformat("2019-11-17")


def scale_coins(val: float) -> float:
    return val / COINS_SCALE


def jaccard_similarity(a: set, b: set) -> float:
    intersection = a.intersection(b)

    return len(intersection) / ((len(a) + len(b)) - len(intersection))


@dataclass
class CoinStats:
    min: int
    max: int
    mean: float
    var: float

    @classmethod
    def from_list(cls, all_coins: list[int]):
        n = len(all_coins)

        if n == 0:
            return cls(mean=0, var=0, max=0, min=0)

        sum_team_coins = 0
        max = -float("inf")
        min = float("inf")

        for coins in all_coins:
            sum_team_coins += coins

            if coins < min:
                min = coins

            if coins > max:
                max = coins

        mean_team_coins = sum_team_coins / n
        team_coin_variance = 0

        if n > 1:
            team_coin_variance = sum((x - mean_team_coins) ** 2 for x in all_coins) / (
                n - 1
            )

        return cls(
            mean=mean_team_coins, var=team_coin_variance, max=int(max), min=int(min)
        )

#     Feature Description
# MCC player history (PlayerTracker.to_tensor)
# 0   win_rate              Fraction of events where their team placed 1st
# 1   top_2_rate            Fraction where their team made top 2 (aka made it into Dodgebolt)
# 2   avg_team_coins        Mean team coins per event (scaled by COINS_SCALE)
# 3   best_team_coins       Max team coins (scaled)
# 4   worst_team_coins      Min team coins (scaled)
# 5   team_coin_volatility  Std dev of team coins (consistency, scaled)
# 6   team_coins_slope      Team coins change per day over last 3 events (scaled)
# 7   avg_player_coins      Mean individual coins per event (scaled)
# 8   best_player_coins     Max individual coins (scaled)
# 9   worst_player_coins    Min individual coins (scaled)
# 10  player_coin_volatility  Std dev of individual coins (consistency, scaled)
# 11  player_coins_slope    Individual coins change per day over last 3 events (scaled)
# 12  n_participations      Log-scaled event count
# 13  time_since_first      log-scaled days since first MCC, normalized by total era length
# 14  recency               Events in the past year / 12 (MCC is roughly monthly)
# 15  avg_teammate_overlap  Mean Jaccard similarity with prior teammates
# 16  is_returning_competitor  1 has played before, 0 is first time
# 17  age                   log-scaled days since birth, 0 if unavailable
# 18  age_available         1 age is available, 0 if not
#
# MCC Island stats (MccIslandStats.to_tensor)
# 19  mcci_trophies_skill        Log-scaled skill trophy count
# 20  mcci_battlebox_score_rate  Battle Box score per round
# 21  mcci_battlebox_win_rate    Battle Box rounds won / rounds played
# 22  mcci_battlebox_wool_rate   Wool placed + enemy wool broken per round
# 23  mcci_skybattle_kill_rate   Sky Battle kills per game
# 24  mcci_skybattle_score_rate  Sky Battle score per game
# 25  mcci_tgttos_top_three_rate TGTTOS top-3 finishes per game
# 26  mcci_tgttos_top_eight_rate TGTTOS top-8 finishes per game
# 27  mcci_tgttos_score_rate     TGTTOS score per game
# 28  mcci_hitw_wall_rate        Hole in the Wall walls dodged per game
# 29  mcci_hitw_top_three_rate   Hole in the Wall top-3 finishes per game
# 30  mcci_pw_medals             Log-scaled Parkour Warrior solo medals banked
#
# Pandora's Box stats
# 31  has_pandora_history    1 has participated in Pandora's Box, 0 otherwise
# 32  pandora_win_rate       Pandora's Box win percentage
# 33  pandora_best_placement Best individual placement
# 34  pandora_avg_placement  Mean individual placement
# 35  pandora_worst_placement Worst individual placement
# 36  pandora_placement_volatility  Std dev of individual placements


class PlayerTracker:
    event_count: int
    team_coins: list[int]
    placements: list[int]
    best_team_coins: int
    worst_team_coins: int
    events: list[date]
    sum_team_similarity: float
    previous_team: Optional[set[str]]
    current_team: Optional[set[str]]
    birthday: Optional[date]
    island: MccIslandStats | None
    pandora: CompetitionStats | None

    def __init__(self, name: str, island_stats: MccIslandStats | None, pandora_stats: PandoraPlayerData | None, birthday: date | None):
        self.event_count = 0
        self.placements = []
        self.team_coins = []
        self.player_coins = []
        self.events = []
        self.sum_team_similarity = 0
        self.previous_team = None
        self.current_team = None
        self.island = island_stats
        self.pandora = CompetitionStats.from_player_data(pandora_stats) if pandora_stats else None
        self.birthday = birthday

    @classmethod
    def from_player_data(cls, name: str, player_data: PlayerData):
        birthday = player_data.get('birthday')
        # players.json stores MCC Island stats as JSON objects, so validate on the
        # way in to get the typed model the feature builder expects.
        island_raw = player_data.get('island')
        island_stats = (
            MccIslandStats.model_validate(island_raw) if island_raw is not None else None
        )

        return cls(
            name=name,
            island_stats=island_stats,
            pandora_stats=player_data.get('pandora'),
            birthday=date.fromisoformat(birthday) if birthday is not None else None
        )

    def update(
        self,
        new_team: set[str],
        placement: int,
        team_coins: int,
        player_coins: int,
        event_date: date
    ):
        self.previous_team = self.current_team
        self.current_team = new_team

        if self.previous_team is not None:
            similarity = jaccard_similarity(
                self.previous_team,
                self.current_team,
            )

            self.sum_team_similarity += similarity

        self.event_count += 1
        self.placements.append(placement)
        self.team_coins.append(team_coins)
        self.player_coins.append(player_coins)

        self.events.append(event_date)

    def has_mcc_events(self):
        return len(self.events)

    def has_pandora(self):
        return self.pandora is not None

    def get_time_since_first(self, now: date) -> float:
        time_since_first = 0

        if len(self.events) > 0:
            log_player_days = math.log(max(1, (now - self.events[0]).days))
            log_total_days = math.log(max(1, (now - FIRST_MCC_DATE).days))
            time_since_first = log_player_days / log_total_days

        return time_since_first

    def to_tensor(self, now: date) -> torch.Tensor:
        tensor = torch.zeros(FEATURES_PER_PLAYER)

        #
        # Placement
        #

        n = len(self.team_coins)
        wins = 0
        seconds = 0

        for placement in self.placements:
            if placement == 1:
                wins += 1
            elif placement == 2:
                seconds += 1

        #
        # Coins
        #

        team_coin_stats = CoinStats.from_list(self.team_coins)
        player_coin_stats = CoinStats.from_list(self.player_coins)

        #
        # Events
        #

        event_count = len(self.events)
        time_since_first = self.get_time_since_first(now)
        events_in_past_year = 0

        for event in self.events:
            time = now - event

            if time.days < 365:
                events_in_past_year += 1

        recency = events_in_past_year / 12  # MCC is roughly monthly

        team_coins_slope = 0
        player_coins_slope = 0

        if event_count > 3:
            event_2_back = self.events[-3]
            event_0_back = self.events[-1]

            time_between_events = (event_0_back - event_2_back).days

            team_coins_2_back = self.team_coins[-3]
            team_coins_0_back = self.team_coins[-1]

            team_coins_slope = (
                (team_coins_0_back - team_coins_2_back) / time_between_events
                if time_between_events != 0
                else 0
            )

            player_coins_2_back = self.player_coins[-3]
            player_coins_0_back = self.player_coins[-1]

            player_coins_slope = (
                (player_coins_0_back - player_coins_2_back) / time_between_events
                if time_between_events != 0
                else 0
            )

        #
        # Age
        # 

        age = None

        if self.birthday is not None:
            age = math.log((now - self.birthday).days)

        #
        # MCC Island
        #

        if self.island is not None:
            self.island.to_tensor(
                tensor[PLAYER_FEATURES:PLAYER_FEATURES + MCCI_FEATURES]
            )

        tensor[0] = (wins / n) if n != 0 else 0
        tensor[1] = ((wins + seconds) / n) if n != 0 else 0
        tensor[2] = scale_coins(team_coin_stats.mean)
        tensor[3] = scale_coins(team_coin_stats.max)
        tensor[4] = scale_coins(team_coin_stats.min)
        tensor[5] = scale_coins(math.sqrt(team_coin_stats.var))
        tensor[6] = scale_coins(team_coins_slope)

        tensor[7] = scale_coins(player_coin_stats.mean)
        tensor[8] = scale_coins(player_coin_stats.max)
        tensor[9] = scale_coins(player_coin_stats.min)
        tensor[10] = scale_coins(math.sqrt(player_coin_stats.var))
        tensor[11] = scale_coins(player_coins_slope)

        tensor[12] = math.log(n) if n > 0 else 0
        tensor[13] = time_since_first
        tensor[14] = recency
        tensor[15] = self.sum_team_similarity / (event_count - 1) if event_count > 1 else 0
        tensor[16] = 1 if event_count > 0 else 0

        tensor[17] = age if age is not None else 0
        tensor[18] = 1 if age is not None else 0

        # MCCI
        # (Written into the slice before the event features above.)

        # Pandora's Box
        pandora_offset = PLAYER_FEATURES + MCCI_FEATURES
        pandora = self.pandora

        tensor[pandora_offset] = 1 if pandora is not None else 0 # has participated in Pandora's Box
        tensor[pandora_offset + 1] = pandora.win_percentage if pandora is not None else 0
        tensor[pandora_offset + 2] = pandora.player_placement.max if pandora is not None else 0
        tensor[pandora_offset + 3] = pandora.player_placement.mean if pandora is not None else 0
        tensor[pandora_offset + 4] = pandora.player_placement.min if pandora is not None else 0
        tensor[pandora_offset + 5] = pandora.player_placement.var if pandora is not None else 0

        return tensor


PLAYER_FEATURES = 19
MCCI_FEATURES = MccIslandStats.FEATURES
PANDORAS_BOX_FEATURES = 6

FEATURES_PER_PLAYER = PLAYER_FEATURES + MCCI_FEATURES + PANDORAS_BOX_FEATURES



class MccTracker:
    _next_player_id: int
    _player_id_lookup: dict[str, int]
    _player_tracker: dict[str, PlayerTracker]

    def __init__(self):
        self._next_player_id = 1
        self._player_id_lookup = {
            'unknown': 0
        }
        self._player_tracker = {
            'unknown': PlayerTracker(
                name='unknown',
                island_stats=None,
                pandora_stats=None,
                birthday=None
            )
        }

    def __len__(self) -> int:
        return len(self._player_tracker)

    def __contains__(self, key: str) -> bool:
        return key in self._player_tracker

    def items(self):
        return self._player_tracker.items()

    def player(self, player_name: str, player_data: PlayerMapping) -> PlayerTracker:
        player_id = self._player_id_lookup.get(player_name)

        if player_id is None:
            self._player_id_lookup[player_name] = self._next_player_id
            self._next_player_id += 1

        player_tracker = self._player_tracker.get(player_name)

        if player_tracker is None:
            player_tracker = PlayerTracker.from_player_data(
                player_name,
                player_data[player_name]
            )
            self._player_tracker[player_name] = player_tracker

        return self._player_tracker[player_name]

    def player_id(self, player_name: str) -> int | None:
        return self._player_id_lookup.get(player_name)

    def get_config(self) -> dict[str, Any]:
        return {
            "player_count": len(self._player_tracker),
            "player_ids": self._player_id_lookup,
        }

    def get_cold_start_ids(self) -> list[int]:
        cold_start_ids = []

        for name, tracker in self._player_tracker.items():
            if tracker.has_pandora() and not tracker.has_mcc_events():
                id = self._player_id_lookup[name]
                cold_start_ids.append(id)

        return cold_start_ids

    @classmethod
    def from_config(cls, config: dict[str, Any]):
        """
        The config only contains player IDs, so this is a partial load and
        doesn't load the player trackers.
        """
        tracker = cls()

        player_id_lookup = config["player_ids"]
        max_id = -1

        for key in player_id_lookup:
            # Force IDs to integers because JSON doesn't do integers
            player_id = int(player_id_lookup[key])
            tracker._player_id_lookup[key] = player_id

            if player_id > max_id:
                max_id = player_id

        # this works even if the look up is empty
        tracker._next_player_id = max_id + 1

        return tracker

