from datetime import datetime
import json
import math
from typing import TYPE_CHECKING, ClassVar, Mapping, NotRequired, Optional, TextIO, TypedDict

from pydantic import BaseModel

from dataclasses import dataclass

if TYPE_CHECKING:
    from torch import Tensor


def _rate(total: int | None, count: int | None) -> float:
    """Ratio of a lifetime total to an opportunity count. Missing/short data is 0."""
    if total is None or count is None or count == 0:
        return 0.0

    return total / count


class ExtractsFile:
    _filename: str
    _fd: Optional[TextIO]

    def __init__(self, filename: str):
        self._filename = filename
        self._fd = None

    def __iter__(self):
        return self

    def __next__(self):
        if self._fd is None:
            raise Exception("File not open")

        json_line = self._fd.readline()

        return json.loads(json_line)

    def __enter__(self):
        self._fd = open(self._filename, "r")

        return self

    def __exit__(self, type, value, traceback):
        if self._fd:
            self._fd.close()

        return True



class MccIslandBattlebox(BaseModel):
    FEATURES: ClassVar[int] = 3

    # Every field is optional because the API returns null for games a player
    # has never touched, and older snapshots used different key names.
    battle_box_total_score_earned: int | None = None
    battle_box_rounds_played: int | None = None
    battle_box_team_rounds_won: int | None = None
    battle_box_wool_placed: int | None = None
    battle_box_enemy_wool_broken: int | None = None

    def to_tensor(self, tensor: "Tensor"):
        rounds_played = self.battle_box_rounds_played
        wool = (self.battle_box_wool_placed or 0) + (
            self.battle_box_enemy_wool_broken or 0
        )

        tensor[0] = _rate(self.battle_box_total_score_earned, rounds_played)
        tensor[1] = _rate(self.battle_box_team_rounds_won, rounds_played)
        tensor[2] = _rate(wool, rounds_played)


class MccIslandSkyBattle(BaseModel):
    FEATURES: ClassVar[int] = 2

    sky_battle_players_killed: int | None = None
    sky_battle_games_played: int | None = None
    sky_battle_total_score_earned: int | None = None

    def to_tensor(self, tensor: "Tensor"):
        games_played = self.sky_battle_games_played

        tensor[0] = _rate(self.sky_battle_players_killed, games_played)
        tensor[1] = _rate(self.sky_battle_total_score_earned, games_played)


class MccIslandTgttos(BaseModel):
    FEATURES: ClassVar[int] = 3

    tgttos_top_three: int | None = None
    tgttos_top_eight: int | None = None
    tgttos_games_played: int | None = None
    tgttos_total_score_earned: int | None = None

    def to_tensor(self, tensor: "Tensor"):
        games_played = self.tgttos_games_played

        tensor[0] = _rate(self.tgttos_top_three, games_played)
        tensor[1] = _rate(self.tgttos_top_eight, games_played)
        tensor[2] = _rate(self.tgttos_total_score_earned, games_played)


class MccIslandHoleInTheWall(BaseModel):
    FEATURES: ClassVar[int] = 2

    hole_in_the_wall_walls_dodged: int | None = None
    hole_in_the_wall_games_played: int | None = None
    hole_in_the_wall_top_three: int | None = None

    def to_tensor(self, tensor: "Tensor"):
        games_played = self.hole_in_the_wall_games_played

        tensor[0] = _rate(self.hole_in_the_wall_walls_dodged, games_played)
        tensor[1] = _rate(self.hole_in_the_wall_top_three, games_played)


class MccIslandParkourWarrior(BaseModel):
    FEATURES: ClassVar[int] = 1

    pw_solo_total_medals_banked: int | None = None

    def to_tensor(self, tensor: "Tensor"):
        if self.pw_solo_total_medals_banked is not None:
            tensor[0] = math.log1p(self.pw_solo_total_medals_banked)


class MccIslandStats(BaseModel):
    FEATURES: ClassVar[int] = (
        1
        + MccIslandBattlebox.FEATURES
        + MccIslandSkyBattle.FEATURES
        + MccIslandTgttos.FEATURES
        + MccIslandHoleInTheWall.FEATURES
        + MccIslandParkourWarrior.FEATURES
    )

    lastupdate: datetime
    trophies_skill: int | None = None
    battlebox: Optional[MccIslandBattlebox] = None
    skybattle: Optional[MccIslandSkyBattle] = None
    tgttos: Optional[MccIslandTgttos] = None
    holeinthewall: Optional[MccIslandHoleInTheWall] = None
    parkourwarrior: Optional[MccIslandParkourWarrior] = None

    def to_tensor(self, tensor: "Tensor"):
        """Writes the MCCI feature block into a view of length FEATURES.

        Offsets are fixed so a player missing one game still leaves that game's
        slots at zero rather than shifting later games around.
        """
        offset = 0
        tensor[offset] = (
            math.log1p(self.trophies_skill) if self.trophies_skill is not None else 0
        )

        offset += 1

        for game, stats in (
            (MccIslandBattlebox, self.battlebox),
            (MccIslandSkyBattle, self.skybattle),
            (MccIslandTgttos, self.tgttos),
            (MccIslandHoleInTheWall, self.holeinthewall),
            (MccIslandParkourWarrior, self.parkourwarrior),
        ):
            if stats is not None:
                stats.to_tensor(tensor[offset:offset + game.FEATURES])
            else:
                tensor[offset:offset + game.FEATURES] = 0

            offset += game.FEATURES


@dataclass
class RankingStats:
    min: float
    max: float
    mean: float
    var: float

    @classmethod
    def from_list(cls, all_rankings: list[float]):
        n = len(all_rankings)

        if n == 0:
            return cls(mean=0, var=0, max=0, min=0)

        sum_ranking = 0
        max = -float("inf")
        min = float("inf")

        for ranking in all_rankings:
            sum_ranking += ranking

            if ranking < min:
                min = ranking

            if ranking > max:
                max = ranking

        mean_ranking = sum_ranking / n
        ranking_variance = 0

        if n > 1:
            ranking_variance = sum((x - mean_ranking) ** 2 for x in all_rankings) / (
                n - 1
            )

        return cls(mean=mean_ranking, var=ranking_variance, max=max, min=min)


class CompetitionStats:
    team_placement: RankingStats
    player_placement: RankingStats
    win_percentage: float

    @classmethod
    def from_player_data(cls, event: PandoraPlayerData):
        event_stats = cls()
        event_stats.win_percentage = event['events_won'] / event['total_events']
        event_stats.team_placement = RankingStats.from_list(event['team_ranking'])
        event_stats.player_placement = RankingStats.from_list(event['player_ranking'])

        return event_stats


class PandoraPlayerData(TypedDict):
    """
    The data from the Pandora's Box Competitions

    https://pandoras-box-event.fandom.com/wiki/
    """
    total_events: int
    events_won: int
    team_ranking: list[float]
    player_ranking: list[float]


class ExternalEventPlayerData(TypedDict):
    total_events: int
    events_won: int
    team_ranking: list[float]
    player_ranking: list[float]


class PlayerData(TypedDict):
    ign: NotRequired[Optional[str]]
    uuid: NotRequired[Optional[str]]
    aliases: NotRequired[list[str]]
    birthday: NotRequired[Optional[str]]
    island: NotRequired[Optional[MccIslandStats]]
    pandora: NotRequired[Optional[PandoraPlayerData]]

PlayerMapping = Mapping[str, PlayerData]

class PlayerDataFile:
    _filename: str | None
    _fd: Optional[TextIO]
    _data: PlayerMapping
    _name_lookup: dict[str, str]

    def __init__(self, filename: str | None = None):
        self._filename = filename
        self._fd = None
        self._name_lookup = {}

    def _build_lookup(self):
        lookup = {}

        for name, data in self._data.items():

            if name == '$schema':
                continue

            # Canonical names are resolvable too, so a scraped name that only
            # differs by casing maps to the existing entry instead of creating a
            # duplicate. IGNs and aliases are applied after this, so an explicit
            # alias still wins over a canonical name.
            lookup[name.casefold()] = name

            ign = data.get('ign')

            if ign is not None:
                lookup[ign.casefold()] = name

            for alias in data.get('aliases', []):
                lookup[alias.casefold()] = name

        self._name_lookup = lookup

    def __enter__(self):
        if self._filename is None:
            raise Exception('To be used as a context manager, PlayerDataFile must be initialized with a file name.')

        self._fd = open(self._filename, "r")

        self._data = json.load(self._fd)
        self._build_lookup()

        return self

    def __exit__(self, type, value, traceback):
        if self._fd:
            self._fd.close()

        # return True

    def __getitem__(self, key: str) -> Optional[PlayerData]:
        return self._data[key]

    def normalize_name(self, name: str) -> str:
        return self._name_lookup.get(name.casefold(), name)

    def get_mapping(self) -> PlayerMapping:
        return self._data

    @classmethod
    def from_player_mapping(cls, mapping: PlayerMapping) -> PlayerDataFile:
        player_data = cls()

        player_data._data = mapping
        player_data._build_lookup()

        return player_data
