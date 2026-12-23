import asyncio
from datetime import datetime, UTC
import os
from typing import Any, TypedDict, TypeVar
import uuid

from gql import Client, gql
from gql.transport.aiohttp import AIOHTTPTransport
from pydantic import BaseModel

from shared_core.data import MccIslandBattlebox, MccIslandHoleInTheWall, MccIslandParkourWarrior, MccIslandSkyBattle, MccIslandStats, MccIslandTgttos, PlayerMapping


LAST_SCHEMA_CHANGE = datetime.fromisoformat('2026-12-16T20:41:58-05:00')

T = TypeVar("T", bound=BaseModel)


def _optional_model(model: type[T], **values: Any) -> T | None:
	"""Build a game's stat model only when the API returned at least one value."""
	if all(value is None for value in values.values()):
		return None

	return model(**values)


async def populate_mcc_island_data(player_data: PlayerMapping):
	api_key = os.getenv("NOXCREW_API_KEY")

	if api_key is None:
		raise Exception("Noxcrew API key is required")

	update_timestamp = datetime.now(UTC)
	players = list(player_data.items())
	transport = AIOHTTPTransport(
		url="https://api.mccisland.net/graphql",
		headers={
			"X-API-Key": api_key
		}
	)

	client = Client(transport=transport)

	async with client as session:
		for [name, player] in players:
			if name == '$schema':
				continue

			raw_island = player.get('island')
			island_stats: MccIslandStats | None = (
				MccIslandStats.model_validate(raw_island)
				if raw_island is not None
				else None
			)

			if island_stats is not None and island_stats.lastupdate > LAST_SCHEMA_CHANGE:
				continue

			player_hex_id = player.get("uuid")

			if player_hex_id is not None and player_hex_id != "unresolvable":
				query = gql("""
					query GetPlayerStats($uuid: UUID!) {
					  player(uuid: $uuid) {
					    uuid
					    username
					    statistics {
				          trophies_skill: rotationValue(statisticKey: "trophies_skill", rotation: LIFETIME)

				          battle_box_total_score_earned: rotationValue(statisticKey: "battle_box_total_score_earned", rotation: LIFETIME)
				          battle_box_rounds_played: rotationValue(statisticKey: "battle_box_rounds_played", rotation: LIFETIME)
				          battle_box_team_rounds_won: rotationValue(statisticKey: "battle_box_team_rounds_won", rotation: LIFETIME)
				          battle_box_wool_placed: rotationValue(statisticKey: "battle_box_wool_placed", rotation: LIFETIME)
				          battle_box_enemy_wool_broken: rotationValue(statisticKey: "battle_box_enemy_wool_broken", rotation: LIFETIME)

				          tgttos_top_three: rotationValue(statisticKey: "tgttos_top_three", rotation: LIFETIME)
				          tgttos_top_eight: rotationValue(statisticKey: "tgttos_top_eight", rotation: LIFETIME)
				          tgttos_games_played: rotationValue(statisticKey: "tgttos_games_played", rotation: LIFETIME)
				          tgttos_total_score_earned: rotationValue(statisticKey: "tgttos_total_score_earned", rotation: LIFETIME)

				          sky_battle_players_killed: rotationValue(statisticKey: "sky_battle_players_killed", rotation: LIFETIME)
				          sky_battle_games_played: rotationValue(statisticKey: "sky_battle_games_played", rotation: LIFETIME)
				          sky_battle_total_score_earned: rotationValue(statisticKey: "sky_battle_total_score_earned", rotation: LIFETIME)

				          hole_in_the_wall_walls_dodged: rotationValue(statisticKey: "hole_in_the_wall_walls_dodged", rotation: LIFETIME)
				          hole_in_the_wall_games_played: rotationValue(statisticKey: "hole_in_the_wall_games_played", rotation: LIFETIME)
				          hole_in_the_wall_top_three: rotationValue(statisticKey: "hole_in_the_wall_top_three", rotation: LIFETIME)

				          pw_solo_total_medals_banked: rotationValue(statisticKey: "pw_solo_total_medals_banked", rotation: LIFETIME)
					    }
					  }
					}
				""")

				player_uuid = str(uuid.UUID(player_hex_id))

				query.variable_values = {
					"uuid": player_uuid
				}

				# Execute the query
				result = await session.execute(query)
				stats = result.get('player', {}).get('statistics')

				if island_stats is None:
					island_stats = MccIslandStats(
						lastupdate=update_timestamp
					)
				else:
					island_stats.lastupdate = update_timestamp

				if stats is not None:
					island_stats.trophies_skill = stats.get("trophies_skill")

					island_stats.battlebox = _optional_model(
						MccIslandBattlebox,
						battle_box_total_score_earned=stats.get("battle_box_total_score_earned"),
						battle_box_rounds_played=stats.get("battle_box_rounds_played"),
						battle_box_team_rounds_won=stats.get("battle_box_team_rounds_won"),
						battle_box_wool_placed=stats.get("battle_box_wool_placed"),
						battle_box_enemy_wool_broken=stats.get("battle_box_enemy_wool_broken"),
					)

					island_stats.tgttos = _optional_model(
						MccIslandTgttos,
						tgttos_top_three=stats.get("tgttos_top_three"),
						tgttos_top_eight=stats.get("tgttos_top_eight"),
						tgttos_games_played=stats.get("tgttos_games_played"),
						tgttos_total_score_earned=stats.get("tgttos_total_score_earned"),
					)

					island_stats.skybattle = _optional_model(
						MccIslandSkyBattle,
						sky_battle_players_killed=stats.get("sky_battle_players_killed"),
						sky_battle_games_played=stats.get("sky_battle_games_played"),
						sky_battle_total_score_earned=stats.get("sky_battle_total_score_earned"),
					)

					island_stats.holeinthewall = _optional_model(
						MccIslandHoleInTheWall,
						hole_in_the_wall_walls_dodged=stats.get("hole_in_the_wall_walls_dodged"),
						hole_in_the_wall_games_played=stats.get("hole_in_the_wall_games_played"),
						hole_in_the_wall_top_three=stats.get("hole_in_the_wall_top_three"),
					)

					island_stats.parkourwarrior = _optional_model(
						MccIslandParkourWarrior,
						pw_solo_total_medals_banked=stats.get("pw_solo_total_medals_banked"),
					)

				player['island'] = island_stats

			await asyncio.sleep(2)


class MccIslandStatistic(TypedDict):
	"""One row of the MCC Island statistics catalog."""

	key: str
	forLeaderboard: bool
	rotations: list[str]


async def fetch_statistics_catalog() -> list[MccIslandStatistic]:
	"""Snapshot every statistic key the MCC Island API tracks.

	The catalog is the map of what else could be pulled per player (which keys
	exist, which rotations they support, which have leaderboards) so nothing is
	lost before we decide what to archive. Capturing this data is still a
	priority, but no longer urgent now that MCC Island is not shutting down.
	"""

	api_key = os.getenv("NOXCREW_API_KEY")

	if api_key is None:
		raise Exception("Noxcrew API key is required")

	query = gql("""
		query StatisticsCatalog {
			statistics {
				key
				forLeaderboard
				rotations
			}
		}
	""")

	transport = AIOHTTPTransport(
		url="https://api.mccisland.net/graphql",
		headers={
			"X-API-Key": api_key
		}
	)

	client = Client(transport=transport)

	async with client as session:
		result = await session.execute(query)

	statistics: list[MccIslandStatistic] = result.get("statistics") or []

	return statistics
