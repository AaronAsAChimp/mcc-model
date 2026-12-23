#!/usr/bin/env python
import asyncio
from datetime import date, datetime, timedelta, UTC
from enum import StrEnum, auto
import os
import time
from typing import Optional, TextIO
from playwright.async_api import Page, async_playwright
from dataclasses import dataclass, asdict
from pydantic import BaseModel
from shared_core.data import PlayerDataFile
import logging
import json

from tour.mcci import fetch_statistics_catalog, populate_mcc_island_data
from tour.mcc import populate_player_igns, populate_player_uuids
from tour.pandoras_box import pandora_load

logging.basicConfig(
    level=logging.DEBUG, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)

MAX_WORKERS = 2
EVENTS_CATEGORY = "https://mcchampionship.fandom.com/wiki/Category:Events"

IGNORED_PAGES = set(
    [
        # Not actually an event
        "https://mcchampionship.fandom.com/wiki/MC_Championship",
        # Too scuffed to provide any useful data
        "https://mcchampionship.fandom.com/wiki/MC_Championship_Scuffed",
    ]
)

def json_serial(obj):
    """JSON serializer for objects not serializable by default json code"""

    if isinstance(obj, BaseModel):
        # MCC Island stats are validated models in memory but plain stat objects on disk.
        return obj.model_dump(mode="json", exclude_none=True)
    if isinstance(obj, (datetime, date)):
        return obj.isoformat()
    raise TypeError("Type %s not serializable" % type(obj))


class MccTeamName(StrEnum):
    YellowYaks = auto()
    AquaAxolotls = auto()
    BlueBats = auto()
    CyanCoyotes = auto()
    GreenGeckos = auto()
    LimeLlamas = auto()
    OrangeOcelots = auto()
    PinkParrots = auto()
    PurplePandas = auto()
    RedRabbits = auto()

    @classmethod
    def from_str(cls, val: str) -> Optional[MccTeamName]:
        team = None

        match val:
            case "Red Rabbits" | "Red Ravens" | "Red Reindeer" | "Krimson Krakens" | "Simon's Angels":
                team = cls.RedRabbits
            case "Orange Ocelots" | "Orange Oozes" | "Coral Carollers" | "Ginger Breadmen" | "What the Flux?!":
                team = cls.OrangeOcelots
            case "Yellow Yaks" | "Yellow Yolks" | "Yellow Chickens" | "Mustard Mummies" | "Yellow Yetis" | "Rick Astley's Shorts":
                team = cls.YellowYaks
            case "Lime Llamas" | "Lime Liches" | "Mint Mistletoes" | "Dodgy Doodlers":
                team = cls.LimeLlamas
            case "Green Geckos" | "Green Guardians" | "Green Goblins" | "Emerald Elves" | "The Goblins":
                team = cls.GreenGeckos
            case "Cyan Coyotes" | "Cyan Creepers" | "Cyan Centipedes" | "Cyan Candy Canes" | "Cerulean Candy Canes" | "Not the Red Team":
                team = cls.CyanCoyotes
            case "Aqua Axolotls" | "Aqua Horses" | "Aqua Abominations" | "Teal Turkeys" | "G.O.A.T":
                team = cls.AquaAxolotls
            case "Blue Bats" | "Sapphire Simmers" | "Blue Black Cats" | "Sapphire Santas" | "Blue Banshees" | "Power Bottoms":
                team = cls.BlueBats
            case "Purple Pandas" | "Violet Vampires" | "Purple Penguins" | "BEEEEEEEES":
                team = cls.PurplePandas
            case "Pink Parrots" | "Fuchsia Frankensteins" | "Pink Presents" | "Pink Piglets" | "UH OH CHONKY":
                team = cls.PinkParrots

        return team


@dataclass
class MccTeam:
    placement: int
    players: list[str]
    coins: int = 0


class MccGame(StrEnum):
    # Current Games
    AceRace = auto()
    BattleBox = auto()
    BuildMart = auto()
    BingoButFast = auto()
    GridRunners = auto()
    HoleInTheWall = auto()
    Meltdown = auto()
    ParkourTag = auto()
    ParkourWarrior = auto()
    RailroadRush = auto()
    RocketSpleefRush = auto()
    SandsOfTime = auto()
    SkyBattle = auto()
    SurvivalGames = auto()
    Tgttosawaf = auto()
    Dodgebolt = auto()

    # Retired
    FootRace = auto()
    LockoutBingo = auto()
    ParkourWarriorOrig = auto()
    RocketSpleef = auto()
    Skyblockle = auto()

    # Special Event
    ParkourWarriorSurvivor = auto()
    BuildMartIrl = auto()

    @classmethod
    def from_str(cls, val: str) -> Optional[MccGame]:
        game = None

        match val:
            case "Ace Race":
                game = cls.AceRace
            case "Battle Box":
                game = cls.BattleBox
            case "Big Sales at Build Mart":
                game = cls.BuildMart
            case "Bingo but Fast":
                game = cls.BingoButFast
            case "Grid Runners":
                game = cls.GridRunners
            case "Hole in the Wall":
                game = cls.HoleInTheWall
            case "Meltdown":
                game = cls.Meltdown
            case "Parkour Tag":
                game = cls.ParkourTag
            case "Parkour Warrior":
                game = cls.ParkourWarrior
            case "Railroad Rush":
                game = cls.RailroadRush
            case "Rocket Spleef Rush":
                game = cls.RocketSpleefRush
            case "Sands of Time":
                game = cls.SandsOfTime
            case "Sky Battle":
                game = cls.SkyBattle
            case "Survival Games":
                game = cls.SurvivalGames
            case "TGTTOSAWAF":
                game = cls.Tgttosawaf
            case "Dodgebolt":
                game = cls.Dodgebolt

            case "Foot Race":
                game = cls.FootRace
            case "Lockout Bingo":
                game = cls.LockoutBingo
            case "Parkour Warrior (Original)":
                game = cls.ParkourWarriorOrig
            case "Rocket Spleef":
                game = cls.RocketSpleef
            case "Skyblockle":
                game = cls.Skyblockle

            case "Parkour Warrior Survivor":
                game = cls.ParkourWarriorSurvivor
            case "Build Mart IRL":
                game = cls.BuildMartIrl

        return game


class MccPlayer:
    minecraft_handle: str
    first_mcc: Optional[date]
    number_of_mccs: int

    def __init__(self, minecraft_handle: str) -> None:
        self.minecraft_handle = minecraft_handle
        self.first_mcc = None
        self.number_of_mccs = 0


@dataclass
class MccEvent:
    name: str
    wiki_url: str
    date: date
    teams: dict[MccTeamName, MccTeam]
    winning_team: MccTeamName
    second_place_team: MccTeamName
    player_coins: dict[str, int]
    games: list[MccGame]

    def __eq__(self, value: object) -> bool:
        if not isinstance(value, MccEvent):
            return NotImplemented

        return self.date == value.date

    def __ne__(self, value: object) -> bool:
        if not isinstance(value, MccEvent):
            return NotImplemented

        return self.date != value.date

    def __lt__(self, value: object) -> bool:
        if not isinstance(value, MccEvent):
            return NotImplemented

        return self.date < value.date

    def __gt__(self, value: object) -> bool:
        if not isinstance(value, MccEvent):
            return NotImplemented

        return self.date > value.date

    def __le__(self, value: object) -> bool:
        if not isinstance(value, MccEvent):
            return NotImplemented

        return self.date <= value.date

    def __ge__(self, value: object) -> bool:
        if not isinstance(value, MccEvent):
            return NotImplemented

        return self.date >= value.date


class Results:
    successes: int
    failures: list[str]

    def __init__(self):
        self.successes = 0
        self.failures = []


async def extract_name(page: Page) -> Optional[str]:
    headings = await page.locator(f"h1").evaluate_all(
        "els => els.map(el => el.textContent)"
    )

    if len(headings) > 0:
        return headings[0].strip()

    return None


async def extract_sidebar_date(page: Page, source: str) -> Optional[date]:
    dates = await page.locator(f'[data-source="{source}"]').evaluate_all(
        'els => els.map(el => el.querySelector(".pi-data-value")?.textContent)'
    )

    if len(dates) > 0:
        return date.strptime(dates[0], "%B %d, %Y")

    return None


async def extract_sidebar_team(page: Page, source: str) -> Optional[MccTeamName]:
    dates = await page.locator(f'[data-source="{source}"]').evaluate_all(
        'els => els.map(el => el.querySelector(".pi-data-value")?.textContent)'
    )

    if len(dates) > 0:
        return MccTeamName.from_str(dates[0].strip())

    return None


async def extract_teams(
    page: Page, player_data: PlayerDataFile
) -> dict[MccTeamName, MccTeam]:
    teams_table = await page.locator("#Teams").evaluate_all(
        """els => {
		const rows = els
			.map(el => {
				return Array.from(el.parentElement.nextElementSibling.getElementsByTagName('tbody'))
			})
			.flat(1)
			.map(el => {
				return Array.from(el.getElementsByTagName('tr'))
			})
			.flat(1)
			.map(el => {
				const teamImg = el.children[0].querySelector('img');
				const playersContainer = el.children[1].querySelector('.nomobile') || el.children[1];
				const rank = el.children[2].textContent;

				return [
					teamImg?.alt,
					playersContainer.textContent.split(/[•·]/).map(name => name.trim()).filter(Boolean),
					parseInt(rank.substring(0, rank.length - 2), 10),
				]
			});

		rows.shift()

		return rows;
	}"""
    )

    teams: dict[MccTeamName, MccTeam] = {}

    for [team_name, players, placement] in teams_table:
        team = MccTeamName.from_str(team_name)

        for i in range(len(players)):
            players[i] = player_data.normalize_name(players[i])

        if len(players) != 4:
            logger.warning(
                "Wrong number of players (%s) for team %s", len(players), team_name
            )
            logger.debug("Page url: %s", page.url)

        if team is not None:
            teams[team] = MccTeam(placement, players)
        else:
            logger.error("No team for %s", team_name)

    return teams


async def extract_games(page: Page) -> list[MccGame]:
    games_headings = await page.locator("#Games").evaluate_all(
        """els => {
		const rows = els
			.map(el => {
				const headings = [];
				let nextSibling = el.parentElement.nextElementSibling;

				while (nextSibling !== null && nextSibling.tagName !== 'H2') {
					if (nextSibling.tagName ==='H3') {
						headings.push(nextSibling.querySelector('a').title)
					}

					nextSibling = nextSibling.nextElementSibling
				}

				return headings;
			})
			.flat(1);

		return rows;
	}"""
    )

    games: list[MccGame] = []

    for game_name in games_headings:
        game = MccGame.from_str(game_name)

        if game is not None:
            games.append(game)
        else:
            logger.error("No game for %s", game_name)

    return games


async def extract_team_coins(page: Page) -> dict[MccTeamName, int]:
    """Extract team coin totals from the Final Team Standings table."""

    coins_data = await page.locator("#Final_Team_Standings").evaluate_all(
        """els => {

			const rows = els.map(el => {
                const headingEl = el.parentElement;
                let tableEl = headingEl.nextElementSibling;

                if (tableEl.tagName !== 'TABLE') {
                    tableEl = tableEl.nextElementSibling;
                }

				return Array.from(tableEl.getElementsByTagName('tbody'));
			})
			.flat(1)
			.map(el => {
				return Array.from(el.getElementsByTagName('tr'))
			})
			.flat(1)
			.map((el) => {
				const teamImg = el.querySelector('img');

				// This is a header row
				if (!teamImg) {
					return [null, null];
				}

				const coinsCell = el.children[2];

				return [
					teamImg.alt,
					parseInt(coinsCell.textContent.replaceAll(',', ''))
				]
			});

			return rows;
		}"""
    )

    result: dict[MccTeamName, int] = {}

    if coins_data:
        for [team_name, coins] in coins_data:
            if team_name is None:
                continue

            team = MccTeamName.from_str(team_name)
            if team is not None:
                result[team] = coins
            else:
                logger.warning("Unknown team in Final Team Standings: %s", team_name)

    return result


async def extract_player_coins(
    page: Page, player_data: PlayerDataFile
) -> dict[str, int]:
    coins_data = await page.locator("#Final_Individual_Standings").evaluate_all(
        """els => {
        	const rows = els.map(el => {
        		return Array.from(el.parentElement.nextElementSibling.getElementsByTagName('tbody'));
        	})
        	.flat(1)
        	.map(el => {
        		return Array.from(el.getElementsByTagName('tr'))
        	})
        	.flat(1)
        	.slice(1) // Skip the table header

        	const player_coins = [];

        	let rowspan = 0;
        	let coins = 0;

        	for (const row of rows) {
        		// When there is a tie the table uses a rowspan so we have to
        		// index the columns from the right.
        		const cols = row.children.length;

        		let playerNameCell;

        		if (rowspan > 0) {
        			playerNameCell = row.children[cols - 1];

        			rowspan -= 1;

        		} else {
	        		const coinsCell = row.children[cols - 1];

	        		rowspan = +coinsCell.getAttribute('rowspan') - 1;
	        		coins = parseInt(coinsCell.textContent.replaceAll(',', ''));

	        		playerNameCell = row.children[cols - 2];
        		}

        		let playerName = playerNameCell.textContent.trim();

        		if (playerName.endsWith('*')) {
        			playerName = playerName.slice(0, playerName.length - 1);
        		}

        		player_coins.push([
        			playerName,
        			coins
        		]);

        	}

        	return player_coins;
        }"""
    )

    print(f"coins {coins_data}")

    result: dict[str, int] = {}

    if coins_data:
        for [player_name, coins] in coins_data:
            if player_name is None:
                print(f"No name {page.url}")
                continue

            result[player_data.normalize_name(player_name)] = coins

    return result


async def extract_mcc_event(
    logger: logging.Logger, page: Page, url: str, player_data: PlayerDataFile
) -> Optional[MccEvent]:
    logger.debug("loading page")

    await page.goto(url, wait_until="domcontentloaded", timeout=30_000)

    await page.wait_for_selector('[data-source="date"]', timeout=1_000)

    [
        event_date,
        event_winner,
        event_second_place,
        name,
        teams,
        games,
        team_coins,
        player_coins,
    ] = await asyncio.gather(
        extract_sidebar_date(page, "date"),
        extract_sidebar_team(page, "winner"),
        extract_sidebar_team(page, "runner-up"),
        extract_name(page),
        extract_teams(page, player_data),
        extract_games(page),
        extract_team_coins(page),
        extract_player_coins(page, player_data),
    )

    if event_date is None:
        logger.warning("No event date, skipping %s", url)
        return None

    if event_winner is None:
        logger.warning("No event winner, skipping %s", url)
        return None

    if event_second_place is None:
        logger.warning("No event second place winner, skipping %s", url)
        return None

    logger.debug("Games: %s", games)

    for team_name, team_data in teams.items():
        team_data.coins = team_coins.get(team_name, 0)

    event = MccEvent(
        name=name if name is not None else "",
        wiki_url=url,
        date=event_date,
        teams=teams,
        winning_team=event_winner,
        second_place_team=event_second_place,
        player_coins=player_coins,
        games=games,
    )

    return event


async def worker(
    worker_id: int,
    queue: asyncio.Queue[str],
    results: Results,
    outfile: TextIO,
    page: Page,
    player_data: PlayerDataFile,
):
    worker_logger = logger.getChild(f"Worker { worker_id }")

    print(f"Worker {worker_id} booted")
    while True:
        try:
            url = queue.get_nowait()
        except asyncio.QueueEmpty:
            break

        try:
            worker_logger.debug("Getting content")

            event = await extract_mcc_event(worker_logger, page, url, player_data)

            if event is not None:
                outfile.write(json.dumps(asdict(event), default=json_serial))

            results.successes += 1

            # worker_logger.debug('Event: %s', event)
        except Exception as e:
            results.failures.append(url)
            logger.exception("Exception processing URL: %s", url, exc_info=e)
        finally:
            worker_logger.debug("Task done")
            queue.task_done()


async def load_from_wiki():
    extracts_filename = "data/extracts.jsonl"

    already_extracted = set()

    if os.path.exists(extracts_filename):
        with open(extracts_filename, "r") as infile:
            for line in infile.readlines():
                extract_json = json.loads(line)
                wiki_url = extract_json.get("wiki_url")

                if wiki_url is not None:
                    already_extracted.add(wiki_url)

    with PlayerDataFile("data/players.json") as player_data:
        async with async_playwright() as playwright:
            with open(extracts_filename, "a") as outfile:
                firefox = playwright.firefox

                browser = await firefox.launch()
                page = await browser.new_page()
                links = None

                try:
                    print("Loading page...")

                    await page.goto(
                        EVENTS_CATEGORY, wait_until="domcontentloaded", timeout=30_000
                    )

                    # print('Waiting for page...')

                    # await page.wait_for_load_state('load')

                    print("Getting links...")

                    title = await page.title()

                    print('Title', title)

                    links = await page.locator("a").evaluate_all(
                        """
    					els => {
    						return els
    							.filter(link => link.classList.contains('category-page__member-link'))
                                .filter(link => {
                                    const href = link.href;

                                    // The MCC Party series awards crowns instead of coins which is a completely
                                    // different scale so it would only serve to pollute the training data. 

                                    return !href.startsWith('https://mcchampionship.fandom.com/wiki/MC_Championship_Party');
                                })
    							.filter(link => {
    								const href = link.href;

    								return href.startsWith('https://mcchampionship.fandom.com/wiki/MC_Championship')
    									|| href === 'https://mcchampionship.fandom.com/wiki/The_Ender_Cup'
    									|| href === 'https://mcchampionship.fandom.com/wiki/Jingle_Jam_Championship';
    							})
    							.filter(link => !link.href.endsWith('(Series)'))
    							.map(link => link.href)
    					}
    				"""
                    )

                    links = [
                        lnk
                        for lnk in links
                        if lnk not in IGNORED_PAGES and lnk not in already_extracted
                    ][0:10]
                    print(links)

                    await page.close()

                    # queue: asyncio.Queue[str] = asyncio.Queue()
                    # tasks = []
                    results: Results = Results()

                    # for i in range(min(len(links), MAX_WORKERS)):
                    # 	print(f'Booting worker {i}')
                    # 	page = await browser.new_page()
                    # 	task = asyncio.create_task(worker(i, queue, results, outfile, page))
                    # 	tasks.append(task)

                    # for link in links:
                    # 	queue.put_nowait(link)

                    started_at = time.monotonic()
                    # await queue.join()

                    for url in links:
                        page = await browser.new_page()

                        try:
                            logger.debug("Getting content")

                            event = await extract_mcc_event(logger, page, url, player_data)

                            if event is not None:
                                outfile.write(
                                    json.dumps(asdict(event), default=json_serial)
                                )
                                outfile.write("\n")

                            results.successes += 1

                            # worker_logger.debug('Event: %s', event)
                        except Exception as e:
                            results.failures.append(url)
                            logger.exception(
                                "Exception processing URL: %s", url, exc_info=e
                            )
                        finally:
                            logger.debug("Task done")
                            await page.close()

                        time.sleep(10)

                    total_slept_for = time.monotonic() - started_at

                    # await asyncio.gather(*tasks)

                    # print(f'{len(tasks)} workers took {total_slept_for:.2f} seconds to process {results.successes} successful results and { len(results.failures) } failures')
                    print(
                        f"Took {total_slept_for:.2f} seconds to process {results.successes} successful results and { len(results.failures) } failures"
                    )
                    print("Failures:")
                    print(results.failures)
                finally:
                    await page.close()
                    await browser.close()


def gather_event_data():
    asyncio.run(load_from_wiki())

def gather_player_data():
    with open("data/players.json", 'r') as player_file:
        player_mapping = json.load(player_file)


    async def _get_data():
        # UUIDs are looked up by IGN so populate those first.
        await populate_player_igns(player_mapping)

        await asyncio.gather(
            populate_player_uuids(player_mapping),
            populate_mcc_island_data(player_mapping),
            # pandora_load(player_mapping),
        )

    asyncio.run(_get_data())

    with open("data/players.json", 'w') as player_file:
        json.dump(player_mapping, player_file, indent='\t', sort_keys=True, default=json_serial)

def gather_statistics_catalog():
    # The catalog is a one-shot reference dump, not per-player data, so it gets
    # its own file rather than living inside players.json.
    catalog = asyncio.run(fetch_statistics_catalog())

    with open("data/mcc-island-statistics.json", 'w') as catalog_file:
        json.dump(
            {
                "lastupdate": datetime.now(UTC).isoformat(),
                "statistics": catalog,
            },
            catalog_file,
            indent='\t',
            sort_keys=True,
        )

    print(f"Wrote {len(catalog)} statistics to data/mcc-island-statistics.json")

if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser()
    subparser = parser.add_subparsers(required=True)

    train_parser = subparser.add_parser('events')
    train_parser.set_defaults(func=gather_event_data)

    run_parser = subparser.add_parser('players')
    run_parser.set_defaults(func=gather_player_data)

    catalog_parser = subparser.add_parser('statistics-catalog')
    catalog_parser.set_defaults(func=gather_statistics_catalog)

    args = parser.parse_args()
    args.func()
    
