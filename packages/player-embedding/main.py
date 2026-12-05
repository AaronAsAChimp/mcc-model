from datetime import date

import math
import json
from pathlib import Path
from shared_core.data import PlayerDataFile, PlayerMapping
import torch
from torch.utils.data import ConcatDataset, DataLoader, Dataset
from torch.nn.utils.rnn import pad_sequence
from games import GAME_IDS
from team import FEATURES_PER_PLAYER, PLAYER_EMBEDDING_SIZE
from mcc_tracker import COINS_SCALE, MccTracker
from evaluation import evaluate_model


# Stage 2 learns the unknown token on a frozen model. Every team in a training
# batch gets its own drop rate, so the token is trained on everything from a full
# roster to a team of unknowns.
UNKNOWN_TOKEN_EPOCHS = 300
UNKNOWN_TOKEN_LR = 1e-3
UNKNOWN_TOKEN_VALIDATION_SEEDS = (0, 1, 2, 3, 4)

# Stage 3 fine-tunes the whole model on synthetic teams where a Pandora's Box
# player has no MCC history. A low learning rate keeps the stage 1 predictions
# intact while the feature encoder learns to read the Pandora stats.
PANDORA_EPOCHS = 300
PANDORA_LR = 1e-4


def fg_color_rgb(r: int, g: int, b:int) -> str:
    return f'\033[38;2;{r};{g};{b}m'

def bg_color_rgb(r: int, g: int, b:int):
    return f'\033[48;2;{r};{g};{b}m'

def reset():
    return "\033[0m"

def console_color(text: str, fg: tuple[int, int, int] | None = None, bg: tuple[int, int, int] | None = None):
    return (fg_color_rgb(*fg) if fg is not None else '') + \
        (bg_color_rgb(*bg) if bg is not None else '') + \
        text + \
        (reset() if bg is not None or fg is not None else '')

#     Feature Description
# 1    win_rate    Fraction of events where their team placed 1st
# 2   dodgebolt_rate  Fraction where their team made top 2
# 3   avg_placement   1 - (mean coins-1)/9 (higher = better)
# 4   best_coins Best coins → inverted [0,1]
# 5   worst_coins Worst placement
# 6   placement_volatility    Std dev of coins (consistency)
# 7   recent_trend    Coins slope over last 3 events
# 8   n_participations    Log-scaled event count
# 9   time_since_first   log-scaled days since first mcc
# 10  recency Events in the past year
# 11  avg_teammate_overlap    Mean Jaccard similarity with prior teammates
# 12  is_returning_competitor 1 has played before, 0 is first time
# 13  age  log-scaled days
# 14  age_available  1 age is available, 0 if not


with open('data/players.json', 'r') as player_json:
    PLAYER_DATA: PlayerMapping = json.load(player_json)

def pandora_only_players(tracker: MccTracker, player_data: PlayerMapping) -> list[str]:
    """Names with Pandora's Box stats who have never played an MCC event.

    They only exist in the player data file, so callers have to add them to the
    tracker explicitly. Otherwise they fall back to the unknown token and their
    stats are ignored.
    """
    return [
        name
        for name, data in player_data.items()
        if name != '$schema'
        and name not in tracker
        and data.get('pandora') is not None
    ]


class PlayerDataset(Dataset):
    _mcc_tracker: MccTracker
    _players: torch.Tensor

    def __init__(self, extract_filename: str, config_filename: str, now: date):
        with open(config_filename, "r") as fd:
            config = json.load(fd)

        tracker = MccTracker.from_config(config)
        self._mcc_tracker = tracker

        with open(extract_filename, "r") as fd:
            for json_line in fd:
                event = json.loads(json_line)

                event_date = date.fromisoformat(event.get("date"))
                teams = event.get("teams")
                player_coin_lookup = event.get("player_coins")

                for team_name, team in teams.items():
                    placement = team.get("placement")
                    team_coins = team.get("coins")
                    players = team.get("players")
                    team_size = len(players)

                    if team_size != 4:
                        print("team_size", team_name, team_size)

                    for i in range(team_size):
                        player_name = players[i]

                        # If the player doesn't exist in the player coins they
                        # most likely are a new player.
                        #
                        # ... or something went terribly wrong in the data
                        # processing step.
                        player_coins = player_coin_lookup.get(player_name, 0)
                        player_tracker = tracker.player(player_name, PLAYER_DATA)

                        player_tracker.update(
                            set(players),
                            placement,
                            team_coins,
                            player_coins,
                            event_date,
                        )

        for player_name in pandora_only_players(tracker, PLAYER_DATA):
            # A player missing from the config cannot be predicted anyway.
            if tracker.player_id(player_name) is None:
                continue

            tracker.player(player_name, PLAYER_DATA)

        self._players = torch.zeros(len(tracker), FEATURES_PER_PLAYER)

        for [name, player] in tracker.items():
            id = tracker.player_id(name)

            if id is not None:
                self._players[id] = player.to_tensor(now)

    def __len__(self) -> int:
        return len(self._players)

    def __getitem__(self, key: int) -> torch.Tensor:
        return self._players[key]

    def get_player_count(self) -> int:
        return len(self._mcc_tracker)

    def get_team_data(
        self, players: list[str], player_data: PlayerDataFile
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        team_size = len(players)
        team_tensor = torch.empty([1, team_size, FEATURES_PER_PLAYER])
        player_ids_tensor = torch.empty([team_size], dtype=torch.int32)

        for i in range(team_size):
            player_name = player_data.normalize_name(players[i])
            player_id = self._mcc_tracker.player_id(player_name)

            if player_id is not None:
                player_tensor = self._players[player_id]
            else:
                print(f'Missing data for player {player_name}')
                # Id 0 is the learned cold-start token. The model replaces these
                # features with its own unknown vector, so zeros are a placeholder.
                player_tensor = torch.zeros(FEATURES_PER_PLAYER)
                player_id = 0
            
            team_tensor[0][i] = player_tensor
            player_ids_tensor[i] = player_id

        return (team_tensor, player_ids_tensor, torch.tensor([team_size]))


MAX_GAMES = 8  # excluding dodgebolt


def games_to_tensor(games: list[str]) -> torch.Tensor:
    # Shift IDs by 1 so that padding value 0 doesn't collide with acerace (raw ID 0)
    game_ids = [GAME_IDS[game] for game in games if game != 'dodgebolt']
    padded = game_ids + [0] * (MAX_GAMES - len(game_ids))

    return torch.tensor(padded, dtype=torch.long)


TeamTrainingData = list[tuple[torch.Tensor, list[str], torch.Tensor, torch.Tensor]]


class TeamDataset(Dataset):
    _players: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]
    _pandora_samples: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]

    def __init__(self, team_data: TeamTrainingData, tracker: MccTracker):
        self._players = []
        self._pandora_samples = []

        for team_tensor, player_names, game_ids, team_coins in team_data:
            player_ids = torch.tensor(
               [tracker.player_id(name) for name in player_names]
            )
            self._players.append((team_tensor, player_ids, game_ids, team_coins))

            # Blank a Pandora player's MCC history so the model has to read the
            # Pandora features to say anything about them. Features 0-16 are the
            # event-derived ones; age, MCC Island, and Pandora data stay.
            for i, player_name in enumerate(player_names):
                if PLAYER_DATA.get(player_name, {}).get('pandora') is None:
                    continue

                cold_start_tensor = team_tensor.clone()
                cold_start_tensor[i, :17] = 0

                self._pandora_samples.append(
                    (cold_start_tensor, player_ids, game_ids, team_coins)
                )

    def __len__(self) -> int:
        return len(self._players)

    def __getitem__(self, key: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return self._players[key]

    def get_pandora_samples(self) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        return self._pandora_samples


def collate_teams(batch):
    """Custom collate for variable-size teams (4 or 5 players)."""
    features = [item[0] for item in batch]
    player_ids = [item[1] for item in batch]
    game_ids = [item[2] for item in batch]
    coins = torch.stack([item[3] for item in batch])

    # Pad to the longest team in the batch
    features_padded = pad_sequence(features, batch_first=True)
    players_padded = pad_sequence(player_ids, batch_first=True, padding_value=0)

    # Pad to the greatest number games in an event
    games_padded = pad_sequence(game_ids, batch_first=True, padding_value=0)

    # Actual team sizes for correct mean pooling
    team_sizes = torch.tensor([f.size(0) for f in features])

    return features_padded, players_padded, team_sizes, games_padded, coins


def build_team_dataset(extract_filename: str, tracker: MccTracker, player_data: PlayerDataFile) -> tuple[int, TeamDataset, TeamDataset]:
    train_team_data: TeamTrainingData = []
    test_team_data: TeamTrainingData = []

    events = []

    with open(extract_filename, "r") as fd:
        for json_line in fd:
            event = json.loads(json_line)

            events.append(event)

    train_set_size = math.ceil(len(events) * 0.8)

    for idx, event in enumerate(events):
        event_date = date.fromisoformat(event.get("date"))
        player_coin_lookup = event.get("player_coins")
        teams = event.get("teams")
        games = event.get("games")

        # print('url:', event.get("wiki_url"))
        game_ids = games_to_tensor(games)

        for team_name, team in teams.items():
            placement = team.get("placement")
            team_coins = team.get("coins")
            players = team.get("players")
            team_size = len(players)

            if team_size != 4:
                print("team_size", team_name, team_size)

            team_tensor = torch.zeros(team_size, FEATURES_PER_PLAYER)
            player_names: list[str] = []

            for i in range(team_size):
                player_name = player_data.normalize_name(players[i])
                player_names.append(player_name)
                player_tracker = tracker.player(player_name, player_data.get_mapping())
                player_coins = player_coin_lookup.get(player_name)

                if player_coins is None:
                    raise Exception(f"No coins for player {player_name}")

                team_tensor[i] = player_tracker.to_tensor(event_date)

                player_tracker.update(
                    set(players),
                    placement,
                    team_coins,
                    player_coins,
                    event_date,
                )

            # The tracker builds features from raw coins; only the label
            # is scaled, so the model predicts in the same units it was
            # trained on.
            if idx < train_set_size:
                train_team_data.append(
                    (team_tensor, player_names, game_ids, torch.tensor(team_coins / COINS_SCALE))
                )
            else:
                test_team_data.append(
                    (team_tensor, player_names, game_ids, torch.tensor(team_coins / COINS_SCALE))
                )

    return (
        len(tracker),
        TeamDataset(train_team_data, tracker),
        TeamDataset(test_team_data, tracker)
    )


class PandoraDataset(Dataset):
    """Synthetic teams where one player has no MCC history but has Pandora stats.

    The label is the team's real result, so the model learns how a Pandora
    ranking translates into performance when there is no MCC history to lean on.
    """

    _samples: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]

    def __init__(self, samples: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]):
        self._samples = samples

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, key: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return self._samples[key]


#
# Coin multiplier schedules by event format.
# Source: https://mcchampionship.fandom.com/wiki/Coin
#
COIN_MULTIPLIERS_6 = torch.tensor([1.0, 1.5, 2.0, 2.0, 2.5, 3.0, 0.0, 0.0])
COIN_MULTIPLIERS_8 = torch.tensor([1.0, 1.5, 1.5, 2.0, 2.0, 2.5, 2.5, 3.0])


class TeamPlacementPredictor(torch.nn.Module):
    def __init__(self, player_count: int):
        super().__init__()

        PLAYER_HIDDEN_SIZE = round(FEATURES_PER_PLAYER * 2.5)
        PLAYER_ATTN_SIZE = 16

        TOTAL_GAME_COUNT = len(GAME_IDS)
        GAME_EMBEDDING_SIZE = 32

        PREDICTOR_SIZE = 64

        self.player_embeddings = torch.nn.Embedding(player_count, PLAYER_EMBEDDING_SIZE)
        # Learned representation for the reserved unknown id. Player dropout in
        # the second training stage gives these a neutral, cold-start meaning
        # without forcing them through the feature encoder.
        self.unknown_embedding = torch.nn.Parameter(
            torch.zeros(PLAYER_EMBEDDING_SIZE)
        )
        self.unknown_encoded = torch.nn.Parameter(torch.zeros(PLAYER_ATTN_SIZE))
        self.player_attention = torch.nn.Linear(PLAYER_ATTN_SIZE, 1)
        self.player_encoder = torch.nn.Sequential(
            torch.nn.LayerNorm(FEATURES_PER_PLAYER),
            torch.nn.Linear(FEATURES_PER_PLAYER, PLAYER_HIDDEN_SIZE),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.2),
            torch.nn.Linear(PLAYER_HIDDEN_SIZE, PLAYER_ATTN_SIZE),
            torch.nn.ReLU(),
        )
        # Players with no MCC history have nothing for the history encoder to
        # read. This path learns from the external stats instead (age, MCC
        # Island, Pandora's Box), and stage 3 trains it on its own so the history
        # path is left untouched.
        self.cold_start_encoder = torch.nn.Sequential(
            torch.nn.LayerNorm(FEATURES_PER_PLAYER),
            torch.nn.Linear(FEATURES_PER_PLAYER, PLAYER_HIDDEN_SIZE),
            torch.nn.ReLU(),
            torch.nn.Linear(PLAYER_HIDDEN_SIZE, PLAYER_ATTN_SIZE),
            torch.nn.ReLU(),
        )

        self.game_id_embedding = torch.nn.Embedding(TOTAL_GAME_COUNT + 1, GAME_EMBEDDING_SIZE, padding_idx=0)
        self.game_encoder = torch.nn.Sequential(
            torch.nn.Linear(GAME_EMBEDDING_SIZE, GAME_EMBEDDING_SIZE),
            torch.nn.ReLU()
        )

        combined_dim = PLAYER_EMBEDDING_SIZE + PLAYER_ATTN_SIZE + GAME_EMBEDDING_SIZE
        self.predictor = torch.nn.Sequential(
            torch.nn.Linear(combined_dim, PREDICTOR_SIZE),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.3),
            torch.nn.Linear(PREDICTOR_SIZE, 1),
        )

    def forward(
        self,
        team_features: torch.Tensor,
        player_ids: torch.Tensor,
        team_sizes: torch.Tensor,
        game_ids: torch.Tensor
    ) -> torch.Tensor:
        unknown_mask = (player_ids == 0).unsqueeze(-1)
        # Feature 16 is is_returning_competitor.
        has_history = team_features[:, :, 16].unsqueeze(-1) > 0

        # Encode each player's feature vector: (batch, max_players, 16)
        encoded = torch.where(
            has_history,
            self.player_encoder(team_features),
            self.cold_start_encoder(team_features),
        )
        # Unknown players use their own learned encoding instead of the
        # feature-derived one. Padding positions also have id 0, but they are
        # masked out below.
        encoded = torch.where(unknown_mask, self.unknown_encoded, encoded)

        # Mask out padded positions for both paths
        batch_size, max_players = team_features.shape[:2]
        device = team_features.device
        player_mask = torch.arange(max_players, device=device).unsqueeze(
            0
        ) < team_sizes.unsqueeze(1)
        player_mask = player_mask.unsqueeze(-1).float()

        attn_logits = self.player_attention(encoded)
        attn_logits = attn_logits.squeeze(-1).masked_fill(~player_mask.squeeze(-1).bool(), float('-inf'))
        player_attention = torch.softmax(attn_logits, dim=-1).unsqueeze(-1)
        team_encoded = (encoded * player_attention).sum(dim=1)

        individual_player_embeds = self.player_embeddings(player_ids)
        # A player with no MCC history has no trained embedding row, so fall back
        # to the unknown token and let the features carry the signal. Feature 16
        # is is_returning_competitor.
        has_history = team_features[:, :, 16].unsqueeze(-1) > 0
        individual_player_embeds = torch.where(
            unknown_mask | ~has_history, self.unknown_embedding, individual_player_embeds
        )
        team_embed = (individual_player_embeds * player_mask).sum(dim=1) / team_sizes.unsqueeze(1).float()

        game_embeds = self.game_id_embedding(game_ids)
        game_mask = (game_ids != 0)  # (batch, max_games)

        # Select the correct coin multiplier schedule per event, then
        # zero out padding positions so they don't contribute to the sum.
        num_games = game_mask.sum(dim=1)  # (batch,)
        is_6_game = (num_games == 6).unsqueeze(1)  # (batch, 1)
        weights = torch.where(
            is_6_game,
            COIN_MULTIPLIERS_6.to(device),
            COIN_MULTIPLIERS_8.to(device),
        )
        weights = (weights * game_mask.float()).unsqueeze(-1)  # (batch, max_games, 1)

        game_embed = (game_embeds * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1)
        game_embed = self.game_encoder(game_embed)

        combined = torch.cat([team_embed, team_encoded, game_embed], dim=1)
        return self.predictor(combined).squeeze(-1)


EXTRACTS_FILENAME = "data/extracts.sorted.jsonl"
MODEL_FILENAME = "packages/player-embedding/model/model.pt"
CONFIG_FILENAME = "packages/player-embedding/model/config.json"
TRAINING_LOG_FILENAME = "train-log.csv"


def drop_players(
    player_ids: torch.Tensor,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Replace players with the unknown id at a per-team random rate.

    Each team gets its own drop probability, so a batch covers everything from a
    full roster to a team of unknowns. Training on fully-unknown teams is what
    teaches the token to stand in for an average player instead of a specific
    roster. The team label still reflects the real players.

    Pass a seeded generator to make validation dropout repeatable.
    """
    probabilities = torch.rand(player_ids.shape[0], 1, generator=generator)
    dropped = torch.rand(player_ids.shape, generator=generator) < probabilities
    return player_ids.masked_fill(dropped, 0)


def train():
    num_epochs = 800
    batch_size = 16
    report_modulus = 8
    tracker: MccTracker = MccTracker()

    with PlayerDataFile('data/players.json') as player_data:
        player_count, train_set, test_set = build_team_dataset(EXTRACTS_FILENAME, tracker, player_data)

    print(f"Players: {player_count}")

    train_size = len(train_set)
    test_size = len(test_set)
    dataset_size = train_size + test_size

    print(f"Total size: {dataset_size}, Train size: {train_size}, Test size: {test_size}")

    total_test_batches = math.ceil(len(test_set) / batch_size)

    train_data = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_teams
    )
    test_data = DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_teams
    )
    model = TeamPlacementPredictor(player_count)
    loss_fn = torch.nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

    with open(TRAINING_LOG_FILENAME, 'w') as log_fd:
        log_fd.write('batch,training loss,validation loss\n')
        best_vloss = float('inf')

        for epoch in range(0, num_epochs):
            running_loss = 0
            last_loss = 0
            batch = 0

            model.train(True)

            for data in train_data:
                features, player_ids, team_sizes, games_multi_hot, labels = data

                batch += 1

                optimizer.zero_grad()

                outputs = model(features, player_ids, team_sizes, games_multi_hot)
                loss = loss_fn(outputs, labels)

                loss.backward()

                optimizer.step()

                running_loss += loss.item()

                if batch % report_modulus == 0:
                    last_loss = running_loss / report_modulus
                    print(f"  batch {epoch + 1} loss: {last_loss}")
                    running_loss = 0

            running_vloss = 0.0

            model.eval()

            with torch.no_grad():
                for vdata in test_data:
                    vfeatures, vplayer_ids, vteam_sizes, vgame_multi_hot, vlabels = vdata
                    voutputs = model(vfeatures, vplayer_ids, vteam_sizes, vgame_multi_hot)

                    vloss = loss_fn(voutputs, vlabels)
                    running_vloss += vloss

            avg_vloss = running_vloss / total_test_batches
            improved = ''

            if avg_vloss < best_vloss:
                best_vloss = avg_vloss
                torch.save(model.state_dict(), MODEL_FILENAME)
                improved = console_color(' ✓', fg=(0, 255, 0))

            print(f"LOSS train {last_loss} valid {avg_vloss}{improved}")
            log_fd.write(f'{epoch + 1},{last_loss},{avg_vloss}\n')

            with open(CONFIG_FILENAME, "w") as fd:
                json.dump(tracker.get_config(), fd)

    #
    # Stage 2: learn the unknown token on the frozen best model.
    #
    # Stage 1 only ever sees full rosters, so the token starts at the average
    # player slot and is then fine-tuned with player dropout. Freezing the rest
    # of the model keeps the clean predictions from stage 1 intact. The best
    # checkpoint is chosen early in stage 1, long before a randomly initialized
    # token would converge, which is why the token gets its own stage.
    #
    model.load_state_dict(torch.load(MODEL_FILENAME, weights_only=True))

    # Average over every player slot, so frequently fielded players weigh more.
    all_players = train_set._players
    all_features = torch.cat([team[0] for team in all_players])
    all_player_ids = torch.cat([team[1] for team in all_players])

    with torch.no_grad():
        model.unknown_embedding.copy_(
            model.player_embeddings.weight[all_player_ids].mean(dim=0)
        )
        model.unknown_encoded.copy_(model.player_encoder(all_features).mean(dim=0))

    for param in model.parameters():
        param.requires_grad = False

    model.unknown_embedding.requires_grad = True
    model.unknown_encoded.requires_grad = True

    unknown_optimizer = torch.optim.Adam(
        [model.unknown_embedding, model.unknown_encoded], lr=UNKNOWN_TOKEN_LR
    )
    unknown_train_data = DataLoader(
        train_set, batch_size=batch_size, shuffle=True, collate_fn=collate_teams
    )
    best_unknown_vloss = float('inf')
    best_unknown_token = (
        model.unknown_embedding.detach().clone(),
        model.unknown_encoded.detach().clone(),
    )

    for _ in range(UNKNOWN_TOKEN_EPOCHS):
        running_loss = 0

        model.train(True)

        for features, player_ids, team_sizes, games_multi_hot, labels in unknown_train_data:
            player_ids = drop_players(player_ids)

            unknown_optimizer.zero_grad()

            outputs = model(features, player_ids, team_sizes, games_multi_hot)
            loss = loss_fn(outputs, labels.float())
            loss.backward()

            unknown_optimizer.step()

            running_loss += loss.item()

        # The token only affects teams with missing players, so judge it on a
        # dropout validation set. Several seeds keep the comparison stable.
        model.eval()
        running_vloss = 0.0

        with torch.no_grad():
            for seed in UNKNOWN_TOKEN_VALIDATION_SEEDS:
                generator = torch.Generator().manual_seed(seed)

                for vdata in test_data:
                    vfeatures, vplayer_ids, vteam_sizes, vgames, vlabels = vdata
                    vplayer_ids = drop_players(vplayer_ids, generator)
                    voutputs = model(vfeatures, vplayer_ids, vteam_sizes, vgames)

                    running_vloss += loss_fn(voutputs, vlabels.float())

        avg_vloss = running_vloss / (len(UNKNOWN_TOKEN_VALIDATION_SEEDS) * total_test_batches)
        improved = ''

        if avg_vloss < best_unknown_vloss:
            best_unknown_vloss = avg_vloss
            best_unknown_token = (
                model.unknown_embedding.detach().clone(),
                model.unknown_encoded.detach().clone(),
            )
            improved = console_color(' ✓', fg=(0, 255, 0))

        print(f"UNKNOWN train {running_loss / len(unknown_train_data)} valid {avg_vloss}{improved}")

    with torch.no_grad():
        model.unknown_embedding.copy_(best_unknown_token[0])
        model.unknown_encoded.copy_(best_unknown_token[1])

    print("Unknown token trained")

    #
    # Stage 3: teach the model to read Pandora's Box stats for players with no
    # MCC history.
    #
    # Stages 1 and 2 only ever see full history, so the Pandora features never
    # help the loss and the model learns to ignore them. This stage mixes in
    # synthetic teams where a Pandora player's MCC history is blanked, leaving
    # the Pandora stats as the only signal about that player.
    #
    for param in model.parameters():
        param.requires_grad = False

    # Only the cold-start path learns here. The history path, the embeddings, and
    # the predictor keep their stage 1 behavior for players who have played MCC.
    for param in model.cold_start_encoder.parameters():
        param.requires_grad = True

    pandora_train_data = DataLoader(
        ConcatDataset([
            train_set,
            PandoraDataset(train_set.get_pandora_samples())
        ]),
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_teams,
    )
    pandora_test_data = DataLoader(
        ConcatDataset([
            test_set,
            PandoraDataset(test_set.get_pandora_samples()),
        ]),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_teams,
    )
    total_pandora_test_batches = math.ceil(len(pandora_test_data) / batch_size)

    pandora_optimizer = torch.optim.Adam(
        [param for param in model.parameters() if param.requires_grad],
        lr=PANDORA_LR,
        weight_decay=1e-4,
    )
    best_pandora_vloss = float('inf')
    best_pandora_state = {
        name: value.detach().clone() for name, value in model.state_dict().items()
    }

    for _ in range(PANDORA_EPOCHS):
        model.train(True)
        running_loss = 0

        for features, player_ids, team_sizes, games_multi_hot, labels in pandora_train_data:
            pandora_optimizer.zero_grad()

            outputs = model(features, player_ids, team_sizes, games_multi_hot)
            loss = loss_fn(outputs, labels)
            loss.backward()

            pandora_optimizer.step()

            running_loss += loss.item()

        model.eval()
        running_vloss = 0.0

        with torch.no_grad():
            for vdata in pandora_test_data:
                vfeatures, vplayer_ids, vteam_sizes, vgames, vlabels = vdata
                voutputs = model(vfeatures, vplayer_ids, vteam_sizes, vgames)
                running_vloss += loss_fn(voutputs, vlabels)

        avg_vloss = running_vloss / total_pandora_test_batches
        improved = ''

        if avg_vloss < best_pandora_vloss:
            best_pandora_vloss = avg_vloss
            best_pandora_state = {
                name: value.detach().clone() for name, value in model.state_dict().items()
            }
            improved = console_color(' ✓', fg=(0, 255, 0))

        print(f"PANDORA train {running_loss / len(pandora_train_data)} valid {avg_vloss}{improved}")

    model.load_state_dict(best_pandora_state)

    with torch.no_grad():
        cold_start_ids = tracker.get_cold_start_ids()
        # Row 0 is the unknown id. Inference reads the parameter directly, but
        # the embedding visualization projects the table, so keep them aligned.
        model.player_embeddings.weight[0] = model.unknown_embedding
        # Pandora-only players are gated to the unknown embedding at inference,
        # so point their unused rows there too.
        model.player_embeddings.weight[cold_start_ids] = model.unknown_embedding

    torch.save(model.state_dict(), MODEL_FILENAME)
    print("Pandora stage trained")


    eval_data = DataLoader(
        test_set,
        batch_size=10, # This makes each batch 1 event
        shuffle=False,
        collate_fn=collate_teams
    )

    print(evaluate_model(model, eval_data).format())


def run():
    with PlayerDataFile('data/players.json') as player_data:
        player_dataset = PlayerDataset(EXTRACTS_FILENAME, CONFIG_FILENAME, date.today())

        model = TeamPlacementPredictor(player_dataset.get_player_count())
        model.load_state_dict(torch.load(MODEL_FILENAME, weights_only=True))
        model.eval()

        event = {
            "games": [
                "skybattle",
                "meltdown",
                "battlebox",
                "railroadrush",
                "acerace",
                "sandsoftime",
                "rocketspleefrush",
                "gridrunners"
            ],

            "teams": {
                "redrabbits": ["Mogswamp", "Foolish Gamers", "PeteZahHutt", "TheOrionSound"],
                "orangeocelots": ["hannahxxrose", "ish13c", "TinaKitten", "MinuteTech"],
                "yellowyaks": ["aldo_geo", "Shadoune666", "iChurro", "CrystalMolly_"],
                "limellamas": ["4CVIT", "DarkEyebrows", "NominalGravy", "Roscumber"],
                "greengeckos": ["FitMC", "jojosolos", "Ph1LzA", "Pyroscythe"],
                "cyancoyotes": ["bekyamon", "ClownPierce", "Smajor1995", "Tubbo"],
                "aquaaxolotls": ["Feinberg", "InfiniteDrift", "Legundo", "ZombieCleo"],
                "bluebats": ["Cambam010", "fruitberries", "Graecie", "millkberry"],
                "purplepandas":  ["GeminiTay", "Grian", "impulseSV", "Purpled"],
                "pinkparrots": [ "aimsey", "Eskay", "fWhip", "Shubble"],
            }
        }

        results = []
        game_ids = games_to_tensor(event.get("games", [])).unsqueeze(0)

        for [team_name, team] in event["teams"].items():
            [team_tensor, player_ids, team_size] = player_dataset.get_team_data(team, player_data)

            outputs = model(team_tensor, player_ids, team_size, game_ids)

            results.append((team_name, outputs[0] * COINS_SCALE))

    results = sorted(results, reverse=True, key=lambda result: result[1])

    for i in range(len(results)):
        [team, coins] = results[i]
        print(f"{i + 1}: { team } {coins}")


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser()
    subparser = parser.add_subparsers(required=True)

    train_parser = subparser.add_parser('train')
    train_parser.set_defaults(func=train)

    run_parser = subparser.add_parser('run')
    run_parser.set_defaults(func=run)

    args = parser.parse_args()

    print(args.func())
