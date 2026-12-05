from dataclasses import dataclass
import math
import torch
from torch.utils.data import DataLoader

def spearman_correlation(actual: torch.Tensor, predicted: torch.Tensor) -> float:
	actual_ranks = torch.argsort(torch.argsort(actual))
	predicted_ranks = torch.argsort(torch.argsort(predicted))
	d_2 = (actual_ranks - predicted_ranks).pow(2)

	n = len(actual)

	return 1 - ((6 * d_2.sum().item()) / (n * (math.pow(n, 2) - 1)))

def kendall_correlation(actual: torch.Tensor, predicted: torch.Tensor) -> float:
	n = len(actual)
	i, j = torch.triu_indices(n, n)

	agreement = (actual[i] - actual[j]) * (predicted[i] - predicted[j])
	concordant = (agreement > 0).sum()
	discordant = (agreement < 0).sum()

	return ((concordant - discordant) / math.comb(n, 2)).item()

@dataclass
class ModelPerformance:
	spearman: float
	kendall: float

	def format(self) -> str:
		return f'''
Spearman correlation coeff: {self.spearman} (1 is good, -1 is bad) 
Kendall rank correlation coeff: {self.kendall} (1 is good, -1 is bad) 
'''


def evaluate_model(model: torch.nn.Module, validation_set: DataLoader) -> ModelPerformance:
	model.eval()

	total_spearman = 0
	total_kendall = 0

	set_size = len(validation_set)

	with torch.no_grad():
		for vdata in validation_set:
			features, player_ids, team_sizes, games, labels = vdata
			voutputs = model(features, player_ids, team_sizes, games)

			total_spearman += spearman_correlation(labels, voutputs)
			total_kendall += kendall_correlation(labels, voutputs)

	return ModelPerformance(
		spearman=total_spearman / set_size,
		kendall=total_kendall / set_size
	)
