"""v6: Not a real model, just predicts NBC so we can see how much of the leaderboard is nbc"""

from torch import nn


class Model(nn.Module):
    def predict(self, batch: list[object]) -> list[str]:
        return ["NBC"] * len(batch)


def get_model() -> Model:
    return Model()
