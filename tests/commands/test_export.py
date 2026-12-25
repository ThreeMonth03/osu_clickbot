import torch

from osu_vision.commands.export import FromBytes


class Average(torch.nn.Module):
    """Answers the average of every channel."""

    def forward(self, x):
        assert x.dtype == torch.float32
        return x.mean((2, 3))


def test_exported_networks_take_pictures_as_they_are_in_memory():
    picture = torch.zeros(1, 4, 6, 9, dtype=torch.uint8)
    picture[..., 2] = 255
    answer = FromBytes(Average())(picture)
    assert answer.tolist() == [[0, 0, 1, 0, 0, 0, 0, 0, 0]]
