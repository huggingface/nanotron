import pytest

from nanotron.config import GenerationArgs
from nanotron.generation.decode import _build_sampler
from nanotron.generation.sampler import BasicSampler, GreedySampler, TopKSampler, TopPSampler


@pytest.mark.parametrize(
    "args,expected",
    [
        (GenerationArgs(), GreedySampler(pg=None)),
        (GenerationArgs(sampler="greedy", temperature=0), GreedySampler(pg=None)),
        (GenerationArgs(sampler="top_k"), TopKSampler(pg=None)),
        (GenerationArgs(sampler="top_p"), TopPSampler(pg=None)),
        (GenerationArgs(sampler="basic"), BasicSampler(pg=None)),
        (GenerationArgs(sampler="top_k", top_k=1, temperature=0.7), TopKSampler(pg=None, k=1, temperature=0.7)),
        (GenerationArgs(sampler="top_p", top_p=0.8, temperature=0.5), TopPSampler(pg=None, p=0.8, temperature=0.5)),
        (GenerationArgs(sampler="basic", temperature=0.6), BasicSampler(pg=None, temperature=0.6)),
    ],
)
def test_generation_sampler_options(args, expected):
    assert _build_sampler(args, None) == expected


@pytest.mark.parametrize("name", ["basic", "top_k", "top_p"])
def test_invalid_sampling_temperature(name):
    with pytest.raises(ValueError, match="temperature"):
        _build_sampler(GenerationArgs(sampler=name, temperature=0), None)
