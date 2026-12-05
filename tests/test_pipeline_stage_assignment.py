"""assign_pipeline_stages: the pipeline stage build_model gives each block, from the blocks' compute costs."""
import random
import types

import pytest
from nanotron.config import LlamaConfig
from nanotron.models.base import assign_pipeline_stages
from nanotron.models.llama import LlamaDecoderLayer, LlamaModel
from nanotron.parallel.tensor_parallel.nn import TensorParallelColumnLinear

# num_hidden_layers, hidden_size, num_attention_heads, intermediate_size, vocab_size
SHAPES = {
    "llama-3.1-8b": (32, 4096, 32, 14336, 128256),
    "llama-3.1-70b": (80, 8192, 64, 28672, 128256),
    "qwen2.5-7b": (28, 3584, 28, 18944, 152064),
    "tiny-large-vocab": (2, 16, 4, 64, 128256),
}


def llama_block_costs(num_layers, hidden_size, num_attention_heads, intermediate_size, vocab_size):
    """LlamaModel.get_block_compute_costs over LlamaForTraining's pipeline blocks, in order: embedding, decoder
    layers, final norm, lm_head, cast to fp32 and loss."""
    config = LlamaConfig(
        num_hidden_layers=num_layers,
        hidden_size=hidden_size,
        num_attention_heads=num_attention_heads,
        intermediate_size=intermediate_size,
        vocab_size=vocab_size,
    )
    costs = LlamaModel.get_block_compute_costs(types.SimpleNamespace(config=config))
    return [0] + [costs[LlamaDecoderLayer]] * num_layers + [0, costs[TensorParallelColumnLinear], 0, 0]


def best_busiest_stage(costs, pp_size):
    """The smallest busiest-stage cost over all contiguous splits whose stages each hold a block with a cost."""
    prefix, costed = [0], [0]
    for cost in costs:
        prefix.append(prefix[-1] + cost)
        costed.append(costed[-1] + (cost > 0))
    inf = float("inf")
    best = [[inf] * (len(costs) + 1) for _ in range(pp_size + 1)]  # best[k][i]: blocks [0, i) in k stages
    best[0][0] = 0
    for k in range(1, pp_size + 1):
        for i in range(1, len(costs) + 1):
            for j in range(i):
                if costed[i] > costed[j]:
                    best[k][i] = min(best[k][i], max(best[k - 1][j], prefix[i] - prefix[j]))
    return best[pp_size][len(costs)]


def check_split(costs, stages, pp_size):
    """Contiguous stages in order, each holding a block with a cost, and the best busiest stage."""
    assert len(stages) == len(costs)
    assert stages[0] == 0 and stages[-1] == pp_size - 1
    assert all(b - a in (0, 1) for a, b in zip(stages, stages[1:])), stages
    loads = [sum(cost for cost, stage in zip(costs, stages) if stage == s) for s in range(pp_size)]
    assert all(any(cost > 0 for cost, stage in zip(costs, stages) if stage == s) for s in range(pp_size)), stages
    assert max(loads) == best_busiest_stage(costs, pp_size), loads


def layers_per_stage(num_layers, stages, pp_size):
    return [stages[1 : num_layers + 1].count(stage) for stage in range(pp_size)]


@pytest.mark.parametrize(
    "shape, pp_size, expected",
    [
        ("llama-3.1-8b", 2, [17, 15]),  # was [18, 14]
        ("llama-3.1-8b", 3, [11, 12, 9]),  # was [12, 11, 9]
        ("llama-3.1-8b", 4, [8, 9, 9, 6]),  # was [9, 9, 8, 6]
        ("llama-3.1-8b", 8, [4, 5, 4, 5, 4, 4, 4, 2]),  # was [5, 4, 4, 5, 4, 4, 4, 2]
        ("llama-3.1-70b", 3, [27, 27, 26]),  # was [28, 27, 25]
        ("qwen2.5-7b", 3, [10, 10, 8]),  # was [11, 10, 7]
        ("qwen2.5-7b", 6, [5, 5, 5, 5, 5, 3]),  # was [6, 5, 5, 5, 5, 2]
    ],
)
def test_real_shapes_get_the_best_busiest_stage(shape, pp_size, expected):
    costs = llama_block_costs(*SHAPES[shape])
    stages = assign_pipeline_stages(costs, pp_size)
    check_split(costs, stages, pp_size)
    assert layers_per_stage(SHAPES[shape][0], stages, pp_size) == expected


def test_stage_zero_holds_no_more_layers_than_a_middle_stage():
    """Stage 0 also holds the embedding and, under 1F1B, the most microbatches in flight."""
    for num_layers in range(3, 41):
        for pp_size in range(3, min(num_layers, 8) + 1):
            for head_cost in range(0, 501, 25):  # 0 to 5 decoder layers
                costs = [0] + [100] * num_layers + [0, head_cost, 0, 0]
                stages = assign_pipeline_stages(costs, pp_size)
                check_split(costs, stages, pp_size)
                layers = layers_per_stage(num_layers, stages, pp_size)
                assert layers[0] <= min(layers[1:-1]), (num_layers, pp_size, head_cost, layers)


def test_random_costs_get_the_best_busiest_stage():
    rng = random.Random(0)
    for _ in range(2000):
        costs = [rng.choice([0, 0, 1, 2, 3, 5, 8, 13]) for _ in range(rng.randint(2, 12))]
        num_costed = sum(cost > 0 for cost in costs)
        if num_costed < 2:
            continue
        pp_size = rng.randint(2, min(5, num_costed))
        check_split(costs, assign_pipeline_stages(costs, pp_size), pp_size)


def test_a_large_vocab_leaves_no_stage_without_a_costed_block():
    """lm_head outweighs every decoder layer: the last stage gets it alone, and no stage is left with only blocks that
    hold no parameters (#108)."""
    costs = llama_block_costs(*SHAPES["tiny-large-vocab"])
    stages = assign_pipeline_stages(costs, 2)
    check_split(costs, stages, 2)
    assert stages == [0, 0, 0, 1, 1, 1, 1]  # embedding and both layers, then final norm, lm_head, cast and loss


def test_more_stages_than_costed_blocks_is_refused():
    with pytest.raises(ValueError, match="only 3 of its pipeline blocks have a compute cost"):
        assign_pipeline_stages([0, 1, 1, 0, 1, 0], 4)


def test_one_stage_holds_every_block():
    assert assign_pipeline_stages([0, 1, 1, 0], 1) == [0, 0, 0, 0]
