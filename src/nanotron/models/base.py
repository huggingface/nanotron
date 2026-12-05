import threading
from abc import ABCMeta, abstractmethod
from contextlib import contextmanager
from typing import TYPE_CHECKING, Callable, Dict, Iterator, List, Optional, Tuple

import torch
from torch import nn

from nanotron import distributed as dist
from nanotron import logging
from nanotron.distributed import ProcessGroup
from nanotron.logging import log_rank
from nanotron.parallel.context import ParallelContext
from nanotron.parallel.pipeline_parallel.block import PipelineBlock
from nanotron.logging import LoggingCollectorMixin
if TYPE_CHECKING:
    from nanotron.config import NanotronConfigs
    from nanotron.parallel.parameters import NanotronParameter

logger = logging.get_logger(__name__)


class NanotronModel(nn.Module, LoggingCollectorMixin, metaclass=ABCMeta):
    """Abstract class for Nanotron models
    We make the following assumptions:
    - When building PP blocks, we assume that the modules order are in the same order as the forward pass."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.parallel_context: "ParallelContext"
        self.config: "NanotronConfigs"
        self.module_id_to_prefix: dict[int, str]

        # Attributes defined when building the model
        self.input_pp_rank: int
        self.output_pp_rank: int

        # Useful mapping to get param names
        self.module_id_to_prefix = {id(module): f"{module_name}." for module_name, module in self.named_modules()}
        self.module_id_to_prefix[id(self)] = ""

    def get_named_params_with_correct_tied(self) -> Iterator[Tuple[str, "NanotronParameter"]]:
        """Return named parameters with correct tied params names.
        For example in the case of tied kv heads in MQA, we need to make sure tied params names are correct."""

        def params_gen():
            for name, param in self.named_parameters():
                if param.is_tied:
                    yield (
                        param.get_tied_info().get_full_name_from_module_id_to_prefix(
                            module_id_to_prefix=self.module_id_to_prefix
                        ),
                        param,
                    )
                else:
                    yield name, param

        yield from params_gen()

    @abstractmethod
    def init_model_randomly(self, config):
        ...

    def tie_custom_params(self) -> None:
        """Tie custom parameters. For example for MQA marks kv heads as tied."""
        pass

    def get_embeddings_lm_head_tied_names(self) -> list[str]:
        """Returns the names of the embeddings and lm_head weights that are tied together. Returns empty list if not tied.

        Example for GPT2 model: ["model.token_position_embeddings.pp_block.token_embedding.weight", "model.lm_head.pp_block.weight"]
        """
        return []

    def before_tbi_sanity_checks(self) -> None:
        pass

    def after_tbi_sanity_checks(self) -> None:
        pass

    def before_optim_step_sanity_checks(self) -> None:
        pass

    def after_optim_step_sanity_checks(self) -> None:
        pass

    def log_modules(self, level: int = logging.DEBUG, group: Optional[ProcessGroup] = None, rank: int = 0):
        assert hasattr(self, "parallel_context"), "`NanotronModel` needs to have a `parallel_context` attribute"

        for name, module in self.named_modules():
            if not isinstance(module, PipelineBlock):
                continue
            log_rank(
                f"module_name: {name} | PP: {module.rank}/{self.parallel_context.pp_pg.size()}",
                logger=logger,
                level=level,
                group=group,
                rank=rank,
            )

    @property
    def named_modules_in_pp_rank(self) -> Dict[str, nn.Module]:
        """Return the named modules that only belongs to the current pp rank.

        An example output:
        {
            'module_name': module,
            ...
        }

        NOTE: not include module_name.weight or bias, but only module_name
        """

        def get_leaf_modules(module: nn.Module) -> List[Tuple[str, nn.Module]]:
            """
            Return all the leaf modules (modules without any child modules) in a PyTorch module.
            """
            leaf_modules = []
            for n, m in module.named_modules():
                if not list(m.children()):
                    leaf_modules.append((n, m))
            return leaf_modules

        modules = get_leaf_modules(self)
        named_modules_in_current_pp_rank = {}
        for name, module in modules:
            if isinstance(module, PipelineBlock):
                # NOTE: these are the modules that aren't belong to the current pp rank
                continue
            named_modules_in_current_pp_rank[name] = module

        return named_modules_in_current_pp_rank


class DTypeInvariantTensor(torch.Tensor):
    """DTypeInvariantTensor is a subclass of torch.Tensor that disallows modification of its dtype. Note that the data
    and other attributes of the tensor can still be modified."""

    def __new__(cls, *args, **kwargs):
        tensor = super().__new__(cls, *args, **kwargs)
        return tensor

    def detach(self, *args, **kwargs):
        raise RuntimeError("Cannot detach an DTypeInvariantTensor")

    def to(self, *args, **kwargs):
        if "dtype" in kwargs or any(isinstance(arg, torch.dtype) for arg in args):
            raise RuntimeError("Cannot change the type of an DTypeInvariantTensor")
        else:
            return super().to(*args, **kwargs)

    def type(self, *args, **kwargs):
        raise RuntimeError("Cannot change the type of an DTypeInvariantTensor")

    def float(self, *args, **kwargs):
        raise RuntimeError("Cannot convert the type of an DTypeInvariantTensor to float")

    def double(self, *args, **kwargs):
        raise RuntimeError("Cannot convert the type of an DTypeInvariantTensor to double")

    def half(self, *args, **kwargs):
        raise RuntimeError("Cannot convert the type of an DTypeInvariantTensor to half")

    def long(self, *args, **kwargs):
        raise RuntimeError("Cannot convert the type of an DTypeInvariantTensor to long")

    def int(self, *args, **kwargs):
        raise RuntimeError("Cannot convert the type of an DTypeInvariantTensor to int")

    def short(self, *args, **kwargs):
        raise RuntimeError("Cannot convert the type of an DTypeInvariantTensor to short")

    def char(self, *args, **kwargs):
        raise RuntimeError("Cannot convert the type of an DTypeInvariantTensor to char")

    def byte(self, *args, **kwargs):
        raise RuntimeError("Cannot convert the type of an DTypeInvariantTensor to byte")

    def bool(self, *args, **kwargs):
        raise RuntimeError("Cannot convert the type of an DTypeInvariantTensor to bool")

    def bfloat16(self, *args, **kwargs):
        raise RuntimeError("Cannot convert the type of an DTypeInvariantTensor to bfloat16")


def _fits_cap(block_costs: List[float], num_stages: int, cap: float) -> bool:
    """Whether the blocks split into ``num_stages`` contiguous stages that each cost at most ``cap`` and each hold a
    block that has a cost. Fills from the last block back, starting a new stage when the current one would exceed
    ``cap`` or when the earlier stages would run out of blocks that have a cost."""
    costed_left = sum(cost > 0 for cost in block_costs)
    if costed_left < num_stages:
        return False
    stage, load, stage_has_cost = num_stages - 1, 0, False
    for cost in reversed(block_costs):
        if cost > cap:
            return False
        if stage_has_cost and (load + cost > cap or (cost > 0 and costed_left - 1 < stage)):
            stage, load, stage_has_cost = stage - 1, 0, False
        load += cost
        stage_has_cost = stage_has_cost or cost > 0
        costed_left -= cost > 0
    return stage == 0


def assign_pipeline_stages(block_costs: List[float], pp_size: int) -> List[int]:
    """The pipeline stage of each block, in model order. The stages are contiguous, each holds a block that has a cost,
    and the busiest one carries the smallest cost such a split allows. Within that, going from the last stage back,
    each stage takes the share of the remaining cost closest to an even split, the later stage taking more on a tie,
    so stage 0, which also holds the input embedding and, under 1F1B, the most microbatches in flight, stays light."""
    if pp_size == 1:
        return [0] * len(block_costs)
    num_costed = sum(cost > 0 for cost in block_costs)
    if num_costed < pp_size:
        raise ValueError(
            f"Cannot split the model across {pp_size} pipeline stages: only {num_costed} of its pipeline blocks have "
            f"a compute cost, and every stage needs at least one. Use a pipeline parallel size of at most {num_costed}."
        )

    prefix = [0]
    for cost in block_costs:
        prefix.append(prefix[-1] + cost)
    # The busiest stage's cost is the sum of a contiguous run of blocks: find the smallest such sum that fits.
    caps = sorted({prefix[j] - prefix[i] for i in range(len(prefix)) for j in range(i + 1, len(prefix))})
    lo, hi = 0, len(caps) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if _fits_cap(block_costs, pp_size, caps[mid]):
            hi = mid
        else:
            lo = mid + 1
    cap = caps[lo]

    stages = [0] * len(block_costs)
    end = len(block_costs)  # blocks [0, end) are not assigned yet
    for stage in range(pp_size - 1, 0, -1):
        target = prefix[end] / (stage + 1)
        best_key, best_start = None, None
        for start in range(end - 1, 0, -1):  # this stage takes blocks [start, end)
            load = prefix[end] - prefix[start]
            if load > cap:
                break
            if load == 0 or not _fits_cap(block_costs[:start], stage, cap):
                continue
            # Closest to an even share, then the heavier load, then zero-cost blocks joining the block after them.
            key = (abs(load - target), -load, start)
            if best_key is None or key < best_key:
                best_key, best_start = key, start
        stages[best_start:end] = [stage] * (end - best_start)
        end = best_start
    return stages


def build_model(
    model_builder: Callable[[], NanotronModel],
    parallel_context: ParallelContext,
    dtype: torch.dtype,
    target_pp_ranks: Optional[List[int]] = None,
    device: Optional[torch.device] = torch.device("cuda"),
) -> NanotronModel:
    """Build the model and set the pp ranks for each pipeline block."""
    # TODO: classes dont take same args
    log_rank(
        "Building model", logger=logger, level=logging.INFO, rank=0, group=parallel_context.world_pg, is_separator=True
    )
    model: NanotronModel = model_builder()

    # If no target pp ranks are specified, we assume that we want to use all pp ranks
    if target_pp_ranks is None:
        pp_size = parallel_context.pp_pg.size()
        target_pp_ranks = list(range(pp_size))
    else:
        pp_size = len(target_pp_ranks)

    # Set rank for each pipeline block
    log_rank("Setting PP block ranks...", logger=logger, level=logging.INFO, rank=0, group=parallel_context.world_pg)
    pipeline_blocks = [module for name, module in model.named_modules() if isinstance(module, PipelineBlock)]
    # "cuda" is already defaulted for each process to it's own cuda device
    with init_on_device_and_dtype(device=device, dtype=dtype):
        # TODO: https://github.com/huggingface/nanotron/issues/65

        # Balance compute across PP blocks
        block_compute_costs = model.get_block_compute_costs()
        block_stages = assign_pipeline_stages(
            [block_compute_costs.get(module.module_builder, 0) for module in pipeline_blocks], pp_size
        )
        for block, stage in zip(pipeline_blocks, block_stages):
            block.build_and_set_rank(target_pp_ranks[stage])

        model.input_pp_rank = target_pp_ranks[0]
        model.output_pp_rank = target_pp_ranks[block_stages[-1]]

    if pp_size > 1:
        model.log_modules(level=logging.INFO, group=parallel_context.world_pg, rank=0)
    return model


@contextmanager
def ignore_init_on_device_and_dtype():
    """
    A context manager that temporarily disables dtype enforcement from init_on_device_and_dtype.

    Example:
    ```python
    with init_on_device_and_dtype(device=torch.device("cuda"), dtype=torch.float32):
        with ignore_init_on_device_and_dtype():
            # This parameter will keep its specified dtype (float32)
            self.weight = nn.Parameter(torch.randn(..., dtype=torch.float32))
    ```
    """
    # Create a thread-local storage for the ignore flag
    if not hasattr(ignore_init_on_device_and_dtype, "_ignore_flag"):
        ignore_init_on_device_and_dtype._ignore_flag = threading.local()

    # Set the ignore flag
    old_value = getattr(ignore_init_on_device_and_dtype._ignore_flag, "value", False)
    ignore_init_on_device_and_dtype._ignore_flag.value = True

    try:
        yield
    finally:
        # Restore the previous value
        ignore_init_on_device_and_dtype._ignore_flag.value = old_value


@contextmanager
def init_on_device_and_dtype(
    device: torch.device = torch.device("cpu"),
    dtype: torch.dtype = torch.float,
):
    """
    A context manager under which models are initialized with all parameters on the specified device.
    Args:
        device (`torch.device` defaults to `cpu`):
            Device to initialize all parameters on.
        dtype (`torch.dtype` defaults to `torch.float`):
            Dtype to initialize all parameters on. If specified, will override any dtype
            set in parameter initialization with a warning, unless within an ignore_init_on_device_and_dtype context.
    """
    old_register_parameter = nn.Module.register_parameter
    old_register_buffer = nn.Module.register_buffer

    def should_ignore_init_on_device_and_dtype():
        if not hasattr(ignore_init_on_device_and_dtype, "_ignore_flag"):
            return False
        return getattr(ignore_init_on_device_and_dtype._ignore_flag, "value", False)

    def register_empty_parameter(module, name, param):
        old_register_parameter(module, name, param)
        if param is not None:
            if should_ignore_init_on_device_and_dtype():
                pass
            else:
                param.data = param.data.to(device, dtype)

    def register_empty_buffer(module, name, buffer, persistent=True):
        old_register_buffer(module, name, buffer, persistent=persistent)
        if buffer is not None:
            if should_ignore_init_on_device_and_dtype():
                pass
            else:
                module._buffers[name] = module._buffers[name].to(device, dtype)

    # Patch tensor creation
    tensor_constructors_to_patch = {
        torch_function_name: getattr(torch, torch_function_name)
        for torch_function_name in ["empty", "zeros", "ones", "full"]
    }

    def patch_tensor_constructor(fn):
        def wrapper(*args, **kwargs):
            kwargs["device"] = device
            kwargs["dtype"] = dtype
            return fn(*args, **kwargs)

        return wrapper

    try:
        nn.Module.register_parameter = register_empty_parameter
        nn.Module.register_buffer = register_empty_buffer
        for torch_function_name in tensor_constructors_to_patch.keys():
            setattr(torch, torch_function_name, patch_tensor_constructor(getattr(torch, torch_function_name)))
        yield
    finally:
        nn.Module.register_parameter = old_register_parameter
        nn.Module.register_buffer = old_register_buffer
        for torch_function_name, old_torch_function in tensor_constructors_to_patch.items():
            setattr(torch, torch_function_name, old_torch_function)


def check_model_has_grad(model: NanotronModel, parallel_context: "ParallelContext"):
    """Check that there's at least a parameter in current PP rank that has a gradient."""
    for param in model.parameters():
        if param.requires_grad:
            return True
    raise ValueError(
        f"Can't use DDP because model in PP={dist.get_rank(parallel_context.pp_pg)} has no gradient. Consider increasing the number of layers of your model, or put a smaller PP size.\n"
        f"Model: {model}"
    )
