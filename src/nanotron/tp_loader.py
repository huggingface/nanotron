"""Share collated NumPy batches between tensor-parallel ranks on one host."""

import json
import mmap
import os
import tempfile
from contextlib import ExitStack, contextmanager

import numpy as np
import torch
from torch.utils.data import DataLoader

from nanotron import distributed as dist
from nanotron.parallel.pipeline_parallel.tensor_pointer import TensorPointer

_HEADER = 4096


@contextmanager
def _shared_buffer(group, size):
    """Unlink the file once all ranks have mapped it, including on early iteration exit."""
    with ExitStack() as mappings, ExitStack() as files:
        path = [None]
        error = None
        if group.rank() == 0:
            try:
                file = files.enter_context(tempfile.NamedTemporaryFile(dir=None if os.name == "nt" else "/dev/shm"))
                if hasattr(os, "posix_fallocate"):
                    os.posix_fallocate(file.fileno(), 0, size)
                else:
                    file.truncate(size)
                path[0] = file.name
            except OSError as exc:
                error = str(exc)
        dist.broadcast_object_list(path, src=dist.get_global_rank(group, 0), group=group)
        if path[0] is not None:
            try:
                if group.rank() != 0:
                    # On Windows, share delete access with NamedTemporaryFile.
                    flags = os.O_RDWR | getattr(os, "O_TEMPORARY", 0)
                    file = files.enter_context(os.fdopen(os.open(path[0], flags), "r+b"))
                buffer = mappings.enter_context(mmap.mmap(file.fileno(), size))
            except (OSError, ValueError) as exc:
                error = str(exc)

        errors = [None] * group.size()
        dist.all_gather_object(errors, error, group=group)
        if any(errors):
            raise RuntimeError(f"TP ranks must share a writable shared memory directory: {errors}")
        files.close()
        yield buffer


def _write_batch(buffer, start, capacity, batch):
    offset = start + _HEADER
    fields = {}
    for name, value in batch.items():
        if isinstance(value, TensorPointer):
            fields[name] = value.group_rank
            continue
        if not isinstance(value, np.ndarray) or value.dtype.kind not in "biu":
            raise TypeError(f"Expected integer or boolean NumPy array for {name}")
        if offset + value.nbytes > start + capacity:
            raise ValueError("Batch exceeds TP shared memory capacity")
        fields[name] = (value.shape, value.dtype.str, offset)
        np.ndarray(value.shape, value.dtype, buffer, offset)[:] = value
        offset += value.nbytes
    header = json.dumps(fields).encode()
    if len(header) >= _HEADER:
        raise ValueError("Batch metadata exceeds TP header capacity")
    buffer[start : start + _HEADER] = header.ljust(_HEADER)


def _read_batch(buffer, start):
    fields = json.loads(buffer[start : start + _HEADER])
    batch = {}
    for name, spec in fields.items():
        if isinstance(spec, int):
            batch[name] = TensorPointer(spec)
        else:
            shape, dtype, offset = spec
            # The trainer may retain the result after this slot has been reused.
            batch[name] = np.ndarray(shape, dtype, buffer, offset).copy()
    return batch


class TPDataLoader(DataLoader):
    """Only TP rank zero starts workers and advances the sampler."""

    def __init__(self, *args, tp_group, batch_bytes, **kwargs):
        # Only the reader creates a DataLoader iterator. Keep its worker seed
        # draw off the RNG stream used by the model on every rank.
        kwargs.setdefault("generator", torch.Generator().manual_seed(torch.initial_seed()))
        super().__init__(*args, **kwargs)
        self.tp_group = tp_group
        self.slot_size = _HEADER + batch_bytes

    def __iter__(self):
        group = self.tp_group
        reader = group.rank() == 0
        with _shared_buffer(group, 2 * self.slot_size) as buffer:
            iterator = None
            start = 0
            while True:
                if reader:
                    try:
                        if iterator is None:
                            iterator = super().__iter__()
                        batch = next(iterator)
                        _write_batch(buffer, start, self.slot_size, batch)
                    except StopIteration:
                        buffer[start] = 0
                    except Exception as exc:
                        # Publish failures before raising so peers do not wait forever.
                        buffer[start] = 1
                        message = str(exc).encode()[: _HEADER - 1]
                        buffer[start + 1 : start + _HEADER] = message.ljust(_HEADER - 1)

                # Alternating slots lets the reader prepare the next batch while
                # peers copy this one. The next barrier retires the current slot.
                dist.barrier(group=group)
                if buffer[start] == 0:
                    return
                if buffer[start] == 1:
                    message = buffer[start + 1 : start + _HEADER].rstrip().decode(errors="replace")
                    raise RuntimeError(f"TP data loader failed: {message}")
                yield batch if reader else _read_batch(buffer, start)
                start = self.slot_size - start
