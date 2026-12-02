"""CPU phase handoffs for independent request replicas, preserving input order."""

import torch
import torch.distributed as dist

from .phase_completion import complete_phase
from .phase_utils import cpu_tree


def map_phase(items, operation, ranks, group):
    """All world ranks participate; only selected ranks load/run the phase.

    operation maps a list to an equally sized list. Errors are agreed before
    gathering results, including errors on replicas without the ingress role.
    """
    rank, world = dist.get_rank(group), dist.get_world_size(group)
    shards = None
    if rank == 0:
        shards = [[] for _ in range(world)]
        for index, item in enumerate(items):
            shards[ranks[index % len(ranks)]].append((index, cpu_tree(item)))
    incoming = [None]
    dist.scatter_object_list(incoming, shards, src=0, group=group)
    indexed = incoming[0]

    def operate():
        if not indexed:
            return []
        values = operation([item for _, item in indexed])
        if len(values) != len(indexed):
            raise ValueError("Phase changed the number of requests")
        return [(index, cpu_tree(value)) for (index, _), value in zip(indexed, values)]

    result = complete_phase(operate)
    gathered = [None] * world if rank == 0 else None
    dist.gather_object(result, gathered, dst=0, group=group)
    if rank != 0:
        return None
    return [
        value
        for _, value in sorted(
            (item for shard in gathered for item in shard), key=lambda item: item[0]
        )
    ]


def encode_replicas(inputs, lengths, encode, groups, group):
    """Stripe ordered encoder rows over PP replicas and restore global row order."""
    rank = dist.get_rank(group)
    leaders = [members[0] for members in groups]
    replica = next((i for i, members in enumerate(groups) if rank in members), None)
    count = len(groups)

    def distribute():
        local = []
        for index in range(len(lengths)):
            leader = leaders[index % count]
            if rank == 0:
                if leader == 0:
                    local.append(inputs[index])
                else:
                    dist.send_object_list([inputs[index]], dst=leader, group=group)
                # Transfer the phased job's reference to its owning ingress.
                inputs[index] = None
            elif rank == leader:
                packet = [None]
                dist.recv_object_list(packet, src=0, group=group)
                local.append(packet[0])
        return local

    rows = complete_phase(distribute, name="Qwen input handoff")

    def run():
        if replica is None or replica >= len(lengths):
            return []
        local_lengths = lengths[replica::count]
        hidden = encode(rows if rank == leaders[replica] else None, local_lengths)
        if rank == leaders[replica]:
            if len(hidden) != len(local_lengths):
                raise ValueError("Qwen replica returned an unexpected row count")
            width = hidden[0].shape[-1]
            for value, length in zip(hidden, local_lengths):
                if (value.shape != (length, width) or value.dtype != torch.bfloat16
                        or value.device.type != "cpu"):
                    raise ValueError("Unexpected Qwen condition tensor")
        return hidden

    hidden = complete_phase(run, name="Qwen PP replicas")
    rows.clear()

    def collect():
        outputs = [] if rank == 0 else None
        widths = {}
        for index in range(len(lengths)):
            leader = leaders[index % count]
            offset = index // count
            if leader == rank:
                value = hidden[offset]
                if rank == 0:
                    outputs.append(value)
                else:
                    if offset == 0:
                        dist.send_object_list([value.shape[1]], dst=0, group=group)
                    dist.send(value.contiguous(), dst=0, group=group)
                hidden[offset] = None
            elif rank == 0:
                if offset == 0:
                    packet = [None]
                    dist.recv_object_list(packet, src=leader, group=group)
                    widths[leader] = packet[0]
                value = torch.empty((lengths[index], widths[leader]), dtype=torch.bfloat16)
                dist.recv(value, src=leader, group=group)
                outputs.append(value)
        return outputs

    return complete_phase(collect, name="Qwen condition handoff")
