"""Low-overhead ticket-linked diagnostic. No extra hot-path synchronizations."""

import json
import threading
import time
from pathlib import Path

import torch
import torch.distributed as dist


class GapProbe:
    def __init__(self, rank, root):
        self.rank = rank
        self.root = Path(root)
        self.rows = []
        self.local = threading.local()
        self.undo = []
        # Common host monotonic clock on this single machine. Bracket the GPU anchor.
        torch.cuda.synchronize()
        anchors = []
        for _ in range(5):
            a = torch.cuda.Event(enable_timing=True)
            lo = time.monotonic()
            a.record()
            a.synchronize()
            hi = time.monotonic()
            anchors.append((hi - lo, lo, hi, a))
        width, self.lo, self.hi, self.anchor = min(anchors, key=lambda x: x[0])
        self.host_anchor = (self.lo + self.hi) / 2
        self.install()

    def keys(self, message, owner=0):
        if not isinstance(message, dict):
            return []
        if "routes" in message:
            return [f"{o}:{t}" for o, t, *_ in message["routes"]]
        return [
            f"{v.get('owner', owner)}:{v['ticket']}"
            for v in message.get("items", [])
            if "ticket" in v
        ]

    def add(self, kind, **kw):
        r = dict(
            kind=kind, host=time.monotonic(), rank=self.rank, thread=threading.get_ident(), **kw
        )
        self.rows.append(r)
        return r

    def gpu_event(self):
        e = torch.cuda.Event(enable_timing=True)
        e.record()
        return e

    def wrap(self, cls, name, factory):
        old = getattr(cls, name)
        self.undo.append((cls, name, old))
        setattr(cls, name, factory(old))

    def state(self, service):
        with service.incoming.mutex:
            incoming = list(service.incoming.queue)
        pending = list(service.pending)
        return dict(
            inbox_bytes=getattr(service.incoming, "used_bytes", None),
            compute_bytes=service.computations.used_bytes,
            send_bytes={
                str(k): getattr(v.queue, "used_bytes", None) for k, v in service.senders.items()
            },
            inbox=len(incoming),
            pending=len(pending),
            inbox_keys=[self.keys(p.message, p.owner) for p in incoming],
            pending_keys=[self.keys(p.message, p.owner) for p in pending],
            inbox_gpu_ready=[p.ready is None or p.ready.query() for p in incoming],
            pending_gpu_ready=[p.ready is None or p.ready.query() for p in pending],
            compute_buffer=len(service.computations.pending),
            send_queue={str(k): v.queue.qsize() for k, v in service.senders.items()},
        )

    def install(self):
        import monowire.channels as ch
        import monowire.models.h3.adapter as adapter
        import monowire.transport as tr

        probe = self

        # Preserve readiness semantics, only enable timestamps on existing events.
        def ready_factory(old):
            def ready(device):
                if torch.device(device).type != "cuda":
                    return old(device)
                e = torch.cuda.Event(enable_timing=True)
                e.record(torch.cuda.current_stream(device))
                return e

            return ready

        self.wrap(ch, "ready_event", ready_factory)
        self.wrap(tr, "ready_event", ready_factory)

        def compute_factory(old):
            def compute(model, packet, **kw):
                r = probe.add(
                    "compute",
                    keys=getattr(probe.local, "keys", []),
                    tokens=int(packet["hidden"].shape[0]),
                    start_layer=kw.get("start_layer", model.start_layer),
                    end_layer=kw.get("end_layer", model.end_layer),
                    gpu_start=probe.gpu_event(),
                )
                result = old(model, packet, **kw)
                r.update(gpu_end=probe.gpu_event(), host_end=time.monotonic())
                probe.local.last_compute = r
                return result

            return compute

        self.wrap(adapter, "compute_stage", compute_factory)

        def submit_factory(old):
            def submit(sender, message, ready=None):
                keys = probe.keys(
                    message,
                    sender.channel.source
                    if sender.channel.source == 0
                    else sender.channel.destination,
                )
                if probe.rank == 0 and keys:
                    last = getattr(probe.local, "last_compute", None)
                    if last is not None and not last["keys"]:
                        last["keys"] = keys
                r = probe.add(
                    "send_enqueue",
                    keys=keys,
                    source=sender.channel.source,
                    destination=sender.channel.destination,
                    queue=sender.queue.qsize(),
                    gpu_ready=ready,
                )
                result = old(sender, message, ready)
                r["host_end"] = time.monotonic()
                return result

            return submit

        for method in ["submit", "submit_nowait"]:
            self.wrap(ch.BufferedSender, method, submit_factory)

        def send_factory(old):
            def send(channel, message, ready=None):
                probe.local.keys = probe.keys(
                    message, channel.source if channel.source == 0 else channel.destination
                )
                probe.local.edge = (channel.source, channel.destination)
                r = probe.add(
                    "send_channel",
                    keys=probe.local.keys,
                    source=channel.source,
                    destination=channel.destination,
                    gpu_ready=ready,
                )
                try:
                    return old(channel, message, ready)
                finally:
                    r["host_end"] = time.monotonic()
                    probe.local.keys = []

            return send

        self.wrap(ch.TensorChannel, "send", send_factory)

        def recv_factory(old):
            def recv(channel):
                probe.local.keys = []
                probe.local.edge = (channel.source, channel.destination)
                probe.local.recv_posts = []
                r = probe.add("recv_call", source=channel.source, destination=channel.destination)
                received = old(channel)
                keys = probe.keys(
                    received.value, channel.source if channel.source == 0 else channel.destination
                )
                r.update(keys=keys, gpu_ready=received.ready, host_end=time.monotonic())
                for post in probe.local.recv_posts:
                    post["keys"] = keys
                return received

            return recv

        self.wrap(ch.TensorChannel, "recv", recv_factory)

        def post_factory(old):
            def post(ops):
                keys = list(getattr(probe.local, "keys", []))
                edge = getattr(probe.local, "edge", None)
                r = probe.add(
                    "p2p_post",
                    keys=keys,
                    edge=edge,
                    operations=[
                        dict(
                            op=x.op.__name__,
                            peer=x.peer,
                            bytes=x.tensor.numel() * x.tensor.element_size(),
                        )
                        for x in ops
                    ],
                )
                if any("irecv" in x.op.__name__ for x in ops) and hasattr(
                    probe.local, "recv_posts"
                ):
                    probe.local.recv_posts.append(r)
                try:
                    return old(ops)
                finally:
                    r["host_end"] = time.monotonic()

            return post

        self.wrap(dist, "batch_isend_irecv", post_factory)

        def init_factory(old):
            def init(service, *a, **kw):
                old(service, *a, **kw)
                original_put = service.incoming.put

                def put(packet, *args, **kwargs):
                    r = probe.add(
                        "inbox_put",
                        keys=probe.keys(packet.message, packet.owner),
                        gpu_ready=packet.ready,
                        queue=service.incoming.qsize(),
                    )
                    result = original_put(packet, *args, **kwargs)
                    r["host_end"] = time.monotonic()
                    return result

                service.incoming.put = put
                probe.add("service_started", state=probe.state(service))

            return init

        self.wrap(tr._StageService, "__init__", init_factory)

        def next_factory(old):
            def next_batch(service):
                r = probe.add("next_batch", state=probe.state(service))
                result = old(service)
                r.update(
                    host_end=time.monotonic(), keys=probe.keys(result), after=probe.state(service)
                )
                return result

            return next_batch

        self.wrap(tr._StageService, "_next_batch", next_factory)

        def process_factory(old):
            def process(service, envelope):
                probe.local.keys = probe.keys(envelope)
                r = probe.add("process_batch", keys=probe.local.keys, state=probe.state(service))
                try:
                    return old(service, envelope)
                finally:
                    r["host_end"] = time.monotonic()
                    probe.local.keys = []

            return process

        self.wrap(tr._StageService, "_process_batch", process_factory)

        def reserve_factory(old):
            def reserve(q, *args, **kwargs):
                r = probe.add(
                    "buffer_reserve",
                    buffer_id=id(q),
                    pending=len(q.pending),
                    capacity=q.capacity,
                    byte_capacity=q.byte_capacity,
                    used_bytes=q.used_bytes,
                    requested_bytes=args[0] if args else 0,
                )
                result = old(q, *args, **kwargs)
                r["host_end"] = time.monotonic()
                return result

            return reserve

        self.wrap(ch.InFlightQueue, "reserve", reserve_factory)

    def save(self):
        torch.cuda.synchronize()
        end_event = torch.cuda.Event(enable_timing=True)
        end_lo = time.monotonic()
        end_event.record()
        end_event.synchronize()
        end_hi = time.monotonic()
        mapped_end = self.host_anchor + self.anchor.elapsed_time(end_event) / 1000
        drift = mapped_end - (end_lo + end_hi) / 2
        for cls, name, old in reversed(self.undo):
            setattr(cls, name, old)
        for r in self.rows:
            for k in ["gpu_start", "gpu_end", "gpu_ready"]:
                if k in r:
                    e = r[k]
                    r[k] = (
                        None if e is None else self.host_anchor + self.anchor.elapsed_time(e) / 1000
                    )
        (self.root / f"gap-rank{self.rank}.json").write_text(
            json.dumps(
                dict(
                    rank=self.rank,
                    anchor_host_lo=self.lo,
                    anchor_host_hi=self.hi,
                    anchor_uncertainty_s=(self.hi - self.lo) / 2,
                    end_anchor_residual_s=drift,
                    end_anchor_bracket_s=end_hi - end_lo,
                    notes="GPU timestamps mapped to shared host monotonic using one bracketed anchor. CUDA events add instrumentation; no hot-path synchronize added. P2P posting is CPU submission, not bytes on wire. recv gpu_ready is actual stream completion event. Keys owner:ticket, each ticket is a single request step. Queues are transition snapshots, not continuous occupancy.",
                    records=self.rows,
                )
            )
        )
