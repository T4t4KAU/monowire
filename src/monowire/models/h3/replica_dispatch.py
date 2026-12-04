"""Pull CPU conditions on demand from the job leader on a single node."""

import math
import os
import pickle
import socket
import socketserver
import tempfile
import threading
from contextlib import ExitStack, contextmanager
from functools import partial
from pathlib import Path

import torch.distributed as dist


class RequestBroker:
    def __init__(self, encoded):
        self.inputs = encoded
        self.next_index = 0
        self.outputs = {}
        self.owners = {}
        self.pending_ack = set()
        self.error = None
        self.lock = threading.Lock()

    def abort(self, reason):
        with self.lock:
            self.error = self.error or reason

    def dispatch(self, owner, op, value=None):
        with self.lock:
            if self.error:
                raise RuntimeError(self.error)
            if op == "abort":
                self.error = f"rank {owner}: {value}"
                return
            if op == "claim":
                if self.next_index == len(self.inputs):
                    return None
                index = self.next_index
                self.next_index += 1
                self.owners[index] = owner
                self.pending_ack.add(index)
                return index, self.inputs[index]
            index = int(value.request_id if op == "publish" else value)
            if self.owners.get(index) != owner:
                raise ValueError(f"rank {owner} does not own request {index}")
            if op == "ack" and index in self.pending_ack:
                self.inputs[index] = None
                self.pending_ack.remove(index)
            elif op == "publish" and index not in self.pending_ack:
                self.outputs[index] = value
                del self.owners[index]
            else:
                raise ValueError(f"Invalid {op} for request {index}")

    def results(self):
        with self.lock:
            if self.error:
                raise RuntimeError(self.error)
            if self.owners or self.next_index != len(self.inputs):
                raise RuntimeError(f"Incomplete DiT requests; active owners: {self.owners}")
            return [self.outputs[i] for i in range(len(self.inputs))]

    def close(self):
        self.inputs.clear()
        self.outputs.clear()
        self.owners.clear()
        self.pending_ack.clear()


def write(stream, message):
    pickle.dump(message, stream, protocol=pickle.HIGHEST_PROTOCOL)
    stream.flush()


class Handler(socketserver.StreamRequestHandler):
    def setup(self):
        self.timeout = self.server.io_timeout
        super().setup()

    def handle(self):
        broker = self.server.broker
        context = "reading replica message"
        try:
            owner, op, value = pickle.load(self.rfile)
            context = f"rank {owner} {op}"
            timed_claim = getattr(broker, "claim_with_timeout", None)
            if op == "claim" and timed_claim is not None:
                # Leave time for the client to receive the reply and acknowledge it.
                result = timed_claim(owner, min(1.0, self.timeout / 2))
            else:
                result = broker.dispatch(owner, op, value)
            if op == "claim" and result is not None:
                index = result[0]
                context = f"rank {owner} claiming request {index}"
                write(self.wfile, (True, result))
                if pickle.load(self.rfile) != index:
                    raise ValueError("Invalid request acknowledgment")
                broker.dispatch(owner, "ack", index)
                result = None
            write(self.wfile, (True, result))
        except Exception as exc:
            reason = f"{context}: {type(exc).__name__}: {exc}"
            broker.abort(reason)
            try:
                write(self.wfile, (False, reason))
            except OSError:
                pass


def receive(stream):
    ok, result = pickle.load(stream)
    if not ok:
        raise RuntimeError(result)
    return result


def remote(path, timeout, owner, op, value):
    with socket.socket(socket.AF_UNIX) as sock:
        sock.settimeout(timeout)
        sock.connect(path)
        with sock.makefile("rwb") as stream:
            write(stream, (owner, op, value))
            result = receive(stream)
            if op == "claim" and result is not None:
                write(stream, result[0])
                receive(stream)
            return result


class ReplicaClient:
    def __init__(self, owner, broker, path, timeout):
        self.owner = owner
        self.broker = broker
        self.send = broker.dispatch if broker else partial(remote, path, timeout)

    def __call__(self, value):
        op = "claim" if value is None else "publish"
        result = self.send(self.owner, op, value)
        if self.broker and op == "claim" and result is not None:
            self.send(self.owner, "ack", result[0])
        return result

    def abort(self, reason):
        self.send(self.owner, "abort", reason)


@contextmanager
def replica_dispatch(encoded, group, *, broker_factory=RequestBroker):
    with ExitStack() as stack:
        address = [None, None, None]
        broker = None
        if dist.get_rank() == 0:
            try:
                timeout = float(os.environ.get("MONOWIRE_REPLICA_IO_TIMEOUT", "180"))
                if not math.isfinite(timeout) or timeout <= 0:
                    raise ValueError("Replica I/O timeout must be finite and positive")
                address[2] = timeout
                directory = stack.enter_context(tempfile.TemporaryDirectory())
                address[0] = str(Path(directory) / "conditions.sock")
                broker = broker_factory(encoded)
                server_type = (
                    socketserver.UnixStreamServer if broker_factory is RequestBroker
                    else socketserver.ThreadingUnixStreamServer
                )
                stack.callback(broker.close)
                server = stack.enter_context(server_type(address[0], Handler))
                server.broker = broker
                server.io_timeout = timeout
                thread = threading.Thread(target=server.serve_forever, daemon=True)
                thread.start()
                stack.callback(thread.join)
                stack.callback(server.shutdown)
            except Exception as exc:
                address[1] = str(exc)
        dist.broadcast_object_list(address, src=0, group=group)
        if address[1] is not None:
            raise RuntimeError(f"Could not start the DiT request broker: {address[1]}")
        yield ReplicaClient(dist.get_rank(), broker, address[0], address[2]), broker
