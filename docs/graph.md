# MonoWire Graph

On the submission host, import `parse_graph` from `monowire.graph` to load a job from XML. Parsing and simulation use only the Python standard library. The parser records media references and leaves the files on disk. To inspect a job and simulate it from the repository root, run

```sh
PYTHONPATH=src python3 -m monowire.graph job.xml --simulate
```

`parse_graph(path)` returns a `ResourceGraph` with the task and external resource declarations. Its `inspect()` method reports the number of initially ready tasks, the number of dependency bindings, and the topological waves, assuming all external resources are available. The waves describe the graph structure. At runtime, each task enters the ready pool as soon as its own inputs are available. The `--simulate` option claims tasks and publishes symbolic output handles until the graph completes.

## Generic XML graphs

```xml
<graph version="1">
  <resource id="condition" type="embedding"/>
  <node id="w1" op="denoise">
    <input name="conditioning" type="embedding"/>
    <output name="latent" type="av"/>
  </node>
  <node id="w2" op="denoise">
    <input name="conditioning" type="embedding"/>
    <input name="history" type="av"/>
    <output name="latent" type="av"/>
  </node>
  <edge from="condition" to="w1.conditioning"/>
  <edge from="condition" to="w2.conditioning"/>
  <edge from="w1.latent" to="w2.history"/>
</graph>
```

Each edge connects an output to an input of the same type. Several nodes can consume one output. A node can have multiple named inputs, each bound to one resource. The caller defines the operation names and supplies workers that implement them. Parsing validates the graph structure.

Create a ready pool with `graph.make_pool({"condition": condition_handle})`, passing a handle for each external resource. Workers use the following operations.

- `pool.claim()` returns the node ID and a mapping from input names to handles.
- `pool.claim(operations={"denoise"})` claims the earliest queued task whose operation matches the filter. It returns a task with `id`, `inputs`, `operation`, and `outputs`. A claim waits when no matching task is ready, raises `TimeoutError` if its timeout expires, and returns `None` once the graph completes.
- `pool.complete("w1", {"w1.latent": latent_handle})` publishes the output handle. Any dependent task whose inputs are now complete enters the ready pool.

## Jingnan workload manifests

```xml
<graph version="1">
  <inputs conditions="pilot/conditions.jsonl" requests="pilot/requests.jsonl"
          dependencies="pilot/dependencies.jsonl" asset_root="."/>
</graph>
```

Manifest mode selects all requests by default. To select a subset, add a `<request id="w1" ref="original-request-id"/>` element for each selected request. Include every upstream request on which the selection depends. Dependencies can come from the JSONL manifest or from an explicit XML edge such as `<edge from="w1.tail_av" to="w2.history_av" overlap_frames="22"/>`. Each node represents one DiT request. Its external condition resource is the static condition produced by the encoder.

To load the existing 2,048-request reference-image workload, use `<inputs workload="benchmark2048/mixed-images.json" asset_root="jingnan_prompt_pack"/>`. The loader preserves request order and candidate seeds. Candidates with the same target ID share a static condition, and the parser checks that their input settings agree. Manifest paths and `asset_root` are relative to the XML file. Media paths are relative to `asset_root`.

## Encoding and job outputs

The first stage encodes every condition in the submitted manifest once per condition ID. It reads media in batches, encodes the media, and temporarily writes the media conditions and prepared Qwen inputs to the job directory. It then runs Qwen in batches. Each participating rank loads its required VAE weights once during the media pass and its Qwen shard once during the Qwen pass. Each pass releases its weights when it finishes.

The CPU registers the encoded condition file under its condition ID. The scheduler handles request selection, shares condition handles across candidates, and tracks dependencies on earlier requests. The first stage cleans up its temporary files. The DiT stage reads the saved conditions and any final latents published by upstream requests.

The job directory retains `results.json`, `_graph/`, and `dit-rank-<rank>.jsonl`. Latent and video output paths in the manifest must be distinct and relative to the job directory.

H3 uses 24 fps. An explicit frame rate must match. Width and height are rounded down to multiples of 32 before comparing continuation windows. Each decoder rank checks its assigned latent files on the CPU, streaming the archive checksums and inspecting the audio/video tensors and decode metadata. Decoding starts after every rank passes this check. Its I/O time is recorded in the separate `graph_validate_latents` phase.

## Execution and Nsight Systems traces

Call `engine.submit_graph(xml)` on each rank to run an H3 manifest job. To profile it with Nsight Systems, collect CUDA and NVTX events and call `engine.submit_graph(xml, trace_nvtx=True)` on each rank.

- Match the `nvtx` field in `dit-rank-*.jsonl` to the range of the same name in Nsight. In each `ingress_compute` event, entries in `requests` and `tickets` correspond by position.
- The `pp_send` and `pp_recv` ranges on the communication threads record the global ranks at both ends of the channel and the tickets for the transfer. When updates run on the tail rank, `channel=state` identifies transfers on the separate ingress-to-tail state channel. Forward activations and feedback use `channel=pipeline`. Match each pair in `owner_tickets` to the ingress rank and its ticket. Each downstream `suffix_compute.routes` entry contains the ingress global rank, ticket, and row count.
- Use the request's `frames`, `text_tokens`, and step index to associate its batch with CUDA kernels. The `wait_input` event measures how long the host waited for input. To measure GPU idle time, use the gaps between kernel, transfer, and communication activity on the device timeline.
- With tail updates enabled, a tail `wait_input` range spans consecutive polls for the same reason. The reason identifies an empty forward queue (`forward_input`), pending activation transfers (`activation_transfer`), an activation awaiting request state (`request_state`), or a full update queue (`tail_capacity`).
