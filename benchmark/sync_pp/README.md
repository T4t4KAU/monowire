# H3 benchmark with Wan-style request-level pipeline parallelism

One physical batch owns the DiT pipeline for its entire timestep loop. Each GPU runs its contiguous H3 block range once per batch and timestep. The last GPU runs the output head and native video/audio solvers. Updated latents return to GPU 0 for the next input or final decode. Stage transfers use PyTorch device copies in a single process. The checkpoint, encoder, solvers, codecs and attention are MiniMax-H3; timings measure this implementation of the Wan scheduling policy.

From the repository root:

```bash
PYTHONPATH=src:third_party/vllm-omni python -m benchmark.sync_pp.run \
  --model /models/MiniMax-H3/FL2VA --workload /data/workload.json \
  --layers 6 7 6 7 6 6 6 6 --batch-size 1 --output /results/wan-style.json
```

The default physical batch size is one. A larger limit coalesces adjacent requests with the same frame count, canvas and number of steps. H3 packs their hidden rows for a single block invocation with separate attention boundaries. Output projection and native solver state remain request-local. The report records the actual request IDs of every physical batch. The old cohort size measured in-flight single-request microbatches and has been removed.

For the 128-request workload, prepare inputs with `python -m benchmark.sync_pp.experiment128 inputs128` and run `bash benchmark/sync_pp/run128.sh MODEL inputs128/requests.json RESULTS [BATCH_SIZE]`. The launcher writes clean and profiled timings. Inspect the per-device kernel/copy lanes under the batch NVTX ranges and use `batch-gaps.csv` for GPU activity gaps. Per-step and stage NVTX ranges mark host submission. The benchmark synchronizes all stages at batch timing boundaries and includes tail state preparation, transfers and updates in `dit_seconds`. Historical cohort-wave figures use a different schedule.

CPU tests: `python -m unittest benchmark.sync_pp.test_schedule`.
