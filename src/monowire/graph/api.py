"""Public entry point for finite XML jobs."""


def submit_graph(engine, xml, *, output_dir=None, trace_nvtx=False):
    """Collective call. Rank zero returns the path to the job result manifest."""
    from ..models.h3.graph_execution import execute_graph

    return execute_graph(engine, xml, output_dir=output_dir, trace_nvtx=trace_nvtx)
