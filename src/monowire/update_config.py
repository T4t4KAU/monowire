"""Shared CLI switches; old invocations retain ingress/reference behavior."""


def add_update_arguments(parser):
    parser.add_argument("--update-location", choices=("ingress", "tail"), default="ingress")
    parser.add_argument("--update-kernel", choices=("reference", "fused"), default="reference")
    for name in ("gpu", "cpu", "pinned"):
        parser.add_argument(
            f"--state-{name}-bytes",
            type=int,
            help=f"Per-rank request-state {name} budget; required for tail updates",
        )


def update_options(options):
    return {
        name: getattr(options, name, default)
        for name, default in (
            ("update_location", "ingress"),
            ("update_kernel", "reference"),
            ("state_gpu_bytes", None),
            ("state_cpu_bytes", None),
            ("state_pinned_bytes", None),
        )
    }
