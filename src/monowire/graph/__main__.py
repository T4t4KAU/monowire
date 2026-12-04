"""Inspect an XML graph, optionally exercising the ready pool with symbolic handles."""

import argparse
import json
import xml.etree.ElementTree as ET

from .parser import parse_graph


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("xml")
    parser.add_argument("--simulate", action="store_true", help="drain the CPU ready pool")
    args = parser.parse_args()
    try:
        print(json.dumps(parse_graph(args.xml).inspect(simulate=args.simulate), indent=2))
    except (OSError, ValueError, KeyError, TypeError, ET.ParseError) as exc:
        parser.exit(2, f"Invalid graph: {exc}\n")


if __name__ == "__main__":
    main()
