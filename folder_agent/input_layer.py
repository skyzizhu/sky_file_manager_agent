#!/usr/bin/env python3

import argparse
import json
import sys
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional


@dataclass
class AgentInput:
    raw_text: str
    normalized_text: str
    cwd: str
    source: str
    session_id: str
    received_at: str
    metadata: Dict[str, str] = field(default_factory=dict)


def normalize_text(text: str) -> str:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return "\n".join(lines)


class InputLayer:
    """Collects a raw user request and turns it into structured agent input."""

    def collect(
        self,
        raw_text: str,
        cwd: Optional[str] = None,
        source: str = "terminal",
        session_id: Optional[str] = None,
        metadata: Optional[Dict[str, str]] = None,
    ) -> AgentInput:
        cleaned = normalize_text(raw_text)
        if not cleaned:
            raise ValueError("User input cannot be empty.")

        return AgentInput(
            raw_text=raw_text,
            normalized_text=cleaned,
            cwd=str(Path(cwd or ".").expanduser().resolve()),
            source=source,
            session_id=session_id or str(uuid.uuid4()),
            received_at=datetime.now(timezone.utc).isoformat(),
            metadata=metadata or {},
        )


def parse_metadata(items: Optional[list]) -> Dict[str, str]:
    data: Dict[str, str] = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"Invalid metadata entry: {item}. Use key=value.")
        key, value = item.split("=", 1)
        data[key] = value
    return data


def read_raw_text(args: argparse.Namespace) -> str:
    if args.stdin:
        return sys.stdin.read()
    if args.text:
        return " ".join(args.text)
    return input("Describe what you want the folder agent to do: ").strip()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Minimal input layer for the folder agent."
    )
    parser.add_argument(
        "text",
        nargs="*",
        help="Natural-language request for the agent. If omitted, you will be prompted.",
    )
    parser.add_argument(
        "--stdin",
        action="store_true",
        help="Read the user request from standard input.",
    )
    parser.add_argument(
        "--cwd",
        default=".",
        help="Working directory for this request. Defaults to the current directory.",
    )
    parser.add_argument(
        "--source",
        default="terminal",
        help="Where the request came from. Defaults to terminal.",
    )
    parser.add_argument(
        "--session-id",
        help="Optional session ID. A UUID will be created if omitted.",
    )
    parser.add_argument(
        "--meta",
        action="append",
        help="Extra metadata in key=value form. Can be repeated.",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    raw_text = read_raw_text(args)
    input_layer = InputLayer()
    agent_input = input_layer.collect(
        raw_text=raw_text,
        cwd=args.cwd,
        source=args.source,
        session_id=args.session_id,
        metadata=parse_metadata(args.meta),
    )
    print(json.dumps(asdict(agent_input), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
