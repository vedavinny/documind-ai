#!/usr/bin/env python3
# scripts/ingest.py
# ─────────────────────────────────────────────────────────────────
# CLI tool to pre-load documents into the vector store
# without using the web UI.
#
# Usage:
#   python scripts/ingest.py --file path/to/document.pdf
#   python scripts/ingest.py --dir path/to/folder/   # ingest all PDFs in a folder
# ─────────────────────────────────────────────────────────────────

import argparse
import os
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from backend.rag_pipeline import ingest_file


def ingest_single(filepath: str):
    print(f"\n📄 Ingesting: {filepath}")
    try:
        result = ingest_file(filepath)
        print(f"   ✅ {result['message']}")
        print(f"   📊 Chunks: {result['total_chunks']} | Chars: {result['total_chars']}")
    except Exception as e:
        print(f"   ❌ Failed: {e}")


def ingest_folder(folder: str):
    supported = {".pdf", ".txt", ".md"}
    files = [
        os.path.join(folder, f)
        for f in os.listdir(folder)
        if os.path.splitext(f)[1].lower() in supported
    ]

    if not files:
        print(f"No supported files found in '{folder}'")
        return

    print(f"\n📁 Found {len(files)} file(s) in '{folder}'")
    for f in files:
        ingest_single(f)

    print("\n✅ All done!")


def main():
    parser = argparse.ArgumentParser(description="DocuMind AI — Document Ingestion CLI")
    group  = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--file", help="Path to a single PDF or TXT file")
    group.add_argument("--dir",  help="Path to a folder containing documents")
    args = parser.parse_args()

    if args.file:
        ingest_single(args.file)
    elif args.dir:
        ingest_folder(args.dir)


if __name__ == "__main__":
    main()
