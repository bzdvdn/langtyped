"""Run the knowledge RAG demo, or the web console with ``--web``."""

from __future__ import annotations

import sys

if __name__ == "__main__":
    args = sys.argv[1:]
    if "--web" in args:
        from .web import main as web_main

        web_main([arg for arg in args if arg != "--web"])
    else:
        from .demo import main

        main()
