"""Moved to random_goop/RandomGOOP_plotting.py. This file keeps the old path working."""

import pathlib
import runpy

if __name__ == "__main__":
    runpy.run_path(str(pathlib.Path(__file__).parent / "random_goop" / "RandomGOOP_plotting.py"), run_name="__main__")
