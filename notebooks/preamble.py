# Newer version of notebooks_preamble.py. TODO: refactor existing notebooks to use this.

import os
from pathlib import Path

import dotenv


def prepare_notebook():
    os.chdir(Path(__file__).absolute().parent.parent)
    dotenv.load_dotenv()
    print(os.getcwd())