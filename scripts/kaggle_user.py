"""Authenticated username for an explicit account alias (see scripts/kaggle_account.py)."""
import sys

import kaggle_account


def user(alias):
    return kaggle_account.verify(alias)


if __name__ == "__main__":
    print(user(sys.argv[1]))
