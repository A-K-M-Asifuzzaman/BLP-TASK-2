"""Authenticated username, checked against the one allowed account (see scripts/kaggle_account.py)."""
import kaggle_account


def user():
    return kaggle_account.verify()


if __name__ == "__main__":
    print(user())
