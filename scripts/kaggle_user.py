"""The account the CLI is really logged in as (kaggle.json on this machine names a different, unused account)."""
import re
import subprocess


def user():
    out = subprocess.run(["kaggle", "config", "view"], capture_output=True, text=True, check=True).stdout
    return re.search(r"username: (\S+)", out).group(1)


if __name__ == "__main__":
    print(user())
