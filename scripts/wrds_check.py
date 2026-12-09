"""
First WRDS login, then a check that the OptionMetrics tables can be read.

Run it with the separate WRDS environment, because the wrds package needs pandas 2 and the
project runs pandas 3:

    WRDS_USERNAME=<your WRDS username> ~/.venvs/wrds/bin/python scripts/wrds_check.py

The first run asks for your password, sends a Duo push, and offers to save the password in
~/.pgpass (answer y). Later runs ask only for the Duo push. The username has to be given on
every run: the saved password is stored under it, not under your computer's login name.
"""
import os
import re
import sys

import wrds


def main() -> int:
    db = wrds.Connection(wrds_username=os.environ.get("WRDS_USERNAME", ""))
    try:
        if "optionm" not in db.list_libraries():
            print("This account cannot see OptionMetrics (library optionm). "
                  "Ask your library which WRDS databases the subscription covers.")
            return 1
        years = sorted(t for t in db.list_tables("optionm") if re.fullmatch(r"opprcd\d{4}", t))
        if not years:
            print("optionm is visible but has no yearly option price tables (opprcdYYYY).")
            return 1
        db.raw_sql(f"SELECT * FROM optionm.{years[-1]} LIMIT 1")   # proves read access, cheaply
        print(f"OptionMetrics is readable: option prices from {years[0][-4:]} to {years[-1][-4:]}.")
        return 0
    finally:
        db.close()


if __name__ == "__main__":
    sys.exit(main())
