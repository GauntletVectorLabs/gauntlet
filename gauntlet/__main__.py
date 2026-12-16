"""`python -m gauntlet` is the same as the `gauntlet` command."""
import sys

from gauntlet.cli import main

if __name__ == "__main__":
    sys.exit(main())
