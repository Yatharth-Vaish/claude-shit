import sys
from .cli import main

if __name__ == "__main__":                                  # guard: render workers re-import this module
    sys.exit(main())
