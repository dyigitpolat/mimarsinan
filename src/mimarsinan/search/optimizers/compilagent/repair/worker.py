"""Former entry point of the repair checker, kept while runs started before the move finish (moved to
``mimarsinan.certification.repair.worker``)."""

import sys

from mimarsinan.certification.repair.worker import main

if __name__ == "__main__":
    sys.exit(main())
