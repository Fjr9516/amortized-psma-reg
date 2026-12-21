"""PSMAReg challenge interface for psmareg-register.

    entrypoint.py FIXED_CT FIXED_PET MOVING_CT MOVING_PET OUTPUT_FIELD [psmareg-register options]

The PET images are accepted for compatibility with the challenge interface but not used.
Extra options (e.g. --seed, --device, --moved-ct) are passed on to psmareg-register.
The weights default to /app/model.pt (the image); set PSMAREG_MODEL to use another file.
"""

import os
import sys

from psmareg.register import main

MODEL = os.environ.get("PSMAREG_MODEL", "/app/model.pt")

if __name__ == "__main__":
    args = sys.argv[1:]
    if len(args) < 5 or args[0] in ("-h", "--help"):
        sys.exit(__doc__)
    fixed_ct, _fixed_pet, moving_ct, _moving_pet, output = args[:5]
    main([fixed_ct, moving_ct, output, "--model", MODEL, *args[5:]])
