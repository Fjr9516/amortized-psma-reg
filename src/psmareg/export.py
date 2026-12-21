"""Export a training checkpoint as a slim release file (weights + architecture, no optimizer state).

    python -m psmareg.export runs/abl3_les1_fu/checkpoints/epoch=00299.ckpt psmareg_ablation_heldout.pt
"""

import argparse
import hashlib

from .model import load_pretrained, save_pretrained


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint")
    p.add_argument("output")
    args = p.parse_args(argv)
    save_pretrained(load_pretrained(args.checkpoint), args.output, source=str(args.checkpoint))
    with open(args.output, "rb") as f:
        print(f"wrote {args.output}  sha256 {hashlib.sha256(f.read()).hexdigest()}")


if __name__ == "__main__":
    main()
