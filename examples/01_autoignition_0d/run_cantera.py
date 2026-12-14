import json
import numpy as np
from case import arguments, trajectory, provenance

if __name__ == "__main__":
    args, cfg = arguments()
    t, fields = trajectory(cfg)
    np.savez(args.out / "reference.npz", time=t, fields=fields)
    (args.out / "reference.json").write_text(json.dumps(provenance(cfg), indent=2))
    print(f"Saved {len(t)} states to {args.out}")
