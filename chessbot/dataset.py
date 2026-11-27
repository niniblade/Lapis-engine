import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from .encoding import PLANES


class Positions(Dataset):
    """x.u8 (n,18,8,8) boards | y.i32 (n,) move class | v.f4 (n,) value target in [-1,1]."""
    def __init__(self, root="data/processed"):
        root = Path(root)
        n = json.loads((root / "meta.json").read_text())["n"]
        self.x = np.memmap(root / "x.u8", mode="r", dtype=np.uint8, shape=(n, PLANES, 8, 8))
        self.y = np.memmap(root / "y.i32", mode="r", dtype=np.int32, shape=(n,))
        if not (root / "v.f4").exists():
            raise FileNotFoundError(f"{root}/v.f4 missing - re-run preprocess (v2 stores value targets)")
        self.v = np.memmap(root / "v.f4", mode="r", dtype=np.float32, shape=(n,))

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        x = torch.from_numpy(np.array(self.x[i], dtype=np.float32))
        x[17] /= 100.0
        return x, int(self.y[i]), torch.tensor(float(self.v[i]), dtype=torch.float32)
