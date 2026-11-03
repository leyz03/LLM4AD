"""Build the EoH-S TSP instances (Liu et al., AAAI 2026, github.com/FeiLiu36/EoH-S commit 7d4b1f7) as JSON.

Search set: the 128 clustered training instances (3 or 10 clusters, std 0.03 or 0.07, 10-200 cities)
with their stored LKH tour lengths, read from the four datasets/tsp/*.pkl files with an unpickler that
only rebuilds numpy arrays (the generator module for these clusters is not in the repo).
Test set: uniform instances regenerated as in datasets/tsp/get_instance_testing.py (np.random.seed(2024),
16 per size; the paper reports sizes 50-500, and dropping 1000 leaves the earlier draws unchanged), with
LKH tour lengths from elkai (runs=10, distances x1000 as in the training script).
"""
import argparse
import json
import pickle
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TRAIN_FILES = ['dataset_tsp_3_0.03_32_training.pkl', 'dataset_tsp_3_0.07_32_training.pkl',
               'dataset_tsp_10_0.03_32_training.pkl', 'dataset_tsp_10_0.07_32_training.pkl']
TEST_SIZES = [50, 100, 200, 500]


class NumpyOnly(pickle.Unpickler):
    ALLOWED = {('numpy.core.multiarray', '_reconstruct'), ('numpy._core.multiarray', '_reconstruct'),
               ('numpy', 'ndarray'), ('numpy', 'dtype'),
               ('numpy.core.multiarray', 'scalar'), ('numpy._core.multiarray', 'scalar')}

    def find_class(self, module, name):
        if (module, name) not in self.ALLOWED:
            raise pickle.UnpicklingError(f'blocked {module}.{name}')
        return super().find_class(module, name)


def lkh(coords):
    import elkai
    d = np.linalg.norm(coords[:, None] - coords[None], axis=-1)
    route = elkai.DistanceMatrix((d * 1000).tolist()).solve_tsp(runs=10)
    return float(sum(d[a, b] for a, b in zip(route, route[1:])))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('eohs_repo', type=Path, help='checkout of github.com/FeiLiu36/EoH-S')
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()

    train = []
    for name in TRAIN_FILES:
        for coords, _, length in NumpyOnly(open(args.eohs_repo / 'datasets/tsp' / name, 'rb')).load():
            train.append({'source': name, 'coords': np.asarray(coords, dtype=float).tolist(), 'lkh': float(length)})

    np.random.seed(2024)
    test_coords = [np.random.rand(n, 2) for n in TEST_SIZES for _ in range(16)]
    with Pool(args.workers) as pool:
        lengths = pool.map(lkh, test_coords, chunksize=1)
    test = [{'size': len(c), 'coords': c.tolist(), 'lkh': L} for c, L in zip(test_coords, lengths)]

    out = HERE / 'seeds/tsp_eohs.json'
    out.write_text(json.dumps({'source': 'github.com/FeiLiu36/EoH-S@7d4b1f7', 'search': train, 'test': test}))
    print(f'wrote {out}: {len(train)} search, {len(test)} test instances')


if __name__ == '__main__':
    main()
