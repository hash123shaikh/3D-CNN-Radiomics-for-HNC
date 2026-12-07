"""Write the experiment grid as job lists (one train.py command line per line), in priority order."""
import sys
phase = sys.argv[1]
TASKS = ['DM', 'LR', 'OS']
V2D = ['m2_masked', 'c_sil2d', 'm3_context', 'c_shuf2d', 'c_norm2d']
V3D = ['m6_whole_ctx', 'c_mask3d', 'm5_prim_ctx', 'm6_whole_mask', 'm5_prim_mask', 'c_shuf3d', 'c_norm3d']


def grid(variants, seeds_cohort=(1, 2, 3), loss='bce', loco=False):
    for v in variants:
        for t in TASKS:
            for s in seeds_cohort:
                yield f'--variant {v} --task {t} --design cohort --fold 0 --seed {s} --loss {loss}'
            for f in range(1, 6):
                yield f'--variant {v} --task {t} --design cv --fold {f} --seed 1 --loss {loss}'
            if loco:
                for f in range(1, 5):
                    yield f'--variant {v} --task {t} --design loco --fold {f} --seed 1 --loss {loss}'


J = {'A': list(grid(V2D)),
     'B': list(grid(V3D, (1, 2))),
     'C': list(grid(['mil'], (1, 2))),
     'D': list(grid(['m2_masked', 'c_sil2d', 'm6_whole_ctx', 'c_mask3d'], (1,), loss='cox')),
     'E': [j for j in grid(['m2_masked', 'm6_whole_ctx', 'c_sil2d'], (), loco=True) if 'loco' in j],
     'U': list(grid(['m2u_masked', 'c_sil2du']))}[phase]   # largest slice of all GTVs (inputs_union2d.py)
print('\n'.join(J))
