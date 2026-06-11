"""
heavy_vehicle_share_scenarios.py

Generate fleet-composition scenarios with varying proportions
of heavy vehicles.

Vehicles are sampled from predefined light-vehicle and
heavy-vehicle pools according to the specified heavy-vehicle
share. Multiple batches are simulated for each fleet
composition level.

Scenarios:
    0%, 25%, 50%, 75%, and 100% heavy vehicles
"""

import os
import random
import numpy as np
from scenario_common import (
    SCENARIO_ROOT, VEHICLE_LIBRARY, LIGHT_VEHICLES, HEAVY_VEHICLES,
    run_batch, _print_pools,
)

NUM_BATCHES   = 25
FLEET_SIZE    = 8                      # vehicles per batch, matching baseline
HEAVY_SHARES  = [0, 25, 50, 75, 100]   # percent heavy


def sample_fleet(share_pct, size, rng):
    """Draw `size` vehicles with Pr(heavy) = share_pct/100."""
    fleet = []
    for _ in range(size):
        if rng.random() * 100 < share_pct:
            fleet.append(rng.choice(HEAVY_VEHICLES))
        else:
            fleet.append(rng.choice(LIGHT_VEHICLES))
    return fleet


def main():
    print("=" * 65)
    print("  SCENARIO: HEAVY-VEHICLE SHARE")
    print(f"  Heavy pool  : {HEAVY_VEHICLES}")
    print(f"  Light pool  : {LIGHT_VEHICLES}")
    print(f"  Fleet size  : {FLEET_SIZE} per batch")
    print(f"  Shares (%)  : {HEAVY_SHARES}")
    print(f"  Batches     : {NUM_BATCHES} per share")
    _print_pools()
    print("=" * 65)

    total_exp, total_skip = 0, 0

    for share in HEAVY_SHARES:
        out_dir = os.path.join(SCENARIO_ROOT, "heavy_share", f"share_{share:03d}")
        # Per-share RNG so reruns are reproducible per share without
        # collapsing all shares onto the same fleet draws
        rng = random.Random(20260516 + share)

        print(f"\n{'─'*65}")
        print(f"  HEAVY SHARE = {share}%")
        print(f"  Output: {out_dir}")
        print(f"{'─'*65}")

        for b in range(1, NUM_BATCHES + 1):
            fleet = sample_fleet(share, FLEET_SIZE, rng)
            n_heavy = sum(1 for v in fleet if v in HEAVY_VEHICLES)
            label = f"[share={share}%  realised={n_heavy}/{FLEET_SIZE}]"

            # NOTE: with replacement, the same vehicle may appear >once in
            # a fleet — run_batch loops over the list in order, but uses
            # the same SUMO veh_id ("veh0") each call in separate sessions,
            # so duplicates produce distinct files only if filenames differ.
            # We append an instance suffix to keep filenames unique.
            seen = {}
            for vname in fleet:
                seen[vname] = seen.get(vname, 0) + 1

            # Run each unique vehicle as many times as it was drawn, with
            # an instance suffix appended to vehicle_name → filename
            # disambiguation only; physics is identical so this is just
            # repeated sampling, useful for downstream aggregation weights.
            unique_runs = []
            for vname, count in seen.items():
                for k in range(count):
                    unique_runs.append((vname, k))

            # We pass the bare vehicle list to run_batch; it overwrites
            # Excel filenames per vehicle. To allow duplicates we call
            # run_batch once per unique vehicle, with batch_id encoded
            # to include the instance index.
            for inst_idx, (vname, k) in enumerate(unique_runs):
                # encode batch + instance so files don't clash
                composite_batch = b * 100 + inst_idx
                exp, skip = run_batch(
                    composite_batch, [vname], out_dir,
                    pre_step_hook=None,
                    label=f"{label}  inst={inst_idx}"
                )
                total_exp += exp; total_skip += skip

    print(f"\n{'='*65}")
    print(f"  ✅ HEAVY-SHARE SCENARIO COMPLETE")
    print(f"  Exported : {total_exp}   Skipped : {total_skip}")
    print(f"{'='*65}")


if __name__ == "__main__":
    main()