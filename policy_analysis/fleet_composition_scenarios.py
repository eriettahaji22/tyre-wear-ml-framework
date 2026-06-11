"""
fleet_composition_scenarios.py

Generate fleet-composition scenario datasets by restricting the
available vehicle pool and running repeated traffic simulations.

Scenarios:
- baseline
- sedan_only
- suv_only
- light_only
- heavy_only

Each scenario is simulated using the same routing and driver
generation framework to isolate the effect of fleet composition.
"""

import os
from scenario_common import (
    SCENARIO_ROOT, VEHICLE_LIBRARY,
    SEDAN_VEHICLES, SUV_VEHICLES, LIGHT_VEHICLES, HEAVY_VEHICLES,
    run_batch, _print_pools,
)

NUM_BATCHES = 25

FLEETS = {
    "baseline":   list(VEHICLE_LIBRARY.keys()),
    "sedan_only": SEDAN_VEHICLES,
    "suv_only":   SUV_VEHICLES,
    "light_only": LIGHT_VEHICLES,
    "heavy_only": HEAVY_VEHICLES,
}


def main():
    print("=" * 65)
    print("  SCENARIO: FLEET COMPOSITION")
    print(f"  Batches per fleet : {NUM_BATCHES}")
    _print_pools()
    print()
    for name, fleet in FLEETS.items():
        print(f"    fleet '{name:<12}' = {len(fleet)} vehicles : {fleet}")
    print("=" * 65)

    total_exp, total_skip = 0, 0

    for fleet_name, fleet in FLEETS.items():
        out_dir = os.path.join(SCENARIO_ROOT, "fleet", fleet_name)
        print(f"\n{'─'*65}")
        print(f"  FLEET = {fleet_name}  ({len(fleet)} vehicles)")
        print(f"  Output: {out_dir}")
        print(f"{'─'*65}")

        for b in range(1, NUM_BATCHES + 1):
            exp, skip = run_batch(b, fleet, out_dir,
                                  pre_step_hook=None,
                                  label=f"[fleet={fleet_name}]")
            total_exp += exp; total_skip += skip

    print(f"\n{'='*65}")
    print(f"  ✅ FLEET SCENARIO COMPLETE")
    print(f"  Exported : {total_exp}   Skipped : {total_skip}")
    print(f"{'='*65}")


if __name__ == "__main__":
    main()