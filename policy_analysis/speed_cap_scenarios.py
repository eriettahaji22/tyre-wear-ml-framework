"""
speed_cap_scenarios.py

Generate speed-limit scenarios by applying network-wide speed
caps before each simulation run.

For each speed cap in [20, 30, 40, 50] kph:
    - Multiple driver batches are simulated
    - All vehicles are evaluated
    - The speed cap is applied to all eligible network edges

Driver compliance is still drawn from the calibrated speed_factor distribution,
so a "30 kph zone" doesn't mean every driver does exactly 30 — some will
push 35, some will sit at 27, mirroring real-world enforcement.

Outputs are organised by speed-limit scenario.
"""

import os
from scenario_common import (
    SCENARIO_ROOT, VEHICLE_LIBRARY, run_batch,
    apply_speed_limit_to_network, _print_pools,
)

NUM_BATCHES = 25
SPEED_CAPS_KPH = [20, 30, 40, 50]


def main():
    fleet = list(VEHICLE_LIBRARY.keys())

    print("=" * 65)
    print("  SCENARIO: SPEED LIMIT POLICY")
    print(f"  Caps     : {SPEED_CAPS_KPH} kph")
    print(f"  Batches  : {NUM_BATCHES} per cap")
    print(f"  Vehicles : {len(fleet)}")
    print(f"  Total    : {NUM_BATCHES * len(SPEED_CAPS_KPH) * len(fleet)} files")
    _print_pools()
    print("=" * 65)

    total_exp, total_skip = 0, 0

    for cap_kph in SPEED_CAPS_KPH:
        cap_ms  = cap_kph / 3.6
        out_dir = os.path.join(SCENARIO_ROOT, "speed_limit", f"{cap_kph}kph")

        # Closure capturing cap_ms — applied inside every simulation's
        # SUMO session, after traci.start() and before vehicle add
        def hook(cap_ms=cap_ms):
            n = apply_speed_limit_to_network(cap_ms)
            # printed once per simulation; comment out if too noisy
            # print(f"    [capped {n} edges @ {cap_ms*3.6:.0f} kph]")
            return n

        print(f"\n{'─'*65}")
        print(f"  CAP = {cap_kph} kph  ({cap_ms:.2f} m/s)")
        print(f"  Output: {out_dir}")
        print(f"{'─'*65}")

        for b in range(1, NUM_BATCHES + 1):
            exp, skip = run_batch(b, fleet, out_dir,
                                  pre_step_hook=hook,
                                  label=f"[{cap_kph} kph cap]")
            total_exp += exp; total_skip += skip

    print(f"\n{'='*65}")
    print(f"  ✅ SPEED-LIMIT SCENARIO COMPLETE")
    print(f"  Exported : {total_exp}   Skipped : {total_skip}")
    print(f"{'='*65}")


if __name__ == "__main__":
    main()