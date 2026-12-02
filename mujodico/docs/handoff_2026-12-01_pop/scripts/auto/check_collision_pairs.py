"""Check active MJX geom pairs in the LP and polishing task models."""
import argparse

from mujodico.mjx._src import collision_driver
from mujodico.mjx._src.types import GeomType

from scene import load_task


APPROVED = {
    (GeomType.CAPSULE, GeomType.CAPSULE),
    (GeomType.PLANE, GeomType.CAPSULE),
    (GeomType.PLANE, GeomType.CYLINDER),
    (GeomType.PLANE, GeomType.ELLIPSOID),
    (GeomType.PLANE, GeomType.SPHERE),
    (GeomType.SPHERE, GeomType.BOX),
    (GeomType.SPHERE, GeomType.CAPSULE),
    (GeomType.SPHERE, GeomType.CYLINDER),
    (GeomType.SPHERE, GeomType.SPHERE),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks", nargs="+", metavar="TASK[:SEED]")
    args = parser.parse_args()
    needs_review = False
    for spec in args.tasks:
        name, _, seed = spec.partition(":")
        model = load_task(name, int(seed or 0)).model
        import table_contacts  # loaded by the benchmark model factory

        pairs = list(collision_driver.geom_pairs(model))
        unknown = []
        for a, b, _ in pairs:
            kinds = GeomType(model.geom_type[a]), GeomType(model.geom_type[b])
            # The benchmark installs a fixed eight-corner plane–box detector.
            if (kinds == (GeomType.PLANE, GeomType.BOX)
                    and table_contacts.corner_detector is not None
                    and collision_driver._COLLISION_FUNC.get(kinds) is table_contacts.corner_detector):
                continue
            if kinds not in APPROVED:
                left = model.geom(a).name or f"geom {a}"
                right = model.geom(b).name or f"geom {b}"
                unknown.append(f"{left} ({kinds[0].name}) / {right} ({kinds[1].name})")
        print(f"{spec}: {len(pairs)} candidate pairs, {len(unknown)} needing review")
        for pair in unknown:
            print(f"  {pair}")
        needs_review |= bool(unknown)
    return int(needs_review)


if __name__ == "__main__":
    raise SystemExit(main())
