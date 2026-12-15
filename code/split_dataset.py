"""Build disjoint, labeled datasets for blocking and pair classification.

Mine training negatives by running the blocker against train S2/S3 only.
Label retrieved pairs against the exact S1-to-target links in that split:
a target owned by another S1 is a known nonmatch, and an unlinked target
is an unlabeled distractor under the competition's ground truth.
Use evaluation for tuning and the derived test split for final measurement.
The competition's original Dataset/test is independent of these splits.
"""

import argparse
import csv
import hashlib
import json
import math
import re
import shutil
import unicodedata
from array import array
from collections import Counter
from contextlib import ExitStack, contextmanager
from pathlib import Path
from uuid import uuid4


FOLDS = ("train", "evaluation", "test")
SOURCE_FIELDS = ("entity_id", "business_name", "business_address", "country")
LABEL_FIELDS = ("source1_entity_id", "matched_entity_ids")
NAME_SEPARATORS = re.compile(r"[\W_]+")
ADDRESS_SEPARATORS = re.compile(r"[^\w/\-]+|_")
AMBIGUOUS = -1
INVALID_ID_CHARACTER = re.compile(r"[\s,]")


@contextmanager
def staging_directory(parent):
    parent = parent.resolve()
    path = parent / f".split-{uuid4().hex}"
    path.mkdir()
    try:
        yield path
    finally:
        if path.exists() and not path.is_symlink() and path.resolve().parent == parent:
            shutil.rmtree(path)


@contextmanager
def table(path, required):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle, delimiter="\t", strict=True)
        header = next(reader, [])
        if len(set(header)) != len(header) or not set(required).issubset(header):
            raise ValueError(f"{path}: expected distinct columns including {', '.join(required)}")
        positions = tuple(header.index(field) for field in required)

        def rows():
            for row in reader:
                if len(row) != len(header):
                    raise ValueError(f"{path}:{reader.line_num}: incorrect number of columns")
                yield row, tuple(row[index] for index in positions)

        yield header, rows()


def check_id(entity_id, prefix):
    if (
        not entity_id.startswith(prefix)
        or len(entity_id) == len(prefix)
        or INVALID_ID_CHARACTER.search(entity_id)
    ):
        raise ValueError(f"Invalid {prefix} record ID {entity_id!r}")


def target_ids(raw_ids):
    if raw_ids:
        yield from raw_ids.split(",")


def normalized_keys(name, address, country):
    country = " ".join(unicodedata.normalize("NFKC", country).casefold().split())
    name = unicodedata.normalize("NFKC", name).casefold().replace("&", " and ")
    name = " ".join(NAME_SEPARATORS.sub(" ", name).split())
    address = unicodedata.normalize("NFKC", address).casefold()
    address = " ".join(ADDRESS_SEPARATORS.sub(" ", address).split())
    return country, name, address


def profile_key(country, name, address):
    return hashlib.blake2b(
        "\0".join((country, name, address)).encode("utf-8"), digest_size=16
    ).digest()


class Groups:
    """Union-find over S1 owners. Size is measured in S1 records."""

    def __init__(self, count):
        self.parents = array("i", range(count))
        self.sizes = array("i", [1]) * count

    def root(self, index):
        while self.parents[index] != index:
            self.parents[index] = self.parents[self.parents[index]]
            index = self.parents[index]
        return index

    def join(self, left, right, limit=None):
        left, right = self.root(left), self.root(right)
        if left == right:
            return True
        total = self.sizes[left] + self.sizes[right]
        if limit is not None and total > limit:
            return False
        if self.sizes[left] < self.sizes[right]:
            left, right = right, left
        self.parents[right] = left
        self.sizes[left] = total
        return True


def load_labels(path):
    anchors, owners = {}, {}
    with table(path, LABEL_FIELDS) as (_, rows):
        for _, (anchor_id, matches) in rows:
            check_id(anchor_id, "S1-")
            if anchor_id in anchors:
                raise ValueError(f"Duplicate ground-truth anchor {anchor_id}")
            owner = anchors[anchor_id] = len(anchors)
            for target_id in target_ids(matches):
                prefix = target_id[:3]
                if prefix not in ("S2-", "S3-"):
                    raise ValueError(f"Invalid target ID {target_id!r} for {anchor_id}")
                check_id(target_id, prefix)
                if target_id in owners:
                    raise ValueError(f"Repeated ground-truth target {target_id}")
                owners[target_id] = owner
    if not anchors:
        raise ValueError("Ground truth has no S1 anchors")
    return anchors, owners


class SplitAssigner:
    def __init__(self, ratios, seed):
        self.cutoffs = (ratios[0], ratios[0] + ratios[1])
        self.key = hashlib.sha256(str(seed).encode()).digest()

    def __call__(self, kind, value):
        digest = hashlib.blake2b(value, key=self.key, person=kind, digest_size=8).digest()
        fraction = int.from_bytes(digest, "big") / (1 << 64)
        if fraction < self.cutoffs[0]:
            return 0
        return 1 if fraction < self.cutoffs[1] else 2


def source_path(directory, number):
    return directory / f"train_source{number}.tsv"


def find_groups(directory, anchors, owners, name_group_limit):
    groups = Groups(len(anchors))
    profiles, names, addresses = {}, {}, {}

    for number in (1, 2, 3):
        print(f"Scanning Source {number} for related labeled records", flush=True)
        lookup = anchors if number == 1 else owners
        with table(source_path(directory, number), SOURCE_FIELDS) as (_, rows):
            for _, (entity_id, name, address, country) in rows:
                owner = lookup.get(entity_id)
                if owner is None:
                    if number == 1:
                        raise ValueError(f"Source 1 record {entity_id} has no ground-truth row")
                    continue
                country, name, address = normalized_keys(name, address, country)
                if name and address:
                    key = profile_key(country, name, address)
                    groups.join(profiles.setdefault(key, owner), owner)
                if name:
                    key = (country, name)
                    first = names.setdefault(key, owner) if number == 1 else names.get(key, AMBIGUOUS)
                    if first != AMBIGUOUS and not groups.join(first, owner, name_group_limit):
                        names[key] = AMBIGUOUS
                if number == 1 and address:
                    key = (country, address)
                    if addresses.setdefault(key, owner) != owner:
                        addresses[key] = AMBIGUOUS
    return groups, profiles, names, addresses


def output_writers(stack, destination, suffix, header):
    writers = []
    for fold in FOLDS:
        path = destination / fold / f"{fold}_{suffix}.tsv"
        handle = stack.enter_context(path.open("w", encoding="utf-8", newline=""))
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(header)
        writers.append(writer)
    return writers


def route_sources(directory, destination, anchors, owners, related, assign):
    groups, profiles, names, addresses = related
    root_fold = bytearray(len(anchors))
    for entity_id, index in anchors.items():
        if groups.parents[index] == index:
            root_fold[index] = assign(b"anchor", entity_id.encode())

    def fold_of(owner):
        return root_fold[groups.root(owner)]

    def distractor_fold(entity_id, country, name, address):
        key = profile_key(country, name, address) if name and address else None
        if key is not None and key in profiles:
            return fold_of(profiles[key]), "exact_profile"
        name_hint = names.get((country, name), AMBIGUOUS)
        address_hint = addresses.get((country, address), AMBIGUOUS)
        if name_hint != AMBIGUOUS and address_hint != AMBIGUOUS:
            if fold_of(name_hint) != fold_of(address_hint):
                value = key if key is not None else entity_id.encode()
                return assign(b"distractor", value), "conflicting_hints"
        if name_hint != AMBIGUOUS:
            return fold_of(name_hint), "same_name"
        if address_hint != AMBIGUOUS:
            return fold_of(address_hint), "same_address"
        value = key if key is not None else entity_id.encode()
        return assign(b"distractor", value), "seeded"

    counts = {fold: Counter() for fold in FOLDS}
    country_counts = {fold: {f"S{n}": Counter() for n in (1, 2, 3)} for fold in FOLDS}
    distractors = {fold: Counter() for fold in FOLDS}
    seen_links = 0
    for number in (1, 2, 3):
        source = f"S{number}"
        prefix = f"{source}-"
        seen = set()
        print(f"Writing partitioned Source {number}", flush=True)
        path = source_path(directory, number)
        lookup = anchors if number == 1 else owners
        with ExitStack() as stack:
            header, rows = stack.enter_context(table(path, SOURCE_FIELDS))
            writers = output_writers(stack, destination, f"source{number}", header)
            for row, (entity_id, name, address, country) in rows:
                check_id(entity_id, prefix)
                if entity_id in seen:
                    raise ValueError(f"Duplicate source record {entity_id} in {path}")
                seen.add(entity_id)
                owner = lookup.get(entity_id)
                if owner is not None:
                    fold_index = fold_of(owner)
                    if number != 1:
                        seen_links += 1
                elif number == 1:
                    raise ValueError(f"Source 1 record {entity_id} has no ground-truth row")
                else:
                    keys = normalized_keys(name, address, country)
                    fold_index, method = distractor_fold(entity_id, *keys)
                    distractors[FOLDS[fold_index]][method] += 1
                fold = FOLDS[fold_index]
                counts[fold][source] += 1
                country_counts[fold][source][country] += 1
                writers[fold_index].writerow(row)
        if number == 1 and len(seen) != len(anchors):
            raise ValueError(f"{len(anchors) - len(seen)} ground-truth S1 IDs missing from {path}")

    if seen_links != len(owners):
        raise ValueError(f"{len(owners) - seen_links} labeled target IDs missing from source files")
    return fold_of, counts, country_counts, distractors


def write_labels(path, destination, anchors, fold_of):
    histograms = {fold: Counter() for fold in FOLDS}
    with ExitStack() as stack:
        header, rows = stack.enter_context(table(path, LABEL_FIELDS))
        writers = output_writers(stack, destination, "ground_truth", header)
        for row, (anchor_id, matches) in rows:
            index = fold_of(anchors[anchor_id])
            histograms[FOLDS[index]][sum(1 for _ in target_ids(matches))] += 1
            writers[index].writerow(row)
    return histograms


def split_dataset(input_dir, output_dir, ratios=(0.8, 0.1, 0.1), seed=42, name_group_limit=256):
    """Split official training TSVs into three self-contained labeled corpora."""
    input_dir, output_dir = Path(input_dir).resolve(), Path(output_dir).resolve()
    if (
        len(ratios) != len(FOLDS)
        or not all(math.isfinite(r) and 0 <= r <= 1 for r in ratios)
        or not math.isclose(sum(ratios), 1.0, rel_tol=0, abs_tol=1e-9)
    ):
        raise ValueError("Provide three nonnegative ratios that sum to 1")
    if name_group_limit < 1:
        raise ValueError("The name-group limit must be at least 1")
    if output_dir.exists():
        raise FileExistsError(f"Output already exists: {output_dir}")

    label_path = input_dir / "train_ground_truth.tsv"
    print("Loading ground-truth ownership", flush=True)
    anchors, owners = load_labels(label_path)
    related = find_groups(input_dir, anchors, owners, name_group_limit)
    assign = SplitAssigner(ratios, seed)

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with staging_directory(output_dir.parent) as staging:
        for fold in FOLDS:
            (staging / fold).mkdir(parents=True)
        fold_of, counts, country_counts, distractors = route_sources(
            input_dir, staging, anchors, owners, related, assign
        )
        histograms = write_labels(label_path, staging, anchors, fold_of)
        groups = related[0]
        manifest = {
            "input_directory": str(input_dir),
            "seed": seed,
            "requested_ratios": dict(zip(FOLDS, ratios)),
            "name_group_limit": name_group_limit,
            "largest_group_source1_records": max(groups.sizes),
            "labeled_links": len(owners),
            "splits": {
                fold: {
                    "records": counts[fold],
                    "countries_by_source": country_counts[fold],
                    "matches_per_source1": dict(sorted(histograms[fold].items())),
                    "distractor_assignment": distractors[fold],
                }
                for fold in FOLDS
            },
        }
        with (staging / "manifest.json").open("w", encoding="utf-8") as handle:
            json.dump(manifest, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
        staging.rename(output_dir)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input-dir", type=Path, default=Path("Dataset/train"))
    parser.add_argument("--output-dir", type=Path, default=Path("Dataset/splits"))
    parser.add_argument("--ratios", nargs=3, type=float, default=(0.8, 0.1, 0.1),
                        metavar=("TRAIN", "EVAL", "TEST"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--name-group-limit", type=int, default=256,
                        help="Cap on S1 anchors joined by a shared normalized name")
    args = parser.parse_args()
    try:
        result = split_dataset(args.input_dir, args.output_dir, args.ratios, args.seed,
                               args.name_group_limit)
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(1, f"Split failed: {error}\n")
    for fold, stats in result["splits"].items():
        print(f"{fold}: {dict(stats['records'])}")
    print(f"Wrote splits to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()

