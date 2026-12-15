"""Download the public dataset from Drive or validate an existing copy."""

import argparse
import csv
import sys
from pathlib import Path
from urllib.parse import urlparse


DEFAULT_LINKS = Path(__file__).resolve().parents[1] / "driveLink.txt"
TRAIN_HEADERS = {
    **{f"train_source{n}.tsv": {"entity_id", "business_name", "business_address", "country"}
       for n in (1, 2, 3)},
    "train_ground_truth.tsv": {"source1_entity_id", "matched_entity_ids"},
}


def dataset_link(path=DEFAULT_LINKS):
    with path.open(encoding="utf-8-sig") as stream:
        entries = dict(line.strip().partition(" : ")[::2] for line in stream if " : " in line)
    link = entries.get("Dataset") or entries.get("Dataset_Id")
    if not link:
        raise ValueError(f"No Dataset URL or Dataset_Id in {path}")
    return link


def drive_url(value, folder=False):
    parsed = urlparse(value)
    if parsed.scheme:
        if parsed.scheme != "https" or parsed.hostname != "drive.google.com":
            raise ValueError("Expected an HTTPS drive.google.com link")
        return value
    if folder:
        return f"https://drive.google.com/drive/folders/{value}"
    return f"https://drive.google.com/uc?id={value}"


def mount_file(file_id, output="driveFile"):
    import gdown

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    downloaded = gdown.download(url=drive_url(file_id), output=str(output), quiet=False)
    if not downloaded:
        raise RuntimeError("Drive file download returned no file")
    return downloaded


def mount_folder(folder_id, output="driveDownloaded_folder"):
    import gdown

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    downloaded = gdown.download_folder(
        url=drive_url(folder_id, folder=True), output=str(output), quiet=False
    )
    if not downloaded:
        raise RuntimeError("Drive folder download returned no files")
    return downloaded


def find_training_directory(root):
    root = Path(root).resolve()
    def has_training_files(directory):
        for name, required in TRAIN_HEADERS.items():
            path = directory / name
            if not path.is_file():
                return False
            with path.open(encoding="utf-8-sig", newline="") as stream:
                reader = csv.reader(stream, delimiter="\t")
                if not required.issubset(next(reader, [])) or not next(reader, []):
                    return False
        return True

    for directory in (root, root / "train"):
        if has_training_files(directory):
            return directory
    matches = [path.parent for path in root.rglob("train_ground_truth.tsv")
               if has_training_files(path.parent)]
    if len(matches) != 1:
        raise ValueError(f"Expected one directory with the four training TSVs in {root}; found {len(matches)}")
    return matches[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", nargs="?", help="Drive folder URL or ID; defaults to Dataset in driveLink.txt")
    parser.add_argument("output", nargs="?", help="Destination (defaults to Dataset for a folder)")
    parser.add_argument("--output-dir", help="Folder destination when using the default Drive link")
    parser.add_argument("--links", type=Path, default=DEFAULT_LINKS)
    parser.add_argument("--file", action="store_true", help="Download a single file")
    parser.add_argument("--verify-dataset", action="store_true", help="Check and print the downloaded training path")
    parser.add_argument("--verify-only", action="store_true", help="Check an existing directory passed as source")
    args = parser.parse_args()
    if args.verify_only and (not args.source or args.file or args.output or args.output_dir):
        parser.error("--verify-only takes exactly one existing directory")
    if args.file and (not args.source or args.verify_dataset):
        parser.error("--file requires a source and works with single-file downloads")
    if args.output_dir and (args.output or args.file):
        parser.error("--output-dir is an alternative to the positional folder destination")
    try:
        if args.verify_only:
            print(find_training_directory(args.source))
        elif args.file:
            print(mount_file(args.source, args.output or "driveFile"))
        else:
            output = args.output_dir or args.output or "Dataset"
            files = mount_folder(args.source or dataset_link(args.links), output)
            print(f"Downloaded {len(files)} files into {Path(output).resolve()}")
            if args.verify_dataset or not args.source:
                print(find_training_directory(output))
    except Exception as error:
        print(f"Drive setup failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
