# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import hashlib
import os
import platform
import subprocess
import sys
from pathlib import Path


# TODO: Replace this with hashlib.file_digest when we drop support for Python 3.10.
def get_file_sha256(file_path: str | Path) -> str:
    hash = hashlib.sha256()

    with open(file_path, "rb") as file:
        # Read the file in 64 kB blocks.
        for block in iter(lambda: file.read(65536), b""):
            hash.update(block)

    return hash.hexdigest()


script_directory = Path(__file__).resolve().parent

project_directory = script_directory.parent

# For tracking failures as (test_name, [failed_files]) and successful runs.
failed_tests: list[tuple[str, dict[str, str]]] = []
passed_tests: list[str] = []

for test_directory in script_directory.iterdir():
    if test_directory.is_dir():
        config_file = test_directory / "config.toml"
        hash_files = list(test_directory.glob("SHA256SUMS.*"))

        if config_file.is_file() and hash_files:
            print("#" * 50)
            print(f"Running test {test_directory.name}")
            print("#" * 50)
            print()

            env = os.environ.copy()
            if (
                env.get("GITHUB_ACTIONS") == "true"
                and sys.platform == "linux"
                and platform.machine() == "x86_64"
                and test_directory.name in {"deepseek-v4", "deepseek-v4-ara"}
            ):
                # Keep the FP8 adapter fixtures reproducible across hosted CPU types.
                env.update(
                    ATEN_CPU_CAPABILITY="avx2",
                    ONEDNN_MAX_CPU_ISA="AVX2",
                    MKL_CBWR="COMPATIBLE",
                    OMP_NUM_THREADS="2",
                    MKL_NUM_THREADS="2",
                )

            subprocess.run(
                [
                    "uv",
                    "run",
                    "--project",
                    project_directory,
                    "--directory",
                    test_directory,
                    "heretic",
                ],
                check=True,
                env=env,
            )

            print()

            valid_hashes: dict[str, set[str]] = {}

            for hash_file in hash_files:
                with open(hash_file, "r", encoding="utf-8") as file:
                    for line in file:
                        if line.strip():
                            sha256, filename = line.split()
                            filename = filename.removeprefix("*")

                            if filename not in valid_hashes:
                                valid_hashes[filename] = set()

                            valid_hashes[filename].add(sha256.lower())

            # Track which specific files failed within this test directory.
            failed_files: dict[str, str] = {}
            for filename, hashes in valid_hashes.items():
                sha256 = get_file_sha256(test_directory / "model" / filename)

                if sha256.lower() not in hashes:
                    print(
                        f"Test {test_directory.name} has FAILED!\n"
                        f"Output file {filename} doesn't match any valid hash.\n\n"
                        f"Valid hashes:\n"
                        f"{chr(10).join(hashes)}\n\n"
                        f"Actual hash:\n"
                        f"{sha256}\n"
                    )
                    failed_files[filename] = sha256

            if failed_files:
                failed_tests.append((test_directory.name, failed_files))
            else:
                passed_tests.append(test_directory.name)

if failed_tests:
    print("#" * 50)
    print("Summary of test failures:")
    for test_name, files in failed_tests:
        files_str = ", ".join(files)
        print(f"- {test_name} (failed files: {files_str})")
        # Keep the exact digests visible even when a CI viewer truncates the log.
        for filename, digest in files.items():
            print(f"  {digest} *{filename}")
    print("#" * 50)
    sys.exit("Tests failed.")
else:
    print("All tests passed.")
