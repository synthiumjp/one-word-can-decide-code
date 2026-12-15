"""
Download AO-CHILDES (Age-Ordered CHILDES) dataset.

AO-CHILDES is a preprocessed version of CHILDES (Child Language Data Exchange System)
ordered by child age, used by BabyBERTa and related work on developmentally plausible
language models.

This script uses the AOCHILDES API to download and prepare the data.

References:
- Huebner et al. (2021) "BabyBERTa: Learning More Grammar With Small-Scale Child-Directed Language"
- MacWhinney (2000) "The CHILDES Project: Tools for Analyzing Talk"
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path


def clone_aochildes_api(data_dir: Path) -> bool:
    """Clone the AOCHILDES API repository."""
    raw_dir = data_dir / "raw"
    api_dir = raw_dir / "AOCHILDES"

    if api_dir.exists():
        print(f"AOCHILDES API already exists at {api_dir}")
        return True

    raw_dir.mkdir(parents=True, exist_ok=True)

    print(f"Cloning AOCHILDES API repository to {api_dir}...")
    try:
        result = subprocess.run(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "https://github.com/UIUCLearningLanguageLab/AOCHILDES",
                str(api_dir),
            ],
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            print(f"Git clone failed: {result.stderr}")
            return False
        print("Successfully cloned AOCHILDES API")
        return True
    except FileNotFoundError:
        print("Git not found. Please install git.")
        return False


def generate_ao_childes_data(data_dir: Path) -> bool:
    """Use AOCHILDES API to generate the dataset."""
    api_dir = data_dir / "raw" / "AOCHILDES"
    output_file = data_dir / "raw" / "ao-childes.txt"

    if output_file.exists():
        print(f"AO-CHILDES data already exists at {output_file}")
        return True

    print("Generating AO-CHILDES data using the API...")

    # Add the API to path and generate data
    script = f"""
import sys
sys.path.insert(0, '{api_dir}')

try:
    from aochildes.dataset import AOChildesDataSet

    # Initialize the dataset (this downloads and caches CHILDES transcripts)
    print("Initializing AOCHILDES dataset (this may take a while on first run)...")
    dataset = AOChildesDataSet()

    # Get age-ordered transcripts
    print("Extracting age-ordered transcripts...")
    transcripts = dataset.get_transcripts()

    # Write to output file
    output_path = '{output_file}'
    with open(output_path, 'w', encoding='utf-8') as f:
        for transcript in transcripts:
            # Each transcript is a list of utterances
            for utterance in transcript:
                f.write(utterance + '\\n')

    print(f"Wrote data to {{output_path}}")

except ImportError as e:
    print(f"Failed to import AOCHILDES: {{e}}")
    print("Installing AOCHILDES dependencies...")
    import subprocess
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-e', '{api_dir}'])
    print("Please re-run the download script")
    sys.exit(1)
except Exception as e:
    print(f"Error generating data: {{e}}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
"""

    try:
        result = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            timeout=600,  # 10 minute timeout
        )
        print(result.stdout)
        if result.stderr:
            print(result.stderr)
        if result.returncode != 0:
            return False
        return True
    except subprocess.TimeoutExpired:
        print("Timeout while generating AO-CHILDES data")
        return False
    except Exception as e:
        print(f"Error: {e}")
        return False


def validate_ao_childes(data_dir: Path) -> dict:
    """Validate the AO-CHILDES data."""
    stats = {
        "valid": False,
        "word_count": 0,
        "line_count": 0,
        "file_size_mb": 0,
    }

    # Check for data file
    data_file = data_dir / "raw" / "ao-childes.txt"
    if not data_file.exists():
        # Also check in AOCHILDES directory
        api_dir = data_dir / "raw" / "AOCHILDES"
        data_files = list(api_dir.glob("**/*.txt"))
        if data_files:
            data_file = max(data_files, key=lambda f: f.stat().st_size)
        else:
            print("No AO-CHILDES data file found")
            return stats

    print(f"Validating {data_file}...")

    # Count words and lines
    word_count = 0
    line_count = 0
    with open(data_file, "r", encoding="utf-8") as f:
        for line in f:
            line_count += 1
            word_count += len(line.split())

    file_size_mb = data_file.stat().st_size / (1024 * 1024)

    stats["word_count"] = word_count
    stats["line_count"] = line_count
    stats["file_size_mb"] = file_size_mb
    stats["main_file"] = str(data_file)

    # Validation criteria: ~5M words expected
    if 4_000_000 <= word_count <= 6_000_000:
        stats["valid"] = True
        print("Validation PASSED:")
    elif word_count > 0:
        stats["valid"] = True  # Accept smaller datasets with warning
        print("Validation WARNING - different word count than expected:")
    else:
        print("Validation FAILED:")

    print(f"  Words: {word_count:,}")
    print(f"  Lines: {line_count:,}")
    print(f"  Size: {file_size_mb:.2f} MB")

    return stats


def clone_babyberta(data_dir: Path) -> bool:
    """Clone the BabyBERTa repository for reference."""
    external_dir = data_dir.parent / "external"
    babyberta_dir = external_dir / "BabyBERTa"

    if babyberta_dir.exists():
        print(f"BabyBERTa already exists at {babyberta_dir}")
        return True

    external_dir.mkdir(parents=True, exist_ok=True)

    print(f"Cloning BabyBERTa repository to {babyberta_dir}...")
    try:
        result = subprocess.run(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "https://github.com/phueb/BabyBERTa",
                str(babyberta_dir),
            ],
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            print(f"Git clone failed: {result.stderr}")
            return False
        print("Successfully cloned BabyBERTa")
        return True
    except FileNotFoundError:
        print("Git not found.")
        return False


def download_zorro(data_dir: Path) -> bool:
    """Download the Zorro evaluation benchmark."""
    zorro_dir = data_dir / "zorro"
    zorro_local = zorro_dir / "Zorro"

    if zorro_local.exists():
        print(f"Zorro already exists at {zorro_local}")
        return True

    zorro_dir.mkdir(parents=True, exist_ok=True)

    print(f"Cloning Zorro benchmark to {zorro_local}...")
    try:
        result = subprocess.run(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "https://github.com/phueb/Zorro",
                str(zorro_local),
            ],
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            print(f"Git clone failed: {result.stderr}")
            return False
        print("Successfully cloned Zorro")
        return True
    except FileNotFoundError:
        print("Git not found.")
        return False


def main():
    """Main download function."""
    # Determine data directory
    if len(sys.argv) > 1:
        data_dir = Path(sys.argv[1])
    else:
        # Default to project data directory
        script_dir = Path(__file__).parent
        data_dir = script_dir.parent.parent / "data"

    data_dir = data_dir.resolve()
    print(f"Data directory: {data_dir}")

    # Create directories
    data_dir.mkdir(parents=True, exist_ok=True)

    success = True

    # Clone AOCHILDES API
    print("\n" + "=" * 60)
    print("Step 1: Cloning AOCHILDES API...")
    print("=" * 60)
    if not clone_aochildes_api(data_dir):
        print("Failed to clone AOCHILDES API")
        success = False

    # Generate AO-CHILDES data
    print("\n" + "=" * 60)
    print("Step 2: Generating AO-CHILDES data...")
    print("=" * 60)
    if not generate_ao_childes_data(data_dir):
        print("Failed to generate AO-CHILDES data")
        print("You may need to run this step manually or use pre-existing data")
        success = False

    # Validate
    print("\n" + "=" * 60)
    print("Step 3: Validating AO-CHILDES...")
    print("=" * 60)
    stats = validate_ao_childes(data_dir)

    # Clone BabyBERTa
    print("\n" + "=" * 60)
    print("Step 4: Cloning BabyBERTa repository...")
    print("=" * 60)
    if not clone_babyberta(data_dir):
        print("Failed to clone BabyBERTa")
        success = False

    # Download Zorro
    print("\n" + "=" * 60)
    print("Step 5: Downloading Zorro benchmark...")
    print("=" * 60)
    if not download_zorro(data_dir):
        print("Failed to download Zorro")
        success = False

    print("\n" + "=" * 60)
    print("Download Summary")
    print("=" * 60)
    print(f"\nData location: {data_dir}")
    print(f"AOCHILDES API: {data_dir / 'raw' / 'AOCHILDES'}")
    print(f"BabyBERTa: {data_dir.parent / 'external' / 'BabyBERTa'}")
    print(f"Zorro: {data_dir / 'zorro' / 'Zorro'}")

    if stats.get("main_file"):
        print(f"\nAO-CHILDES data: {stats['main_file']}")
        print(f"  Words: {stats['word_count']:,}")

    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
