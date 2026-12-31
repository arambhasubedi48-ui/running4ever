"""Bundle reviewable sources and public research summaries. No raw data or models."""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
PATTERNS = (
    "README.md",
    "LEARNING_GUIDE.md",
    "LEARNING_SCHEDULE.md",
    "INTERVIEW_PREPARATION.md",
    "DEVELOPMENT_LOG.md",
    "PROJECT_STATUS.md",
    "UI_DESIGN.md",
    "pytest.ini",
    "main.py",
    "requirements.txt",
    ".gitignore",
    ".streamlit/config.toml",
    "src/**/*.py",
    "experiments/*.py",
    "tests/*.py",
    "scripts/*.py",
    "dashboard/*.py",
    "dashboard/*.css",
    "dashboard/frontend/*.html",
    "dashboard/frontend/*.css",
    "dashboard/frontend/*.js",
    "docs/*.md",
    "docs/print.css",
    "docs/manuscript.md.in",
    "docs/dashboard.png",
    "notebooks/*.ipynb",
    "configs/study.json",
    "configs/vision.json",
    "configs/files.json",
    "configs/c3d_files.json",
    "reports/running4ever.md",
    "reports/running4ever.pdf",
    "reports/results/*.csv",
    "reports/results/run.json",
    "reports/figures/*.png",
    "reports/figures/*.pdf",
)


def main():
    archive = ROOT / "outputs/running4ever-review.zip"
    archive.parent.mkdir(parents=True, exist_ok=True)
    version = 1
    while archive.exists():
        version += 1
        archive = archive.with_name(f"running4ever-review-{version}.zip")
    paths = set()
    for pattern in PATTERNS:
        matched = list(ROOT.glob(pattern))
        if not matched:
            raise FileNotFoundError(pattern)
        for path in matched:
            if (
                path.resolve() != path
                or not path.is_file()
                or path.stat().st_size > 5_000_000
            ):
                raise ValueError(f"Inspect before packaging {path}")
            paths.add(path)
    with ZipFile(archive, "x", compression=ZIP_DEFLATED) as package:
        for path in sorted(paths):
            package.write(path, Path("running4ever") / path.relative_to(ROOT))
    with ZipFile(archive) as package:
        if package.testzip() or len(package.namelist()) != len(paths):
            raise ValueError("Review package verification failed")
    print(
        f"Verified {len(paths)} files in {archive.name} ({archive.stat().st_size:,} bytes)"
    )


if __name__ == "__main__":
    main()
