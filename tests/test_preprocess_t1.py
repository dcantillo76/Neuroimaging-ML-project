"""Selection and resume regressions; no MRI libraries or real scans required."""

import argparse
import csv
import importlib.util
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "preprocess_t1.py"
spec = importlib.util.spec_from_file_location("preprocessing", SCRIPT)
preprocessing = importlib.util.module_from_spec(spec)
spec.loader.exec_module(preprocessing)


class PreprocessingTests(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.input = self.root / "raw"
        self.input.mkdir()
        self.output = self.root / "processed"
        self.args = argparse.Namespace(
            input=self.input, output=self.output, dataset="ucla", participants=None,
            exclude_ghosting=False, session=None, run=None, limit=None,
        )

    def scan(self, relative):
        path = self.input / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"fixture: scan planning does not read image contents")
        return path

    def table(self, text):
        (self.input / "participants.tsv").write_text(text)

    def test_subject_folder_matches_classifier_and_diagnosis(self):
        self.scan("sub-001/anat/sub-001_T1w.nii.gz")
        self.table("participant_id\tdiagnosis\nsub-001\tCONTROL\n")
        row, = preprocessing.scan_plan(self.args)
        self.assertEqual(row["processed_path"], str(self.output / "sub-001/t1.nii.gz"))
        self.assertEqual(row["diagnosis"], "CONTROL")

    def test_repeated_sessions_require_selection_even_with_limit(self):
        for session in ("01", "02"):
            self.scan(f"sub-001/ses-{session}/anat/sub-001_ses-{session}_T1w.nii.gz")
        self.args.limit = 1
        with self.assertRaisesRegex(ValueError, "Multiple eligible scans"):
            preprocessing.scan_plan(self.args)
        self.args.session = "02"
        rows = preprocessing.scan_plan(self.args)
        selected = [r for r in rows if r["processing_status"] == "pending"]
        self.assertEqual([r["session_id"] for r in selected], ["02"])
        self.assertIn("session_not_selected", [r["exclusion_reason"] for r in rows])

    def test_repeated_runs_require_explicit_selection(self):
        for run in ("1", "2"):
            self.scan(f"sub-001_run-{run}_T1w.nii.gz")
        with self.assertRaisesRegex(ValueError, "Multiple eligible scans"):
            preprocessing.scan_plan(self.args)
        self.args.run = "2"
        rows = preprocessing.scan_plan(self.args)
        self.assertEqual([r["run_id"] for r in rows if r["processing_status"] == "pending"], ["2"])

    def test_ghosting_exclusions_are_recorded(self):
        for subject in ("001", "002", "003"):
            self.scan(f"sub-{subject}_T1w.nii.gz")
        self.table("participant_id\tT1w\tghost_NoGhost\n"
                   "sub-001\t1\tNo_ghost\nsub-002\t1\tghost\nsub-003\tn/a\tNo_ghost\n")
        self.args.exclude_ghosting = True
        rows = preprocessing.scan_plan(self.args)
        self.assertEqual([r["participant_id"] for r in rows if r["processing_status"] == "pending"], ["sub-001"])
        self.assertEqual(sum(bool(r["exclusion_reason"]) for r in rows), 2)

    def test_participant_table_rejects_duplicate_or_missing_identity(self):
        self.scan("sub-001_T1w.nii.gz")
        self.table("participant_id\tdiagnosis\nsub-001\tCONTROL\nsub-001\tADHD\n")
        with self.assertRaisesRegex(ValueError, "duplicate participant"):
            preprocessing.scan_plan(self.args)
        self.table("participant_id\tdiagnosis\nsub-002\tCONTROL\n")
        with self.assertRaisesRegex(ValueError, "absent from"):
            preprocessing.scan_plan(self.args)

    def test_directory_identity_must_match_filename(self):
        self.scan("sub-002/anat/sub-001_T1w.nii.gz")
        with self.assertRaisesRegex(ValueError, "mismatch"):
            preprocessing.scan_plan(self.args)

    def test_derivatives_are_not_reprocessed_as_raw(self):
        self.scan("sub-001_space-MNI152_desc-preproc_T1w.nii.gz")
        with self.assertRaisesRegex(ValueError, "derivative"):
            preprocessing.scan_plan(self.args)

    def test_pilot_limit_is_documented_and_nii_is_supported(self):
        self.scan("sub-001_T1w.nii")
        self.scan("sub-002_T1w.nii.gz")
        self.args.limit = 1
        rows = preprocessing.scan_plan(self.args)
        self.assertEqual(rows[1]["exclusion_reason"], "pilot_limit")

    def test_cache_rejects_changed_source_settings_and_outputs(self):
        dest = self.output / "sub-001"
        dest.mkdir(parents=True)
        for name in preprocessing.ARTIFACTS:
            (dest / name).write_text("fixture")
        stats = {
            "source_sha256": "source", "config_sha256": "config",
            "artifact_sha256": {name: preprocessing.file_hash(dest / name)
                                for name in preprocessing.ARTIFACTS if name != "qc.json"},
        }
        preprocessing.write_json(dest / "qc.json", stats)
        self.assertEqual(preprocessing.check_cache(dest, "source", "config"), stats)
        for source, config in (("changed", "config"), ("source", "changed")):
            with self.assertRaisesRegex(ValueError, "Source or settings changed"):
                preprocessing.check_cache(dest, source, config)
        (dest / "t1.nii.gz").write_text("changed")
        with self.assertRaisesRegex(ValueError, "Changed output"):
            preprocessing.check_cache(dest, "source", "config")

    def test_old_or_partial_outputs_cannot_be_silently_skipped(self):
        dest = self.output / "sub-001"
        dest.mkdir(parents=True)
        (dest / "t1.nii.gz").write_text("old result")
        with self.assertRaisesRegex(ValueError, "Incomplete output"):
            preprocessing.check_cache(dest, "source", "config")

    def test_dry_run_is_read_only_and_does_not_need_mri_libraries(self):
        self.scan("sub-001_T1w.nii.gz")
        result = subprocess.run(
            [sys.executable, str(SCRIPT), str(self.input), str(self.output), "--dry-run"],
            text=True, capture_output=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("sub-001", result.stdout)
        self.assertFalse(self.output.exists())

    def test_manifest_round_trip_preserves_paths_and_exclusions(self):
        self.scan("sub-001_T1w.nii.gz")
        self.scan("sub-002_T1w.nii.gz")
        self.args.limit = 1
        rows = preprocessing.scan_plan(self.args)
        path = self.root / "manifest.csv"
        preprocessing.write_manifest(path, rows)
        with path.open(newline="") as stream:
            self.assertEqual(list(csv.DictReader(stream)), rows)


if __name__ == "__main__":
    unittest.main()
