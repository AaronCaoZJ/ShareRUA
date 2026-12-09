"""Zero-dependency regression test suite for ShareRUA validator, review builder, packer, and PR auditor."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import tempfile
import unittest

from sharerua.audit_pr import audit_contribution
from sharerua.packer import pack_submission
from sharerua.validate import compute_action_dim, validate_dataset

REPO_ROOT = Path(__file__).resolve().parent.parent
EXAMPLE_DIR = REPO_ROOT / "examples" / "minimal_cup_place"


def _write_jsonl(rows: list[dict], path: Path) -> None:
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")


class ShareRUATestSuite(unittest.TestCase):
    def _clone_example(
        self,
        tmp_dir: Path,
        name: str,
        sub_patch: dict | None = None,
        row_fn=None,
    ) -> Path:
        dst = tmp_dir / name
        shutil.copytree(EXAMPLE_DIR, dst)
        if sub_patch:
            sub = json.loads((dst / "submission.json").read_text(encoding="utf-8"))
            for k, v in sub_patch.items():
                if v is None:
                    sub.pop(k, None)
                elif k == "dataset_meta" and isinstance(v, dict):
                    sub.setdefault("dataset_meta", {}).update(v)
                else:
                    sub[k] = v
            (dst / "submission.json").write_text(json.dumps(sub, indent=2) + "\n", encoding="utf-8")
        if row_fn:
            rows = [
                json.loads(line)
                for line in (dst / "rollouts.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            rows = [row_fn(i, row) for i, row in enumerate(rows)]
            _write_jsonl(rows, dst / "rollouts.jsonl")
        return dst

    def test_compute_action_dim_sums_field_shapes(self) -> None:
        contract = json.loads((EXAMPLE_DIR / "contract.json").read_text(encoding="utf-8"))
        self.assertEqual(compute_action_dim(contract), 7)

    def test_validate_minimal_example(self) -> None:
        report = validate_dataset(EXAMPLE_DIR, write_report=False)
        self.assertEqual(report["status"], "PASS", report)
        self.assertEqual(report["stats"]["episodes"], 2)

    def test_train_eval_split_validation_rules(self) -> None:
        with tempfile.TemporaryDirectory(prefix="sharerua_test_split_") as td:
            td_p = Path(td)

            d_lp_ok = self._clone_example(
                td_p, "lp_eval", {"benchmark_id": "libero_plus", "dataset_split": "eval", "training_eligible": False}
            )
            self.assertEqual(validate_dataset(d_lp_ok, write_report=False)["status"], "PASS")

            d_lp_bad = self._clone_example(
                td_p, "lp_train", {"benchmark_id": "libero_plus", "dataset_split": "train", "training_eligible": True}
            )
            self.assertEqual(validate_dataset(d_lp_bad, write_report=False)["status"], "FAIL")

            def set_l90(_i, r):
                r.setdefault("meta", {})["suite_or_task"] = "libero_90/task_demo"
                return r

            d_l90 = self._clone_example(
                td_p, "l90_train", {"benchmark_id": "libero", "dataset_split": "train", "training_eligible": True}, set_l90
            )
            self.assertEqual(validate_dataset(d_l90, write_report=False)["status"], "PASS")

            def set_l10_train(_i, r):
                r.setdefault("meta", {})["suite_or_task"] = "libero_10/long_task"
                return r

            d_l10_bad = self._clone_example(
                td_p, "l10_train", {"benchmark_id": "libero", "dataset_split": "train", "training_eligible": True}, set_l10_train
            )
            self.assertEqual(validate_dataset(d_l10_bad, write_report=False)["status"], "FAIL")

            def set_mixed(i, r):
                r.setdefault("meta", {})
                if i == 0:
                    r["meta"]["split"] = "train"
                else:
                    r["meta"]["split"] = "eval"
                    r["meta"]["suite_or_task"] = "libero_10/long_task"
                return r

            d_mixed = self._clone_example(
                td_p,
                "mixed_ok",
                {"benchmark_id": "libero", "dataset_split": "split_by_episode_meta", "training_eligible": True},
                set_mixed,
            )
            rep_m = validate_dataset(d_mixed, write_report=False)
            self.assertEqual(rep_m["status"], "PASS", rep_m)
            self.assertEqual(rep_m["stats"]["split_counts"], {"train": 1, "eval": 1, "unlabeled": 0})

    def test_real_robot_two_tier_separation(self) -> None:
        with tempfile.TemporaryDirectory(prefix="sharerua_test_real_") as td:
            td_p = Path(td)

            def mark_partial(i, r):
                r.setdefault("meta", {})
                if i == 1:
                    r["meta"]["success"] = False
                    r["meta"]["outcome_tier"] = "goal_directed_partial"
                else:
                    r["meta"]["success"] = True
                    r["meta"]["outcome_tier"] = "success_complete"
                return r

            d_mix_fail = self._clone_example(
                td_p,
                "real_mix_fail",
                {"benchmark_id": "real_franka", "dataset_meta": {"outcome_tier": "success_complete"}},
                mark_partial,
            )
            self.assertEqual(validate_dataset(d_mix_fail, write_report=False)["status"], "FAIL")

            d_split_ok = self._clone_example(
                td_p,
                "real_split_ok",
                {"benchmark_id": "real_franka", "dataset_meta": {"outcome_tier": "split_by_episode_meta"}},
                mark_partial,
            )
            rep_ok = validate_dataset(d_split_ok, write_report=False)
            self.assertEqual(rep_ok["status"], "PASS", rep_ok)
            self.assertEqual(rep_ok["stats"]["outcome_tier_counts"]["success_complete"], 1)
            self.assertEqual(rep_ok["stats"]["outcome_tier_counts"]["goal_directed_partial"], 1)

    def test_layout_missing_does_not_falsely_trip_over_cap(self) -> None:
        with tempfile.TemporaryDirectory(prefix="sharerua_test_layout_") as td:
            td_p = Path(td)
            d = self._clone_example(td_p, "no_layout", {"is_example": False, "training_eligible": True})
            rows = [json.loads(l) for l in (d / "rollouts.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            expanded = []
            for idx in range(4):
                r = json.loads(json.dumps(rows[0]))
                r["uid"] = f"ep_{idx}"
                r.setdefault("meta", {}).pop("layout_id", None)
                r["meta"].pop("seed", None)
                r["meta"]["suite_or_task"] = "same_task"
                expanded.append(r)
            _write_jsonl(expanded, d / "rollouts.jsonl")
            rep = validate_dataset(d, write_report=False, max_per_layout=2, strict_layout_cap=True)
            self.assertEqual(rep["status"], "PASS", rep)
            self.assertEqual(rep["stats"]["layouts_over_cap"], 0)
            self.assertEqual(rep["stats"]["episodes_missing_layout_id"], 4)
            self.assertTrue(any("lack meta.layout_id" in w for w in rep["warnings"]))

            for r in expanded:
                r["meta"]["layout_id"] = "layout_0"
            _write_jsonl(expanded, d / "rollouts.jsonl")
            rep2 = validate_dataset(d, write_report=False, max_per_layout=2, strict_layout_cap=True)
            self.assertEqual(rep2["status"], "FAIL")
            self.assertEqual(rep2["stats"]["layouts_over_cap"], 1)

    def test_pack_review_and_audit_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory(prefix="sharerua_test_e2e_") as td:
            td_p = Path(td)
            fake_repo = td_p / "repo"
            (fake_repo / "registry").mkdir(parents=True)
            (fake_repo / "contributions").mkdir(parents=True)
            shutil.copy2(REPO_ROOT / "registry" / "wishlist.json", fake_repo / "registry" / "wishlist.json")

            ds = self._clone_example(
                td_p,
                "my_contrib",
                {
                    "slug": "test_lab_libero_sft",
                    "is_example": False,
                    "review_html_path": None,
                    "dataset_split": "train",
                    "training_eligible": True,
                    "hf_dataset_id": "test-lab/libero-sft-v1",
                    "dataset_meta": {
                        "rollout_method": "test_agent_v1",
                        "cot_pattern": "stepwise_visual_cot",
                    },
                },
            )
            contrib_dir = pack_submission(ds, repo_root=fake_repo, max_review_episodes=2)
            self.assertTrue((contrib_dir / "submission.json").exists())
            self.assertTrue((contrib_dir / "contract.json").exists())
            self.assertTrue((contrib_dir / "validation_report.json").exists())
            self.assertFalse((contrib_dir / "review.html").exists())
            self.assertTrue((ds / "review.html").exists())
            self.assertTrue((ds / "review.html.zip").exists())
            self.assertTrue((ds / "PR_DESCRIPTION.md").exists())

            hf_card = (ds / "README.md").read_text(encoding="utf-8")
            self.assertIn("7 DoF", hf_card)
            self.assertIn("stepwise_visual_cot", hf_card)
            self.assertIn("`train`", hf_card)

            rev_html = (ds / "review.html").read_text(encoding="utf-8")
            self.assertIn('"action_dim": 7', rev_html)
            self.assertIn('"dataset_split": "train"', rev_html)

            audit = audit_contribution(contrib_dir, repo_root=fake_repo, verify_hf=False, review_html_path=ds / "review.html")
            self.assertEqual(audit["status"], "PASS", audit)
            self.assertEqual(audit["coexistence_and_quota"]["status"], "PARALLEL_NON_CONFLICTING")


if __name__ == "__main__":
    unittest.main()
