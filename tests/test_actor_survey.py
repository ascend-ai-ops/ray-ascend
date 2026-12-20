"""Contract tests for capability evidence across actor lifetimes."""

import unittest
from unittest.mock import patch

from ray_ascend.actor_survey import ActorSurvey
from ray_ascend.capabilities import snapshot


class SurveyTests(unittest.TestCase):
    def setUp(self):
        self.actors = {"learn": "a", "sample": "b"}
        self.survey = ActorSurvey(self.actors, 30000)
        self.rows = [
            dict(role=k, actor=v, request=self.survey.request(k), probe=snapshot())
            for k, v in self.actors.items()
        ]

    def test_no_promotion_or_union(self):
        for row in self.rows:
            row["probe"]["routes"]["yr.tensor"]["registry_key"] = "registered"
        left, right = self.rows
        left["probe"]["routes"]["hccl.tensor"]["registry_key"] = "registered"
        right["probe"]["routes"]["hccl.tensor"]["registry_key"] = "absent"
        result = self.survey.summarize([right, left])
        hccl = result["routes"]["hccl.tensor"]
        self.assertEqual(hccl["sample"]["registry_key"], "absent")
        self.assertEqual(hccl["learn"]["registry_key"], "registered")
        self.assertIsNone(result["selected_backend"])

    def test_clock_deadline_and_rollback(self):
        with patch("ray_ascend.actor_survey.time.monotonic_ns") as clock:
            clock.return_value = 100
            survey = ActorSurvey(self.actors, 1)
            for row in self.rows:
                row["request"] = survey.request(row["role"])
            clock.return_value = 1000099
            self.assertEqual(survey.summarize(self.rows)["elapsed_ns"], 999999)
            for now in (99, 1000100):
                clock.return_value = now
                with self.assertRaisesRegex(ValueError, "expired"):
                    survey.summarize(self.rows)

    def test_mixed_rounds_and_duplicate_coverage(self):
        fresh = ActorSurvey(self.actors, 30000)
        with self.assertRaises(ValueError):
            fresh.summarize(self.rows)
        for rows in (self.rows[:1], [self.rows[0]] * 2):
            with self.assertRaises(ValueError):
                self.survey.summarize(rows)
        with self.assertRaises(ValueError):
            ActorSurvey({"learn": "a", "sample": "a"}, 10)

    def test_wrong_scope_and_wrong_actor(self):
        left, right = self.rows
        for bad in (dict(left, actor="retired"), dict(left, role="driver")):
            with self.assertRaises(ValueError):
                self.survey.summarize([bad, right])
        for change in ({"scope": "cluster"}, {"device_binding": "verified"}):
            bad = dict(left, probe={**left["probe"], **change})
            with self.assertRaises(ValueError):
                self.survey.summarize([bad, right])
        left["probe"]["routes"]["yr.tensor"]["execution"] = "verified"
        with self.assertRaises(ValueError):
            self.survey.summarize(self.rows)
