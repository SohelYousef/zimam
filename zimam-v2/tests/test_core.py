import unittest

from zimam_v2.core import Detection, Policy, ReviewEngine, iou

LEFT = (0.1, 0.1, 0.3, 0.4)
RIGHT = (0.6, 0.1, 0.8, 0.4)
SMOKE = Detection("Fire-Smoke", 0.7, LEFT)
OTHER = Detection("Fire-Smoke", 0.8, RIGHT)
DISTRESS = Detection("Person drowning", 0.7, RIGHT)


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.engine = ReviewEngine("sadeem", "camera-1")

    def confirm(self):
        for i in (0, 1):
            self.assertEqual(self.engine.step(i, [SMOKE]), [])
        event, = self.engine.step(2, [SMOKE])
        self.assertEqual(event["event"], "review_requested")
        return event

    def test_stable_evidence_requests_one_review(self):
        event = self.confirm()
        self.assertEqual(event["first_seen_s"], 0)
        self.assertEqual(event["time_s"], 2)
        self.assertEqual(self.engine.step(3, [SMOKE]), [])
        end, = self.engine.finish()
        self.assertEqual(end["case_id"], event["case_id"])
        self.assertEqual(end["event"], "source_ended")
        self.assertEqual(end["last_seen_s"], 3)

    def test_missing_or_weak_evidence_breaks_streak(self):
        low = Detection("Fire-Smoke", 0.34, LEFT)
        for t, hits in enumerate([[SMOKE], [], [SMOKE], [low], [SMOKE], [SMOKE]]):
            self.assertEqual(self.engine.step(t, hits), [])
        self.assertEqual(self.engine.finish(), [])

    def test_multiple_boxes_in_one_sample_do_not_confirm(self):
        self.assertEqual(self.engine.step(0, [SMOKE] * 5), [])
        self.assertEqual(self.engine.step(1, [SMOKE]), [])
        self.assertEqual(len(self.engine.step(2, [SMOKE])), 1)

    def test_disjoint_locations_do_not_accumulate(self):
        for t, det in enumerate([SMOKE, OTHER, SMOKE, OTHER, SMOKE]):
            self.assertEqual(self.engine.step(t, [det]), [])

    def test_independent_tracks(self):
        for t in range(3):
            events = self.engine.step(t, [SMOKE, OTHER])
        self.assertEqual(len({e["case_id"] for e in events}), 2)
        for t in range(3, 6):
            lost = self.engine.step(t, [OTHER])
        self.assertEqual(lost[0]["box_xyxy"], list(LEFT))
        self.assertEqual(lost[0]["event"], "evidence_lost")
        self.assertEqual(self.engine.finish()[0]["box_xyxy"], list(RIGHT))

    def test_ordinary_water_activity_is_context_only(self):
        engine = ReviewEngine("yamm", "lake")
        context = [Detection(name, 1.0, LEFT) for name in
                   ("Boat", "Person in water", "Person out of water")]
        for t in range(5):
            self.assertEqual(engine.step(t, context), [])
        for t in range(5, 8):
            events = engine.step(t, [DISTRESS, *context])
        self.assertEqual([e["label"] for e in events], ["Person drowning"])

    def test_independent_sources(self):
        second = ReviewEngine("sadeem", "camera-2")
        self.confirm()
        self.assertEqual(second.step(0, [SMOKE]), [])
        self.assertNotEqual(self.engine.session, second.session)

    def test_gap_interrupts_evidence(self):
        event = self.confirm()
        gap, = self.engine.step(15, [SMOKE])
        self.assertEqual(gap["event"], "source_gap")
        self.assertEqual(gap["case_id"], event["case_id"])
        self.assertEqual(self.engine.step(16, [SMOKE]), [])
        self.assertNotEqual(self.engine.step(17, [SMOKE])[0]["case_id"], event["case_id"])

    def test_one_missed_sample_does_not_duplicate_active_case(self):
        self.confirm()
        self.assertEqual(self.engine.step(3, []), [])
        for t in range(4, 8):
            self.assertEqual(self.engine.step(t, [SMOKE]), [])

    def test_source_error_is_not_a_clear(self):
        self.confirm()
        self.assertEqual(self.engine.finish(failed=True)[0]["event"], "source_error")
        self.assertEqual(self.engine.finish(), [])
        with self.assertRaises(RuntimeError):
            self.engine.step(4, [])

    def test_invalid_time_or_class_does_not_advance_state(self):
        self.engine.step(1, [SMOKE])
        for t in (0, 1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                self.engine.step(t, [])
        with self.assertRaises(ValueError):
            self.engine.step(2, [DISTRESS])
        self.engine.step(2, [SMOKE])
        self.assertEqual(len(self.engine.step(3, [SMOKE])), 1)

    def test_rejects_bad_inputs(self):
        with self.assertRaises(ValueError):
            ReviewEngine("unknown", "test")
        with self.assertRaises(ValueError):
            ReviewEngine("sadeem", "private/path")
        for opts in ({"score": 2}, {"hits": 0}, {"hits": 1.5}, {"overlap": 0},
                     {"forget_s": float("nan")}, {"max_gap_s": 10}):
            with self.assertRaises(ValueError):
                Policy(**opts)
        for score, rect in [(float("nan"), LEFT), (0.5, (0.4, 0, 0.1, 1)), (1, (0, 0, 2, 1))]:
            with self.assertRaises(ValueError):
                Detection("Fire-Smoke", score, rect)

    def test_overlap(self):
        self.assertEqual(iou(LEFT, RIGHT), 0)
        self.assertAlmostEqual(iou(LEFT, LEFT), 1)
        self.assertAlmostEqual(iou((0, 0, 1, 1), (0, 0, 0.5, 0.5)), 0.25)


if __name__ == "__main__":
    unittest.main()
