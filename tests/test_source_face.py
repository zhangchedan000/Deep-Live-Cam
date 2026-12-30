import unittest
from unittest import mock

import numpy as np
from insightface.app.common import Face

from modules import face_analyser


class SourceFaceTest(unittest.TestCase):
    def test_face_found_directly_is_returned_as_is(self):
        face = Face(bbox=np.array([1, 2, 3, 4], dtype=np.float32))
        with mock.patch.object(face_analyser, "get_one_face", return_value=face) as get:
            self.assertIs(face_analyser.get_source_face(np.zeros((100, 100, 3), np.uint8)), face)
        self.assertEqual(get.call_count, 1)

    def test_close_up_is_retried_with_a_border_and_mapped_back(self):
        frame = np.zeros((400, 400, 3), np.uint8)
        pad = 100  # 25% of 400
        seen = []

        def fake_get_one_face(image):
            seen.append(image.shape)
            if image.shape[0] == 400:
                return None  # the close-up itself: nothing found
            return Face(
                bbox=np.array([pad - 10, pad + 5, pad + 390, pad + 420], dtype=np.float32),
                kps=np.array([[pad + 150, pad + 160], [pad + 250, pad + 160]], dtype=np.float32),
                det_score=0.9,
            )

        with mock.patch.object(face_analyser, "get_one_face", side_effect=fake_get_one_face):
            face = face_analyser.get_source_face(frame)

        self.assertEqual(seen, [(400, 400, 3), (600, 600, 3)])
        # bbox shifted back and clamped to the original image
        np.testing.assert_allclose(face.bbox, [0, 5, 390, 399])
        np.testing.assert_allclose(face.kps, [[150, 160], [250, 160]])

    def test_no_face_even_with_border(self):
        with mock.patch.object(face_analyser, "get_one_face", return_value=None) as get:
            self.assertIsNone(face_analyser.get_source_face(np.zeros((50, 80, 3), np.uint8)))
        self.assertEqual(get.call_count, 2)


if __name__ == "__main__":
    unittest.main()
