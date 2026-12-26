import json
import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from annotation_model import (
    AnnotationData,
    AnnotationObject,
    DEFAULT_ATTRIBUTE_SCHEMA,
    ellipse_bbox,
    ellipse_from_points,
    ellipse_to_polygon,
    cuboid3d_corners,
    normalize_attribute_schema,
    normalize_attributes,
    polyline_length,
)


class TestExtendedAnnotationModel(unittest.TestCase):
    def test_polyline_points_ellipse_cuboid_roundtrip(self):
        objs = [
            AnnotationObject(id='l', type='polyline', label='lane',
                             points=[[0, 0], [10, 10], [20, 5]], attributes={'side': 'left'},
                             z_order=1),
            AnnotationObject(id='p', type='points', label='defect',
                             points=[[1, 2], [3, 4], [5, 6]], z_order=2),
            AnnotationObject(id='e', type='ellipse', label='sign',
                             ellipse=ellipse_from_points(50, 40, 20, 10, 30),
                             z_order=3, occluded=True),
            AnnotationObject(id='c', type='cuboid', label='car',
                             points=[[0, 0], [10, 0], [10, 10], [0, 10],
                                     [2, 2], [12, 2], [12, 12], [2, 12]], z_order=4),
        ]
        data = AnnotationData(objects=objs, classifications=['day'])
        loaded = AnnotationData.from_json(data.to_json())
        self.assertEqual(len(loaded.get_polylines()), 1)
        self.assertEqual(len(loaded.get_points()), 1)
        self.assertEqual(len(loaded.get_ellipses()), 1)
        self.assertEqual(len(loaded.get_cuboids()), 1)
        self.assertEqual(loaded.objects[0].attributes['side'], 'left')
        self.assertEqual(loaded.objects[1].point_count, 3)
        self.assertTrue(loaded.objects[2].occluded)
        self.assertEqual(loaded.objects[2].ellipse['rotation'], 30.0)
        self.assertEqual(len(loaded.objects[3].points), 8)
        self.assertEqual([o.z_order for o in loaded.objects], [1, 2, 3, 4])

    def test_geometry_helpers(self):
        self.assertAlmostEqual(polyline_length([[0, 0], [3, 4]]), 5.0)
        self.assertAlmostEqual(polyline_length([[0, 0], [3, 4], [0, 0]], closed=False), 10.0)
        bbox = ellipse_bbox(50, 40, 20, 10, 0)
        self.assertEqual(bbox, [30.0, 30.0, 70.0, 50.0])
        poly = ellipse_to_polygon(ellipse_from_points(50, 40, 20, 10, 0), segments=16)
        self.assertEqual(len(poly), 16)
        el = AnnotationObject(id='e', type='ellipse', label='x',
                              ellipse=ellipse_from_points(50, 40, 20, 10, 90))
        self.assertEqual(el.get_bbox(), [40.0, 20.0, 60.0, 60.0])
        corners = cuboid3d_corners({'center': [0, 0, 10], 'dimensions': [4, 2, 2],
                                    'calib': {'fx': 100, 'fy': 100, 'cx': 50, 'cy': 50}})
        self.assertEqual(len(corners), 8)

    def test_z_order_assignment_and_sorting(self):
        objs = [
            AnnotationObject(id='a', type='bbox', label='a', bbox=[0, 0, 1, 1], z_order=5),
            AnnotationObject(id='b', type='bbox', label='b', bbox=[0, 0, 1, 1]),
            AnnotationObject(id='c', type='bbox', label='c', bbox=[0, 0, 1, 1], z_order=1),
        ]
        data = AnnotationData(objects=objs)
        data.assign_z_orders()
        self.assertEqual(objs[1].z_order, 6)
        self.assertEqual([o.id for o in data.sorted_objects()], ['c', 'a', 'b'])

    def test_validation_catches_bad_geometry(self):
        bad = [
            AnnotationObject(id='1', type='polyline', label='x', points=[[1, 1]]),
            AnnotationObject(id='2', type='polygon', label='x', points=[[1, 1], [2, 2]]),
            AnnotationObject(id='3', type='ellipse', label='x',
                             ellipse={'cx': 0, 'cy': 0, 'rx': 0, 'ry': 5}),
            AnnotationObject(id='4', type='cuboid', label='x', points=[[1, 1]]),
            AnnotationObject(id='5', type='bbox', label='', bbox=[1, 2, 3]),
        ]
        errors = AnnotationData(objects=bad).validate()
        self.assertEqual(len(errors), 5)
        good = AnnotationData(objects=[AnnotationObject(id='g', type='points', label='p',
                                                        points=[[1, 1]])])
        self.assertEqual(good.validate(), [])

    def test_attribute_schema_and_cvat_attribute_list(self):
        schema = normalize_attribute_schema([
            {'name': 'ocr_text', 'type': 'text', 'default': 'n/a'},
            {'name': 'occluded_flag', 'input_type': 'checkbox', 'default_value': 'true'},
            {'name': 'color', 'input_type': 'select', 'values': 'red, blue'},
        ])
        self.assertEqual(len(schema), 3)
        self.assertEqual(schema[0]['input_type'], 'text')
        self.assertTrue(schema[1]['default_value'])
        self.assertEqual(schema[2]['values'], ['red', 'blue'])
        attrs = normalize_attributes([
            {'name': 'ocr_text', 'value': 'XYZ'},
            {'name': 'occluded_flag', 'value': 'false'},
            {'spec_id': 7, 'value': '42'},
        ])
        self.assertEqual(attrs['ocr_text'], 'XYZ')
        self.assertFalse(attrs['occluded_flag'])
        self.assertEqual(attrs['7'], '42')
        self.assertEqual(normalize_attribute_schema(None), DEFAULT_ATTRIBUTE_SCHEMA)

    def test_legacy_compatibility(self):
        legacy = AnnotationObject(id='b', type='bbox', label='cat', bbox=[1, 2, 3, 4])
        d = legacy.to_dict()
        self.assertNotIn('holes', d)
        self.assertNotIn('attributes', d)
        polygon = AnnotationObject(id='p', type='polygon', label='x',
                                   points=[[0, 0], [5, 0], [5, 5]],
                                   holes=[[[1, 1], [2, 1], [2, 2]]])
        self.assertIn('holes', polygon.to_dict())
        self.assertEqual(polygon.get_bbox(), [0.0, 0.0, 5.0, 5.0])
        empty = AnnotationData.from_json('')
        self.assertEqual(empty.objects, [])
        broken = AnnotationData.from_json('{not-json')
        self.assertEqual(broken.objects, [])


if __name__ == '__main__':
    unittest.main()
