// Automated test for Corner Handle Resizing & Reshaping across all annotation modes
const fs = require('fs');
const path = require('path');
const assert = require('assert');

// Simple DOM & jQuery mock for testing
global.document = {};
global.window = {
    addEventListener: () => {},
    showToast: () => {}
};
global.$ = function(selector) {
    return {
        is: () => false,
        removeClass: function() { return this; },
        addClass: function() { return this; },
        on: function() { return this; },
        data: () => null,
        length: 0
    };
};
global.$.on = () => {};

const vm = require('vm');

// Load annotators
const multiShapeCode = fs.readFileSync(path.join(__dirname, '..', 'static/js/annotation/annotator_multishape.js'), 'utf8');
const detectionCode = fs.readFileSync(path.join(__dirname, '..', 'static/js/annotation/annotator_detection.js'), 'utf8');

vm.runInThisContext(multiShapeCode);
vm.runInThisContext(detectionCode);

console.log('--- Testing MultiShapeAnnotator Corner Handle Resizing & Reshaping ---');

class MockCore {
    constructor() {
        this.annotations = { objects: [] };
        this.selectedObjectId = null;
        this.selectedClass = 'car';
        this.saved = false;
        this.canvas = { style: { cursor: 'default' } };
    }
    screenToCanvasPx(p) { return p; }
    getSelectedObject() {
        return this.annotations.objects.find(o => o.id === this.selectedObjectId) || null;
    }
    getSortedObjects() {
        return (this.annotations.objects || []).slice().sort((a, b) => (a.z_order || 0) - (b.z_order || 0));
    }
    render() {}
    updateSidebarList() {}
    saveAnnotations() { this.saved = true; }
    nextZOrder() { return 1; }
}

// 1. Test BBox Resizing
{
    const core = new MockCore();
    const annotator = new MultiShapeAnnotator(core);
    const box = { id: 'box1', type: 'bbox', bbox: [100, 100, 200, 200], label: 'car' };
    core.annotations.objects.push(box);
    core.selectedObjectId = 'box1';

    // Hover check
    annotator.onMouseMove({ x: 100, y: 100 }, {});
    assert.strictEqual(core.canvas.style.cursor, 'nwse-resize', 'Hovering top-left corner must set nwse-resize cursor');

    // Drag top-left handle outward to (50, 60)
    annotator.onMouseDown({ x: 100, y: 100 }, { button: 0 });
    assert.strictEqual(annotator.drag.mode, 'resize', 'Clicking corner handle must activate resize mode, not move mode');
    assert.strictEqual(annotator.drag.handle.key, 'tl');

    annotator.onMouseMove({ x: 50, y: 60 }, {});
    assert.deepStrictEqual(box.bbox, [50, 60, 200, 200], 'Dragging top-left handle must resize bbox x1, y1 and keep x2, y2 fixed');

    annotator.onMouseUp({ x: 50, y: 60 }, {});
    assert.strictEqual(core.saved, true, 'Releasing resize drag must save annotations');
    console.log('✔ BBox corner resize: PASSED');
}

// 2. Test BBox Edge Midpoint Resizing
{
    const core = new MockCore();
    const annotator = new MultiShapeAnnotator(core);
    const box = { id: 'box1', type: 'bbox', bbox: [100, 100, 200, 200], label: 'car' };
    core.annotations.objects.push(box);
    core.selectedObjectId = 'box1';

    // Drag right-middle handle (200, 150) outward to (250, 150)
    annotator.onMouseDown({ x: 200, y: 150 }, { button: 0 });
    assert.strictEqual(annotator.drag.mode, 'resize');
    assert.strictEqual(annotator.drag.handle.key, 'rm');

    annotator.onMouseMove({ x: 250, y: 160 }, {});
    assert.deepStrictEqual(box.bbox, [100, 100, 250, 200], 'Dragging right-middle handle must resize width only');
    annotator.onMouseUp({ x: 250, y: 160 }, {});
    console.log('✔ BBox edge midpoint resize: PASSED');
}

// 3. Test Polygon Reshaping
{
    const core = new MockCore();
    const annotator = new MultiShapeAnnotator(core);
    const poly = { id: 'poly1', type: 'polygon', points: [[100, 100], [200, 100], [150, 200]], polygon: [[100, 100], [200, 100], [150, 200]], label: 'zone' };
    core.annotations.objects.push(poly);
    core.selectedObjectId = 'poly1';

    // Drag vertex 1 (200, 100) to (280, 120)
    annotator.onMouseDown({ x: 200, y: 100 }, { button: 0 });
    assert.strictEqual(annotator.drag.mode, 'resize');
    assert.strictEqual(annotator.drag.handle.key, 'vertex_1');

    annotator.onMouseMove({ x: 280, y: 120 }, {});
    assert.deepStrictEqual(poly.points[1], [280, 120], 'Dragging polygon vertex handle must reshape polygon');
    assert.deepStrictEqual(poly.polygon[1], [280, 120]);
    annotator.onMouseUp({ x: 280, y: 120 }, {});
    console.log('✔ Polygon vertex reshape: PASSED');
}

// 4. Test Polyline Reshaping
{
    const core = new MockCore();
    const annotator = new MultiShapeAnnotator(core);
    const line = { id: 'line1', type: 'polyline', points: [[50, 50], [150, 150], [250, 300]], label: 'lane' };
    core.annotations.objects.push(line);
    core.selectedObjectId = 'line1';

    // Drag vertex 0 (50, 50) to (30, 80)
    annotator.onMouseDown({ x: 50, y: 50 }, { button: 0 });
    assert.strictEqual(annotator.drag.mode, 'resize');
    assert.strictEqual(annotator.drag.handle.key, 'vertex_0');

    annotator.onMouseMove({ x: 30, y: 80 }, {});
    assert.deepStrictEqual(line.points[0], [30, 80], 'Dragging polyline vertex handle must reshape lane line');
    annotator.onMouseUp({ x: 30, y: 80 }, {});
    console.log('✔ Polyline vertex reshape: PASSED');
}

// 5. Test Points Counting Reshaping
{
    const core = new MockCore();
    const annotator = new MultiShapeAnnotator(core);
    const pts = { id: 'pts1', type: 'points', points: [[100, 100], [200, 200], [300, 300]], label: 'trees' };
    core.annotations.objects.push(pts);
    core.selectedObjectId = 'pts1';

    // Drag point 1 (200, 200) to (210, 220)
    annotator.onMouseDown({ x: 200, y: 200 }, { button: 0 });
    assert.strictEqual(annotator.drag.mode, 'resize');
    assert.strictEqual(annotator.drag.handle.key, 'point_1');

    annotator.onMouseMove({ x: 210, y: 220 }, {});
    assert.deepStrictEqual(pts.points[1], [210, 220], 'Dragging individual point must reposition only that point');
    assert.deepStrictEqual(pts.points[0], [100, 100], 'Other points must remain unaffected');
    annotator.onMouseUp({ x: 210, y: 220 }, {});
    console.log('✔ Points individual reposition: PASSED');
}

// 6. Test Ellipse Radii Resizing
{
    const core = new MockCore();
    const annotator = new MultiShapeAnnotator(core);
    const el = { id: 'el1', type: 'ellipse', ellipse: { cx: 200, cy: 200, rx: 50, ry: 30, rotation: 0 }, label: 'cell' };
    core.annotations.objects.push(el);
    core.selectedObjectId = 'el1';

    // Cardinal handle: right (250, 200) dragged to (280, 200)
    annotator.onMouseDown({ x: 250, y: 200 }, { button: 0 });
    assert.strictEqual(annotator.drag.mode, 'resize');
    assert.strictEqual(annotator.drag.handle.key, 'right');

    annotator.onMouseMove({ x: 280, y: 200 }, {});
    assert.strictEqual(el.ellipse.rx, 80, 'Dragging right handle must expand ellipse rx to 80');
    assert.strictEqual(el.ellipse.ry, 30, 'ry must remain unchanged');
    annotator.onMouseUp({ x: 280, y: 200 }, {});

    // Corner handle: top-right (200 + 80, 200 - 30) = (280, 170) dragged to (300, 150)
    annotator.onMouseDown({ x: 280, y: 170 }, { button: 0 });
    assert.strictEqual(annotator.drag.mode, 'resize');
    assert.strictEqual(annotator.drag.handle.key, 'tr');

    annotator.onMouseMove({ x: 300, y: 150 }, {});
    assert.strictEqual(el.ellipse.rx, 100);
    assert.strictEqual(el.ellipse.ry, 50);
    annotator.onMouseUp({ x: 300, y: 150 }, {});
    console.log('✔ Ellipse radii resize: PASSED');
}

// 7. Test Cuboid Front & Back Face Resizing
{
    const core = new MockCore();
    const annotator = new MultiShapeAnnotator(core);
    const cuboid = {
        id: 'cub1',
        type: 'cuboid',
        points: [
            [100, 100], [200, 100], [200, 200], [100, 200], // front face (0..3)
            [120, 80], [220, 80], [220, 180], [120, 180]    // back face (4..7, dx=20, dy=20)
        ],
        cuboid: {},
        label: 'vehicle'
    };
    core.annotations.objects.push(cuboid);
    core.selectedObjectId = 'cub1';

    // Drag front-top-left (100, 100) to (80, 70)
    annotator.onMouseDown({ x: 100, y: 100 }, { button: 0 });
    assert.strictEqual(annotator.drag.mode, 'resize');
    assert.strictEqual(annotator.drag.handle.key, 'vertex_0');

    annotator.onMouseMove({ x: 80, y: 70 }, {});
    assert.deepStrictEqual(cuboid.points[0], [80, 70], 'Front-top-left corner updated');
    assert.deepStrictEqual(cuboid.points[4], [100, 50], 'Back face must automatically follow 3D extrusion offset');
    annotator.onMouseUp({ x: 80, y: 70 }, {});

    // Drag back-top-right corner -> adjust 3D perspective extrusion
    const p5 = cuboid.points[5];
    annotator.onMouseDown({ x: p5[0], y: p5[1] }, { button: 0 });
    assert.strictEqual(annotator.drag.mode, 'resize');
    assert.strictEqual(annotator.drag.handle.key, 'vertex_5');

    annotator.onMouseMove({ x: 240, y: 60 }, {});
    assert.deepStrictEqual(cuboid.points[5], [240, 60]);
    annotator.onMouseUp({ x: 240, y: 60 }, {});
    console.log('✔ Cuboid 3D corner resize & perspective adjustment: PASSED');
}

// 8. Test Direct Unselected Corner Handle Click
{
    const core = new MockCore();
    const annotator = new MultiShapeAnnotator(core);
    const box = { id: 'box99', type: 'bbox', bbox: [300, 300, 500, 500], label: 'person' };
    core.annotations.objects.push(box);
    core.selectedObjectId = null; // NOT selected yet

    // Click directly on bottom-right corner (500, 500)
    annotator.onMouseDown({ x: 500, y: 500 }, { button: 0 });
    assert.strictEqual(core.selectedObjectId, 'box99', 'Direct corner click on unselected object must select it');
    assert.strictEqual(annotator.drag.mode, 'resize', 'Direct corner click must enter resize mode immediately without moving');
    assert.strictEqual(annotator.drag.handle.key, 'br');

    annotator.onMouseMove({ x: 600, y: 650 }, {});
    assert.deepStrictEqual(box.bbox, [300, 300, 600, 650]);
    annotator.onMouseUp({ x: 600, y: 650 }, {});
    console.log('✔ Direct unselected corner click & resize: PASSED');
}

// 9. Test DetectionAnnotator
{
    const core = new MockCore();
    const annotator = new DetectionAnnotator(core);
    const box = { id: 'det1', type: 'bbox', bbox: [50, 50, 150, 150], label: 'dog' };
    core.annotations.objects.push(box);
    core.selectedObjectId = 'det1';

    // Drag top-right corner (150, 50) to (180, 30)
    annotator.onMouseDown({ x: 150, y: 50 }, { button: 0 });
    assert.strictEqual(annotator.drag.mode, 'resize');
    assert.strictEqual(annotator.drag.handle.key, 'tr');

    annotator.onMouseMove({ x: 180, y: 30 }, {});
    assert.deepStrictEqual(box.bbox, [50, 30, 180, 150]);
    annotator.onMouseUp({ x: 180, y: 30 }, {});
    console.log('✔ DetectionAnnotator corner resize: PASSED');
}

console.log('\nALL 9 TESTS PASSED! Corner handle resizing and reshaping verified successfully.');
