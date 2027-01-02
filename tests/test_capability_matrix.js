// Capability-matrix logic tests: mixed paint/hole/vertex editing,
// duplicate + copy-to-frame, ellipse rotation, cuboid metadata,
// mask/tag handles, points append, pose append, frame attributes.
const fs = require('fs');
const path = require('path');
const assert = require('assert');
const vm = require('vm');

// ---- DOM / jQuery mocks ----
const keydownHandlers = [];
function chainable() {
    const o = {
        length: 0,
        is: () => false,
        off: function () { return o; },
        on: function () { return o; },
        toggleClass: function () { return o; },
        toggle: function () { return o; },
        val: function () { return ''; },
        text: function () { return o; },
        prop: function () { return o; },
        show: function () { return o; },
        hide: function () { return o; },
        empty: function () { return o; },
        append: function () { return o; },
        data: () => null,
        removeClass: function () { return o; },
        addClass: function () { return o; },
        attr: function () { return o; },
        each: function () { return o; },
        find: function () { return o; },
        remove: function () { return o; },
        html: function () { return o; },
        click: function () { return o; },
        focus: function () { return o; },
        select: function () { return o; },
    };
    return o;
}
global.$ = function () { return chainable(); };
global.$.get = () => ({ fail: () => {} });

// Minimal raster canvas so the shared paint engine can really run.
function makeRasterCanvas() {
    const canvas = { width: 0, height: 0 };
    canvas.getContext = () => {
        if (canvas._ctx) return canvas._ctx;
        const ctx = {
            tx: 0, ty: 0, paths: [], current: null,
            globalCompositeOperation: 'source-over',
            lineWidth: 1, fillStyle: '', strokeStyle: '',
            translate(x, y) { this.tx += x; this.ty += y; },
            save() {}, restore() {},
            beginPath() { this.paths = []; this.current = null; },
            moveTo(x, y) { this.current = { pts: [[x + this.tx, y + this.ty]] }; this.paths.push(this.current); },
            lineTo(x, y) { if (this.current) this.current.pts.push([x + this.tx, y + this.ty]); },
            closePath() { if (this.current) this.current.closed = true; },
            arc(x, y, r) { this.paths.push({ circle: [x + this.tx, y + this.ty, r] }); },
            _buffer() {
                if (!canvas._data || canvas._data.length !== canvas.width * canvas.height * 4) {
                    canvas._data = new Uint8ClampedArray(canvas.width * canvas.height * 4);
                }
                return canvas._data;
            },
            _set(x, y, on) {
                if (x < 0 || y < 0 || x >= canvas.width || y >= canvas.height) return;
                this._buffer()[(y * canvas.width + x) * 4 + 3] = on ? 255 : 0;
            },
            _inside(px, py) {
                let inside = false;
                for (const p of this.paths) {
                    if (p.circle) {
                        const [cx, cy, r] = p.circle;
                        if (Math.hypot(px - cx, py - cy) <= r) return true;
                    } else if (p.pts && p.pts.length >= 3) {
                        let c = false;
                        const vs = p.pts;
                        for (let i = 0, j = vs.length - 1; i < vs.length; j = i++) {
                            const xi = vs[i][0], yi = vs[i][1], xj = vs[j][0], yj = vs[j][1];
                            if (((yi > py) !== (yj > py)) &&
                                (px < (xj - xi) * (py - yi) / ((yj - yi) || 1e-9) + xi)) c = !c;
                        }
                        if (c) inside = !inside; // evenodd across subpaths
                    }
                }
                return inside;
            },
            fill() {
                const on = this.globalCompositeOperation !== 'destination-out';
                for (let y = 0; y < canvas.height; y++) {
                    for (let x = 0; x < canvas.width; x++) {
                        if (this._inside(x + 0.5, y + 0.5)) this._set(x, y, on);
                    }
                }
            },
            stroke() {
                const on = this.globalCompositeOperation !== 'destination-out';
                const r = this.lineWidth / 2;
                const segs = [];
                for (const p of this.paths) {
                    if (!p.pts) continue;
                    for (let i = 1; i < p.pts.length; i++) segs.push([p.pts[i - 1], p.pts[i]]);
                }
                for (let y = 0; y < canvas.height; y++) {
                    for (let x = 0; x < canvas.width; x++) {
                        for (const [a, b] of segs) {
                            const dx = b[0] - a[0], dy = b[1] - a[1];
                            const len2 = dx * dx + dy * dy;
                            let t = len2 ? ((x - a[0]) * dx + (y - a[1]) * dy) / len2 : 0;
                            t = Math.max(0, Math.min(1, t));
                            if (Math.hypot(x - (a[0] + t * dx), y - (a[1] + t * dy)) <= r) {
                                this._set(x, y, on);
                                break;
                            }
                        }
                    }
                }
            },
            getImageData(x, y, w, h) {
                const src = this._buffer();
                const out = new Uint8ClampedArray(w * h * 4);
                for (let row = 0; row < h; row++) {
                    const s = ((y + row) * canvas.width + x) * 4;
                    out.set(src.subarray(s, s + w * 4), row * w * 4);
                }
                return { data: out, width: w, height: h };
            },
        };
        canvas._ctx = ctx;
        return ctx;
    };
    return canvas;
}
global.document = {
    getElementById: () => null,
    createElement: (tag) => {
        if (tag === 'canvas') return makeRasterCanvas();
        return {
            style: {}, className: '', innerHTML: '', textContent: '', title: '',
            children: [],
            appendChild(c) { this.children.push(c); return c; },
            setAttribute() {},
            addEventListener() {},
            focus() {}, select() {}, remove() {},
        };
    },
    activeElement: null,
    body: { appendChild() {} },
};
global.window = {
    addEventListener: (type, fn) => { if (type === 'keydown') keydownHandlers.push(fn); },
    showToast: () => {},
    sysAlert: () => {},
};
global.localStorage = { getItem: () => null, setItem: () => {} };

const load = (rel) => vm.runInThisContext(
    fs.readFileSync(path.join(__dirname, '..', rel), 'utf8'), { filename: rel });
load('static/js/annotation/annotation_core.js');
load('static/js/annotation/annotator_segmentation.js');
load('static/js/annotation/annotator_classification.js');
load('static/js/annotation/annotator_pose.js');
load('static/js/annotation/annotator_multishape.js');

class MockCore {
    constructor() {
        this.annotations = { objects: [], classifications: [] };
        this.selectedObjectId = null;
        this.selectedClass = 'car';
        this.canvas = { style: { cursor: 'default' } };
        this.image = { naturalWidth: 220, naturalHeight: 220 };
        this.currentFrame = 5;
        this.videoUuid = 'vid-1';
        this.annotationType = 'mixed';
        this.savedCount = 0;
        this._frameStates = new Map();
        this._frameVersions = new Map();
    }
    screenToCanvasPx(p) { return p; }
    px(p) { return p; }
    getSelectedObject() {
        return this.annotations.objects.find(o => o.id === this.selectedObjectId) || null;
    }
    getObjects() { return this.annotations.objects; }
    getSortedObjects() {
        return this.annotations.objects.slice().sort((a, b) => (a.z_order || 0) - (b.z_order || 0));
    }
    nextZOrder() {
        return this.annotations.objects.reduce((m, o) => Math.max(m, o.z_order || 0), -1) + 1;
    }
    guardFrameReady() { return true; }
    isFrameReady() { return true; }
    render() {}
    updateSidebarList() {}
    saveAnnotations() { this.savedCount++; return Promise.resolve({ success: true }); }
    classColorFor() { return '#38BDF8'; }
    colorWithAlpha(c) { return c; }
    fillAlphaForState(s, f) { return f; }
    labelVisible() { return true; }
}
function keyEvent(key, opts = {}) {
    return Object.assign({
        key, ctrlKey: false, metaKey: false, altKey: false, shiftKey: false,
        target: {}, preventDefault() { this.defaultPrevented = true; },
    }, opts);
}
function dispatchKey(e) { keydownHandlers.slice().forEach(fn => fn(e)); }

let passed = 0;
function check(name, fn) {
    return Promise.resolve().then(fn).then(() => {
        passed++;
        console.log('ok -', name);
    });
}

(async () => {
    // 1. Mixed brush creates a polygon through the shared engine.
    await check('mixed brush creates polygon', () => {
        const core = new MockCore();
        const ann = new MultiShapeAnnotator(core);
        ann.setPaintTool('brush');
        assert.strictEqual(ann.paintTool, 'brush');
        assert.strictEqual(ann.tool, 'polygon');
        ann.onMouseDown({ x: 50, y: 50 }, { button: 0, detail: 1 });
        ann.onMouseMove({ x: 90, y: 50 }, {});
        ann.onMouseUp({ x: 90, y: 50 }, {});
        assert.strictEqual(core.annotations.objects.length, 1);
        const obj = core.annotations.objects[0];
        assert.strictEqual(obj.type, 'polygon');
        assert.strictEqual(obj.label, 'car');
        assert.ok(obj.polygon.length >= 3);
        assert.strictEqual(obj.points.length, obj.polygon.length);
    });

    // 2. Mixed eraser carves / removes.
    await check('mixed eraser removes painted polygon', () => {
        const core = new MockCore();
        const ann = new MultiShapeAnnotator(core);
        const ring = [[30, 30], [110, 30], [110, 110], [30, 110]];
        core.annotations.objects.push({
            id: 'p1', type: 'polygon', label: 'car',
            polygon: ring, points: ring.map(q => q.slice()), holes: [], z_order: 0,
        });
        ann.setPaintTool('eraser');
        ann.brushRadius = 60;
        ann.onMouseDown({ x: 70, y: 70 }, { button: 0, detail: 1 });
        ann.onMouseMove({ x: 70, y: 70 }, {});
        ann.onMouseUp({ x: 70, y: 70 }, {});
        assert.strictEqual(core.annotations.objects.length, 0);
    });

    // 3. Add Hole through shared closeHole + validation.
    await check('mixed add hole', () => {
        const core = new MockCore();
        const ann = new MultiShapeAnnotator(core);
        const ring = [[10, 10], [150, 10], [150, 150], [10, 150]];
        core.annotations.objects.push({
            id: 'p1', type: 'polygon', label: 'car',
            points: ring, holes: [], z_order: 0, // points-only import
        });
        core.selectedObjectId = 'p1';
        ann.setPaintTool('add_hole');
        assert.strictEqual(ann.paintTool, 'add_hole');
        ann.onMouseDown({ x: 50, y: 50 }, { button: 0, detail: 1 });
        ann.onMouseDown({ x: 90, y: 50 }, { button: 0, detail: 1 });
        ann.onMouseDown({ x: 70, y: 90 }, { button: 0, detail: 1 });
        assert.strictEqual(ann.closeHole(), true);
        const obj = core.annotations.objects[0];
        assert.strictEqual(obj.holes.length, 1);
        assert.strictEqual(obj.holes[0].length, 3);
        assert.ok(Array.isArray(obj.polygon), 'mirror normalized');
    });

    // 4. Hovered vertex delete: outer, hole<3 removes whole hole,
    //    polyline floor, points single delete.
    await check('hovered vertex delete rules', () => {
        const core = new MockCore();
        const ann = new MultiShapeAnnotator(core);
        const ring = [[0, 0], [100, 0], [100, 100], [0, 100]];
        const poly = {
            id: 'p1', type: 'polygon', label: 'car', polygon: ring,
            points: ring.map(q => q.slice()),
            holes: [[[20, 20], [40, 20], [30, 40]]], z_order: 0,
        };
        core.annotations.objects.push(poly);
        core.selectedObjectId = 'p1';
        ann.hoveredHandle = { id: 'p1', key: 'hole_0_1', index: 1, holeIndex: 0 };
        assert.strictEqual(ann.deleteHoveredVertex(), true);
        assert.strictEqual(poly.holes.length, 0, 'hole below 3 points removed whole');
        ann.hoveredHandle = { id: 'p1', key: 'vertex_1', index: 1 };
        assert.strictEqual(ann.deleteHoveredVertex(), true);
        assert.strictEqual(poly.polygon.length, 3);
        assert.strictEqual(poly.points.length, 3);
        ann.hoveredHandle = { id: 'p1', key: 'vertex_0', index: 0 };
        assert.strictEqual(ann.deleteHoveredVertex(), true, 'handled, not object delete');
        assert.strictEqual(poly.polygon.length, 3, 'triangle floor kept');

        const line = { id: 'l1', type: 'polyline', label: 'lane', points: [[0, 0], [50, 0], [100, 0]], z_order: 1 };
        core.annotations.objects.push(line);
        ann.hoveredHandle = { id: 'l1', key: 'vertex_1', index: 1 };
        assert.strictEqual(ann.deleteHoveredVertex(), true);
        assert.strictEqual(line.points.length, 2);
        ann.hoveredHandle = { id: 'l1', key: 'vertex_0', index: 0 };
        ann.deleteHoveredVertex();
        assert.strictEqual(line.points.length, 2, 'polyline floor kept');

        const pts = { id: 'pt1', type: 'points', label: 'car', points: [[1, 1], [2, 2]], point_count: 2, z_order: 2 };
        core.annotations.objects.push(pts);
        ann.hoveredHandle = { id: 'pt1', key: 'point_0', index: 0 };
        assert.strictEqual(ann.deleteHoveredVertex(), true);
        assert.strictEqual(pts.points.length, 1);
        assert.strictEqual(pts.point_count, 1);
    });

    // 5. Backspace pops drawing buffer before deleting objects.
    await check('backspace pops buffer first', () => {
        const core = new MockCore();
        const ann = new MultiShapeAnnotator(core);
        core.annotations.objects.push({ id: 'b1', type: 'bbox', label: 'car', bbox: [0, 0, 9, 9], z_order: 0 });
        core.selectedObjectId = 'b1';
        ann.polygonPoints = [[1, 1], [2, 2]];
        const before = keydownHandlers.length;
        dispatchKey(keyEvent('Backspace'));
        assert.strictEqual(ann.polygonPoints.length, 1);
        assert.strictEqual(core.annotations.objects.length, 1, 'object not deleted');
        assert.ok(before > 0);
        ann.polygonPoints = [];
    });

    // 6. Midpoint insert for polygon + polyline.
    await check('midpoint vertex insert', () => {
        const core = new MockCore();
        const ann = new MultiShapeAnnotator(core);
        const ring = [[0, 0], [100, 0], [100, 100], [0, 100]];
        const poly = { id: 'p1', type: 'polygon', label: 'car', polygon: ring, points: ring.map(q => q.slice()), holes: [], z_order: 0 };
        core.annotations.objects.push(poly);
        core.selectedObjectId = 'p1';
        assert.strictEqual(ann.insertVertexAtMidpoint({ x: 50, y: 0 }), true);
        assert.strictEqual(poly.polygon.length, 5);
        assert.deepStrictEqual(poly.polygon[1], [50, 0]);

        const line = { id: 'l1', type: 'polyline', label: 'lane', points: [[0, 0], [100, 0]], z_order: 1 };
        core.annotations.objects.push(line);
        core.selectedObjectId = 'l1';
        assert.strictEqual(ann.insertVertexAtMidpoint({ x: 50, y: 0 }), true);
        assert.strictEqual(line.points.length, 3);
    });

    // 7. Points append to selected group (append mode + Alt+click).
    await check('points append to selected group', () => {
        const core = new MockCore();
        const ann = new MultiShapeAnnotator(core, { allowedTools: ['points', 'select'], defaultTool: 'points' });
        const grp = { id: 'pt1', type: 'points', label: 'car', points: [[1, 1]], point_count: 1, z_order: 0 };
        core.annotations.objects.push(grp);
        core.selectedObjectId = 'pt1';
        ann.pointsAppendMode = true;
        ann.onMouseDown({ x: 30, y: 40 }, { button: 0, detail: 1 });
        assert.strictEqual(grp.points.length, 2);
        assert.strictEqual(grp.point_count, 2);
        ann.pointsAppendMode = false;
        ann.onMouseDown({ x: 50, y: 60 }, { button: 0, detail: 1, altKey: true });
        assert.strictEqual(grp.points.length, 3);
    });

    // 8. Ellipse rotation: slider path, R key path, rot handle drag.
    await check('ellipse rotation editing', () => {
        const core = new MockCore();
        const ann = new MultiShapeAnnotator(core);
        const el = {
            id: 'e1', type: 'ellipse', label: 'car', z_order: 0, rotation: 0,
            ellipse: { cx: 100, cy: 100, rx: 60, ry: 30, rotation: 0 },
            points: [[100, 100]],
        };
        core.annotations.objects.push(el);
        core.selectedObjectId = 'e1';
        ann.setSelectedEllipseRotation(45, true);
        assert.strictEqual(el.ellipse.rotation, 45);
        assert.strictEqual(el.rotation, 45);
        ann.adjustSelectedEllipseRotation(-15);
        assert.strictEqual(el.ellipse.rotation, 30);
        const handles = ann.getObjectHandles(el);
        assert.ok(handles.some(h => h.key === 'rot'), 'rot handle exists');
        const snap = JSON.parse(JSON.stringify(el));
        // Pointer due right of center => rotation 90.
        ann.resizeObject(el, snap, { key: 'rot' }, { x: 200, y: 100 });
        assert.strictEqual(el.ellipse.rotation, 90);
        assert.strictEqual(el.rotation, 90);
    });

    // 9. Cuboid: resize preserves z/depth/yaw; panel apply moves corners.
    await check('cuboid metadata preserve + apply', () => {
        const core = new MockCore();
        const ann = new MultiShapeAnnotator(core);
        const pts = [[10, 20], [110, 20], [110, 80], [10, 80],
                     [38, 3], [138, 3], [138, 63], [38, 63]];
        const cub = {
            id: 'c1', type: 'cuboid', label: 'car', z_order: 0, points: pts,
            cuboid: {
                points: pts, center: [74, 41.5, 12.5],
                dimensions: [128, 77, 4.2], rotation_y: -0.7,
                coordinate_system: 'camera',
            },
        };
        core.annotations.objects.push(cub);
        core.selectedObjectId = 'c1';
        const snap = JSON.parse(JSON.stringify(cub));
        ann.resizeObject(cub, snap, { key: 'vertex_2', index: 2 }, { x: 130, y: 100 });
        assert.strictEqual(cub.cuboid.center[2], 12.5, 'center z preserved');
        assert.strictEqual(cub.cuboid.dimensions[2], 4.2, 'depth preserved');
        assert.strictEqual(cub.cuboid.rotation_y, -0.7, 'yaw preserved');
        assert.strictEqual(cub.cuboid.coordinate_system, 'camera');

        // Camera-space cuboid: 2D panel must refuse to reinterpret
        // metric 3D metadata as pixels; nothing may move.
        const before = cub.points.map(q => q.slice());
        const meta = ann.cuboidMeta(cub);
        meta.center = [meta.center[0] + 10, meta.center[1], 99];
        meta.rotation_y = 0.3;
        assert.strictEqual(ann.applyCuboidMeta(cub, meta), false,
            'camera cuboid panel apply refused');
        assert.deepStrictEqual(cub.points, before, 'camera corners unchanged');
        assert.strictEqual(cub.cuboid.center[2], 12.5, 'camera center z unchanged');
        assert.strictEqual(cub.cuboid.rotation_y, -0.7, 'camera yaw unchanged');

        // Image-space cuboid: same panel edit applies and moves corners.
        cub.cuboid.coordinate_system = 'image';
        assert.strictEqual(ann.applyCuboidMeta(cub, meta), true);
        assert.strictEqual(cub.points[0][0], before[0][0] + 10, 'corners follow center x');
        assert.strictEqual(cub.cuboid.center[2], 99);
        assert.strictEqual(cub.cuboid.rotation_y, 0.3);
    });

    // 10. Mask/tag handles, resize scaling, translate bbox sync.
    await check('mask/tag handles + bbox sync', () => {
        const core = new MockCore();
        const ann = new MultiShapeAnnotator(core);
        const mask = {
            id: 'm1', type: 'mask', label: 'car', z_order: 0,
            bbox: [0, 0, 100, 50], points: [[0, 0], [100, 0], [100, 50], [0, 50]],
        };
        core.annotations.objects.push(mask);
        core.selectedObjectId = 'm1';
        assert.strictEqual(ann.getObjectHandles(mask).length, 8);
        const snap = JSON.parse(JSON.stringify(mask));
        ann.resizeObject(mask, snap, { key: 'br' }, { x: 200, y: 100 });
        assert.deepStrictEqual(mask.bbox, [0, 0, 200, 100]);
        assert.deepStrictEqual(mask.points[2], [200, 100], 'points scaled with bbox');

        const tag = { id: 't1', type: 'tag', label: 'scene', z_order: 1, bbox: [10, 10, 60, 40] };
        core.annotations.objects.push(tag);
        const tagSnap = JSON.parse(JSON.stringify(tag));
        ann.translateObject(tag, tagSnap, 5, 7);
        assert.deepStrictEqual(tag.bbox, [15, 17, 65, 47], 'tag bbox follows drag');

        const poly = { id: 'p9', type: 'polygon', label: 'car', z_order: 2,
            polygon: [[0, 0], [10, 0], [10, 10]], points: [[0, 0], [10, 0], [10, 10]],
            holes: [], bbox: [0, 0, 10, 10] };
        const polySnap = JSON.parse(JSON.stringify(poly));
        ann.translateObject(poly, polySnap, 3, 4);
        assert.deepStrictEqual(poly.bbox, [3, 4, 13, 14], 'polygon bbox follows drag');
    });

    // 11. Duplicate: deep copy, new id, offset, attributes kept.
    await check('duplicate object', () => {
        const core = new MockCore();
        Object.setPrototypeOf(core, AnnotationCore.prototype);
        core.guardFrameReady = () => true;
        core.screenToCanvasPx = (v) => v;
        core.render = () => {};
        core.updateSidebarList = () => {};
        core.saveAnnotations = () => Promise.resolve({ success: true });
        const src = {
            id: 'b1', type: 'bbox', label: 'car', bbox: [10, 10, 60, 60],
            z_order: 0, occluded: true, track_id: 'trk1',
            attributes: { ocr_text: 'ABC' },
        };
        core.annotations.objects.push(src);
        core.selectedObjectId = 'b1';
        const copy = core.duplicateSelectedObject();
        assert.ok(copy && copy.id !== 'b1');
        assert.deepStrictEqual(copy.bbox, [22, 22, 72, 72]);
        assert.strictEqual(copy.attributes.ocr_text, 'ABC');
        assert.strictEqual(copy.occluded, true);
        assert.strictEqual(copy.track_id, null);
        assert.strictEqual(core.selectedObjectId, copy.id);
        assert.strictEqual(src.bbox[0], 10, 'source untouched');
    });

    // 12. Copy to next frame keeps ID, replaces same-ID seed.
    await check('copy to adjacent frame same ID', async () => {
        const core = new MockCore();
        Object.setPrototypeOf(core, AnnotationCore.prototype);
        core.guardFrameReady = () => true;
        core.screenToCanvasPx = (v) => v;
        core.render = () => {};
        core.updateSidebarList = () => {};
        core.saveAnnotations = () => Promise.resolve({ success: true });
        core.annotations.objects.push({
            id: 'b1', type: 'bbox', label: 'car', bbox: [10, 10, 60, 60],
            z_order: 0, attributes: { ocr_text: 'XYZ' },
        });
        core.selectedObjectId = 'b1';
        // Same-ID replacement on the target requires user confirmation
        // (never silent); approve it like the user clicking Confirm.
        global.window.z2yConfirm = async () => true;
        let posted = null;
        global.fetch = async (url, opts) => {
            if (String(url).startsWith('/getFrameAnnotations')) {
                return { ok: true, json: async () => ({
                    success: true, version: 3,
                    annotations: { objects: [
                        { id: 'b1', type: 'bbox', label: 'car', bbox: [0, 0, 5, 5], z_order: 0 },
                        { id: 'other', type: 'bbox', label: 'bus', bbox: [1, 1, 9, 9], z_order: 1 },
                    ], classifications: ['scene'] },
                }) };
            }
            posted = JSON.parse(opts.body);
            return { ok: true, json: async () => ({ success: true, version: 4 }) };
        };
        const ok = await core.copySelectedToFrame(1);
        assert.strictEqual(ok, true);
        assert.strictEqual(posted.frame_number, 6);
        assert.strictEqual(posted.expected_version, 3);
        const ann = JSON.parse(posted.annotations_json);
        assert.strictEqual(ann.objects.length, 2, 'seed replaced, other kept');
        const seed = ann.objects.find(o => o.id === 'b1');
        assert.deepStrictEqual(seed.bbox, [10, 10, 60, 60]);
        assert.strictEqual(seed.attributes.ocr_text, 'XYZ');
        assert.deepStrictEqual(ann.classifications, ['scene']);
    });

    // 13. Pose append to existing skeleton.
    await check('pose append keypoint to existing', () => {
        const core = new MockCore();
        const pose = new PoseAnnotator(core);
        const obj = {
            id: 'pose1', type: 'keypoint', label: 'person', z_order: 0,
            keypoints: [{ name: 'nose', x: 10, y: 10, v: 2 }], bbox: [0, 0, 20, 20],
        };
        core.annotations.objects.push(obj);
        core.selectedObjectId = 'pose1';
        assert.strictEqual(pose.armAppendKeypoint(), true);
        assert.strictEqual(pose.isFreeformAdding, true);
        pose.onMouseDown({ x: 40, y: 50 }, { button: 0, clientX: 40, clientY: 50 });
        // Name input is shown; confirm it like the user pressing Enter.
        pose.confirmNameInput();
        assert.strictEqual(obj.keypoints.length, 2);
        pose.finishFreeformAdding();
        assert.strictEqual(core.annotations.objects.length, 1, 'existing skeleton kept');
        assert.strictEqual(pose.isAppendingToExisting, false);
    });

    // 14. Classification frame attributes add/remove persistence shape.
    await check('classification frame attributes', async () => {
        const core = new MockCore();
        core.annotationType = 'classification';
        const cls = new ClassificationAnnotator(core);
        assert.strictEqual(await cls.addFrameAttribute('scene', 'rain'), true);
        assert.deepStrictEqual(core.annotations.attributes, { scene: 'rain' });
        assert.ok(core.savedCount > 0);
    });

    console.log(`\n${passed} capability checks passed`);
})().catch(err => {
    console.error(err);
    process.exit(1);
});
