// Logic tests for the r2 front-end review fixes (H1-H3 + medium items).
// Run: node tests/test_r2front_logic.js
'use strict';
const fs = require('fs');
const path = require('path');
const vm = require('vm');
const assert = require('assert');

const root = path.join(__dirname, '..');
let toasts = [];
const sandbox = {
    console,
    setTimeout, clearTimeout, Promise, JSON, Math, Date, Map, Set, WeakMap,
    document: {
        getElementById: () => null,
        addEventListener: () => {},
        activeElement: null,
    },
    localStorage: { getItem: () => null, setItem: () => {} },
};
sandbox.window = sandbox;
sandbox.globalThis = sandbox;
sandbox.addEventListener = () => {};
sandbox.showToast = (msg) => { toasts.push(String(msg)); };
sandbox.$ = function () {
    const chain = {
        off: () => chain, on: () => chain, val: () => '', text: () => chain,
        toggleClass: () => chain, toggle: () => chain, prop: () => chain,
        hide: () => chain, show: () => chain, empty: () => chain,
        append: () => chain, html: () => chain, is: () => false,
        length: 0,
    };
    return chain;
};
vm.createContext(sandbox);
const exportsFor = {
    'annotation_core.js': 'AnnotationCore',
    'annotator_segmentation.js': 'SegmentationAnnotator',
    'annotator_pose.js': 'PoseAnnotator',
    'annotator_multishape.js': 'MultiShapeAnnotator',
};
for (const f of Object.keys(exportsFor)) {
    const code = fs.readFileSync(path.join(root, 'static/js/annotation', f), 'utf8');
    vm.runInContext(code + '\n;globalThis.' + exportsFor[f] + ' = ' + exportsFor[f] + ';',
        sandbox, { filename: f });
}
const { AnnotationCore, MultiShapeAnnotator, PoseAnnotator } = sandbox;
// deepStrictEqual is realm-sensitive for vm-created arrays; compare JSON.
const eq = (actual, expected, msg) =>
    assert.strictEqual(JSON.stringify(actual), JSON.stringify(expected), msg);
assert(AnnotationCore && MultiShapeAnnotator && PoseAnnotator, 'classes loaded');

function fakeCore(objects) {
    return {
        annotations: { objects: objects || [], classifications: [] },
        selectedObjectId: null,
        currentFrame: 5,
        canvas: { style: {} },
        guardFrameReady: () => true,
        getSelectedObject() {
            return this.annotations.objects.find(o => o.id === this.selectedObjectId) || null;
        },
        getObjects() { return this.annotations.objects; },
        nextZOrder() {
            return this.annotations.objects.reduce(
                (m, o) => Math.max(m, Number(o.z_order) || 0), -1) + 1;
        },
        saveAnnotations: () => Promise.resolve({ success: true }),
        updateSidebarList: () => {},
        render: () => {},
        screenToCanvasPx: (v) => v,
    };
}
function multi(core) {
    const m = Object.create(MultiShapeAnnotator.prototype);
    m.core = core;
    m.paintTool = null; m.holePoints = []; m.holeTargetId = null;
    m._bboxCache = new WeakMap();
    return m;
}

async function main() {
    // ---- H3: non-mirror points ring survives paint prepare/restore ----
    {
        const core0 = fakeCore([]);
        const m = multi(core0);
        const longer = [[0,0],[10,0],[10,10],[0,10],[5,12]];
        const obj = { id: 'p1', type: 'polygon',
                      polygon: [[0,0],[10,0],[10,10],[0,10]],
                      points: JSON.parse(JSON.stringify(longer)) };
        core0.annotations.objects.push(obj);
        const st = m.preparePolygonForPaint(obj);
        eq(obj.polygon, longer, 'engine sees real (longer) ring');
        m.restorePolygonAfterPaint(st, false);
        eq(obj.polygon, [[0,0],[10,0],[10,10],[0,10]],
            'no-change restore: polygon exact');
        eq(obj.points, longer, 'no-change restore: points exact');

        const st2 = m.preparePolygonForPaint(obj);
        obj.polygon = [[0,0],[20,0],[20,20],[0,20],[5,22]]; // engine result
        obj.points = obj.polygon.map(q => q.slice());        // engine overwrite
        m.restorePolygonAfterPaint(st2, true);
        eq(obj.points, obj.polygon,
            'points was the real ring: follows new polygon');

        const diff = { id: 'p2', type: 'polygon',
                       polygon: [[0,0],[10,0],[10,10],[0,10]],
                       points: [[1,1],[2,1],[2,2]] };
        core0.annotations.objects.push(diff);
        const st3 = m.preparePolygonForPaint(diff);
        diff.polygon = [[0,0],[12,0],[12,12],[0,12]];
        diff.points = diff.polygon.map(q => q.slice());
        m.restorePolygonAfterPaint(st3, true);
        eq(diff.points, [[1,1],[2,1],[2,2]],
            'different points ring is data: restored untouched');

        const only = { id: 'p3', type: 'polygon', points: [[0,0],[4,0],[4,4]] };
        const st4 = m.preparePolygonForPaint(only);
        m.restorePolygonAfterPaint(st4, false);
        assert(!('polygon' in only), 'unsaved stroke adds no polygon field');
    }

    // ---- H2: non-image cuboid panel/resize/translate preservation ----
    {
        const core = fakeCore([]);
        const m = multi(core);
        const cam = {
            id: 'c1', type: 'cuboid',
            points: [[0,0],[100,0],[100,50],[0,50],[20,-10],[120,-10],[120,40],[20,40]],
            cuboid: {
                points: [[0,0],[100,0],[100,50],[0,50],[20,-10],[120,-10],[120,40],[20,40]],
                location: { x: 1.5, y: 2.5, z: 30 },
                scale: { l: 4, w: 1.8, h: 1.6 },
                rotation: [0, 0.25, 0],
                coordinate_system: 'camera',
            },
        };
        const meta = m.cuboidMeta(cam);
        eq(meta.center, [1.5, 2.5, 30], 'dict location parsed');
        eq(meta.dimensions, [4, 1.8, 1.6], 'dict scale parsed');
        assert.strictEqual(meta.rotation_y, 0.25, 'Euler yaw parsed');
        assert.strictEqual(m.isImageCuboid(cam), false);
        const before = JSON.stringify(cam.cuboid);
        assert.strictEqual(m.applyCuboidMeta(cam, {
            center: [500, 500, 0], dimensions: [200, 100, 1],
            rotation_y: 0, coordinate_system: 'camera',
        }), false, 'panel apply refused for camera cuboid');
        assert.strictEqual(JSON.stringify(cam.cuboid), before, 'metric meta untouched');

        const snap = JSON.parse(JSON.stringify(cam));
        m.resizeObject(cam, snap, { key: 'vertex_2', index: 2 }, { x: 140, y: 80 });
        assert.strictEqual(JSON.stringify(cam.cuboid.location),
            JSON.stringify({ x: 1.5, y: 2.5, z: 30 }), 'resize keeps metric center');
        eq(cam.cuboid.scale, { l: 4, w: 1.8, h: 1.6 },
            'resize keeps metric dimensions');
        eq(cam.cuboid.rotation, [0, 0.25, 0], 'resize keeps yaw');

        const cam2 = JSON.parse(JSON.stringify(snap));
        m.translateObject(cam2, snap, 30, 40);
        eq(cam2.cuboid.location, { x: 1.5, y: 2.5, z: 30 },
            'translate keeps metric center');
        eq(cam2.points[0], [30, 40], 'corners translate');

        // Image cuboid: panel apply + alias sync (dict shapes preserved).
        const img = {
            id: 'c2', type: 'cuboid',
            points: [[0,0],[100,0],[100,50],[0,50],[20,-10],[120,-10],[120,40],[20,40]],
            cuboid: {
                location: { x: 60, y: 20, z: 0 },
                size: [120, 60, 1],
                rotation: [0, 0.1, 0],
                coordinate_system: 'image',
            },
        };
        assert.strictEqual(m.applyCuboidMeta(img, {
            center: [70, 30, 5], dimensions: [240, 120, 2],
            rotation_y: 0.5, coordinate_system: 'image',
        }), true);
        eq(img.cuboid.center, [70, 30, 5]);
        eq(img.cuboid.location, { x: 70, y: 30, z: 5 },
            'location alias synced, dict shape kept');
        eq(img.cuboid.dimensions, [240, 120, 2]);
        eq(img.cuboid.size, [240, 120, 2], 'size alias synced');
        eq(img.cuboid.rotation, [0, 0.5, 0], 'Euler alias synced');
        assert.strictEqual(m.applyCuboidMeta(img, {
            center: [0, 0, 0], dimensions: [0, 10, 1],
            rotation_y: 0, coordinate_system: 'image',
        }), false, 'zero dimension refused');
    }

    // ---- Ellipse alias sync ----
    {
        const m = multi(fakeCore([]));
        const obj = { id: 'e1', type: 'ellipse', rotation: 30,
                      ellipse: { x: 10, y: 20, width: 5, height: 3, rotation_deg: 30 },
                      points: [[10, 20]] };
        const meta = m.ellipseMeta(obj);
        eq([meta.cx, meta.cy, meta.rx, meta.ry, meta.rotation],
            [10, 20, 5, 3, 30]);
        obj.ellipse.cx = 50; obj.ellipse.cy = 60; obj.ellipse.rotation = 45;
        m.syncEllipseAliases(obj);
        assert.strictEqual(obj.ellipse.x, 50);
        assert.strictEqual(obj.ellipse.rotation_deg, 45);
        assert.strictEqual(obj.rotation, 45);
        eq(obj.points, [[50, 60]]);
    }

    // ---- Add-hole reselection cancels ----
    {
        const core = fakeCore([{ id: 'a', type: 'polygon' }, { id: 'b', type: 'polygon' }]);
        const m = multi(core);
        m.paintTool = 'add_hole'; m.holeTargetId = 'a'; m.holePoints = [[1, 1]];
        core.selectedObjectId = 'b';
        assert.strictEqual(m.checkHoleTargetSelection(), false);
        assert.strictEqual(m.paintTool, null);
        eq(m.holePoints, []);
    }

    // ---- Core duplicate/copy: stale id errors, no selected fallback ----
    {
        const core = Object.create(AnnotationCore.prototype);
        core.annotations = { objects: [
            { id: 'sel', type: 'bbox', label: 'x', bbox: [0, 0, 10, 10], z_order: 0 },
        ], classifications: [] };
        core.selectedObjectId = 'sel';
        core.currentFrame = 5;
        core.guardFrameReady = () => true;
        core.screenToCanvasPx = (v) => v;
        core.saveAnnotations = () => Promise.resolve({ success: true });
        core.updateSidebarList = () => {};
        core.render = () => {};
        core.annotator = null;
        toasts = [];
        assert.strictEqual(core.duplicateObjectById('gone'), null);
        assert.strictEqual(core.annotations.objects.length, 1,
            'stale duplicate id does not duplicate the selection');
        assert(toasts.some(t => t.includes('no longer exists')));
        assert.strictEqual(await core.copyObjectToFrame('gone', 1), false);
    }

    // ---- Core copy: flush source first, confirm replace, z handling ----
    {
        const core = Object.create(AnnotationCore.prototype);
        core.annotations = { objects: [
            { id: 'o1', type: 'bbox', label: 'car', bbox: [0, 0, 10, 10], z_order: 0 },
        ], classifications: [] };
        core.selectedObjectId = 'o1';
        core.currentFrame = 5;
        core.videoUuid = 'v';
        core.guardFrameReady = () => true;
        core._frameStates = new Map();
        core._frameVersions = new Map();
        let flushed = false;
        core.flushSaves = async () => { flushed = true; return { success: true, failedFrames: [], conflictFrames: [] }; };
        let targetAnn = { objects: [{ id: 'o1', type: 'bbox', label: 'old', bbox: [1, 1, 2, 2], z_order: 7 }],
                          classifications: [] };
        let posted = null;
        core._fetchFrameAnnotations = async () => ({
            annotations: JSON.parse(JSON.stringify(targetAnn)), version: 3,
        });
        core._postFrameAnnotations = async (frame, ann) => { posted = ann; return { version: 4 }; };
        sandbox.z2yConfirm = async () => false;
        assert.strictEqual(await core.copyObjectToFrame('o1', 1), false,
            'declined replace cancels copy');
        assert.strictEqual(posted, null, 'nothing posted on cancel');
        assert(flushed, 'source flushed before copy');
        sandbox.z2yConfirm = async () => true;
        assert.strictEqual(await core.copyObjectToFrame('o1', 1), true);
        assert.strictEqual(posted.objects[0].label, 'car', 'replaced after confirm');
        assert.strictEqual(posted.objects[0].z_order, 7, 'target layer kept on replace');
        // Flush failure on source aborts.
        core.flushSaves = async () => ({ success: false, failedFrames: [5], conflictFrames: [] });
        posted = null;
        assert.strictEqual(await core.copyObjectToFrame('o1', 1), false);
        assert.strictEqual(posted, null, 'flush failure aborts copy');
    }

    // ---- Pose degenerate rule matches shared validation ----
    {
        const pose = Object.create(PoseAnnotator.prototype);
        assert.strictEqual(pose.isValidPosePrediction(
            { keypoints: [{ x: 1, y: 2, v: 2 }] }), true);
        assert.strictEqual(pose.isValidPosePrediction(
            { keypoints: [{ x: true, y: 2, v: 2 }] }), false, 'boolean coord rejected');
        assert.strictEqual(pose.isValidPosePrediction(
            { keypoints: [{ x: '', y: 2, v: 2 }] }), false, 'empty coord rejected');
        assert.strictEqual(pose.isValidPosePrediction(
            { keypoints: [{ x: 1, y: 2, v: 0 }] }), false, 'all-absent rejected');
        assert.strictEqual(pose.isValidPosePrediction(
            { keypoints: [{ x: '3', y: '4' }] }), true, 'numeric strings, default v');
    }

    console.log('test_r2front_logic: all assertions passed');
}

main().catch((err) => { console.error(err); process.exit(1); });
